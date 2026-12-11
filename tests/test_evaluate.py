"""evaluate.py: accuracy, per-signer accuracy, confusion matrix, and the
computational metrics for the setup table."""

import csv
import json

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

import evaluate as evaluate_module
from config import Config
from data import SkeletonDataset, collate_fn
from evaluate import (
    confusion_matrix,
    evaluate,
    evaluate_checkpoint,
    evaluate_split,
    inference_latency,
    per_signer_accuracy,
    predict,
    topk_accuracy,
)
from runtime import build_model, parameter_counts, save_checkpoint, seed_everything
from tests.notebook_helpers import write_split_dataset

ARMS = [(s, t) for s in ("gcn", "gat") for t in ("transformer", "bilstm")]


@pytest.fixture(scope="module")
def dataset_dir(pipeline, tmp_path_factory):
    out_dir, _ = write_split_dataset(pipeline, tmp_path_factory.mktemp("data"))
    return out_dir


@pytest.fixture
def model_and_config(dataset_dir):
    config = Config(dataset_dir=str(dataset_dir), n_classes=2)
    seed_everything(0, True)
    return build_model(config, 2).eval(), config


def test_topk_accuracy():
    logits = torch.tensor([[3.0, 2.0, 1.0], [1.0, 3.0, 2.0], [1.0, 2.0, 3.0]])
    labels = torch.tensor([0, 2, 0])      # hit at top-1; hit only at top-2; miss at both
    assert topk_accuracy(logits, labels, 1) == pytest.approx(1 / 3)
    assert topk_accuracy(logits, labels, 2) == pytest.approx(2 / 3)
    assert topk_accuracy(logits, labels, 5) == 1.0          # k capped at the class count


def test_confusion_matrix_rows_are_true_classes():
    m = confusion_matrix(torch.tensor([0, 1, 1, 2]), torch.tensor([0, 0, 1, 2]), 3)
    assert m.tolist() == [[1, 1, 0], [0, 1, 0], [0, 0, 1]]


def test_per_signer_accuracy_has_one_row_per_signer():
    logits = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    labels = torch.tensor([0, 1, 1, 0, 0])
    rows = per_signer_accuracy(logits, labels, ["P_01", "P_02", "P_01", "P_02", "P_02"])
    assert rows == {"P_01": {"n_clips": 2, "top1": 1.0},
                    "P_02": {"n_clips": 3, "top1": pytest.approx(1 / 3)}}


def test_per_signer_accuracy_rejects_misaligned_signers():
    with pytest.raises(ValueError):
        per_signer_accuracy(torch.zeros(3, 2), torch.zeros(3, dtype=torch.long), ["P_01"])


def test_evaluate_matches_a_manual_computation(dataset_dir, model_and_config):
    model, _ = model_and_config
    ds = SkeletonDataset(dataset_dir, "train")
    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=collate_fn)
    loss, top1, top5 = evaluate(model, loader, torch.device("cpu"))

    with torch.no_grad():
        logits = torch.cat([model(x, m) for x, m, _ in loader])
    labels = torch.tensor(ds.labels)
    assert loss == pytest.approx(torch.nn.functional.cross_entropy(logits, labels).item())
    assert top1 == (logits.argmax(1) == labels).float().mean().item()
    assert top5 == 1.0                                       # 2 classes


def test_evaluate_split_reports_every_signer(dataset_dir, model_and_config):
    model, _ = model_and_config
    ds = SkeletonDataset(dataset_dir, "train")              # signers P_01, P_02, P_02
    results = evaluate_split(model, ds, torch.device("cpu"), batch_size=32)
    assert {s: r["n_clips"] for s, r in results["per_signer"].items()} == {"P_01": 1, "P_02": 2}
    assert results["confusion"].sum() == len(ds)
    logits, labels = predict(model, DataLoader(ds, batch_size=32, collate_fn=collate_fn),
                             torch.device("cpu"))
    overall = sum(r["top1"] * r["n_clips"] for r in results["per_signer"].values()) / len(ds)
    assert overall == pytest.approx(results["top1"])


@pytest.mark.parametrize("spatial, temporal", ARMS)
def test_parameter_counts_by_component(dataset_dir, spatial, temporal):
    model = build_model(Config(spatial=spatial, temporal=temporal, n_classes=2), 2)
    counts = parameter_counts(model)
    assert set(counts) == {"spatial", "temporal", "seam", "head", "total"}
    assert all(counts[k] > 0 for k in counts)
    assert counts["total"] == sum(p.numel() for p in model.parameters())
    assert counts["head"] == 64 * 2 + 2


def test_inference_latency(dataset_dir, model_and_config):
    model, _ = model_and_config
    ds = SkeletonDataset(dataset_dir, "train")
    latency = inference_latency(model, ds, torch.device("cpu"), warmup=1)
    assert latency["n_clips"] == len(ds) and latency["median_ms"] > 0 and latency["device"] == "cpu"


def test_evaluate_checkpoint_writes_results_and_confusion(dataset_dir, model_and_config, tmp_path):
    model, config = model_and_config
    ds = SkeletonDataset(dataset_dir, "test")
    path = tmp_path / "best.pt"
    save_checkpoint(path, model, config, 2, epoch=4, label_names=ds.label_names,
                    git_commit="abc", training={"mean_epoch_time_s": 1.5, "peak_gpu_memory_mb": None})

    results = evaluate_checkpoint(path, split="test", out_dir=tmp_path / "eval")

    saved = json.loads((tmp_path / "eval" / "eval_test.json").read_text(encoding="utf-8"))
    assert saved["checkpoint_epoch"] == 4 and saved["n_clips"] == len(ds)
    assert set(saved["per_signer"]) == set(ds.signers)
    comp = saved["computational"]
    assert comp["parameters"]["total"] == sum(p.numel() for p in model.parameters())
    assert comp["mean_epoch_time_s"] == 1.5 and comp["inference_latency_per_clip"]["median_ms"] > 0

    matrix = np.load(tmp_path / "eval" / "confusion_test.npy")
    assert matrix.shape == (2, 2) and matrix.sum() == len(ds)
    with open(tmp_path / "eval" / "confusion_test.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0][1:] == ds.label_names
    assert [list(map(int, r[1:])) for r in rows[1:]] == matrix.tolist()
    assert np.array_equal(results["confusion"], matrix)


def read_predictions(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_evaluate_checkpoint_always_writes_per_clip_predictions(dataset_dir, tmp_path):
    """The primary output: one row per clip with the run's identity, clip id,
    signer, true and predicted label and the logits. Two configurations
    evaluated on the same split pair up clip by clip (what McNemar needs)."""
    ds = SkeletonDataset(dataset_dir, "train")              # 3 clips, signers P_01 / P_02
    files = {}
    for spatial, temporal in (("gcn", "transformer"), ("gat", "bilstm")):
        config = Config(spatial=spatial, temporal=temporal, dataset_dir=str(dataset_dir),
                        n_classes=2, seed=4)
        seed_everything(0, True)
        path = tmp_path / f"{spatial}-{temporal}" / "best.pt"
        save_checkpoint(path, build_model(config, 2), config, 2, epoch=7,
                        label_names=ds.label_names, git_commit="c0ffee")
        results = evaluate_checkpoint(path, split="train")   # no option to turn it off
        rows = read_predictions(path.parent / "predictions_train.csv")
        files[(spatial, temporal)] = rows

        assert results["predictions_file"] == str(path.parent / "predictions_train.csv")
        assert [r["clip"] for r in rows] == ds.clips
        assert [r["signer"] for r in rows] == ds.signers
        for row, label in zip(rows, ds.labels):
            assert (row["experiment"], row["spatial"], row["temporal"], row["seed"],
                    row["fold"], row["split"], row["checkpoint_epoch"], row["git_commit"]) == (
                "main-grid", spatial, temporal, "4", "fixed", "train", "7", "c0ffee")
            assert int(row["true_index"]) == label and row["true_label"] == ds.label_names[label]
            logits = [float(row[f"logit:{n}"]) for n in ds.label_names]
            assert int(row["pred_index"]) == int(np.argmax(logits))
            assert row["pred_label"] == ds.label_names[int(row["pred_index"])]
            assert row["correct"] == str(int(row["true_index"] == row["pred_index"]))
        # the aggregate is recomputable from the file
        assert sum(int(r["correct"]) for r in rows) / len(rows) == pytest.approx(results["top1"])

    a, b = files.values()
    assert [r["clip"] for r in a] == [r["clip"] for r in b]   # paired on clip id


def test_write_predictions_rejects_misaligned_inputs(dataset_dir, tmp_path):
    from evaluate import write_predictions

    ds = SkeletonDataset(dataset_dir, "train")
    labels = torch.as_tensor(ds.labels)
    with pytest.raises(ValueError, match="not aligned"):
        write_predictions(tmp_path / "p.csv", ds, torch.zeros(len(ds) - 1, 2), labels[:-1], {})
    wrong = (labels + 1) % 2                                 # every label swapped
    with pytest.raises(ValueError, match="dataset order"):
        write_predictions(tmp_path / "p.csv", ds, torch.zeros(len(ds), 2), wrong, {})


def test_evaluate_cli(dataset_dir, model_and_config, tmp_path, capsys):
    model, config = model_and_config
    path = tmp_path / "best.pt"
    save_checkpoint(path, model, config, 2, epoch=1,
                    label_names=SkeletonDataset(dataset_dir, "val").label_names)
    evaluate_module.main([str(path), "--split", "val"])
    assert "top-1" in capsys.readouterr().out
    assert (tmp_path / "eval_val.json").exists() and (tmp_path / "confusion_val.csv").exists()
