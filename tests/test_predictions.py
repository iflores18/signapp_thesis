"""Per-clip predictions: the primary output of evaluation.

Every downstream statistical test runs from these files, so the guarantees
are tested directly: one row per clip, exactly once; the dataset's clips by
content; aggregates recomputable from the file; distinct runs never
overwriting each other; self-describing; no dependency on wandb.
"""

import csv
import json
import shutil
import sys

import numpy as np
import pytest
import torch

from config import Config
from folds import build_folds
from data import SkeletonDataset, collate_fn
from evaluate import (
    COLUMN_DESCRIPTIONS,
    PREDICTION_KEY,
    PREDICTIONS_FORMAT,
    _verify_written,
    evaluate_checkpoint,
    load_predictions,
    topk_accuracy,
    write_predictions,
)
from runtime import build_model, run_dir, save_checkpoint, seed_everything
from tests.notebook_helpers import DEFAULT_SPEC, write_split_dataset

SPLITS = ("train", "val", "test")


@pytest.fixture(scope="module")
def dataset_dir(pipeline, tmp_path_factory):
    out_dir, _ = write_split_dataset(pipeline, tmp_path_factory.mktemp("data"))
    return out_dir


def make_checkpoint(dataset_dir, root, spatial="gcn", temporal="transformer", seed=4,
                    fold="fixed", epoch=7, folds_file=None):
    """A checkpoint saved where training would save it (runtime.run_dir)."""
    config = Config(spatial=spatial, temporal=temporal, dataset_dir=str(dataset_dir),
                    output_dir=str(root), n_classes=2, seed=seed, fold=fold,
                    **({"folds_file": str(folds_file)} if folds_file else {}))
    seed_everything(seed, True)
    path = run_dir(config) / "best.pt"
    label_names = SkeletonDataset(dataset_dir, "train").label_names
    save_checkpoint(path, build_model(config, 2), config, 2, epoch=epoch,
                    label_names=label_names, git_commit="c0ffee")
    return path, config


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# --- 1-2. one row per clip, exactly once, the dataset's clips --------------------


@pytest.mark.parametrize("split", SPLITS)
def test_one_row_per_clip_and_the_datasets_clips(dataset_dir, tmp_path, split):
    """Row count equals clip count exactly, and the clip ids are the
    Dataset's by content and order. The train split mixes clip lengths
    (3, 7, 5 frames) in one batch, so padded frames are present and must not
    produce rows."""
    path, _ = make_checkpoint(dataset_dir, tmp_path)
    ds = SkeletonDataset(dataset_dir, split)
    if split == "train":
        assert len(set(ds.lengths.tolist())) > 1            # padding happens in this batch

    evaluate_checkpoint(path, split=split, device="cpu")
    rows = read_rows(path.parent / f"predictions_{split}.csv")

    assert len(rows) == len(ds)
    assert [r["clip_id"] for r in rows] == ds.clips
    assert len({r["clip_id"] for r in rows}) == len(rows)
    assert [r["signer"] for r in rows] == ds.signers
    assert [int(r["true_label"]) for r in rows] == ds.labels.tolist()
    assert [r["true_label_name"] for r in rows] == [ds.label_names[i] for i in ds.labels]


def test_row_contents(dataset_dir, tmp_path):
    path, _ = make_checkpoint(dataset_dir, tmp_path, spatial="gat", temporal="bilstm", seed=9)
    evaluate_checkpoint(path, split="train", device="cpu")
    names = SkeletonDataset(dataset_dir, "train").label_names
    for row in read_rows(path.parent / "predictions_train.csv"):
        assert (row["experiment"], row["spatial"], row["temporal"], row["seed"], row["fold"],
                row["split"], row["checkpoint_epoch"], row["git_commit"]) == (
            "main-grid", "gat", "bilstm", "9", "fixed", "train", "7", "c0ffee")
        logits = [float(row[f"logit:{n}"]) for n in names]
        assert int(row["pred_label"]) == int(np.argmax(logits))
        assert row["pred_label_name"] == names[int(row["pred_label"])]
        assert row["correct"] == str(int(row["true_label"] == row["pred_label"]))


def test_logits_round_trip_exactly(dataset_dir, tmp_path):
    """Saved logits reproduce the model's float32 logits bit for bit, so
    top-5, calibration and ranking metrics need no checkpoint reload."""
    path, config = make_checkpoint(dataset_dir, tmp_path)
    evaluate_checkpoint(path, split="train", device="cpu")
    ds = SkeletonDataset(dataset_dir, "train")
    from runtime import load_checkpoint

    model, _ = load_checkpoint(path)
    with torch.no_grad():
        direct = model(*collate_fn([ds[i] for i in range(len(ds))])[:2])
    rows = read_rows(path.parent / "predictions_train.csv")
    saved = torch.tensor([[float(r[f"logit:{n}"]) for n in ds.label_names] for r in rows],
                         dtype=torch.float32)
    assert torch.equal(saved, direct)


# --- 3. aggregates recomputed from the file equal the reported ones ---------------


@pytest.mark.parametrize("split", SPLITS)
def test_accuracy_recomputed_from_the_file_matches_the_report(dataset_dir, tmp_path, split):
    path, _ = make_checkpoint(dataset_dir, tmp_path)
    results = evaluate_checkpoint(path, split=split, device="cpu")
    table = load_predictions(tmp_path, split=split)
    names = SkeletonDataset(dataset_dir, split).label_names

    # exact equality: both are a ratio of integer counts
    assert table["correct"].sum() / len(table) == results["top1"]
    logits = torch.tensor(table[[f"logit:{n}" for n in names]].to_numpy(), dtype=torch.float32)
    labels = torch.tensor(table["true_label"].to_numpy())
    assert topk_accuracy(logits, labels, 5) == results["top5"]


# --- 4. round trip: per-signer accuracy ------------------------------------------


def test_round_trip_per_signer_accuracy(dataset_dir, tmp_path):
    path, _ = make_checkpoint(dataset_dir, tmp_path)
    results = evaluate_checkpoint(path, split="train", device="cpu")      # signers P_01, P_02
    table = load_predictions(tmp_path)

    from_file = table.groupby("signer")["correct"].agg(["count", "mean"])
    assert set(from_file.index) == set(results["per_signer"]) == {"P_01", "P_02"}
    for signer, row in results["per_signer"].items():
        assert from_file.loc[signer, "count"] == row["n_clips"]
        assert from_file.loc[signer, "mean"] == pytest.approx(row["top1"], abs=0)


# --- 5. distinct runs never overwrite each other ---------------------------------


def test_two_configurations_write_distinguishable_files(dataset_dir, tmp_path):
    a, _ = make_checkpoint(dataset_dir, tmp_path, spatial="gcn", temporal="transformer")
    b, _ = make_checkpoint(dataset_dir, tmp_path, spatial="gat", temporal="bilstm")
    evaluate_checkpoint(a, split="test", device="cpu")
    first = (a.parent / "predictions_test.csv").read_bytes()
    evaluate_checkpoint(b, split="test", device="cpu")

    assert a.parent != b.parent
    assert (a.parent / "predictions_test.csv").read_bytes() == first   # untouched
    table = load_predictions(tmp_path)
    n = len(SkeletonDataset(dataset_dir, "test"))
    assert table.groupby(["spatial", "temporal"]).size().to_dict() == {
        ("gat", "bilstm"): n, ("gcn", "transformer"): n}


def test_folds_and_seeds_do_not_overwrite_each_other(dataset_dir, tmp_path):
    """Same configuration, different fold or seed: separate directories."""
    train_set = SkeletonDataset(dataset_dir, "train")
    folds = build_folds(train_set.signers, train_set.labels, train_set.label_names, n_folds=2)
    folds_file = tmp_path / "folds.json"
    folds_file.write_text(json.dumps(folds), encoding="utf-8")
    paths = [make_checkpoint(dataset_dir, tmp_path, fold=f, seed=s, folds_file=folds_file)[0]
             for f, s in (("0", 0), ("1", 0), ("0", 1))]
    for p in paths:
        evaluate_checkpoint(p, split="val", device="cpu")
    assert len({p.parent for p in paths}) == 3
    table = load_predictions(tmp_path)
    # Each run's rows are exactly its fold's validation clips, pooled from all files.
    every_clip = [c for c, _, _ in DEFAULT_SPEC]
    expected = {(f, s): sorted(c for c in every_clip
                               if c.split("/")[0] in folds["folds"][f]["val"])
                for f, s in (("0", 0), ("1", 0), ("0", 1))}
    assert table.groupby(["fold", "seed"])["clip_id"].apply(sorted).to_dict() == expected


def test_run_directory_contains_every_identity_component(tmp_path):
    config = Config(output_dir=str(tmp_path), experiment="exp", fold="f3", spatial="gat",
                    temporal="bilstm", seed=2)
    assert run_dir(config) == tmp_path / "exp" / "f3" / "gat-bilstm-N2-Ls1-Lt1-s2"
    deeper = Config(**{**config.to_dict(), "n_blocks": 3, "L_temporal": 2})
    assert run_dir(deeper) == tmp_path / "exp" / "f3" / "gat-bilstm-N3-Ls1-Lt2-s2"


# --- exactly once, enforced --------------------------------------------------------


def test_loading_rejects_a_clip_repeated_for_the_same_run(dataset_dir, tmp_path):
    """A run copied or evaluated twice into the tree would double-count clips."""
    path, _ = make_checkpoint(dataset_dir, tmp_path)
    evaluate_checkpoint(path, split="test", device="cpu")
    copy = tmp_path / "copy"
    copy.mkdir()
    for suffix in (".csv", ".json"):
        shutil.copy(path.parent / f"predictions_test{suffix}", copy / f"predictions_test{suffix}")
    with pytest.raises(ValueError, match="repeat a clip"):
        load_predictions(tmp_path)


def test_write_rejects_misaligned_or_duplicated_inputs(dataset_dir, tmp_path):
    ds = SkeletonDataset(dataset_dir, "train")
    labels = torch.as_tensor(ds.labels)
    with pytest.raises(ValueError, match="not aligned"):
        write_predictions(tmp_path / "p.csv", ds, torch.zeros(len(ds) - 1, 2), labels[:-1], {})
    with pytest.raises(ValueError, match="dataset order"):
        write_predictions(tmp_path / "p.csv", ds, torch.zeros(len(ds), 2), (labels + 1) % 2, {})
    ds.clips[1] = ds.clips[0]                                 # a duplicated clip id
    with pytest.raises(ValueError, match="duplicate clip ids"):
        write_predictions(tmp_path / "p.csv", ds, torch.zeros(len(ds), 2), labels, {})


def test_read_back_check_catches_a_bad_file(dataset_dir, tmp_path):
    ds = SkeletonDataset(dataset_dir, "train")
    bad = tmp_path / "p.csv"
    with open(bad, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["clip_id"])
        for clip in [ds.clips[0], *ds.clips]:                # first clip twice
            writer.writerow([clip])
    with pytest.raises(RuntimeError, match="duplicated"):
        _verify_written(bad, ds)


def test_dataset_rejects_duplicate_clip_ids(dataset_dir, tmp_path):
    with np.load(dataset_dir / "train.npz") as raw:
        data = dict(raw)
    data["clips"] = np.array([data["clips"][0], data["clips"][0], data["clips"][2]])
    target = tmp_path / "ds"
    shutil.copytree(dataset_dir, target)
    np.savez(target / "train.npz", **data)
    with pytest.raises(ValueError, match="more than once"):
        SkeletonDataset(target, "train")


# --- self-describing, and independent of wandb ----------------------------------


def test_sidecar_describes_the_file(dataset_dir, tmp_path):
    path, config = make_checkpoint(dataset_dir, tmp_path)
    evaluate_checkpoint(path, split="test", device="cpu")
    csv_path = path.parent / "predictions_test.csv"
    sidecar = json.loads(csv_path.with_suffix(".json").read_text(encoding="utf-8"))

    assert sidecar["format"] == PREDICTIONS_FORMAT and sidecar["csv_file"] == csv_path.name
    assert sidecar["label_names"] == SkeletonDataset(dataset_dir, "test").label_names
    assert sidecar["n_rows"] == len(read_rows(csv_path))
    header = next(csv.reader(open(csv_path, newline="", encoding="utf-8")))
    for column in header:
        key = "logit:<class>" if column.startswith("logit:") else column
        assert key in sidecar["columns"], f"{column} is not described"
    assert set(PREDICTION_KEY) <= set(COLUMN_DESCRIPTIONS)
    assert sidecar["run"]["spatial"] == config.spatial and sidecar["checkpoint"] == str(path)
    assert sidecar["training_config"]["seed"] == config.seed


def test_predictions_do_not_need_wandb(dataset_dir, tmp_path, monkeypatch):
    """With wandb made unimportable, evaluation still writes its predictions."""
    monkeypatch.setitem(sys.modules, "wandb", None)
    with pytest.raises(ImportError):
        import wandb  # noqa: F401
    path, _ = make_checkpoint(dataset_dir, tmp_path)
    evaluate_checkpoint(path, split="test", device="cpu")
    assert (path.parent / "predictions_test.csv").exists()
