"""Evaluation and metrics.

`evaluate` is also what train.py uses for validation, so a validation number
during training and a test number afterwards come from the same code.

Command line:

    python evaluate.py runs/main-grid/0/gcn-transformer-N2-Ls1-Lt1-s0/best.pt --split test

writes, next to the checkpoint (or to --out-dir):

    predictions_{split}.csv       one row per clip: run identity (experiment,
                                  spatial, temporal, seed, fold, split,
                                  checkpoint epoch, git commit), clip id,
                                  signer, true and predicted label as index
                                  and name, correct, and the logit of every
                                  class
    predictions_{split}.json      sidecar: format, column meanings, class
                                  order, run identity, checkpoint, dataset
    eval_{split}.json             top-1, top-5, loss, per-signer accuracy and
                                  the computational metrics
    confusion_{split}.csv / .npy  confusion matrix, rows = true class,
                                  columns = predicted class

The per-clip predictions are the primary output and are always written. Every
aggregate above can be recomputed from them, and so can what the aggregates
cannot give: paired tests between configurations on the same clips (McNemar),
per-signer comparisons (Wilcoxon), any breakdown -- all without retraining.

Layout: runs live at {output_dir}/{experiment}/{fold}/{spatial}-{temporal}-{depth}-s{seed}/
(runtime.run_dir), so each (experiment, fold, configuration, seed) has its own
prediction files. `load_predictions(root)` gathers every file under a root into
one table, without being told what was run, and rejects any clip that appears
twice for the same run.
"""

import argparse
import csv
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import Config
from data import SkeletonDataset, collate_fn
from runtime import load_checkpoint, parameter_counts, resolve_device, resolve_path, use_strict_fp32

TOP_K = 5


@torch.no_grad()
def predict(model, loader, device):
    """Logits and labels for every clip, in loader order: ([n, C], [n])."""
    model.eval()
    logits, labels = [], []
    for x, mask, label in loader:
        logits.append(model(x.to(device), mask.to(device)).float().cpu())
        labels.append(label)
    return torch.cat(logits), torch.cat(labels)


def topk_accuracy(logits: torch.Tensor, labels: torch.Tensor, k: int) -> float:
    """Fraction of clips whose label is among the k highest logits. k is capped
    at the number of classes."""
    k = min(k, logits.shape[1])
    hits = (logits.topk(k, dim=1).indices == labels[:, None]).any(dim=1)
    # An exact ratio of integer counts. A float32 mean would round (2/3 came
    # out as 0.6666666865), so the reported number would disagree with the
    # same accuracy recomputed from the predictions file.
    return int(hits.sum().item()) / len(hits)


def evaluate(model, loader, device):
    """Returns (loss, top1, top5): mean cross-entropy per clip and accuracies."""
    logits, labels = predict(model, loader, device)
    loss = F.cross_entropy(logits, labels).item()
    return loss, topk_accuracy(logits, labels, 1), topk_accuracy(logits, labels, TOP_K)


def confusion_matrix(predictions: torch.Tensor, labels: torch.Tensor, n_classes: int) -> np.ndarray:
    """[n_classes, n_classes] counts; rows = true class, columns = prediction."""
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(matrix, (labels.numpy(), predictions.numpy()), 1)
    return matrix


def confusion(model, loader, device, n_classes: int) -> np.ndarray:
    logits, labels = predict(model, loader, device)
    return confusion_matrix(logits.argmax(dim=1), labels, n_classes)


def per_signer_accuracy(logits: torch.Tensor, labels: torch.Tensor, signers) -> dict:
    """{signer: {"n_clips", "top1"}}, one row per signer present.

    Framing quality varies by signer, and an aggregate accuracy hides that.
    `signers` is in the same order as `logits` (an unshuffled loader over a
    SkeletonDataset, whose `signers` attribute gives it).
    """
    correct = (logits.argmax(dim=1) == labels).tolist()
    by_signer = defaultdict(list)
    for signer, hit in zip(signers, correct, strict=True):
        by_signer[signer].append(hit)
    return {s: {"n_clips": len(h), "top1": sum(h) / len(h)} for s, h in sorted(by_signer.items())}


@torch.no_grad()
def inference_latency(model, dataset, device, warmup: int = 3, max_clips: int | None = None) -> dict:
    """Wall-clock forward time per clip at batch size 1, in milliseconds.

    The first `warmup` clips are run and not timed. On CUDA each measurement
    synchronises, so it covers the kernels and not just their launch.
    """
    model.eval()
    n = len(dataset) if max_clips is None else min(max_clips, len(dataset))
    # Synchronise the device in use: a bare torch.cuda.synchronize() would wait
    # on the current device (GPU 0), not on cuda:1.
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)
    for i in range(min(warmup, n)):
        x, mask, _ = collate_fn([dataset[i]])
        model(x.to(device), mask.to(device))
    times = []
    for i in range(n):
        x, mask, _ = collate_fn([dataset[i]])
        x, mask = x.to(device), mask.to(device)
        sync()
        start = time.perf_counter()
        model(x, mask)
        sync()
        times.append((time.perf_counter() - start) * 1000.0)
    return {"median_ms": statistics.median(times), "mean_ms": statistics.fmean(times),
            "n_clips": n, "device": device.type}


def evaluate_split(model, dataset: SkeletonDataset, device, batch_size: int) -> dict:
    """Every metric for one split of a SkeletonDataset, plus the raw logits and
    labels in dataset order (the loader does not shuffle)."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    logits, labels = predict(model, loader, device)
    n_classes = len(dataset.label_names)
    return {
        "split": dataset.split,
        "n_clips": len(dataset),
        "loss": F.cross_entropy(logits, labels).item(),
        "top1": topk_accuracy(logits, labels, 1),
        f"top{TOP_K}": topk_accuracy(logits, labels, TOP_K),
        "per_signer": per_signer_accuracy(logits, labels, dataset.signers),
        "confusion": confusion_matrix(logits.argmax(dim=1), labels, n_classes),
        "logits": logits,
        "labels": labels,
    }


# /2 (2026-12-21) adds the depth column.
PREDICTIONS_FORMAT = "signapp-predictions/2"
PREDICTION_ID_COLUMNS = ("experiment", "spatial", "temporal", "depth", "seed", "fold", "split",
                         "checkpoint_epoch", "git_commit")
PREDICTION_COLUMNS = ("clip_id", "signer", "true_label", "true_label_name", "pred_label",
                      "pred_label_name", "correct")
# The key under which every clip appears exactly once across all prediction files.
PREDICTION_KEY = ("experiment", "fold", "spatial", "temporal", "depth", "seed", "split",
                  "clip_id")

COLUMN_DESCRIPTIONS = {
    "experiment": "experiment name (Config.experiment); groups runs that belong together",
    "spatial": "spatial cell of the configuration: gcn or gat",
    "temporal": "temporal cell of the configuration: transformer or bilstm",
    "depth": "n_blocks, L_spatial, L_temporal of the model, as N2-Ls1-Lt1 (Config.depth_label)",
    "seed": "random seed of the training run",
    "fold": "which data split / held-out fold produced this run (Config.fold)",
    "split": "which split of that fold was evaluated: train, val or test",
    "checkpoint_epoch": "training epoch of the evaluated checkpoint (best validation accuracy)",
    "git_commit": "commit of the code that trained the checkpoint",
    "clip_id": "clip path signer/label/clip as stored by pipeline section 6, e.g. P_09/a_veces/a_veces09_10",
    "signer": "signer id, the first component of clip_id",
    "true_label": "true class index into label_names",
    "true_label_name": "true class name",
    "pred_label": "predicted class index (argmax of the logits) into label_names",
    "pred_label_name": "predicted class name",
    "correct": "1 if pred_label == true_label, else 0",
    "logit:<class>": "the model's logit for that class, before softmax; softmax over these columns gives the probabilities",
}


def write_predictions(path, dataset: SkeletonDataset, logits: torch.Tensor,
                      labels: torch.Tensor, run: dict, metadata: dict | None = None) -> None:
    """One CSV row per clip, plus a JSON sidecar that describes the file.

    The CSV (`path`) holds, per clip in dataset order: the identity columns
    (PREDICTION_ID_COLUMNS, from `run`, repeated on every row so files from
    different configurations, seeds and folds concatenate without context),
    the clip id, its signer, the true and predicted class as index and name,
    whether it was correct, and one `logit:<class>` column per class. Logits
    are written with 9 significant digits, which round-trips float32 exactly.

    The sidecar (`path` with a .json suffix) records the format, what each
    column means, the class order, the run identity and `metadata` (checkpoint,
    dataset, versions), so the CSV can be read without the training code.

    Every clip must appear exactly once: this is checked before writing and
    again by reading the file back.
    """
    if not (len(dataset) == len(logits) == len(labels)):
        raise ValueError("predictions are not aligned with the dataset")
    if not torch.equal(labels, torch.as_tensor(dataset.labels)):
        raise ValueError("labels are not in dataset order")
    if len(set(dataset.clips)) != len(dataset.clips):
        raise ValueError("duplicate clip ids in the dataset")
    path = Path(path)
    names = dataset.label_names
    predicted = logits.argmax(dim=1)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([*PREDICTION_ID_COLUMNS, *PREDICTION_COLUMNS,
                         *(f"logit:{n}" for n in names)])
        ids = [run.get(c) for c in PREDICTION_ID_COLUMNS]
        for i, clip in enumerate(dataset.clips):
            t, p = int(labels[i]), int(predicted[i])
            writer.writerow([*ids, clip, dataset.signers[i], t, names[t], p, names[p],
                             int(t == p), *(f"{v:.9g}" for v in logits[i].tolist())])

    sidecar = {
        "format": PREDICTIONS_FORMAT,
        "description": ("Per-clip predictions of one trained model on one split: one row per "
                        "clip, exactly once. Each row carries the run identity, so files from "
                        "many runs can be concatenated; PREDICTION key columns: "
                        + ", ".join(PREDICTION_KEY) + "."),
        "csv_file": path.name,
        "n_rows": len(dataset),
        "columns": COLUMN_DESCRIPTIONS,
        "label_names": names,
        "run": {c: run.get(c) for c in PREDICTION_ID_COLUMNS},
        **(metadata or {}),
    }
    path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    _verify_written(path, dataset)


def _verify_written(path: Path, dataset: SkeletonDataset) -> None:
    """Read the file back: one row per clip, exactly once, the dataset's clips."""
    with open(path, newline="", encoding="utf-8") as f:
        written = [row["clip_id"] for row in csv.DictReader(f)]
    if len(written) != len(dataset) or len(set(written)) != len(written):
        raise RuntimeError(f"{path.name}: {len(written)} rows for {len(dataset)} clips, "
                           f"{len(written) - len(set(written))} duplicated")
    if written != list(dataset.clips):
        raise RuntimeError(f"{path.name}: clip ids differ from the dataset's")


def load_predictions(root, split: str | None = None):
    """Every predictions file under `root`, as one pandas DataFrame.

    Finds `predictions_*.csv` at any depth, so the caller needs no list of
    what was run. Each file must have its JSON sidecar with the expected
    format. Adds a `source` column. Raises if any clip appears more than once
    for the same PREDICTION_KEY across files -- a duplicated run would
    silently double-count it.
    """
    import pandas as pd

    frames = []
    for path in sorted(Path(root).rglob("predictions_*.csv")):
        sidecar = path.with_suffix(".json")
        if not sidecar.exists():
            raise ValueError(f"{path} has no sidecar {sidecar.name}")
        if json.loads(sidecar.read_text(encoding="utf-8")).get("format") != PREDICTIONS_FORMAT:
            raise ValueError(f"{sidecar} is not a {PREDICTIONS_FORMAT} file")
        frame = pd.read_csv(path, dtype={"fold": str, "experiment": str, "git_commit": str})
        frames.append(frame.assign(source=str(path)))
    if not frames:
        raise FileNotFoundError(f"no predictions_*.csv under {root}")
    table = pd.concat(frames, ignore_index=True)
    if split is not None:
        table = table[table["split"] == split].reset_index(drop=True)
    duplicated = table.duplicated(list(PREDICTION_KEY), keep=False)
    if duplicated.any():
        raise ValueError(f"{int(duplicated.sum())} rows repeat a clip for the same run; "
                         f"files: {sorted(table.loc[duplicated, 'source'].unique())}")
    return table


def evaluate_checkpoint(checkpoint_path, split: str = "test", dataset_dir=None,
                        out_dir=None, device: str = "auto", batch_size: int | None = None) -> dict:
    """Load a checkpoint, evaluate one split, and write the results to disk."""
    device = resolve_device(device)
    use_strict_fp32()
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    config = checkpoint["config"]
    if split == "test" and config.get("tuning"):
        raise ValueError(
            f"{checkpoint_path} is a depth-tuning run: tuning chooses on validation data, and "
            "evaluating it on the test split would let the test signers influence the choice")
    dataset = SkeletonDataset(resolve_path(dataset_dir or config["dataset_dir"]), split,
                              config.get("fold", Config.fold),
                              resolve_path(config.get("folds_file", Config.folds_file)),
                              trust_channel=config.get("trust_channel", Config.trust_channel))
    if dataset.label_names != checkpoint["label_names"]:
        raise ValueError("the dataset's classes differ from the ones the checkpoint was trained on")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    results = evaluate_split(model, dataset, device, batch_size or config["batch_size"])
    latency = inference_latency(model, dataset, device)
    confusion_counts = results.pop("confusion")
    logits, labels = results.pop("logits"), results.pop("labels")

    training = checkpoint.get("training", {})
    results.update({
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint["epoch"],
        "spatial": config["spatial"],
        "temporal": config["temporal"],
        "seed": config["seed"],
        "git_commit": checkpoint.get("git_commit"),
        "computational": {
            "parameters": parameter_counts(model),
            "inference_latency_per_clip": latency,
            "peak_gpu_memory_mb_eval": (torch.cuda.max_memory_allocated(device) / 2**20
                                        if device.type == "cuda" else None),
            # measured during training, carried in the checkpoint
            "peak_gpu_memory_mb_train": training.get("peak_gpu_memory_mb"),
            "mean_epoch_time_s": training.get("mean_epoch_time_s"),
        },
    })

    out_dir = Path(out_dir) if out_dir else Path(checkpoint_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = out_dir / f"predictions_{split}.csv"
    write_predictions(predictions_path, dataset, logits, labels, {
        "experiment": config["experiment"], "spatial": config["spatial"],
        "temporal": config["temporal"], "depth": Config(**config).depth_label,
        "seed": config["seed"], "fold": config.get("fold", Config.fold),
        "split": split, "checkpoint_epoch": checkpoint["epoch"],
        "git_commit": checkpoint.get("git_commit"),
    }, metadata={
        "checkpoint": str(checkpoint_path),
        "dataset_file": str(dataset.path),
        "training_config": config,
        "metrics": {"top1": results["top1"], f"top{TOP_K}": results[f"top{TOP_K}"],
                    "loss": results["loss"]},
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "versions": {"torch": torch.__version__, "numpy": np.__version__},
    })
    results["predictions_file"] = str(predictions_path)
    np.save(out_dir / f"confusion_{split}.npy", confusion_counts)
    with open(out_dir / f"confusion_{split}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true \\ predicted", *dataset.label_names])
        for name, row in zip(dataset.label_names, confusion_counts):
            writer.writerow([name, *row.tolist()])
    (out_dir / f"eval_{split}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    results["confusion"] = confusion_counts
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint")
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--dataset-dir", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    results = evaluate_checkpoint(args.checkpoint, args.split, args.dataset_dir,
                                  args.out_dir, args.device)
    print(f"{args.split}: top-1 {results['top1']:.3f}  top-{TOP_K} {results[f'top{TOP_K}']:.3f}  "
          f"loss {results['loss']:.4f}  ({results['n_clips']} clips)")
    for signer, row in results["per_signer"].items():
        print(f"  {signer}: top-1 {row['top1']:.3f} over {row['n_clips']} clips")


if __name__ == "__main__":
    main()
