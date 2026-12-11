"""Evaluation and metrics.

`evaluate` is also what train.py uses for validation, so a validation number
during training and a test number afterwards come from the same code.

Command line:

    python evaluate.py runs/main-grid/gcn-transformer-s0/best.pt --split test

writes, next to the checkpoint (or to --out-dir):

    predictions_{split}.csv       one row per clip: run identity (experiment,
                                  spatial, temporal, seed, fold), clip id,
                                  signer, true and predicted label, and the
                                  logit of every class
    eval_{split}.json             top-1, top-5, loss, per-signer accuracy and
                                  the computational metrics
    confusion_{split}.csv / .npy  confusion matrix, rows = true class,
                                  columns = predicted class

The per-clip predictions are the primary output and are always written. Every
aggregate above can be recomputed from them, and so can what the aggregates
cannot give: paired tests between configurations on the same clips (McNemar),
per-signer comparisons (Wilcoxon), any breakdown -- all without retraining.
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
from runtime import load_checkpoint, parameter_counts, resolve_device, resolve_path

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
    return hits.float().mean().item()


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
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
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


PREDICTION_ID_COLUMNS = ("experiment", "spatial", "temporal", "seed", "fold", "split",
                         "checkpoint_epoch", "git_commit")
PREDICTION_COLUMNS = ("clip", "signer", "true_index", "true_label", "pred_index",
                      "pred_label", "correct")


def write_predictions(path, dataset: SkeletonDataset, logits: torch.Tensor,
                      labels: torch.Tensor, run: dict) -> None:
    """One CSV row per clip, in dataset order.

    `run` gives the identity columns (PREDICTION_ID_COLUMNS), repeated on every
    row so files from different configurations, seeds and folds can simply be
    concatenated and joined on `clip`. Then the clip id, its signer, the true
    and predicted class (index and name), whether it was correct, and one
    `logit:<class>` column per class.
    """
    if not (len(dataset) == len(logits) == len(labels)):
        raise ValueError("predictions are not aligned with the dataset")
    if not torch.equal(labels, torch.as_tensor(dataset.labels)):
        raise ValueError("labels are not in dataset order")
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
                             int(t == p), *(f"{v:.6g}" for v in logits[i].tolist())])


def evaluate_checkpoint(checkpoint_path, split: str = "test", dataset_dir=None,
                        out_dir=None, device: str = "auto", batch_size: int | None = None) -> dict:
    """Load a checkpoint, evaluate one split, and write the results to disk."""
    device = resolve_device(device)
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    config = checkpoint["config"]
    dataset = SkeletonDataset(resolve_path(dataset_dir or config["dataset_dir"]), split)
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
        "temporal": config["temporal"], "seed": config["seed"], "fold": config.get("fold", Config.fold),
        "split": split, "checkpoint_epoch": checkpoint["epoch"],
        "git_commit": checkpoint.get("git_commit"),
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
