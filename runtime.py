"""Pieces shared by train.py and evaluate.py.

Seeding, device and path resolution, model construction from a Config,
parameter counts by component, git provenance, and checkpoint save / load.
Kept apart from both entry points so neither has to import the other.
"""

import os
import random
import subprocess
from pathlib import Path

import numpy as np
import torch

from config import Config
from models.graph import build_adjacency, build_edges
from models.model import STModel
from models.spatial import GAT, GCN
from models.temporal import BiLSTMTemporalCell, TransformerTemporalCell

REPO = Path(__file__).resolve().parent

SPATIAL = {"gcn": GCN, "gat": GAT}
TEMPORAL = {"transformer": TransformerTemporalCell, "bilstm": BiLSTMTemporalCell}


def resolve_path(path) -> Path:
    """Relative paths in a Config resolve against the repository root."""
    path = Path(path)
    return path if path.is_absolute() else (REPO / path).resolve()


def run_dir(config: Config) -> Path:
    """Where one run's checkpoint, history and evaluation outputs live:

        {output_dir}/{experiment}/{fold}/{spatial}-{temporal}-{depth}-s{seed}/

    Every component of a run's identity is in the path, so no two runs
    (configuration, depth, seed or fold) can overwrite each other's files.
    """
    return resolve_path(config.output_dir) / config.experiment / config.fold / config.run_name


def resolve_device(name: str) -> torch.device:
    """"auto" -> CUDA if available, else CPU; otherwise any torch device name,
    e.g. "cpu", "cuda" (the current GPU, normally 0) or "cuda:1".

    A CUDA device that does not exist fails here, before any work starts,
    rather than at the first tensor moved to it."""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        device = torch.device(name)
    except RuntimeError as error:
        raise ValueError(f"unknown device {name!r}; use auto, cpu, cuda or cuda:<index>") from error
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(f"device {name!r} requested, but CUDA is not available")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"device {name!r} requested, but only {torch.cuda.device_count()} "
                             f"GPU(s) are visible (cuda:0..cuda:{torch.cuda.device_count() - 1})")
    return device


def seed_everything(seed: int, deterministic: bool) -> None:
    """Seed Python, NumPy and torch (CPU and every CUDA device) from one value.

    With `deterministic`, also require deterministic kernels. On CUDA that
    needs CUBLAS_WORKSPACE_CONFIG set before cuBLAS initialises, hence the
    environment variable; it has no effect on CPU.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def use_strict_fp32() -> dict:
    """Full IEEE FP32 for every float32 kernel, on every arm.

    PyTorch 2.14's defaults let cuDNN convolutions and cuDNN RNNs use TF32 on
    Ampere and newer GPUs while matmuls stay in full FP32, so on the RTX GPU the
    Transformer arm's Conv1d and the BiLSTM would run at lower precision than
    the GCN/GAT products: a precision difference between the arms. Decided
    2026-12-21: full FP32 everywhere, for training, evaluation and the cost
    benchmark. No effect on CPU. Returns the settings, read back, for the record.
    """
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    torch.backends.cudnn.rnn.fp32_precision = "ieee"
    return {
        "fp32_matmul": torch.backends.cuda.matmul.fp32_precision,
        "fp32_cudnn_conv": torch.backends.cudnn.conv.fp32_precision,
        "fp32_cudnn_rnn": torch.backends.cudnn.rnn.fp32_precision,
    }


def build_model(config: Config, n_classes: int) -> STModel:
    """The STModel for `config`'s two arms. Every other argument is shared by
    all four configurations. The graph is bone edges plus the semantic shortcut
    groups `config` enables (all four by default; the edge-set ablation turns
    some off). The adjacency is not stored in checkpoints: it is rebuilt from
    these config fields, so a checkpoint saved before they existed loads with
    all four groups on, which is what it was trained with."""
    return STModel(
        spatial_cls=SPATIAL[config.spatial],
        temporal_cls=TEMPORAL[config.temporal],
        n_blocks=config.n_blocks,
        C_in=config.C_in,
        hidden=config.hidden,
        n_classes=n_classes,
        A=build_adjacency(build_edges(**config.edge_flags)),
        L_spatial=config.L_spatial,
        L_temporal=config.L_temporal,
        n_heads=config.n_heads,
        dropout=config.temporal_dropout,
        spatial_dropout=config.spatial_dropout,
    )


def parameter_counts(model: STModel) -> dict:
    """Trainable parameters by component, for the setup table.

    spatial   every spatial cell, all blocks
    temporal  every temporal cell, all blocks
    seam      the seam LayerNorms and projections
    head      the classifier
    """
    def count(modules):
        return sum(p.numel() for m in modules for p in m.parameters() if p.requires_grad)

    counts = {
        "spatial": count(model.spatial),
        "temporal": count(model.temporal),
        "seam": count(list(model.seam_norm) + list(model.seam_proj)),
        "head": count([model.head]),
    }
    counts["total"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if counts["total"] != sum(v for k, v in counts.items() if k != "total"):
        raise RuntimeError("parameter components do not add up to the total")
    return counts


def git_info() -> dict:
    """The commit the code was run from, and whether the tree had changes."""
    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return {"git_commit": git("rev-parse", "HEAD"),
                "git_dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty": None}


def save_checkpoint(path, model: STModel, config: Config, n_classes: int, **extra) -> None:
    """Weights plus everything needed to rebuild the model and trace the run.
    Only tensors and plain Python values, so it loads with weights_only=True."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_state": model.state_dict(), "config": config.to_dict(),
         "n_classes": n_classes, **extra},
        path,
    )


def load_checkpoint(path, device="cpu"):
    """Rebuild the model from a checkpoint. Returns (model in eval mode, checkpoint dict)."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    config = Config(**checkpoint["config"])
    model = build_model(config, checkpoint["n_classes"])
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model.to(device).eval(), checkpoint
