"""Training loop.

    result = train(Config(spatial="gat", temporal="bilstm", seed=1))

Per epoch: one pass over the training split, then validation with
`evaluate.evaluate` (the same code that reports test numbers afterwards).

Two separate decisions are made from validation:

  * Checkpoint selection: keep the epoch with the best validation accuracy, not
    the last one. Accuracies are ratios of a few hundred clips and can tie; a
    tie goes to the epoch with the lower validation loss, and a tie on both
    keeps the earlier epoch. This is what guards against overfitting.
  * Early stopping: off by default (`early_stopping_patience` None; decided
    2026-12-26), so every run trains the full budget under the same schedule.
    With an integer patience, training stops once validation loss has not
    reached a new minimum for that many consecutive epochs.

The learning rate follows CosineAnnealingLR with T_max = `config.t_max`
(= `epochs` by default), stepped after each epoch: epoch e (counted from 1)
trains at lr_min + (lr - lr_min) * (1 + cos(pi * (e - 1) / T_max)) / 2, so with
T_max = epochs the last epoch trains just above lr_min (0.6% of lr at 20
epochs, 0.1% at 50) and the schedule reaches lr_min as the budget ends.

Every hyperparameter comes from the Config and is shared by all four
configurations; only `spatial` and `temporal` differ between them.
"""

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.data import DataLoader

from config import Config
from data import SkeletonDataset, collate_fn
from folds import file_sha256
from evaluate import evaluate
from models.graph import N_NODES, build_edges
from runtime import (
    SPATIAL,
    TEMPORAL,
    build_model,
    git_info,
    parameter_counts,
    resolve_device,
    resolve_path,
    run_dir as run_directory,
    save_checkpoint,
    seed_everything,
    use_strict_fp32,
)


@dataclass
class EarlyStopping:
    """Stop after `patience` consecutive epochs without a new minimum.

    "New minimum" is strict: a loss equal to the best so far does not count
    as a decrease.
    """
    patience: int
    best: float = math.inf
    bad_epochs: int = 0

    def step(self, loss: float) -> bool:
        """Record one epoch's validation loss; True means stop now."""
        if loss < self.best:
            self.best, self.bad_epochs = loss, 0
        else:
            self.bad_epochs += 1
        return self.bad_epochs >= self.patience


def build_run(config: Config) -> SimpleNamespace:
    """Datasets, loaders, model, optimiser, scheduler, loss and early stopping,
    all from `config`. Seed first (`seed_everything`) so initialisation is
    reproducible."""
    device = resolve_device(config.device)
    dataset_dir = resolve_path(config.dataset_dir)
    folds_file = resolve_path(config.folds_file)
    train_set = SkeletonDataset(dataset_dir, "train", config.fold, folds_file, config.trust_channel)
    val_set = SkeletonDataset(dataset_dir, "val", config.fold, folds_file, config.trust_channel)
    if set(train_set.signers) & set(val_set.signers) and config.fold != "fixed":
        raise ValueError(f"fold {config.fold}: a signer is in both train and val")

    n_classes = len(train_set.label_names)
    if config.n_classes != n_classes:
        raise ValueError(f"config.n_classes is {config.n_classes}, the dataset has {n_classes} classes")
    if (config.C_in, config.V) != (train_set.n_channels, N_NODES):
        raise ValueError(
            f"config expects C_in={config.C_in}, V={config.V}; the data has "
            f"C={train_set.n_channels}, V={N_NODES}"
            + ("" if config.trust_channel else " (trust_channel=False drops the trust channel: set C_in one lower)")
        )
    if config.optimizer != "adam" or config.scheduler != "cosine" or config.loss != "cross_entropy":
        raise ValueError("only optimizer='adam', scheduler='cosine', loss='cross_entropy' are implemented")

    # Shuffling draws from its own generator, seeded from the run seed, so the
    # batch order is reproducible and independent of other uses of the RNG.
    shuffle_generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(train_set, batch_size=config.batch_size, shuffle=True,
                              collate_fn=collate_fn, num_workers=config.num_workers,
                              generator=shuffle_generator)
    val_loader = DataLoader(val_set, batch_size=config.batch_size, shuffle=False,
                            collate_fn=collate_fn, num_workers=config.num_workers)

    model = build_model(config, n_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.t_max, eta_min=config.lr_min
    )
    return SimpleNamespace(
        device=device, train_set=train_set, val_set=val_set,
        train_loader=train_loader, val_loader=val_loader, model=model,
        optimizer=optimizer, scheduler=scheduler, criterion=nn.CrossEntropyLoss(),
        early_stopping=(None if config.early_stopping_patience is None
                        else EarlyStopping(config.early_stopping_patience)),
        n_classes=n_classes,
    )


def train_one_epoch(model, loader, optimizer, criterion, device):
    """One pass over `loader`. Returns (mean loss per clip, accuracy)."""
    model.train()
    total_loss, correct, seen = 0.0, 0, 0
    for x, mask, label in loader:
        x, mask, label = x.to(device), mask.to(device), label.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x, mask)
        loss = criterion(logits, label)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(label)
        correct += (logits.argmax(dim=1) == label).sum().item()
        seen += len(label)
    return total_loss / seen, correct / seen


class WandbLogger:
    """Weights & Biases logging.

    Grouping: one wandb group per configuration within an experiment,
    "{experiment}/{spatial}-{temporal}", so the seeds of one configuration
    aggregate in the UI and the four groups sit side by side. job_type is the
    experiment, and the tags carry the experiment and both cell names for
    filtering, plus "edges-{edge set}" ("edges-all" for the main grid). The
    run name is "{spatial}-{temporal}-{depth}-s{seed}", prefixed with
    "f{fold}-" for a cross-validation fold, and the fold is a tag too, so one
    group holds every fold and seed of a configuration.
    """

    def __init__(self, config: Config, run_dir: Path):
        self.config, self.run_dir, self.run = config, run_dir, None

    def start(self, run_config: dict) -> None:
        import wandb  # imported here so training without wandb does not need it

        c = self.config
        self.run = wandb.init(
            project=c.wandb_project, mode=c.wandb_mode, dir=str(self.run_dir),
            group=f"{c.experiment}/{c.spatial}-{c.temporal}", job_type=c.experiment,
            name=c.run_name if c.fold == "fixed" else f"f{c.fold}-{c.run_name}",
            tags=[c.experiment, c.spatial, c.temporal, f"fold-{c.fold}", f"edges-{c.edge_set}",
                  f"depth-{c.depth_label}", f"trust-{'on' if c.trust_channel else 'off'}",
                  *(["tuning"] if c.tuning else [])],
            config=run_config,
        )

    def log(self, metrics: dict, step: int) -> None:
        self.run.log(metrics, step=step)

    def summary(self, values: dict) -> None:
        self.run.summary.update(values)

    def finish(self) -> None:
        self.run.finish()


def train(config: Config, logger=None) -> dict:
    """Train one configuration. Returns the run summary, including the history.

    `logger` receives start(run_config), log(metrics, step), summary(values) and
    finish(); it defaults to a WandbLogger.
    """
    seed_everything(config.seed, config.deterministic)
    precision = use_strict_fp32()
    run = build_run(config)
    run_dir = run_directory(config)
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "best.pt"
    logger = logger or WandbLogger(config, run_dir)

    params = parameter_counts(run.model)
    provenance = git_info()
    run_config = {
        **config.to_dict(),
        "t_max": config.t_max,
        "edge_set": config.edge_set,
        "depth": config.depth_label,
        "n_edges": len(build_edges(**config.edge_flags)),
        "spatial_cell": SPATIAL[config.spatial].__name__,
        "temporal_cell": TEMPORAL[config.temporal].__name__,
        **provenance,
        **{f"params/{k}": v for k, v in params.items()},
        "n_train_clips": len(run.train_set),
        "n_val_clips": len(run.val_set),
        "train_signers": sorted(set(run.train_set.signers)),
        "val_signers": sorted(set(run.val_set.signers)),
        "folds_sha256": (None if config.fold == "fixed"
                         else file_sha256(resolve_path(config.folds_file))),
        "device_type": run.device.type,
        **precision,
        "torch_version": torch.__version__,
    }
    logger.start(run_config)

    cuda = run.device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(run.device)

    history = []
    best = {"val_acc": -math.inf, "val_loss": math.inf, "epoch": None}
    stopped_early = False
    for epoch in range(1, config.epochs + 1):
        lr = run.optimizer.param_groups[0]["lr"]          # the rate used this epoch
        start = time.perf_counter()
        train_loss, train_acc = train_one_epoch(
            run.model, run.train_loader, run.optimizer, run.criterion, run.device
        )
        train_time = time.perf_counter() - start
        val_loss, val_acc, val_top5 = evaluate(run.model, run.val_loader, run.device)
        run.scheduler.step()
        epoch_time = time.perf_counter() - start

        record = {"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                  "val_loss": val_loss, "val_acc": val_acc, "val_top5": val_top5,
                  "lr": lr, "train_time_s": train_time, "epoch_time_s": epoch_time}
        history.append(record)

        improved = val_acc > best["val_acc"] or (
            val_acc == best["val_acc"] and val_loss < best["val_loss"]
        )
        if improved:
            best = {"val_acc": val_acc, "val_loss": val_loss, "epoch": epoch}
            save_checkpoint(
                checkpoint_path, run.model, config, run.n_classes,
                epoch=epoch, val_acc=val_acc, val_loss=val_loss,
                label_names=run.train_set.label_names, **provenance,
            )

        logger.log({"train/loss": train_loss, "train/acc": train_acc,
                    "val/loss": val_loss, "val/acc": val_acc, "val/top5": val_top5,
                    "lr": lr, "time/train_epoch_s": train_time, "time/epoch_s": epoch_time,
                    "best/val_acc": best["val_acc"]}, step=epoch)

        if run.early_stopping is not None and run.early_stopping.step(val_loss):
            stopped_early = True
            break

    epochs_run = len(history)
    summary = {
        "best_val_acc": best["val_acc"],
        "best_val_loss": best["val_loss"],
        "best_epoch": best["epoch"],
        "epochs_run": epochs_run,
        "stopped_epoch": epochs_run,
        "stopped_early": stopped_early,
        "t_max": config.t_max,
        "lr_last_epoch": history[-1]["lr"],
        "mean_epoch_time_s": sum(h["epoch_time_s"] for h in history) / epochs_run,
        "mean_train_epoch_time_s": sum(h["train_time_s"] for h in history) / epochs_run,
        "peak_gpu_memory_mb": (torch.cuda.max_memory_allocated(run.device) / 2**20) if cuda else None,
        **{f"params/{k}": v for k, v in params.items()},
    }

    # The checkpoint also carries the training-time computational metrics, so
    # evaluate.py can report them in the setup table without the run directory.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    checkpoint["training"] = {k: summary[k] for k in
                              ("epochs_run", "stopped_early", "mean_epoch_time_s",
                               "peak_gpu_memory_mb")}
    torch.save(checkpoint, checkpoint_path)

    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps({**run_config, **summary}, indent=2),
                                          encoding="utf-8")
    logger.summary(summary)
    logger.finish()
    return {**summary, "history": history, "checkpoint": str(checkpoint_path),
            "run_dir": str(run_dir), "params": params, **provenance}
