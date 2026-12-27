"""train.py: the loop, seeding, checkpoint selection, early stopping, logging,
and the constraint that every hyperparameter is shared by all four
configurations.

The data is written by the notebook's own section 6 (see notebook_helpers).
Where a test needs a particular validation curve, `train.evaluate` is replaced
by a scripted one; training itself still runs for real.
"""

import dataclasses
import math

import pytest
import torch
from torch import nn

import train as train_module
from config import Config
from data import collate_fn
from runtime import load_checkpoint, save_checkpoint, seed_everything
from tests.notebook_helpers import write_split_dataset
from train import EarlyStopping, build_run, train, train_one_epoch

ARMS = [pytest.param(s, t, id=f"{s}-{t}") for s in ("gcn", "gat") for t in ("transformer", "bilstm")]
METRICS = ("train_loss", "train_acc", "val_loss", "val_acc", "val_top5", "lr")


@pytest.fixture(scope="module")
def dataset_dir(pipeline, tmp_path_factory):
    out_dir, _ = write_split_dataset(pipeline, tmp_path_factory.mktemp("data"))
    return out_dir


def make_config(dataset_dir, tmp_path, **overrides):
    # device="cpu": the tests compare tensors built on the CPU with the model's,
    # and must give the same answer on a GPU machine, where "auto" picks CUDA.
    values = dict(dataset_dir=str(dataset_dir), output_dir=str(tmp_path / "runs"),
                  n_classes=2, epochs=2, wandb_mode="disabled", device="cpu")
    values.update(overrides)
    return Config(**values)


class RecordingLogger:
    def __init__(self):
        self.config, self.logs, self.summaries, self.finished = None, [], {}, False

    def start(self, run_config):
        self.config = run_config

    def log(self, metrics, step):
        self.logs.append((step, metrics))

    def summary(self, values):
        self.summaries.update(values)

    def finish(self):
        self.finished = True


def scripted_validation(curve, states=None):
    """Replace train.evaluate with fixed (val_loss, val_acc) per epoch; optionally
    record the model's weights at each validation."""
    epochs = iter(curve)

    def fake_evaluate(model, loader, device):
        if states is not None:
            states.append({k: v.detach().clone() for k, v in model.state_dict().items()})
        loss, acc = next(epochs)
        return loss, acc, acc

    return fake_evaluate


def metrics_only(history):
    return [{k: h[k] for k in METRICS} for h in history]


# --- 1. a full training step, all four configurations ----------------------------


@pytest.mark.parametrize("spatial, temporal", ARMS)
def test_training_step_updates_every_component(dataset_dir, tmp_path, spatial, temporal):
    config = make_config(dataset_dir, tmp_path, spatial=spatial, temporal=temporal)
    seed_everything(config.seed, config.deterministic)
    run = build_run(config)
    model = run.model
    parts = {"spatial": model.spatial, "temporal": model.temporal,
             "seam": nn.ModuleList([*model.seam_norm, *model.seam_proj]), "head": model.head}
    before = {name: [p.detach().clone() for p in part.parameters()] for name, part in parts.items()}

    loss, acc = train_one_epoch(model, run.train_loader, run.optimizer, run.criterion, run.device)

    assert torch.isfinite(torch.tensor(loss)) and 0.0 <= acc <= 1.0
    for name, part in parts.items():
        moved = any(not torch.equal(a, b) for a, b in zip(before[name], part.parameters()))
        assert moved, f"{name} parameters did not change after a training step"


# --- 2-3. seeding --------------------------------------------------------------


def test_same_seed_gives_identical_results(dataset_dir, tmp_path):
    """Catches unseeded randomness anywhere: initialisation, shuffling, dropout."""
    a = train(make_config(dataset_dir, tmp_path / "a", epochs=3, seed=7), logger=RecordingLogger())
    b = train(make_config(dataset_dir, tmp_path / "b", epochs=3, seed=7), logger=RecordingLogger())

    assert metrics_only(a["history"]) == metrics_only(b["history"])
    state_a = torch.load(a["checkpoint"], weights_only=True)["model_state"]
    state_b = torch.load(b["checkpoint"], weights_only=True)["model_state"]
    assert all(torch.equal(state_a[k], state_b[k]) for k in state_a)


def test_different_seeds_give_different_results(dataset_dir, tmp_path):
    a = train(make_config(dataset_dir, tmp_path / "a", epochs=2, seed=0), logger=RecordingLogger())
    b = train(make_config(dataset_dir, tmp_path / "b", epochs=2, seed=1), logger=RecordingLogger())
    assert [h["train_loss"] for h in a["history"]] != [h["train_loss"] for h in b["history"]]


def test_seeding_enables_deterministic_algorithms():
    seed_everything(0, deterministic=True)
    assert torch.are_deterministic_algorithms_enabled()


# --- 4. the best checkpoint is the best, not the last ----------------------------


def test_checkpoint_is_the_best_epoch_not_the_last(dataset_dir, tmp_path, monkeypatch):
    curve = [(1.0, 0.2), (0.9, 0.9), (0.8, 0.5), (0.7, 0.6), (0.6, 0.4)]   # accuracy peaks at epoch 2
    states = []
    monkeypatch.setattr(train_module, "evaluate", scripted_validation(curve, states))

    result = train(make_config(dataset_dir, tmp_path, epochs=5), logger=RecordingLogger())

    assert (result["best_epoch"], result["epochs_run"], result["stopped_early"]) == (2, 5, False)
    checkpoint = torch.load(result["checkpoint"], weights_only=True)
    assert checkpoint["epoch"] == 2 and checkpoint["val_acc"] == 0.9
    saved = checkpoint["model_state"]
    assert all(torch.equal(saved[k], states[1][k]) for k in saved), "not epoch 2's weights"
    assert not all(torch.equal(saved[k], states[-1][k]) for k in saved), "saved the last epoch"


@pytest.mark.parametrize("curve, best_epoch", [
    ([(1.0, 0.5), (0.8, 0.5), (0.9, 0.5)], 2),    # accuracy tie -> lower validation loss
    ([(1.0, 0.5), (1.0, 0.5), (1.0, 0.5)], 1),    # tie on both -> earliest epoch
    ([(0.5, 0.4), (0.9, 0.6)], 2),                # accuracy wins over loss
])
def test_checkpoint_tie_breaking(dataset_dir, tmp_path, monkeypatch, curve, best_epoch):
    monkeypatch.setattr(train_module, "evaluate", scripted_validation(curve))
    result = train(make_config(dataset_dir, tmp_path, epochs=len(curve)), logger=RecordingLogger())
    assert result["best_epoch"] == best_epoch


# --- 5. early stopping -----------------------------------------------------------


def test_early_stopping_fires_at_the_right_epoch(dataset_dir, tmp_path, monkeypatch):
    """Validation loss reaches its minimum at epoch 3 and never goes lower (an
    equal value is not a decrease), so with patience 10 training stops after
    epoch 13 and runs no further epoch."""
    losses = [1.0, 0.9, 0.8, 0.85, 0.8] + [0.95] * 30
    calls = []
    fake = scripted_validation([(loss, 0.5) for loss in losses])
    monkeypatch.setattr(train_module, "evaluate",
                        lambda *a: (calls.append(1), fake(*a))[1])

    result = train(make_config(dataset_dir, tmp_path, epochs=100, early_stopping_patience=10),
                   logger=RecordingLogger())

    assert result["stopped_early"] is True
    assert result["epochs_run"] == result["stopped_epoch"] == 13 == len(calls)


def test_by_default_every_run_trains_the_full_budget(dataset_dir, tmp_path, monkeypatch):
    """Early stopping is off by default (decided 2026-12-26): the same curve
    that stops at epoch 13 with patience 10 runs all 20 epochs, the schedule
    reaches lr_min at the last one, and the checkpoint is still the best
    validation epoch."""
    losses = [1.0, 0.9, 0.8, 0.85, 0.8] + [0.95] * 15
    accs = [0.2, 0.4, 0.9, 0.5, 0.6] + [0.5] * 15                  # best accuracy at epoch 3
    calls = []
    fake = scripted_validation(list(zip(losses, accs)))
    monkeypatch.setattr(train_module, "evaluate", lambda *a: (calls.append(1), fake(*a))[1])
    logger = RecordingLogger()

    result = train(make_config(dataset_dir, tmp_path, epochs=20), logger=logger)

    assert Config().early_stopping_patience is None
    assert result["stopped_early"] is False
    assert result["epochs_run"] == 20 == len(calls)
    assert result["best_epoch"] == 3
    # Epoch e trains at lr * (1 + cos(pi * (e - 1) / 20)) / 2: the last epoch at
    # 0.6% of lr, and the schedule reaches lr_min = 0 as the budget ends.
    last = 1e-3 * (1 + math.cos(math.pi * 19 / 20)) / 2
    assert result["lr_last_epoch"] == pytest.approx(last, rel=1e-5)
    lrs = [m["lr"] for _, m in logger.logs]
    assert lrs[0] == pytest.approx(1e-3) and all(a > b for a, b in zip(lrs, lrs[1:]))


def test_early_stopping_counter():
    stopper = EarlyStopping(patience=3)
    decisions = [stopper.step(loss) for loss in [1.0, 0.9, 0.9, 0.95, 0.8, 0.85, 0.85, 0.85]]
    assert decisions == [False, False, False, False, False, False, False, True]


def test_cosine_schedule_uses_t_max_equal_to_epochs(dataset_dir, tmp_path):
    config = make_config(dataset_dir, tmp_path, epochs=100)
    run = build_run(config)
    assert config.cosine_t_max is None and run.scheduler.T_max == 100 == config.t_max
    for epoch in range(1, 41):
        run.optimizer.step()
        run.scheduler.step()
    expected = 1e-3 * (1 + torch.cos(torch.tensor(torch.pi * 40 / 100)).item()) / 2
    assert run.optimizer.param_groups[0]["lr"] == pytest.approx(expected, rel=1e-6)


# --- 6. checkpoint round trip ----------------------------------------------------


@pytest.mark.parametrize("spatial, temporal", ARMS)
def test_checkpoint_round_trip(dataset_dir, tmp_path, spatial, temporal):
    config = make_config(dataset_dir, tmp_path, spatial=spatial, temporal=temporal)
    seed_everything(config.seed, config.deterministic)
    run = build_run(config)
    train_one_epoch(run.model, run.train_loader, run.optimizer, run.criterion, run.device)
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, run.model, config, run.n_classes, epoch=1,
                    label_names=run.train_set.label_names)

    reloaded, checkpoint = load_checkpoint(path)
    assert Config(**checkpoint["config"]) == config

    x, mask, _ = collate_fn([run.train_set[i] for i in range(len(run.train_set))])
    run.model.eval()
    with torch.no_grad():
        assert torch.equal(run.model(x, mask), reloaded(x, mask))


# --- 7. identical hyperparameters across the four configurations -----------------


def fingerprint(run):
    """Everything a hyperparameter could reach: optimiser, scheduler, loss,
    loaders, early stopping, and the dropout rate in every module."""
    def loader(dl):
        return (dl.batch_size, dl.drop_last, dl.num_workers, type(dl.sampler).__name__,
                dl.collate_fn.__name__)

    return {
        "optimizer": type(run.optimizer).__name__,
        "defaults": dict(run.optimizer.defaults),
        "param_groups": [{k: v for k, v in g.items() if k != "params"}
                         for g in run.optimizer.param_groups],
        "scheduler": (type(run.scheduler).__name__, run.scheduler.T_max,
                      run.scheduler.eta_min, run.scheduler.base_lrs),
        "criterion": (type(run.criterion).__name__, run.criterion.reduction,
                      run.criterion.label_smoothing, run.criterion.weight),
        "train_loader": loader(run.train_loader),
        "val_loader": loader(run.val_loader),
        "early_stopping": None if run.early_stopping is None else run.early_stopping.patience,
        # Spatial dropout must match across all four arms. Temporal dropout is
        # compared per temporal cell type in test_spatial_cells_read_dropout_from_config:
        # a one-layer BiLSTM has no dropout module at all, by construction.
        "spatial_dropout": sorted({m.p for m in run.model.spatial.modules()
                                   if isinstance(m, nn.Dropout)}),
    }


def test_hyperparameters_identical_across_configurations(dataset_dir):
    """The settled defaults, untouched except for the data location and the
    class count of the synthetic data."""
    prints = {}
    for param in ARMS:
        spatial, temporal = param.values
        config = Config(spatial=spatial, temporal=temporal, dataset_dir=str(dataset_dir),
                        n_classes=2)
        prints[param.id] = fingerprint(build_run(config))

    first = next(iter(prints.values()))
    for arm, fp in prints.items():
        assert fp == first, f"{arm} differs from the other configurations"
    assert first["optimizer"] == "Adam" and first["param_groups"][0]["lr"] == 1e-3
    assert first["scheduler"][:3] == ("CosineAnnealingLR", 100, 0.0)
    assert first["criterion"][0] == "CrossEntropyLoss"
    assert first["train_loader"][:4] == (32, False, 0, "RandomSampler")
    assert first["early_stopping"] is None
    assert first["spatial_dropout"] == [0.2]


@pytest.mark.parametrize("spatial, temporal", ARMS)
def test_spatial_cells_read_dropout_from_config(spatial, temporal):
    """Both spatial cells take their rate from config.spatial_dropout -- input
    dropout, and for GAT the attention-coefficient dropout too -- and the
    temporal cells from config.temporal_dropout. Unusual values, so a cell
    falling back to a default of its own cannot pass by coincidence."""
    from runtime import build_model
    from models.spatial import GAT

    config = Config(spatial=spatial, temporal=temporal, spatial_dropout=0.37, temporal_dropout=0.11)
    model = build_model(config, n_classes=10)

    for cell in model.spatial:
        rates = {m.p for m in cell.modules() if isinstance(m, nn.Dropout)}
        assert rates == {0.37}, f"{spatial}: spatial dropout rates {rates}"
        assert cell.dropout.p == 0.37                       # input dropout, all four channels
        if isinstance(cell, GAT):
            assert cell.attn_dropout.p == 0.37              # same p on the attention coefficients

    for cell in model.temporal:
        if temporal == "transformer":
            assert {m.p for m in cell.modules() if isinstance(m, nn.Dropout)} == {0.11}
        else:
            # Received the configured rate, but nn.LSTM drops only between
            # layers, so at L_temporal=1 nothing is applied.
            assert cell.dropout == 0.11 and cell.lstm.dropout == 0.0
            assert not any(isinstance(m, nn.Dropout) for m in cell.modules())


def test_default_spatial_dropout_is_the_decided_value():
    assert Config().spatial_dropout == 0.2 and Config().temporal_dropout == 0.1


@pytest.mark.parametrize("cell_name", ["GCN", "GAT"])
def test_spatial_cells_have_no_default_dropout(cell_name):
    """A cell built without an explicit rate fails, instead of silently using
    a rate of its own that could differ from the other arm's."""
    import models.spatial as spatial_module

    with pytest.raises(TypeError, match="dropout"):
        getattr(spatial_module, cell_name)(4, 64)


def test_only_the_arms_differ_between_configurations():
    fields = {f.name for f in dataclasses.fields(Config)}
    configs = [Config(spatial=s, temporal=t) for s in ("gcn", "gat") for t in ("transformer", "bilstm")]
    differing = {name for name in fields if len({getattr(c, name) for c in configs}) > 1}
    assert differing == {"spatial", "temporal"}


def test_default_config_is_the_settled_table():
    c = Config()
    assert (c.optimizer, c.lr, c.scheduler, c.epochs, c.early_stopping_patience,
            c.batch_size, c.loss) == ("adam", 1e-3, "cosine", 100, None, 32, "cross_entropy")


def test_rejects_a_class_count_that_disagrees_with_the_data(dataset_dir, tmp_path):
    with pytest.raises(ValueError, match="n_classes"):
        build_run(make_config(dataset_dir, tmp_path, n_classes=10))


# --- logging ----------------------------------------------------------------------


def test_logger_receives_config_metrics_and_summary(dataset_dir, tmp_path):
    logger = RecordingLogger()
    result = train(make_config(dataset_dir, tmp_path, spatial="gat", temporal="bilstm",
                               seed=3, epochs=2), logger=logger)

    c = logger.config
    assert (c["spatial"], c["temporal"], c["seed"]) == ("gat", "bilstm", 3)
    assert (c["spatial_cell"], c["temporal_cell"]) == ("GAT", "BiLSTMTemporalCell")
    assert isinstance(c["git_commit"], str) and len(c["git_commit"]) == 40
    assert c["t_max"] == 2 and c["lr"] == 1e-3 and c["batch_size"] == 32
    assert c["params/total"] == sum(c[f"params/{k}"] for k in ("spatial", "temporal", "seam", "head"))

    assert [step for step, _ in logger.logs] == [1, 2]
    for _, metrics in logger.logs:
        assert {"train/loss", "train/acc", "val/loss", "val/acc", "lr"} <= set(metrics)

    s = logger.summaries
    assert (s["best_val_acc"], s["best_epoch"], s["epochs_run"]) == (
        result["best_val_acc"], result["best_epoch"], 2)
    assert "params/total" in s and logger.finished


def test_wandb_logger_end_to_end_in_disabled_mode(dataset_dir, tmp_path, monkeypatch):
    """The real WandbLogger, with wandb in disabled mode (no network). Fails,
    rather than skips, if wandb cannot be imported -- with wandb's own error,
    since a broken install (e.g. a protobuf mismatch) is not a missing one."""
    import wandb

    captured = {}
    real_init = wandb.init
    monkeypatch.setattr(wandb, "init", lambda **kw: (captured.update(kw), real_init(**kw))[1])

    train(make_config(dataset_dir, tmp_path, spatial="gcn", temporal="bilstm", seed=5, epochs=1))

    assert captured["mode"] == "disabled"
    assert captured["group"] == "main-grid/gcn-bilstm"
    assert captured["name"] == "gcn-bilstm-N2-Ls1-Lt1-s5" and captured["job_type"] == "main-grid"
    assert captured["config"]["seed"] == 5 and captured["config"]["git_commit"]


# --- device selection ---------------------------------------------------------------


def test_resolve_device_accepts_names_and_rejects_bad_ones(monkeypatch):
    from runtime import resolve_device

    assert resolve_device("cpu") == torch.device("cpu")
    with pytest.raises(ValueError, match="unknown device"):
        resolve_device("gpu1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA is not available"):
        resolve_device("cuda:0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert resolve_device("cuda:1") == torch.device("cuda", 1)
    with pytest.raises(ValueError, match="only 2 GPU"):
        resolve_device("cuda:2")


def test_main_passes_device_to_config(monkeypatch, chosen_depths):
    import main as main_module

    seen = {}

    def fake_train(config):
        seen["device"] = config.device
        return {"best_val_acc": 0.0, "best_epoch": 1, "epochs_run": 1, "stopped_early": False,
                "checkpoint": "x"}

    monkeypatch.setattr(main_module, "train", fake_train)
    main_module.main(["--device", "cuda:1", "--no-test", "--wandb-mode", "disabled"])
    assert seen["device"] == "cuda:1"
    main_module.main(["--no-test", "--wandb-mode", "disabled"])
    assert seen["device"] == "auto"


# --- numerical precision ------------------------------------------------------------


def test_training_runs_and_records_strict_fp32(dataset_dir, tmp_path):
    """Every arm trains in full IEEE FP32: PyTorch's TF32 default for cuDNN
    convolutions and RNNs would put the Transformer's Conv1d and the BiLSTM at
    lower precision than the GCN/GAT products on an RTX GPU."""
    backends = torch.backends
    saved = (backends.cuda.matmul.fp32_precision, backends.cudnn.conv.fp32_precision,
             backends.cudnn.rnn.fp32_precision)
    try:
        backends.cudnn.conv.fp32_precision = "tf32"
        backends.cudnn.rnn.fp32_precision = "tf32"
        logger = RecordingLogger()
        train(make_config(dataset_dir, tmp_path, epochs=1), logger=logger)
        assert (backends.cuda.matmul.fp32_precision, backends.cudnn.conv.fp32_precision,
                backends.cudnn.rnn.fp32_precision) == ("ieee", "ieee", "ieee")
        assert {k: logger.config[k] for k in ("fp32_matmul", "fp32_cudnn_conv", "fp32_cudnn_rnn")} \
            == {"fp32_matmul": "ieee", "fp32_cudnn_conv": "ieee", "fp32_cudnn_rnn": "ieee"}
    finally:
        (backends.cuda.matmul.fp32_precision, backends.cudnn.conv.fp32_precision,
         backends.cudnn.rnn.fp32_precision) = saved


# --- pilot budget ---------------------------------------------------------------------


def test_main_epochs_is_for_pilots_only(monkeypatch, chosen_depths, capsys):
    import main as main_module

    seen = {}

    def fake_train(config):
        seen["config"] = config
        return {"best_val_acc": 0.0, "best_epoch": 1, "epochs_run": 1, "stopped_early": False,
                "checkpoint": "x"}

    monkeypatch.setattr(main_module, "train", fake_train)
    main_module.main(["--epochs", "50", "--experiment", "pilot-e50", "--depth", "N2-Ls1-Lt1",
                      "--no-test", "--wandb-mode", "disabled"])
    assert seen["config"].epochs == 50 and seen["config"].t_max == 50
    main_module.main(["--experiment", "pilot", "--depth", "N2-Ls1-Lt1", "--no-test"])
    assert seen["config"].epochs == Config.epochs

    monkeypatch.setattr(main_module, "train", lambda config: pytest.fail("must not train"))
    for argv, message in [
        (["--epochs", "50", "--no-test"], "--epochs is for pilots"),
        (["--epochs", "50", "--tuning", "--fold", "0", "--depth", "N2-Ls1-Lt1",
          "--experiment", "t"], "--epochs is for pilots"),
        (["--epochs", "0", "--experiment", "p", "--depth", "N2-Ls1-Lt1"], "at least 1"),
    ]:
        with pytest.raises(SystemExit):
            main_module.main(argv)
        assert message in capsys.readouterr().err
