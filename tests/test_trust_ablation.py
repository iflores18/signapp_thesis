"""The trust-channel ablation: SkeletonDataset(trust_channel=False), Config,
main.py --no-trust, training, evaluation and the benchmark with x, y, z only."""

import json

import pytest
import torch

import benchmark
import main as main_module
from config import Config
from data import SkeletonDataset, collate_fn
from evaluate import evaluate_checkpoint
from layout import N_CHANNELS, TRUST_CHANNEL
from runtime import build_model
from tests.test_benchmark import restore_backend  # noqa: F401  (fixture)
from tests.notebook_helpers import write_split_dataset
from train import build_run, train


@pytest.fixture(scope="module")
def dataset_dir(pipeline, tmp_path_factory):
    out_dir, _ = write_split_dataset(pipeline, tmp_path_factory.mktemp("data"))
    return out_dir


class QuietLogger:
    def start(self, run_config): self.config = run_config
    def log(self, metrics, step): pass
    def summary(self, values): pass
    def finish(self): pass


def no_trust_config(dataset_dir, tmp_path, **overrides):
    return Config(dataset_dir=str(dataset_dir), output_dir=str(tmp_path / "runs"), n_classes=2,
                  epochs=1, device="cpu", wandb_mode="disabled", experiment="ablation-no-trust",
                  trust_channel=False, C_in=N_CHANNELS - 1, **overrides)


# --- the dataset ---------------------------------------------------------------------


def test_dataset_drops_exactly_the_trust_channel(dataset_dir):
    full = SkeletonDataset(dataset_dir, "train")
    xyz = SkeletonDataset(dataset_dir, "train", trust_channel=False)
    assert (full.n_channels, xyz.n_channels) == (N_CHANNELS, N_CHANNELS - 1)
    assert xyz.clips == full.clips and list(xyz.labels) == list(full.labels)
    keep = [c for c in range(N_CHANNELS) if c != TRUST_CHANNEL]
    saw_partial_trust = False
    for i in range(len(full)):
        (a, la), (b, lb) = full[i], xyz[i]
        assert b.shape == (*a.shape[:-1], N_CHANNELS - 1) and la == lb
        assert torch.equal(b, a[..., keep])
        saw_partial_trust |= bool(((a[..., TRUST_CHANNEL] > 0) & (a[..., TRUST_CHANNEL] < 1)).any()
                                  or (a[..., TRUST_CHANNEL] == 0).any())
    assert saw_partial_trust, "fixture should contain undetected or low-trust landmarks"


def test_batches_and_model_run_without_trust(dataset_dir):
    xyz = SkeletonDataset(dataset_dir, "train", trust_channel=False)
    x, mask, _ = collate_fn([xyz[0], xyz[1]])
    assert x.shape[-1] == N_CHANNELS - 1
    model = build_model(Config(trust_channel=False, C_in=N_CHANNELS - 1), 2).eval()
    with torch.no_grad():
        assert torch.isfinite(model(x, mask)).all()


def test_training_refuses_a_c_in_that_still_counts_trust(dataset_dir, tmp_path):
    config = Config(**{**no_trust_config(dataset_dir, tmp_path).to_dict(), "C_in": N_CHANNELS})
    with pytest.raises(ValueError, match="trust_channel=False"):
        build_run(config)


# --- training and evaluation ---------------------------------------------------------


def test_trains_records_and_evaluates_without_trust(dataset_dir, tmp_path):
    logger = QuietLogger()
    result = train(no_trust_config(dataset_dir, tmp_path), logger=logger)
    assert logger.config["trust_channel"] is False and logger.config["C_in"] == N_CHANNELS - 1
    summary = json.loads((tmp_path / "runs" / "ablation-no-trust" / "fixed" /
                          "gcn-transformer-N2-Ls1-Lt1-s0" / "summary.json").read_text(encoding="utf-8"))
    assert summary["trust_channel"] is False
    # evaluate.py rebuilds the 3-channel data from the checkpoint's config.
    report = evaluate_checkpoint(result["checkpoint"], "val", device="cpu")
    assert 0.0 <= report["top1"] <= 1.0
    sidecar = json.loads((tmp_path / "runs" / "ablation-no-trust" / "fixed" /
                          "gcn-transformer-N2-Ls1-Lt1-s0" / "predictions_val.json")
                         .read_text(encoding="utf-8"))
    assert sidecar["training_config"]["trust_channel"] is False


def test_old_checkpoints_without_the_field_keep_trust(dataset_dir, tmp_path):
    result = train(Config(dataset_dir=str(dataset_dir), output_dir=str(tmp_path / "runs"),
                          n_classes=2, epochs=1, device="cpu", wandb_mode="disabled"),
                   logger=QuietLogger())
    path = result["checkpoint"]
    checkpoint = torch.load(path, weights_only=True)
    del checkpoint["config"]["trust_channel"]
    torch.save(checkpoint, path)
    assert 0.0 <= evaluate_checkpoint(path, "val", device="cpu")["top1"] <= 1.0


# --- main.py -------------------------------------------------------------------------


def fake_train(seen):
    def run(config):
        seen["config"] = config
        return {"best_val_acc": 0.0, "best_epoch": 1, "epochs_run": 1, "stopped_early": False,
                "checkpoint": "x"}
    return run


def test_main_no_trust_sets_both_fields(monkeypatch, chosen_depths):
    seen = {}
    monkeypatch.setattr(main_module, "train", fake_train(seen))
    main_module.main(["--no-trust", "--experiment", "ablation-no-trust", "--no-test"])
    assert seen["config"].trust_channel is False and seen["config"].C_in == N_CHANNELS - 1
    main_module.main(["--no-test"])
    assert seen["config"].trust_channel is True and seen["config"].C_in == N_CHANNELS


@pytest.mark.parametrize("argv, message", [
    (["--no-trust", "--no-test"], "own --experiment"),
    (["--no-trust", "--tuning", "--fold", "0", "--depth", "N2-Ls1-Lt1", "--experiment", "t"],
     "keeps the trust channel"),
])
def test_main_refuses(argv, message, monkeypatch, chosen_depths, capsys):
    monkeypatch.setattr(main_module, "train", lambda config: pytest.fail("must not train"))
    with pytest.raises(SystemExit):
        main_module.main(argv)
    assert message in capsys.readouterr().err


# --- benchmark -----------------------------------------------------------------------


def test_benchmark_feeds_the_models_channel_count(restore_backend):
    rows = benchmark.measure_arm("gcn", "bilstm", torch.device("cpu"), 1, [24], 0, 1, 1,
                                 config_overrides={"trust_channel": False, "C_in": N_CHANNELS - 1})
    full = benchmark.measure_arm("gcn", "bilstm", torch.device("cpu"), 1, [24], 0, 1, 1)
    assert rows[0]["params_total"] < full[0]["params_total"]
    assert rows[0]["flops"] < full[0]["flops"]

