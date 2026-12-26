"""The edge-set ablation: Config fields -> build_edges -> the spatial cells'
adjacency, through main.py, training records and checkpoints."""

import dataclasses

import pytest
import torch

import main as main_module
from config import EDGE_GROUPS, Config
from models.graph import build_adjacency, build_edges, normalize_adjacency
from runtime import build_model, load_checkpoint, parameter_counts, save_checkpoint
from tests.notebook_helpers import write_split_dataset
from train import train

ALL_OFF = {f"edges_{g}": False for g in EDGE_GROUPS}
EDGE_SETS = [
    pytest.param({}, id="all"),
    pytest.param(ALL_OFF, id="bone"),
    *[pytest.param({**ALL_OFF, f"edges_{g}": True}, id=f"bone+{g}") for g in EDGE_GROUPS],
    *[pytest.param({f"edges_{g}": False}, id=f"all-minus-{g}") for g in EDGE_GROUPS],
]


@pytest.fixture(scope="module")
def dataset_dir(pipeline, tmp_path_factory):
    out_dir, _ = write_split_dataset(pipeline, tmp_path_factory.mktemp("data"))
    return out_dir


def expected_graph(config):
    A = build_adjacency(build_edges(**config.edge_flags))
    return A, normalize_adjacency(A)


# --- the graph the model is built with ----------------------------------------------


@pytest.mark.parametrize("flags", EDGE_SETS)
@pytest.mark.parametrize("spatial", ["gcn", "gat"])
def test_every_spatial_layer_uses_the_configured_edges(spatial, flags):
    config = Config(spatial=spatial, temporal="bilstm", **flags)
    A, A_hat = expected_graph(config)
    support = (A + torch.eye(A.shape[0])).gt(0).float()
    model = build_model(config, 10)
    for cell in model.spatial:
        assert torch.equal(cell.support, support)
        assert torch.allclose(cell.A_hat, A_hat)


def test_the_edge_sets_really_differ():
    n = {name: len(build_edges(**Config(**flags).edge_flags))
         for name, flags in (("all", {}), ("bone", ALL_OFF),
                             ("no_fingertips", {"edges_intra_hand_fingertips": False}))}
    assert n == {"all": 118, "bone": 82, "no_fingertips": 98}


@pytest.mark.parametrize("spatial", ["gcn", "gat"])
def test_only_the_graph_changes_not_the_parameters(spatial):
    """The ablation must not change capacity: no parameter depends on the edges."""
    full = parameter_counts(build_model(Config(spatial=spatial), 10))
    bone = parameter_counts(build_model(Config(spatial=spatial, **ALL_OFF), 10))
    assert full == bone


def test_edge_set_names():
    assert Config().edge_set == "all"
    assert Config(**ALL_OFF).edge_set == "bone"
    assert Config(**{**ALL_OFF, "edges_inter_hand": True, "edges_hand_to_face": True}).edge_set \
        == "bone+inter_hand+hand_to_face"


def test_main_grid_default_is_every_group():
    assert all(Config().edge_flags.values())


# --- checkpoints ------------------------------------------------------------------------


def test_checkpoint_rebuilds_the_ablated_graph(tmp_path):
    config = Config(spatial="gat", **ALL_OFF)
    save_checkpoint(tmp_path / "best.pt", build_model(config, 10), config, 10)
    model, _ = load_checkpoint(tmp_path / "best.pt")
    _, A_hat = expected_graph(config)
    assert all(torch.allclose(cell.A_hat, A_hat) for cell in model.spatial)


def test_checkpoint_from_before_the_fields_loads_with_every_group(tmp_path):
    config = Config(spatial="gcn")
    path = tmp_path / "old.pt"
    save_checkpoint(path, build_model(config, 10), config, 10)
    checkpoint = torch.load(path, weights_only=True)
    for group in EDGE_GROUPS:
        del checkpoint["config"][f"edges_{group}"]
    torch.save(checkpoint, path)
    model, _ = load_checkpoint(path)
    _, A_hat = expected_graph(Config())
    assert all(torch.allclose(cell.A_hat, A_hat) for cell in model.spatial)


# --- training records it -------------------------------------------------------------


def test_training_records_the_edge_set(dataset_dir, tmp_path):
    class Logger:
        def start(self, run_config): self.config = run_config
        def log(self, metrics, step): pass
        def summary(self, values): pass
        def finish(self): pass

    logger = Logger()
    flags = {**ALL_OFF, "edges_hand_to_face": True}
    train(Config(dataset_dir=str(dataset_dir), output_dir=str(tmp_path), n_classes=2, epochs=1,
                 wandb_mode="disabled", device="cpu", experiment="ablation-edges", **flags), logger=logger)
    assert logger.config["edge_set"] == "bone+hand_to_face"
    assert logger.config["n_edges"] == 82 + 8
    assert all(logger.config[k] == v for k, v in flags.items())


def test_wandb_tags_carry_the_edge_set(tmp_path, monkeypatch):
    import wandb

    from train import WandbLogger

    seen = {}
    monkeypatch.setattr(wandb, "init", lambda **kw: seen.update(kw))
    WandbLogger(Config(**ALL_OFF, experiment="x"), tmp_path).start({})
    assert "edges-bone" in seen["tags"]
    WandbLogger(Config(), tmp_path).start({})
    assert "edges-all" in seen["tags"]


# --- main.py --------------------------------------------------------------------------


@pytest.mark.parametrize("text, on", [
    ("all", set(EDGE_GROUPS)),
    ("bone", set()),
    ("inter_hand", {"inter_hand"}),
    ("bone+inter_hand+hand_to_face", {"inter_hand", "hand_to_face"}),
    (" intra_hand_fingertips , wrist_to_shoulder ", {"intra_hand_fingertips", "wrist_to_shoulder"}),
])
def test_parse_edges(text, on):
    assert main_module.parse_edges(text) == {f"edges_{g}": g in on for g in EDGE_GROUPS}


@pytest.mark.parametrize("text", ["", "fingers", "all,bone", "bone,elbows"])
def test_parse_edges_rejects_unknown_groups(text):
    with pytest.raises(ValueError):
        main_module.parse_edges(text)


def test_main_refuses_an_ablation_under_the_main_grid_name(monkeypatch, chosen_depths):
    monkeypatch.setattr(main_module, "train", lambda config: pytest.fail("must not train"))
    with pytest.raises(SystemExit):
        main_module.main(["--edges", "bone", "--no-test"])


def test_main_passes_the_edge_set_to_config(monkeypatch, chosen_depths):
    seen = {}

    def fake_train(config):
        seen["config"] = config
        return {"best_val_acc": 0.0, "best_epoch": 1, "epochs_run": 1, "stopped_early": False,
                "checkpoint": "x"}

    monkeypatch.setattr(main_module, "train", fake_train)
    main_module.main(["--edges", "bone,inter_hand", "--experiment", "ablation-edges",
                      "--no-test", "--wandb-mode", "disabled"])
    assert seen["config"].edge_set == "bone+inter_hand"
    main_module.main(["--no-test", "--wandb-mode", "disabled"])
    assert seen["config"].edge_set == "all"
    assert dataclasses.asdict(seen["config"]) == dataclasses.asdict(
        Config(wandb_mode="disabled")), "the default run must be the main grid"
