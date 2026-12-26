"""Signer-group cross-validation: folds.py, the fold mode of SkeletonDataset,
and a training / evaluation run on one fold."""

import json

import numpy as np
import pytest

from config import Config
from data import SkeletonDataset
from evaluate import evaluate_checkpoint
from folds import (ROLES, _imbalance, assign_groups, build_folds, fold_roles, load_folds,
                   signer_label_counts)
from tests.notebook_helpers import write_split_dataset
from train import train

# Six signers, two signs; the pipeline's own split puts every signer in several
# files, as the real random clip-level split does.
SIGNERS = [f"P_{i:02d}" for i in range(1, 7)]
SPEC = [
    (f"{signer}/sign_{c % 2}/clip_{i}_{c}", ("train", "val", "test")[(i + c) % 3], 3 + (i + c) % 4)
    for i, signer in enumerate(SIGNERS)
    for c in range(4)
]
N_FOLDS = 3


@pytest.fixture(scope="module")
def cv_data(pipeline, tmp_path_factory):
    """(dataset_dir, folds_file) for SPEC, with folds built as the script builds them."""
    root = tmp_path_factory.mktemp("cv")
    dataset_dir, _ = write_split_dataset(pipeline, root, spec=SPEC)
    clips = [clip for clip, _, _ in SPEC]
    labels = ["sign_0", "sign_1"]
    folds = build_folds([c.split("/")[0] for c in clips],
                        [labels.index(c.split("/")[1]) for c in clips], labels, N_FOLDS)
    folds_file = root / "folds.json"
    folds_file.write_text(json.dumps(folds), encoding="utf-8")
    return dataset_dir, folds_file


# --- the grouping ----------------------------------------------------------------


def uneven_counts(n_signers=26, n_classes=10, seed=0):
    """Mostly 10 clips per sign, a few small signers and skipped signs, like the data."""
    rng = np.random.default_rng(seed)
    counts = np.full((n_signers, n_classes), 10)
    counts[rng.choice(n_signers, 4, replace=False)] = rng.integers(0, 5, size=(4, n_classes))
    counts[rng.integers(0, n_signers, 5), rng.integers(0, n_classes, 5)] = 0
    return [f"P_{i:02d}" for i in range(n_signers)], counts


def test_groups_are_disjoint_complete_and_sized_within_one():
    signers, counts = uneven_counts()
    groups = assign_groups(signers, counts, 5)
    flat = [s for g in groups for s in g]
    assert sorted(flat) == sorted(signers) and len(flat) == len(set(flat))
    sizes = [len(g) for g in groups]
    assert max(sizes) - min(sizes) <= 1


def test_grouping_is_deterministic_and_order_independent():
    signers, counts = uneven_counts()
    a = assign_groups(signers, counts, 5)
    order = np.random.default_rng(1).permutation(len(signers))
    b = assign_groups([signers[i] for i in order], counts[order], 5)
    assert a == b == assign_groups(signers, counts, 5)


def test_grouping_balances_better_than_consecutive_blocks():
    """The swap search must beat the obvious naive split (signers in id order)."""
    signers, counts = uneven_counts()
    index = {s: i for i, s in enumerate(signers)}

    def imbalance(groups):
        return _imbalance(np.stack([counts[[index[s] for s in g]].sum(axis=0) for g in groups]))

    naive = [signers[i::5] for i in range(5)]
    blocks = [list(b) for b in np.array_split(signers, 5)]
    groups = assign_groups(signers, counts, 5)
    assert imbalance(groups) < min(imbalance(naive), imbalance(blocks))


def test_every_signer_is_tested_once_and_validation_is_the_next_group():
    groups = [["A", "B"], ["C"], ["D", "E"], ["F"]]
    folds = fold_roles(groups)
    tested = [s for roles in folds.values() for s in roles["test"]]
    assert sorted(tested) == list("ABCDEF")
    for i, roles in folds.items():
        i = int(i)
        assert roles["test"] == sorted(groups[i])
        assert roles["val"] == sorted(groups[(i + 1) % len(groups)])
        assert set(roles["train"]) == set("ABCDEF") - set(roles["test"]) - set(roles["val"])


def test_counts_table():
    names, counts = signer_label_counts(["P_02", "P_01", "P_02"], [1, 0, 1], 2)
    assert names == ["P_01", "P_02"] and counts.tolist() == [[1, 0], [0, 2]]


def test_load_folds_rejects_a_signer_in_two_roles(cv_data, tmp_path):
    _, folds_file = cv_data
    folds = json.loads(folds_file.read_text(encoding="utf-8"))
    folds["folds"]["0"]["train"].append(folds["folds"]["0"]["test"][0])
    bad = tmp_path / "folds.json"
    bad.write_text(json.dumps(folds), encoding="utf-8")
    with pytest.raises(ValueError, match="shares a signer"):
        load_folds(bad)


# --- the Dataset in fold mode ----------------------------------------------------


@pytest.mark.parametrize("fold", [str(i) for i in range(N_FOLDS)])
def test_fold_selects_exactly_its_signers_from_all_three_files(cv_data, fold):
    dataset_dir, folds_file = cv_data
    roles = load_folds(folds_file)["folds"][fold]
    sets = {role: SkeletonDataset(dataset_dir, role, fold, folds_file) for role in ROLES}
    for role, ds in sets.items():
        expected = sorted(c for c, _, _ in SPEC if c.split("/")[0] in roles[role])
        assert ds.clips == expected, f"{role}: wrong clips"
        assert set(ds.signers) == set(roles[role])
        # Each clip comes with its own frames and label, not a neighbour's.
        for i, clip in enumerate(ds.clips):
            assert ds.label_names[ds.labels[i]] == clip.split("/")[1]
            assert ds.lengths[i] == dict((c, n) for c, _, n in SPEC)[clip]
    all_clips = sorted(c for ds in sets.values() for c in ds.clips)
    assert all_clips == sorted(c for c, _, _ in SPEC), "a fold must use every clip exactly once"


def test_fold_items_equal_the_fixed_split_items(cv_data):
    """Pooling must not change a clip's frames."""
    dataset_dir, folds_file = cv_data
    fixed = {}
    for split in ROLES:
        ds = SkeletonDataset(dataset_dir, split)
        fixed.update({c: ds[i][0] for i, c in enumerate(ds.clips)})
    ds = SkeletonDataset(dataset_dir, "train", "0", folds_file)
    for i, clip in enumerate(ds.clips):
        assert np.array_equal(ds[i][0].numpy(), fixed[clip].numpy())


def test_every_clip_is_tested_exactly_once_across_folds(cv_data):
    dataset_dir, folds_file = cv_data
    tested = [c for f in range(N_FOLDS)
              for c in SkeletonDataset(dataset_dir, "test", str(f), folds_file).clips]
    assert sorted(tested) == sorted(c for c, _, _ in SPEC)


def test_fixed_fold_still_reads_one_file(cv_data):
    dataset_dir, _ = cv_data
    ds = SkeletonDataset(dataset_dir, "val")
    assert ds.path.name == "val.npz"
    assert sorted(ds.clips) == sorted(c for c, s, _ in SPEC if s == "val")


def test_fold_mode_guards(cv_data, tmp_path):
    dataset_dir, folds_file = cv_data
    with pytest.raises(ValueError, match="needs folds_file"):
        SkeletonDataset(dataset_dir, "train", "0")
    with pytest.raises(ValueError, match="not in"):
        SkeletonDataset(dataset_dir, "train", "7", folds_file)
    folds = json.loads(folds_file.read_text(encoding="utf-8"))
    dropped = folds["groups"]["0"].pop()
    for roles in folds["folds"].values():
        for role in ROLES:
            if dropped in roles[role]:
                roles[role].remove(dropped)
    stale = tmp_path / "folds.json"
    stale.write_text(json.dumps(folds), encoding="utf-8")
    with pytest.raises(ValueError, match="in no group"):
        SkeletonDataset(dataset_dir, "train", "0", stale)


# --- training and evaluation on a fold ------------------------------------------


def test_training_and_evaluation_on_a_fold_keep_signers_apart(cv_data, tmp_path):
    dataset_dir, folds_file = cv_data
    config = Config(dataset_dir=str(dataset_dir), folds_file=str(folds_file), fold=1,
                    output_dir=str(tmp_path / "runs"), n_classes=2, epochs=1, wandb_mode="disabled",
                    device="cpu")
    assert config.fold == "1"

    class Logger:
        def start(self, run_config): self.config = run_config
        def log(self, metrics, step): pass
        def summary(self, values): pass
        def finish(self): pass

    logger = Logger()
    result = train(config, logger=logger)
    roles = load_folds(folds_file)["folds"]["1"]
    assert logger.config["train_signers"] == roles["train"]
    assert logger.config["val_signers"] == roles["val"]
    assert len(logger.config["folds_sha256"]) == 64
    assert "/1/" in result["checkpoint"].replace("\\", "/")

    report = evaluate_checkpoint(result["checkpoint"], "test", device="cpu")
    assert set(report["per_signer"]) == set(roles["test"])


def test_main_trains_a_fold_and_writes_its_test_predictions(cv_data, tmp_path, monkeypatch, chosen_depths):
    """main.py: one command trains fold 2 and leaves per-clip test predictions
    for exactly that fold's test signers next to the checkpoint."""
    import dataclasses

    import main as main_module
    from evaluate import load_predictions

    dataset_dir, folds_file = cv_data
    @dataclasses.dataclass
    class TinyConfig(Config):
        n_classes: int = 2
        epochs: int = 1
        device: str = "cpu"

    monkeypatch.setattr(main_module, "Config", TinyConfig)
    result = main_module.main(["--fold", "2", "--folds-file", str(folds_file),
                               "--dataset-dir", str(dataset_dir),
                               "--output-dir", str(tmp_path / "runs"), "--wandb-mode", "disabled"])
    table = load_predictions(tmp_path / "runs", split="test")
    test_signers = load_folds(folds_file)["folds"]["2"]["test"]
    assert sorted(table["clip_id"]) == sorted(c for c, _, _ in SPEC
                                              if c.split("/")[0] in test_signers)
    assert set(table["fold"]) == {"2"}
    assert table["checkpoint_epoch"].iloc[0] == 1 and result["epochs_run"] == 1
