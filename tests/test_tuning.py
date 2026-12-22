"""Depth tuning: depth strings, the selection rule, collecting tuning runs, and
the guards in main.py, evaluate.py and benchmark.py that keep test data out of
the choice and keep the main grid at the chosen depth."""

import dataclasses
import json

import pandas as pd
import pytest

import benchmark
import main as main_module
import tuning
from config import Config
from evaluate import evaluate_checkpoint
from tests.test_benchmark import restore_backend  # noqa: F401  (fixture)
from tests.test_folds import cv_data  # noqa: F401  (fixture)
from tuning import choose, collect_runs, depth_label, load_chosen_depth, parse_depth, summarize

# --- depth strings -------------------------------------------------------------------


def test_depth_label_round_trips_and_matches_config():
    assert depth_label(3, 1, 2) == "N3-Ls1-Lt2"
    assert parse_depth("N3-Ls1-Lt2") == {"n_blocks": 3, "L_spatial": 1, "L_temporal": 2}
    assert Config(**parse_depth("N3-Ls1-Lt2")).depth_label == "N3-Ls1-Lt2"
    assert Config().depth_label == "N2-Ls1-Lt1"


@pytest.mark.parametrize("text", ["", "N2", "N2-Ls1", "2-1-1", "N0-Ls1-Lt1", "N2-Lt1-Ls1"])
def test_parse_depth_rejects_malformed(text):
    with pytest.raises(ValueError):
        parse_depth(text)


def test_load_chosen_depth(tmp_path, chosen_depths):
    path, write = chosen_depths
    write({"gat-bilstm": {"n_blocks": 3, "L_spatial": 2, "L_temporal": 1}})
    assert load_chosen_depth(path, "gat-bilstm") == {"n_blocks": 3, "L_spatial": 2, "L_temporal": 1}
    assert load_chosen_depth(path, "gcn-bilstm") == {"n_blocks": 2, "L_spatial": 1, "L_temporal": 1}
    with pytest.raises(FileNotFoundError, match="no depth has been chosen"):
        load_chosen_depth(tmp_path / "missing.json", "gat-bilstm")
    path.write_text(json.dumps({"format": "other", "arms": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="format"):
        load_chosen_depth(path, "gat-bilstm")
    path.write_text(json.dumps({"format": tuning.CHOICE_FORMAT, "arms": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="no depth for gat-bilstm"):
        load_chosen_depth(path, "gat-bilstm")


# --- the rule ------------------------------------------------------------------------


def runs_table(results: dict, params: dict, arm="gcn-transformer", seeds=(0,)) -> pd.DataFrame:
    """results: depth -> per-fold val accuracies; params: depth -> parameter count."""
    rows = []
    for depth, accs in results.items():
        for fold, acc in enumerate(accs):
            for seed in seeds:
                rows.append({"arm": arm, "depth": depth, **parse_depth(depth), "fold": str(fold),
                             "seed": seed, "best_val_acc": acc, "params_total": params[depth],
                             "path": f"{arm}/{depth}/{fold}/{seed}"})
    return pd.DataFrame(rows)


def test_summarize_means_and_sample_std_over_folds():
    table = summarize(runs_table({"N2-Ls1-Lt1": [0.5, 0.6, 0.7]}, {"N2-Ls1-Lt1": 100}))
    row = table.iloc[0]
    assert row["val_acc_mean"] == pytest.approx(0.6)
    assert row["val_acc_std"] == pytest.approx(0.1)          # ddof=1
    assert (row["n_folds"], row["folds"], row["params_total"]) == (3, "0,1,2", 100)


def test_summarize_averages_seeds_within_a_fold_first():
    runs = runs_table({"N2-Ls1-Lt1": [0.5, 0.7]}, {"N2-Ls1-Lt1": 100}, seeds=(0, 1))
    runs.loc[(runs["fold"] == "0") & (runs["seed"] == 1), "best_val_acc"] = 0.3   # fold 0: 0.4
    row = summarize(runs).iloc[0]
    assert row["val_acc_mean"] == pytest.approx(0.55)
    assert row["val_acc_std"] == pytest.approx(pd.Series([0.4, 0.7]).std())
    assert row["seeds_per_fold"] == 2


def test_summarize_refuses_candidates_run_on_different_folds():
    runs = runs_table({"N2-Ls1-Lt1": [0.5, 0.6, 0.7], "N3-Ls1-Lt1": [0.9, 0.9]},
                      {"N2-Ls1-Lt1": 100, "N3-Ls1-Lt1": 200})
    with pytest.raises(ValueError, match="different folds"):
        summarize(runs)
    assert len(summarize(runs, allow_incomplete=True)) == 2


def test_rule_takes_the_smallest_candidate_within_one_std_of_the_best():
    # Best: N3 (mean 0.70, std 0.10 -> threshold 0.60). N2 (0.65) is tied and
    # smaller, so it wins; N1 (0.55) is below the threshold even though smallest.
    table = summarize(runs_table(
        {"N3-Ls1-Lt1": [0.6, 0.7, 0.8], "N2-Ls1-Lt1": [0.6, 0.65, 0.7], "N1-Ls1-Lt1": [0.5, 0.55, 0.6]},
        {"N3-Ls1-Lt1": 300, "N2-Ls1-Lt1": 200, "N1-Ls1-Lt1": 100}))
    c = choose(table)["gcn-transformer"]
    assert c["depth"] == "N2-Ls1-Lt1" and c["best_depth"] == "N3-Ls1-Lt1"
    assert c["tie_threshold"] == pytest.approx(0.6)
    assert c["tied_candidates"] == ["N2-Ls1-Lt1", "N3-Ls1-Lt1"]
    assert (c["n_blocks"], c["L_spatial"], c["L_temporal"]) == (2, 1, 1)


def test_rule_keeps_the_best_when_nothing_smaller_is_tied():
    table = summarize(runs_table({"N3-Ls1-Lt1": [0.79, 0.8, 0.81], "N1-Ls1-Lt1": [0.5, 0.5, 0.5]},
                                 {"N3-Ls1-Lt1": 300, "N1-Ls1-Lt1": 100}))
    assert choose(table)["gcn-transformer"]["depth"] == "N3-Ls1-Lt1"


def test_rule_breaks_a_parameter_tie_by_mean_and_is_per_arm():
    runs = pd.concat([
        runs_table({"N2-Ls1-Lt1": [0.6, 0.7, 0.8], "N1-Ls2-Lt1": [0.65, 0.7, 0.85]},
                   {"N2-Ls1-Lt1": 100, "N1-Ls2-Lt1": 100}),
        runs_table({"N2-Ls1-Lt1": [0.5, 0.5, 0.5], "N1-Ls2-Lt1": [0.9, 0.9, 0.9]},
                   {"N2-Ls1-Lt1": 50, "N1-Ls2-Lt1": 60}, arm="gat-bilstm"),
    ])
    chosen = choose(summarize(runs))
    assert chosen["gcn-transformer"]["depth"] == "N1-Ls2-Lt1"     # same params, higher mean
    assert chosen["gat-bilstm"]["depth"] == "N1-Ls2-Lt1"          # its own best, not tied


# --- collecting runs -----------------------------------------------------------------


def write_summary(root, depth, fold, acc, params=1000, tuning_run=True, **extra):
    config = Config(spatial="gcn", temporal="bilstm", fold=str(fold), tuning=tuning_run,
                    experiment="tune", **parse_depth(depth))
    d = root / "tune" / str(fold) / config.run_name
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps({**config.to_dict(), **extra, "best_val_acc": acc,
                                                "params/total": params}), encoding="utf-8")


def test_collect_runs_reads_summaries(tmp_path):
    write_summary(tmp_path, "N2-Ls1-Lt1", 0, 0.5)
    write_summary(tmp_path, "N3-Ls1-Lt1", 0, 0.6, params=2000)
    runs = collect_runs(tmp_path, "tune")
    assert sorted(runs["depth"]) == ["N2-Ls1-Lt1", "N3-Ls1-Lt1"]
    assert set(runs["arm"]) == {"gcn-bilstm"} and set(runs["fold"]) == {"0"}
    assert runs.set_index("depth").loc["N3-Ls1-Lt1", "params_total"] == 2000


def test_collect_runs_refuses_non_tuning_runs_and_mismatched_settings(tmp_path):
    write_summary(tmp_path / "a", "N2-Ls1-Lt1", 0, 0.5, tuning_run=False)
    with pytest.raises(ValueError, match="not a tuning run"):
        collect_runs(tmp_path / "a", "tune")
    write_summary(tmp_path / "b", "N2-Ls1-Lt1", 0, 0.5)
    write_summary(tmp_path / "b", "N3-Ls1-Lt1", 0, 0.5, lr=1e-4)
    with pytest.raises(ValueError, match=r"different settings: \['lr'\]"):
        collect_runs(tmp_path / "b", "tune")
    with pytest.raises(FileNotFoundError):
        collect_runs(tmp_path / "empty", "tune")


# --- main.py guards ------------------------------------------------------------------


def fake_train(seen):
    def train(config):
        seen["config"] = config
        return {"best_val_acc": 0.0, "best_epoch": 1, "epochs_run": 1, "stopped_early": False,
                "checkpoint": "x"}
    return train


@pytest.mark.parametrize("argv, message", [
    (["--tuning", "--fold", "0", "--experiment", "t"], "explicit --depth"),
    (["--tuning", "--fold", "0", "--depth", "N3-Ls1-Lt1"], "own --experiment"),
    (["--tuning", "--depth", "N3-Ls1-Lt1", "--experiment", "t"], "numbered --fold"),
    (["--depth", "N3-Ls1-Lt1", "--no-test"], "not the depth chosen"),
    (["--depth", "N3-Ls1", "--experiment", "t", "--no-test"], "must look like"),
])
def test_main_refuses(argv, message, monkeypatch, chosen_depths, capsys):
    monkeypatch.setattr(main_module, "train", lambda config: pytest.fail("must not train"))
    with pytest.raises(SystemExit):
        main_module.main(argv)
    assert message in capsys.readouterr().err


def test_main_grid_needs_a_chosen_depth(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(main_module, "CHOSEN_DEPTHS", str(tmp_path / "missing.json"))
    monkeypatch.setattr(main_module, "train", lambda config: pytest.fail("must not train"))
    with pytest.raises(SystemExit):
        main_module.main(["--no-test"])
    assert "no depth has been chosen" in capsys.readouterr().err


def test_main_uses_each_arms_chosen_depth(monkeypatch, chosen_depths):
    _, write = chosen_depths
    write({"gat-bilstm": {"n_blocks": 3, "L_spatial": 2, "L_temporal": 1}})
    seen = {}
    monkeypatch.setattr(main_module, "train", fake_train(seen))
    main_module.main(["--spatial", "gat", "--temporal", "bilstm", "--no-test"])
    assert seen["config"].depth_label == "N3-Ls2-Lt1" and not seen["config"].tuning
    main_module.main(["--spatial", "gat", "--temporal", "bilstm", "--depth", "N3-Ls2-Lt1",
                      "--no-test"])                      # explicit but equal: allowed
    main_module.main(["--spatial", "gcn", "--temporal", "bilstm", "--no-test"])
    assert seen["config"].depth_label == "N2-Ls1-Lt1"


def test_main_tuning_run_sets_the_flag_and_never_evaluates_test(monkeypatch, chosen_depths):
    seen = {}
    monkeypatch.setattr(main_module, "train", fake_train(seen))
    monkeypatch.setattr(main_module, "evaluate_checkpoint",
                        lambda *a, **k: pytest.fail("tuning must not evaluate test"))
    main_module.main(["--tuning", "--fold", "1", "--depth", "N1-Ls2-Lt1",
                      "--experiment", "tuning-depth"])
    c = seen["config"]
    assert c.tuning and c.fold == "1" and c.experiment == "tuning-depth"
    assert (c.n_blocks, c.L_spatial, c.L_temporal) == (1, 2, 1)


def test_evaluate_refuses_the_test_split_of_a_tuning_checkpoint(tmp_path, monkeypatch):
    import evaluate

    path = tmp_path / "best.pt"
    monkeypatch.setattr(evaluate, "load_checkpoint",
                        lambda p, d: (None, {"config": Config(tuning=True).to_dict()}))
    monkeypatch.setattr(evaluate, "SkeletonDataset",
                        lambda *a, **k: pytest.fail("must refuse before loading test data"))
    with pytest.raises(ValueError, match="depth-tuning run"):
        evaluate_checkpoint(path, "test", device="cpu")


# --- benchmark ------------------------------------------------------------------------


def test_benchmark_children_get_the_chosen_depth_of_their_arm(tmp_path, monkeypatch, chosen_depths):
    _, write = chosen_depths
    write({"gat-bilstm": {"n_blocks": 3, "L_spatial": 2, "L_temporal": 1}})
    seen = {}
    monkeypatch.setattr(benchmark, "measure_arm",
                        lambda s, t, *a, config_overrides=None, **k: seen.update(
                            {f"{s}-{t}": config_overrides}) or [])
    monkeypatch.setattr(benchmark, "write_rows", lambda path, rows: None)
    for arm in ("gat-bilstm", "gcn-bilstm"):
        benchmark.main(["--child", "--arms", arm, "--device", "cpu", "--threads", "1",
                        "--out", str(tmp_path)])
    assert seen["gat-bilstm"] == {"n_blocks": 3, "L_spatial": 2, "L_temporal": 1}
    assert seen["gcn-bilstm"] == {"n_blocks": 2, "L_spatial": 1, "L_temporal": 1}
    benchmark.main(["--child", "--arms", "gat-bilstm", "--device", "cpu", "--threads", "1",
                    "--depth", "N1-Ls1-Lt3", "--out", str(tmp_path)])
    assert seen["gat-bilstm"] == {"n_blocks": 1, "L_spatial": 1, "L_temporal": 3}


def test_benchmark_parent_passes_depth_to_children(tmp_path, monkeypatch, chosen_depths):
    calls = []
    monkeypatch.setattr(benchmark.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    monkeypatch.setattr(benchmark, "write_summary", lambda out: pd.DataFrame())
    benchmark.main(["--device", "cpu", "--threads", "1", "--depth", "N1-Ls1-Lt3",
                    "--out", str(tmp_path)])
    assert all(cmd[cmd.index("--depth") + 1] == "N1-Ls1-Lt3" for cmd in calls)


def test_benchmark_records_the_depth(restore_backend):  # noqa: F811
    import torch

    rows = benchmark.measure_arm("gcn", "bilstm", torch.device("cpu"), 1, [24], 0, 1, 1,
                                 config_overrides=parse_depth("N1-Ls2-Lt1"))
    assert rows[0]["depth"] == "N1-Ls2-Lt1" and rows[0]["L_spatial"] == 2


# --- end to end ------------------------------------------------------------------------


def test_tuning_end_to_end(cv_data, tmp_path, monkeypatch, chosen_depths):  # noqa: F811
    """Two candidate depths x two folds trained for real (tiny), then tuning.main
    applies the rule and writes a choice main.py can read."""
    dataset_dir, folds_file = cv_data

    @dataclasses.dataclass
    class TinyConfig(Config):
        n_classes: int = 2
        epochs: int = 1
        device: str = "cpu"

    monkeypatch.setattr(main_module, "Config", TinyConfig)
    monkeypatch.setattr(main_module, "evaluate_checkpoint",
                        lambda *a, **k: pytest.fail("tuning must not evaluate test"))
    runs = tmp_path / "runs"
    for depth in ("N1-Ls1-Lt1", "N2-Ls1-Lt1"):
        for fold in ("0", "1"):
            main_module.main(["--spatial", "gcn", "--temporal", "bilstm", "--tuning",
                              "--depth", depth, "--fold", fold, "--experiment", "tune",
                              "--folds-file", str(folds_file), "--dataset-dir", str(dataset_dir),
                              "--output-dir", str(runs), "--wandb-mode", "disabled"])
    assert not list(runs.rglob("predictions_test.csv"))

    out = tmp_path / "choice"
    tuning.main(["--experiment", "tune", "--output-dir", str(runs), "--out", str(out)])
    table = pd.read_csv(out / "depth_tuning.csv")
    assert sorted(table["depth"]) == ["N1-Ls1-Lt1", "N2-Ls1-Lt1"]
    assert set(table["n_folds"]) == {2}
    choice = json.loads((out / "chosen_depths.json").read_text(encoding="utf-8"))
    picked = choice["arms"]["gcn-bilstm"]
    expected = choose(summarize(collect_runs(runs, "tune")))["gcn-bilstm"]["depth"]
    assert picked["depth"] == expected
    assert load_chosen_depth(out / "chosen_depths.json", "gcn-bilstm") == parse_depth(expected)
