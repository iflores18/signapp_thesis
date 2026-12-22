"""Depth tuning: choose each arm's depth on validation data, before the main grid.

    python tuning.py --experiment tuning-depth          # summarise and choose

Why tune
--------
Nothing in the literature or the budget fixes n_blocks, L_spatial and
L_temporal for this project, so each arm's depth is selected on validation data
with a rule fixed before the runs (decided 2026-12-21):

  * per arm: each of the four configurations gets its own depth, with the same
    candidates and budget. The main comparison is then "each module at its
    tuned depth"; the arms differ in depth as well as in the module.
  * metric: the best checkpoint's validation accuracy (summary.json,
    `best_val_acc`), averaged over seeds within a fold, then mean and standard
    deviation over folds. Test signers are never evaluated in tuning runs
    (main.py --tuning; evaluate.py refuses split=test for a tuning checkpoint).
  * rule: highest mean; every candidate within one standard deviation (over
    folds) of the best is treated as tied, and the one with the fewest
    parameters wins (then the higher mean, then the shorter depth label).

The choice is written to tuning/chosen_depths.json (committed). main.py
--depth chosen (the default) and benchmark.py read it; the main grid refuses
any other depth.

Depth strings look like "N3-Ls1-Lt1": n_blocks, L_spatial, L_temporal.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from config import SPATIAL_CELLS, TEMPORAL_CELLS, Config

REPO = Path(__file__).resolve().parent
CHOSEN_DEPTHS = "tuning/chosen_depths.json"
CHOICE_FORMAT = "signapp-depth-choice/1"
DEPTH_FIELDS = ("n_blocks", "L_spatial", "L_temporal")
ARMS = tuple(f"{s}-{t}" for s in SPATIAL_CELLS for t in TEMPORAL_CELLS)
RULE = ("per arm: highest mean best-checkpoint validation accuracy over folds; candidates "
        "within one standard deviation (over folds) of the best are tied, and the one with "
        "the fewest parameters wins (then higher mean, then shorter depth label)")
# Config fields that may differ between tuning runs. Every other field must be
# identical, or the candidates were not trained alike.
VARYING = {"spatial", "temporal", *DEPTH_FIELDS, "fold", "seed", "device", "output_dir",
           "dataset_dir", "folds_file", "wandb_mode", "num_workers"}

_DEPTH = re.compile(r"^N(\d+)-Ls(\d+)-Lt(\d+)$")


def depth_label(n_blocks: int, L_spatial: int, L_temporal: int) -> str:
    return f"N{n_blocks}-Ls{L_spatial}-Lt{L_temporal}"


def parse_depth(text: str) -> dict:
    """"N3-Ls1-Lt1" -> {"n_blocks": 3, "L_spatial": 1, "L_temporal": 1}."""
    match = _DEPTH.match(text.strip())
    if not match:
        raise ValueError(f"depth {text!r} must look like N2-Ls1-Lt1 (n_blocks, L_spatial, L_temporal)")
    values = dict(zip(DEPTH_FIELDS, map(int, match.groups())))
    if min(values.values()) < 1:
        raise ValueError(f"depth {text!r}: every number must be at least 1")
    return values


def load_chosen_depth(path, arm: str) -> dict:
    """The depth tuning chose for `arm` ("gcn-transformer", ...)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist: no depth has been chosen yet. Run the depth tuning first "
            "(HANDOFF.md, 'Depth tuning'), or pass an explicit --depth such as N2-Ls1-Lt1 "
            "for a pilot or a tuning run")
    choice = json.loads(path.read_text(encoding="utf-8"))
    if choice.get("format") != CHOICE_FORMAT:
        raise ValueError(f"{path}: format {choice.get('format')!r}, expected {CHOICE_FORMAT!r}")
    if arm not in choice["arms"]:
        raise ValueError(f"{path} has no depth for {arm}")
    return {field: int(choice["arms"][arm][field]) for field in DEPTH_FIELDS}


# --- summarising tuning runs ----------------------------------------------------------


def collect_runs(output_dir, experiment: str) -> pd.DataFrame:
    """One row per finished tuning run under {output_dir}/{experiment}/."""
    rows, configs = [], []
    for path in sorted((Path(output_dir) / experiment).glob("*/*/summary.json")):
        s = json.loads(path.read_text(encoding="utf-8"))
        if not s.get("tuning"):
            raise ValueError(f"{path}: not a tuning run (trained without --tuning)")
        rows.append({
            "arm": f"{s['spatial']}-{s['temporal']}",
            "depth": depth_label(s["n_blocks"], s["L_spatial"], s["L_temporal"]),
            **{f: s[f] for f in DEPTH_FIELDS},
            "fold": str(s["fold"]), "seed": s["seed"],
            "best_val_acc": s["best_val_acc"], "params_total": s["params/total"],
            "path": str(path),
        })
        configs.append({k: s[k] for k in Config().to_dict() if k in s and k not in VARYING})
    if not rows:
        raise FileNotFoundError(f"no summary.json under {Path(output_dir) / experiment}")
    first = configs[0]
    for row, config in zip(rows, configs):
        differing = sorted(k for k in set(first) | set(config) if first.get(k) != config.get(k))
        if differing:
            raise ValueError(f"{row['path']} was trained with different settings: {differing}")
    return pd.DataFrame(rows)


def summarize(runs: pd.DataFrame, allow_incomplete: bool = False) -> pd.DataFrame:
    """One row per (arm, depth): validation accuracy over folds, parameters."""
    per_fold = (runs.groupby(["arm", "depth", *DEPTH_FIELDS, "fold"], as_index=False)
                .agg(best_val_acc=("best_val_acc", "mean"), n_seeds=("seed", "nunique"),
                     params_total=("params_total", "first")))
    table = (per_fold.groupby(["arm", "depth", *DEPTH_FIELDS], as_index=False)
             .agg(val_acc_mean=("best_val_acc", "mean"),
                  val_acc_std=("best_val_acc", lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0),
                  n_folds=("fold", "nunique"), folds=("fold", lambda v: ",".join(sorted(v))),
                  seeds_per_fold=("n_seeds", "min"), params_total=("params_total", "first")))
    if not allow_incomplete:
        for arm, g in table.groupby("arm"):
            if g["folds"].nunique() > 1:
                detail = "; ".join(f"{d}: folds {f}" for d, f in zip(g["depth"], g["folds"]))
                raise ValueError(f"{arm}: candidates were run on different folds ({detail}). "
                                 "Finish the missing runs, or pass --allow-incomplete")
    return table


def choose(table: pd.DataFrame) -> dict:
    """Apply the rule per arm. Returns {arm: chosen row as a dict}."""
    chosen = {}
    for arm, g in table.groupby("arm"):
        best = g.loc[g["val_acc_mean"].idxmax()]
        threshold = best["val_acc_mean"] - best["val_acc_std"]
        tied = g[g["val_acc_mean"] >= threshold - 1e-12]
        tied = tied.assign(label_len=tied["depth"].str.len())
        pick = tied.sort_values(["params_total", "val_acc_mean", "label_len", "depth"],
                                ascending=[True, False, True, True]).iloc[0]
        chosen[arm] = {
            **{f: int(pick[f]) for f in DEPTH_FIELDS}, "depth": pick["depth"],
            "val_acc_mean": float(pick["val_acc_mean"]), "val_acc_std": float(pick["val_acc_std"]),
            "n_folds": int(pick["n_folds"]), "params_total": int(pick["params_total"]),
            "best_depth": best["depth"], "best_val_acc_mean": float(best["val_acc_mean"]),
            "tie_threshold": float(threshold),
            "tied_candidates": sorted(tied["depth"]),
        }
    return chosen


def write_choice(out_dir: Path, experiment: str, table: pd.DataFrame, chosen: dict) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    table.sort_values(["arm", "depth"]).to_csv(out_dir / "depth_tuning.csv", index=False,
                                               encoding="utf-8")
    path = out_dir / "chosen_depths.json"
    path.write_text(json.dumps({
        "format": CHOICE_FORMAT, "experiment": experiment, "rule": RULE,
        "metric": "best-checkpoint validation accuracy (summary.json best_val_acc), "
                  "mean over seeds within a fold, then mean and std over folds",
        "arms": chosen,
    }, indent=2) + "\n", encoding="utf-8")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--experiment", default="tuning-depth")
    parser.add_argument("--output-dir", default=Config.output_dir, help="where the runs are")
    parser.add_argument("--out", default="tuning", help="where to write the choice")
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="choose even if candidates were run on different folds")
    args = parser.parse_args(argv)

    from runtime import resolve_path

    runs = collect_runs(resolve_path(args.output_dir), args.experiment)
    table = summarize(runs, args.allow_incomplete)
    missing = sorted(set(ARMS) - set(table["arm"]))
    if missing:
        print(f"warning: no tuning runs for {missing}")
    chosen = choose(table)
    path = write_choice(resolve_path(args.out), args.experiment, table, chosen)
    print(table.sort_values(["arm", "val_acc_mean"], ascending=[True, False]).to_string(index=False))
    for arm, c in chosen.items():
        print(f"{arm}: {c['depth']}  (val {c['val_acc_mean']:.3f} ± {c['val_acc_std']:.3f}, "
              f"{c['params_total']:,} params; best mean was {c['best_depth']})")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
