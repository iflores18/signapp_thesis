"""Entry point: builds the objects from Config and runs one configuration.

    python main.py --spatial gat --temporal bilstm --seed 1 --fold 0
    python main.py --spatial gat --temporal bilstm --seed 1 --fold 0 --device cuda:1

Trains, then evaluates the best checkpoint on the fold's test split (its test
signers), writing predictions_test.csv and eval_test.json next to the
checkpoint. --no-test skips that step (evaluate.py can run it later).

Edge-set ablation: --edges picks which semantic shortcut groups join the bone
edges ("all", the default; "bone" for none; or a list such as
"inter_hand,hand_to_face"). A non-default edge set needs its own --experiment,
because the run directory does not encode the edge set:

    python main.py --spatial gcn --temporal transformer --fold 0 \
        --edges bone --experiment ablation-edges-bone

Trust-channel ablation: --no-trust drops the trust channel (x, y, z only;
C_in 3). Like --edges, it needs its own --experiment:

    python main.py --spatial gcn --temporal transformer --fold 0 \
        --no-trust --experiment ablation-no-trust

Depth: --depth "chosen" (the default) uses the depth that depth tuning chose for
this arm (tuning/chosen_depths.json). An explicit depth such as N3-Ls1-Lt1
(n_blocks, L_spatial, L_temporal) is for pilots and tuning runs; the main grid
refuses any depth but the chosen one.

Depth tuning: --tuning marks a run as a tuning candidate. It needs an explicit
--depth, a numbered fold and its own --experiment, and never touches the test
split (evaluate.py also refuses split=test for such a checkpoint):

    python main.py --spatial gcn --temporal transformer --fold 0 \
        --depth N3-Ls1-Lt1 --tuning --experiment tuning-depth
    python tuning.py --experiment tuning-depth      # apply the rule, write the choice

Batch size lives here and in Config only. No module takes it as a constructor
argument -- N is read from the tensor at runtime.
"""

import argparse

from config import EDGE_GROUPS, SPATIAL_CELLS, TEMPORAL_CELLS, Config
from evaluate import evaluate_checkpoint
from runtime import resolve_path
from train import train
from tuning import CHOSEN_DEPTHS, load_chosen_depth, parse_depth


def parse_edges(text: str) -> dict:
    """--edges value -> the Config fields edges_<group>. Accepts "all", "bone",
    or group names separated by "," or "+" (a leading "bone" is allowed)."""
    tokens = [t.strip() for t in text.replace("+", ",").split(",") if t.strip()]
    if tokens == ["all"]:
        on = set(EDGE_GROUPS)
    else:
        unknown = sorted(set(tokens) - set(EDGE_GROUPS) - {"bone"})
        if unknown or not tokens:
            raise ValueError(f"unknown edge groups {unknown or tokens}; use 'all', 'bone' or "
                             f"a comma-separated subset of {', '.join(EDGE_GROUPS)}")
        on = set(tokens) - {"bone"}
    return {f"edges_{group}": group in on for group in EDGE_GROUPS}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train one spatial x temporal configuration.")
    parser.add_argument("--spatial", choices=SPATIAL_CELLS, default=Config.spatial)
    parser.add_argument("--temporal", choices=TEMPORAL_CELLS, default=Config.temporal)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--fold", default=Config.fold,
                        help="signer-group fold 0-4 (dataset_stats/folds.json), or 'fixed' for "
                             "the pipeline's random clip-level split (default: %(default)s)")
    parser.add_argument("--folds-file", default=Config.folds_file)
    parser.add_argument("--dataset-dir", default=Config.dataset_dir)
    parser.add_argument("--output-dir", default=Config.output_dir)
    parser.add_argument("--experiment", default=Config.experiment)
    parser.add_argument("--edges", default="all",
                        help="semantic edge groups on top of the bone edges: 'all' (default), "
                             f"'bone', or a comma-separated subset of {', '.join(EDGE_GROUPS)}")
    parser.add_argument("--epochs", type=int, default=None,
                        help="training budget for a pilot only (default: Config.epochs); "
                             "refused for the main grid and for tuning, which use Config.epochs. "
                             "The run folder does not encode it: give each budget its own "
                             "--experiment")
    parser.add_argument("--no-trust", action="store_true",
                        help="trust-channel ablation: drop channel 3 and train on x, y, z only")
    parser.add_argument("--depth", default="chosen",
                        help="'chosen' (default: the depth tuning chose for this arm, "
                             f"{CHOSEN_DEPTHS}) or an explicit N<blocks>-Ls<L_spatial>-Lt<L_temporal> "
                             "such as N2-Ls1-Lt1, for pilots and tuning runs")
    parser.add_argument("--tuning", action="store_true",
                        help="depth-tuning run: needs an explicit --depth, a numbered --fold and "
                             "its own --experiment; never evaluates the test split")
    parser.add_argument("--device", default=Config.device,
                        help="'auto' (CUDA if available, else CPU), 'cpu', 'cuda', or a specific "
                             "GPU such as 'cuda:1' (default: %(default)s)")
    parser.add_argument("--no-test", action="store_true",
                        help="do not evaluate the best checkpoint on the test split after training")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"),
                        default=Config.wandb_mode)
    args = parser.parse_args(argv)
    try:
        edges = parse_edges(args.edges)
    except ValueError as error:
        parser.error(str(error))
    if not all(edges.values()) and args.experiment == Config.experiment:
        parser.error(f"--edges {args.edges} is an ablation: give it its own --experiment "
                     f"(not '{Config.experiment}'), or its runs would share the main grid's "
                     "run directories")

    if args.epochs is not None:
        if args.experiment == Config.experiment or args.tuning:
            parser.error("--epochs is for pilots: the main grid and tuning train for "
                         "Config.epochs, so every run gets the same budget and schedule")
        if args.epochs < 1:
            parser.error("--epochs must be at least 1")
    budget = {} if args.epochs is None else {"epochs": args.epochs}
    if args.no_trust and args.experiment == Config.experiment:
        parser.error(f"--no-trust is an ablation: give it its own --experiment (not "
                     f"'{Config.experiment}'), or its runs would share the main grid's run directories")
    if args.no_trust and args.tuning:
        parser.error("--tuning chooses the main configuration's depth, which keeps the trust channel")
    trust = {} if not args.no_trust else {"trust_channel": False, "C_in": Config.C_in - 1}
    arm = f"{args.spatial}-{args.temporal}"
    chosen_path = resolve_path(CHOSEN_DEPTHS)
    if args.tuning:
        if args.depth == "chosen":
            parser.error("--tuning needs an explicit --depth (the candidate being tuned)")
        if args.experiment == Config.experiment:
            parser.error(f"--tuning runs need their own --experiment (not '{Config.experiment}')")
        if str(args.fold) == "fixed":
            parser.error("--tuning needs a numbered --fold: the rule averages over folds")
    try:
        depth = (load_chosen_depth(chosen_path, arm) if args.depth == "chosen"
                 else parse_depth(args.depth))
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    if args.experiment == Config.experiment:
        try:
            chosen = load_chosen_depth(chosen_path, arm)
        except (ValueError, FileNotFoundError) as error:
            parser.error(f"the main grid runs at the tuned depth only: {error}")
        if depth != chosen:
            parser.error(f"--depth {args.depth} is not the depth chosen for {arm} "
                         f"({chosen}); the main grid runs at the tuned depth only. Give other "
                         "depths their own --experiment")

    config = Config(spatial=args.spatial, temporal=args.temporal, seed=args.seed,
                    fold=args.fold, folds_file=args.folds_file,
                    dataset_dir=args.dataset_dir, output_dir=args.output_dir,
                    experiment=args.experiment, wandb_mode=args.wandb_mode,
                    device=args.device, tuning=args.tuning, **depth, **edges, **trust, **budget)
    result = train(config)
    print(f"{config.run_name} (fold {config.fold}, edges {config.edge_set}, trust {'on' if config.trust_channel else 'off'}): best val acc {result['best_val_acc']:.3f} at epoch "
          f"{result['best_epoch']}; ran {result['epochs_run']} epochs"
          f"{' (early stop)' if result['stopped_early'] else ''}; "
          f"checkpoint {result['checkpoint']}")
    if not (args.no_test or args.tuning):
        report = evaluate_checkpoint(result["checkpoint"], "test", device=config.device)
        print(f"test ({len(report['per_signer'])} signers): top-1 {report['top1']:.3f}, "
              f"top-5 {report['top5']:.3f}")
    return result


if __name__ == "__main__":
    main()
