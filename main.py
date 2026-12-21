"""Entry point: builds the objects from Config and runs one configuration.

    python main.py --spatial gat --temporal bilstm --seed 1 --fold 0
    python main.py --spatial gat --temporal bilstm --seed 1 --fold 0 --device cuda:1

Trains, then evaluates the best checkpoint on the fold's test split (its test
signers), writing predictions_test.csv and eval_test.json next to the
checkpoint. --no-test skips that step (evaluate.py can run it later).

Batch size lives here and in Config only. No module takes it as a constructor
argument -- N is read from the tensor at runtime.
"""

import argparse

from config import SPATIAL_CELLS, TEMPORAL_CELLS, Config
from evaluate import evaluate_checkpoint
from train import train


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
    parser.add_argument("--device", default=Config.device,
                        help="'auto' (CUDA if available, else CPU), 'cpu', 'cuda', or a specific "
                             "GPU such as 'cuda:1' (default: %(default)s)")
    parser.add_argument("--no-test", action="store_true",
                        help="do not evaluate the best checkpoint on the test split after training")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"),
                        default=Config.wandb_mode)
    args = parser.parse_args(argv)

    config = Config(spatial=args.spatial, temporal=args.temporal, seed=args.seed,
                    fold=args.fold, folds_file=args.folds_file,
                    dataset_dir=args.dataset_dir, output_dir=args.output_dir,
                    experiment=args.experiment, wandb_mode=args.wandb_mode,
                    device=args.device)
    result = train(config)
    print(f"{config.run_name} (fold {config.fold}): best val acc {result['best_val_acc']:.3f} at epoch "
          f"{result['best_epoch']}; ran {result['epochs_run']} epochs"
          f"{' (early stop)' if result['stopped_early'] else ''}; "
          f"checkpoint {result['checkpoint']}")
    if not args.no_test:
        report = evaluate_checkpoint(result["checkpoint"], "test", device=config.device)
        print(f"test ({len(report['per_signer'])} signers): top-1 {report['top1']:.3f}, "
              f"top-5 {report['top5']:.3f}")
    return result


if __name__ == "__main__":
    main()
