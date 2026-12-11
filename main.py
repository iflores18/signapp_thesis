"""Entry point: builds the objects from Config and runs one configuration.

    python main.py --spatial gat --temporal bilstm --seed 1

Batch size lives here and in Config only. No module takes it as a constructor
argument -- N is read from the tensor at runtime.
"""

import argparse

from config import SPATIAL_CELLS, TEMPORAL_CELLS, Config
from train import train


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train one spatial x temporal configuration.")
    parser.add_argument("--spatial", choices=SPATIAL_CELLS, default=Config.spatial)
    parser.add_argument("--temporal", choices=TEMPORAL_CELLS, default=Config.temporal)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--dataset-dir", default=Config.dataset_dir)
    parser.add_argument("--output-dir", default=Config.output_dir)
    parser.add_argument("--experiment", default=Config.experiment)
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"),
                        default=Config.wandb_mode)
    args = parser.parse_args(argv)

    config = Config(spatial=args.spatial, temporal=args.temporal, seed=args.seed,
                    dataset_dir=args.dataset_dir, output_dir=args.output_dir,
                    experiment=args.experiment, wandb_mode=args.wandb_mode)
    result = train(config)
    print(f"{config.run_name}: best val acc {result['best_val_acc']:.3f} at epoch "
          f"{result['best_epoch']}; ran {result['epochs_run']} epochs"
          f"{' (early stop)' if result['stopped_early'] else ''}; "
          f"checkpoint {result['checkpoint']}")


if __name__ == "__main__":
    main()
