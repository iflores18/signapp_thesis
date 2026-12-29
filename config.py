"""Run configuration.

Holds every value that is a choice rather than a consequence. No model code
lives here, and neither `models/` nor `data.py` reads this file: only the entry
points (`main.py`, `train.py`, `evaluate.py`) read a Config and pass what each
module needs explicitly, so the modules stay importable and testable on their
own.

The comparison constraint
-------------------------
The four configurations (spatial x temporal) differ ONLY in `spatial` and
`temporal`. Every other field is shared by all four arms; a value that varied by
arm would be a confound in the comparison the thesis exists to make.
`tests/test_train.py::test_hyperparameters_identical_across_configurations`
checks what actually reaches the optimiser, scheduler, loss and loader.
"""

from dataclasses import asdict, dataclass

SPATIAL_CELLS = ("gcn", "gat")
# The four semantic shortcut groups of models/graph.py, in build_edges order.
EDGE_GROUPS = ("intra_hand_fingertips", "inter_hand", "hand_to_face", "wrist_to_shoulder")
TEMPORAL_CELLS = ("transformer", "bilstm")


@dataclass
class Config:
    # --- the two arms: the only fields that differ between configurations -----
    spatial: str = "gcn"            # one of SPATIAL_CELLS
    temporal: str = "transformer"   # one of TEMPORAL_CELLS

    # --- optimisation (settled; identical across configurations) --------------
    optimizer: str = "adam"         # torch.optim.Adam with PyTorch's default betas and eps
    lr: float = 1e-3
    weight_decay: float = 0.0
    scheduler: str = "cosine"       # torch.optim.lr_scheduler.CosineAnnealingLR
    # T_max of the cosine schedule, in epochs. None means `epochs`: the rate
    # decays from lr to lr_min over exactly the training budget.
    cosine_t_max: int | None = None
    lr_min: float = 0.0             # eta_min of the cosine schedule
    # Fixed budget (decided 2026-12-26): every run trains all `epochs`, so every
    # arm and depth gets the identical schedule, decayed to lr_min at the end.
    # The checkpoint is still the best validation epoch (train.py). 100 was set
    # from the fixed-budget pilot (2026-12-28, HANDOFF.md "Pilot run", step 4):
    # gat-bilstm peaked at epoch 47 of 50 but at 61 of 100.
    epochs: int = 100
    # Early stopping is off (None). The pilot showed why: with patience 10 runs
    # stopped near epoch 30 of 100, so the cosine schedule never got below 81%
    # of lr, and when it fired depended on the run, so arms and depths would
    # have trained under different effective schedules. An integer turns it
    # back on: stop when validation loss has not reached a new minimum for that
    # many consecutive epochs.
    early_stopping_patience: int | None = None
    loss: str = "cross_entropy"
    batch_size: int = 32            # used only by the DataLoader

    # --- architecture ----------------------------------------------------------
    #
    # Three depth parameters, deliberately independent. n_blocks is the
    # arrangement parameter -- how many times spatial and temporal mixing
    # alternate -- while the two L_* are depth *inside* a cell. N=3 with
    # L_temporal=1 and N=1 with L_temporal=3 have the same number of attention
    # layers and are different architectures: the first interleaves, the second
    # collapses toward a pipeline. Never derive one from another.
    n_blocks: int = 2        # N: (Spatial -> Temporal) x N
    L_spatial: int = 1       # graph layers inside one spatial cell (1 hop each)
    L_temporal: int = 1      # encoder / recurrent layers inside one temporal cell
    # x, y, z plus a trust channel in [0, 1] (section 2a of the pipeline):
    # per-landmark visibility for pose, a block-detected flag for face and hands.
    C_in: int = 4
    # Trust-channel ablation (main.py --no-trust): False drops channel 3, so
    # the model sees x, y, z only and C_in must be 3 (training checks it).
    # Undetected landmarks stay at 0 either way; only the explicit signal of how
    # far to believe each coordinate goes.
    trust_channel: bool = True
    V: int = 75              # joints in the skeleton graph
    hidden: int = 64         # channel width after the first spatial block
    n_heads: int = 4
    # Spatial cells (GCN and GAT alike): decided 2026-12-10, matching the SLR
    # precedent. It applies to all four input channels, the trust channel
    # included; GAT uses the same p on its attention coefficients (Velickovic et
    # al.). Known, accepted interaction: during training about a fifth of trust
    # values are zeroed (read as "absent") and the rest scaled by 1/(1-p) = 1.25.
    spatial_dropout: float = 0.2
    # Temporal cells: Vaswani et al. (2017)'s base-model rate (P_drop = 0.1,
    # section 5.4; verify against the paper before citing) and PyTorch's default
    # for nn.TransformerEncoderLayer. A one-layer BiLSTM applies no dropout at
    # all (nn.LSTM drops only between layers).
    temporal_dropout: float = 0.1

    n_classes: int = 10

    # --- graph: which semantic shortcut groups join the bone edges -------------
    # All on for the main grid (118 edges). The edge-set ablation turns groups
    # off (models/graph.py::build_edges; HANDOFF.md, "The graph's shortcut
    # edges"). Bone edges are always present. Not part of the run directory:
    # every non-default edge set must run under its own `experiment` name.
    edges_intra_hand_fingertips: bool = True
    edges_inter_hand: bool = True
    edges_hand_to_face: bool = True
    edges_wrist_to_shoulder: bool = True

    # --- reproducibility -------------------------------------------------------
    seed: int = 0
    deterministic: bool = True      # torch.use_deterministic_algorithms(True)

    # --- data and runtime ------------------------------------------------------
    # Relative paths resolve against the repository root.
    dataset_dir: str = "../split_dataset"
    num_workers: int = 0
    device: str = "auto"            # "auto" -> CUDA when available, else CPU
    output_dir: str = "runs"

    # --- experiment tracking ---------------------------------------------------
    experiment: str = "main-grid"   # one name per experiment; becomes a wandb tag
    # Which data split this run trains, validates and tests on; recorded on
    # every per-clip prediction and part of the run directory.
    #   "0".."4"  signer-group cross-validation (decided 2026-12-20, folds.py):
    #             fold i tests on signer group i, validates on group i+1 and
    #             trains on the rest, as listed in `folds_file`. The protocol
    #             for the thesis results: run every fold.
    #   "fixed"   the pipeline's random clip-level split ({split}.npz), where
    #             every signer is in every split. Signer-dependent; for pilots.
    fold: str = "fixed"
    folds_file: str = "dataset_stats/folds.json"
    # Depth-tuning run (main.py --tuning): selects a depth on validation data,
    # so evaluate.py refuses to evaluate its checkpoint on the test split.
    tuning: bool = False
    wandb_project: str = "signapp"
    wandb_mode: str = "online"      # "online", "offline" or "disabled"

    def __post_init__(self):
        if self.spatial not in SPATIAL_CELLS:
            raise ValueError(f"spatial must be one of {SPATIAL_CELLS}, got {self.spatial!r}")
        if self.temporal not in TEMPORAL_CELLS:
            raise ValueError(f"temporal must be one of {TEMPORAL_CELLS}, got {self.temporal!r}")
        self.fold = str(self.fold)

    @property
    def t_max(self) -> int:
        """The cosine schedule's T_max actually used."""
        return self.epochs if self.cosine_t_max is None else self.cosine_t_max

    @property
    def edge_flags(self) -> dict:
        """Keyword arguments for models.graph.build_edges."""
        return {group: getattr(self, f"edges_{group}") for group in EDGE_GROUPS}

    @property
    def edge_set(self) -> str:
        """Short name of the edge set: "all", "bone", or the groups that are on,
        joined by "+" (e.g. "bone+inter_hand+hand_to_face")."""
        on = [group for group, enabled in self.edge_flags.items() if enabled]
        if len(on) == len(EDGE_GROUPS):
            return "all"
        return "+".join(["bone", *on])

    @property
    def depth_label(self) -> str:
        """n_blocks, L_spatial, L_temporal as "N2-Ls1-Lt1"."""
        return f"N{self.n_blocks}-Ls{self.L_spatial}-Lt{self.L_temporal}"

    @property
    def run_name(self) -> str:
        # Depth is part of the name: tuning runs of one arm at several depths
        # share an experiment and a fold, and must not overwrite each other.
        return f"{self.spatial}-{self.temporal}-{self.depth_label}-s{self.seed}"

    def to_dict(self) -> dict:
        return asdict(self)
