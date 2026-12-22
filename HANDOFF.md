# signapp — status report and handoff

Written against commit `89d26f2` (2026-10-17); updated 2026-12-09 after the test-suite audit and the decision to retire §7 standardisation (see **Decision: §7 standardisation is retired**, below). Updated again 2026-12-10 when `data.py`, then `train.py` / `evaluate.py` were built. Suite: 243 passed (`uv run pytest -q`, ~30 s); dependencies are pinned and locked (mediapipe 0.10.21, wandb 0.20.1; see *Dependencies* below).

## Project in one paragraph

Isolated sign language recognition (ISLR) for Panamanian Sign Language (LSP), for a thesis. Input is MediaPipe Holistic keypoints. The thesis compares **2 spatial modules (GCN, GAT) × 2 temporal modules (Transformer, BiLSTM)** inside one interleaved model, `(Spatial → Temporal) × N → pooling → linear head`, and also looks at computational cost. Planned ablations:
- the edge set (bone edges only vs. bone plus semantic shortcuts)
- the depth arrangement (`n_blocks` vs. `L_spatial` / `L_temporal`)
- the trust channel (on vs. off)

**Design rule that runs through the whole codebase:** the four configurations must differ *only* in the module being compared. Shared behaviour (seams, masking, residual, LayerNorm, adjacency) lives in one place so the arms can't drift apart. Keep to this rule; the docstrings explain each case.

### Data

| Item | Value |
|---|---|
| Signers | 1 (`P_09`) extracted so far. **The full dataset has 26 signers**, about 100 clips each apart from two |
| Clips | 100 for `P_09`, in 10 classes, 10 clips per class |
| Frames | 10,459 for `P_09`; longest clip 172 frames |
| Split | stratified by label, train/val/test = 70/15/15, seed 42 |
| Signer-independent split | no: only `P_09` is extracted. The evaluation protocol is undecided, likely leave-one-signer-out over the 26 signers |
| Classes | a_veces, buenos_dias, como_se_dice, cual_es_tu_nombre, cuidado, de_nada, encantado_de_conocerte, poco_a_poco, por_favor, repetir |

Data lives **outside the repo**, under `C:\Users\isabe\signapp\` (`P_09`, `frames`, `keypoints`, `sequences`, `sequences_normalized`, `split_dataset`). The paths are hard-coded in notebook cell 0. A `wlasl/` folder also sits there, but no code uses it; ask the user before using it.

---

## 1. What is implemented

### Data pipeline: `data_pipeline.ipynb`

| § | What it does | Output |
|---|---|---|
| 0 | Path constants | |
| 1 | Video → JPEG frames (scaled to 0.75, quality 80) | `frames/` |
| 2a | Landmark definitions and `extract_keypoints`: pose landmarks 11–22 (12), 21 hand-picked face-mesh points, 2 × 21 hand landmarks. **Each landmark has 4 channels: x, y, z, trust.** Trust is the per-landmark visibility for pose; for face and hands it is a 1/0 flag for whether the block was detected. `FEATURE_DIM` = 75 × 4 = **300** | |
| 2b | MediaPipe Holistic (`static_image_mode=True`) on every frame | `keypoints/**/*.npy`, one file per frame |
| 3 | Stratified clip-level split | `split_dataset/splits.csv`, `split_config.json` |
| 4 | Stacks each clip's frame files into one `(T, FEATURE_DIM)` array per clip | `sequences/` |
| 5 | Centres on the mid-shoulder point and divides by shoulder width. Applies to channels 0–2 only; trust is left untouched and undetected landmarks stay at 0 | `sequences_normalized/` |
| 6 | Zero-pads every clip to `MAX_LEN` (derived from the data) and stores the true lengths and the clip ids | `{split}.npz` with `X`, `y`, `lengths`, `clips` |
| ~~7~~ | **Retired.** The per-feature z-score now sits inert in *Appendix A* at the end of the notebook, behind `RUN_RETIRED_STANDARDIZATION = False`. It is not a pipeline step. | none |
| 8 | `to_nodes`: flat vector → `(…, 75, 4)`, imported from `layout.py` (shared with `data.py`); asserts §2a's layout equals `layout.py`'s. Reads `{split}.npz` from §6 | |
| 9 | Report on the graph the model uses, imported from `models/graph.py`: edges per group, then degree, connectivity and fingertip-to-fingertip hops for bone-only (82 edges) and the default (118 edges). Saves nothing; the model builds its adjacency at runtime from `models/graph.py`. Until 2026-12-09 this cell kept its own bone-only copy of the graph; it was never loaded by the model | |

**Run order:** 0 → (1 → 2a → 2b, only when re-extracting) → 3 → 4 → 5 → 6 → 8 → 9. Section numbers are kept as they were, so 7 is a deliberate gap. Verified on 2026-12-09 by running §2a–§9 and the appendix on a 30-clip subset: everything runs, and the appendix prints that it was skipped.

### Data loading: `layout.py`, `data.py`

- **`layout.py`**: the single definition of the flat-vector layout. It holds `N_CHANNELS` = 4, `FEATURE_DIM` = 300, the four block column slices, and `to_nodes` (one reshape of the last axis). Node counts come from `models/graph.py`. The notebook's §8 imports `to_nodes` from here.
- **`data.py`**:
  - `SkeletonDataset(dataset_dir, split)` reads `{split}.npz` and `split_config.json` from `dataset_dir`.
  - `ds[i]` returns `(clip, label)`: `clip` is a float32 tensor `[T_i, 75, C]`, already trimmed to its real length; `label` is an int. C comes from `feature_dim`.
  - It also exposes `clips`, `signers` (first component of the clip path, e.g. `P_09`), `lengths`, `labels`, `label_names` and `path`.
  - Clip ids come from the `clips` array that §6 stores in each `{split}.npz`, row for row; signer ids are the first component of each path. The Dataset checks every path's label folder against `y`, and rejects an `.npz` without `clips` with "re-run section 6".
  - It also raises on: a clip of length 0, a `feature_dim` that isn't a multiple of 75, an `X` width that disagrees with `feature_dim`, labels out of range, and an unknown split name.
- **`collate_fn(batch)`** returns `x [N, T, V, C]`, zero-padded to the longest clip **in that batch**; `mask [N, T]` bool, built from the lengths and never inferred from values; and `label [N]` long. It raises on an empty clip or mismatched shapes. Nothing here takes `batch_size`.
- **Checked on real data** (2026-12-10): a 30-clip subset rebuilt in the 300-value layout, run through the notebook's §3–§9, then Dataset → DataLoader (batch size 8) → `STModel`. Batches padded to their own longest clip (172, 115, 112), every padded value was 0, trust stayed in [0, 1], and all four configurations ran forward with finite output.
- **Not implemented, possible later optimisation: length-bucketed batching.** On the real training lengths, global padding to `MAX_LEN` wastes 39.0% of positions. Per-batch padding in random order still wastes 25.3% (batch size 8), 28.5% (16) or 31.1% (32). Bucketing would cut that further, but it interacts with shuffling.

### Training and evaluation: `config.py`, `runtime.py`, `train.py`, `evaluate.py`, `main.py`

- **`config.py`** holds the settled values:
  - Adam, lr 1e-3, weight decay 0;
  - CosineAnnealingLR with `T_max = epochs` = 100 and `eta_min` 0;
  - 100 epochs;
  - early stopping on validation loss with patience 10;
  - batch size 32, cross-entropy;
  - `spatial_dropout` 0.2 for both spatial cells (decided), `temporal_dropout` 0.1: Vaswani et al. (2017)'s base-model rate and PyTorch's default for `nn.TransformerEncoderLayer` (verify the paper's value, §5.4, before it reaches the thesis).

  It also holds the arms (`spatial`, `temporal`), `seed`, `deterministic`, paths and the wandb settings. **Only `spatial` and `temporal` differ between the four configurations**; tests check that.
- **`runtime.py`** holds what both entry points need:
  - `seed_everything` seeds Python, NumPy, torch and CUDA, and calls `torch.use_deterministic_algorithms`;
  - `build_model` builds the model, using the default graph with all 118 edges;
  - `parameter_counts` gives spatial / temporal / seam / head / total;
  - `git_info` gives the commit and whether the tree had uncommitted changes;
  - `save_checkpoint` and `load_checkpoint` save and load; checkpoints load with `weights_only=True`.
- **`train.py`**:
  - `train(config, logger=None)` runs one configuration.
  - Each epoch it trains, then validates with `evaluate.evaluate`, so validation and test numbers come from the same code.
  - **Checkpoint:** the best validation accuracy, not the last epoch. Ties go to the lower validation loss, then to the earlier epoch.
  - **Early stopping:** stop after 10 consecutive epochs without a strictly new validation-loss minimum.
  - It writes `best.pt`, `history.json` and `summary.json` to `runs/{experiment}/{fold}/{spatial}-{temporal}-s{seed}/` (`runtime.run_dir`). Every part of a run's identity is in the path, so no two runs (configuration, seed or fold) can overwrite each other.
  - `best.pt` contains the weights, config, epoch, validation metrics, class names, git commit and the training-time computational metrics.
- **`evaluate.py`**:
  - `evaluate(model, loader, device)` returns `(loss, top1, top5)`. Accuracies are exact ratios of integer counts; until 2026-12-10 they were float32 means, which reported 2/3 as 0.6666666865 and disagreed with the predictions file.
  - `evaluate_checkpoint(path, split)` **always** writes `predictions_{split}.csv`, the primary output, next to the checkpoint. It has no option to skip it and no dependency on wandb.
    - **Rows:** one per clip, exactly once; padded frames produce no rows.
    - **Columns:** the run identity (experiment, spatial, temporal, seed, fold, split, checkpoint_epoch, git_commit), `clip_id`, `signer`, `true_label` / `pred_label` (class index) with `true_label_name` / `pred_label_name`, `correct`, and one `logit:<class>` column per class. Logits are written with 9 significant digits, which round-trips float32 exactly, so top-5, calibration and ranking need no checkpoint reload.
    - **Sidecar `predictions_{split}.json`:** the format tag (`signapp-predictions/1`), what each column means, the class order, the run identity, the checkpoint, the dataset file, the full training config, headline metrics and package versions. The CSV can be read without the training code.
    - **Exactly once is enforced:** duplicate clip ids are rejected before writing, the file is read back and checked after writing, and `SkeletonDataset` rejects duplicate ids when it loads.
    - **Format choice:** one CSV plus sidecar per (experiment, fold, configuration, seed, split), in the run directory. CSV opens in anything and needs no new dependency, and each row repeats its identity, so files simply concatenate. Logits stay in the same file rather than a separate one: a second file would have to be re-aligned row by row, which is the failure the exactly-once checks exist to prevent, and 10 logit columns keep the file readable.
    - **Loading everything:** `evaluate.load_predictions(root)` gathers every `predictions_*.csv` under a root into one pandas table, with no list of what was run. It checks each sidecar's format and rejects any clip that appears twice for the same (experiment, fold, spatial, temporal, seed, split).
  - It also writes `eval_{split}.json` (per-signer accuracy and computational metrics) and `confusion_{split}.csv` / `.npy` (rows = true class).
  - `fold` comes from `Config.fold`: `"0"`–`"4"` for the signer-group folds, or `"fixed"` for the pipeline's random split (see *Decision: signer-group cross-validation*).
  - Computational metrics: parameters by component, inference latency per clip at batch size 1, and peak GPU memory (None on CPU); the mean epoch time is carried over from training.
  - Command line: `python evaluate.py <best.pt> --split test`.
- **`main.py`**: `python main.py --spatial gat --temporal bilstm --seed 1`.
- **wandb:**
  - logged config: all `Config` fields, `t_max`, the cell class names, the git commit and dirty flag, parameter counts, the device and the torch version;
  - per epoch: `train/loss`, `train/acc`, `val/loss`, `val/acc`, `val/top5`, `lr` and epoch times;
  - summary: best val acc and loss, best epoch, epochs run, whether it stopped early, mean epoch time, peak GPU memory and parameter counts.

  **Grouping:**
  - group: `"{experiment}/{spatial}-{temporal}"`, so the seeds of one configuration aggregate and the four groups sit side by side;
  - job_type: the experiment;
  - tags: experiment, spatial, temporal;
  - run name: `{spatial}-{temporal}-s{seed}`.
- **Determinism:** with `torch.use_deterministic_algorithms(True)`, all four configurations run forward and backward on CPU without any op refusing, and two runs with the same seed give bit-identical histories and weights. **CUDA is untested**: this machine has a CPU-only torch build. `seed_everything` sets `CUBLAS_WORKSPACE_CONFIG`, which CUDA requires for deterministic mode.
- **Checked on real data** (2026-12-10): all four configurations trained for 3 epochs and were evaluated on test, using the 30-clip real subset in the 300-value layout. Mean epoch time on CPU was 17–28 s for 21 training clips. Parameter counts:

  | Configuration | Spatial | Temporal | Seam | Head | Total |
  |---|---|---|---|---|---|
  | GCN + Transformer | 4,480 | 149,376 | 576 | 650 | 155,082 |
  | GCN + BiLSTM | 4,480 | 50,176 | 576 | 650 | 55,882 |
  | GAT + Transformer | 18,432 | 149,376 | 576 | 650 | 169,034 |
  | GAT + BiLSTM | 18,432 | 50,176 | 576 | 650 | 69,834 |

  The Transformer arm has about 3× the BiLSTM arm's temporal parameters at the same width. That is a capacity difference between arms, not a hyperparameter, but the comparison has to acknowledge it.

### Dependencies: mediapipe 0.10.21 (decided 2026-12-10)

**One environment, one lockfile.** The pins in `pyproject.toml`:

| Package | Pin | Why |
|---|---|---|
| mediapipe | `==0.10.21` | The extraction must use legacy `mp.solutions.holistic`. That API exists up to 0.10.21 and was removed in 0.10.30, where only the Tasks API remains. 0.10.14, the previous pin, was removed from PyPI, so its lock could not be re-resolved. |
| wandb | `==0.20.1` | The newest wandb that accepts `protobuf <5`, which every mediapipe with `mp.solutions` requires. It does everything needed: runs, config, metrics, grouping. |
| opencv-contrib-python | `>=4.11` (resolves to 4.11.0.86) | Replaces the direct `opencv-python>=5.0.0.93` pin. opencv 5 needs numpy ≥ 2, which conflicts with mediapipe's `numpy<2`; mediapipe already requires `opencv-contrib-python`; and the two packages ship the same `cv2` module, both of which had been installed. |
| Python | `>=3.12,<3.13` | mediapipe 0.10.21 ships wheels up to CPython 3.12. `.python-version` was already 3.12. |

Resulting versions: numpy 1.26.4 (down from 2.5.2), protobuf 4.25.9, jax 0.7.1. torch 2.14.0, pandas 3.0.5 and torch-geometric 2.8.0.post1 are unchanged.

**Verified before committing:**
- **Test suite:** 220 tests pass on the new environment, with nothing skipped and no warnings.
- **Real-data path:** the 30-clip real subset through notebook §3–§9, then Dataset → DataLoader → `STModel` in all four configurations, gives output identical to before, including `.npy` files written by numpy 2.5 and read by 1.26.
- **§2a findings:** `scripts/probe_mediapipe.py` ran Holistic exactly as §2b does, on 200 real frames (25 clips × 8), under 0.10.14 and then 0.10.21. Summaries are in `scripts/probe_results/`.
  - **Every finding is unchanged:** `presence` is never populated; `visibility` is populated for pose only; face and hands are whole blocks or `None`; landmark counts are 33 / 468 / 21 / 21, with the same indices.
  - **Pose and face are bit-identical**, visibility included. That also shows the new opencv decodes the JPEG frames to the same pixels.
  - **Hands differ slightly,** from mediapipe's hand model: mean |Δ| 1e-5, max 5.7e-3 in normalised coordinates (left), max 1.3e-4 (right). Detection is identical: the same 128 left-hand and 103 right-hand frames.
- **Re-run the probe** (`probe` and then `compare`) whenever the mediapipe version changes.

**Training on the GPU computer (Windows, RTX 50-series).** Set up 2026-12-15.
- **The torch build:** PyPI only ships CPU-only torch for Windows, so `pyproject.toml` takes torch from PyTorch's CUDA 13.0 index on Windows (`[tool.uv.sources]`, `pytorch-cu130`), locked as **torch 2.14.1+cu130**. RTX 50-series (Blackwell) cards need CUDA ≥ 12.8; cu130 is the build PyTorch publishes for this version, and it needs an **NVIDIA driver ≥ 580**. Linux keeps PyPI's torch 2.14.0, which bundles CUDA.
- **This machine is affected too:** the next `uv sync` / `uv run` here also installs the CUDA build, a 1.9 GB download. It runs fine on a CPU.
- **Setup on the GPU computer, step by step:**
  1. **On the extraction computer**, copy the four training files from `C:\Users\isabe\signapp\split_dataset\` (about 160 MB, not in git): `train.npz`, `val.npz`, `test.npz`, `split_config.json`. Nothing else in that folder is needed (`splits.csv` is only a record of the split).
  2. **Check the driver:** `nvidia-smi` must show driver version 580 or newer; otherwise update it from NVIDIA.
  3. **Install Git and uv**, then reopen PowerShell:
     ```powershell
     winget install Git.Git astral-sh.uv
     ```
  4. **Clone the branch:**
     ```powershell
     mkdir C:\Users\<you>\signapp
     cd C:\Users\<you>\signapp
     git clone -b test/audit-gaps https://github.com/iflores18/signapp_thesis.git signapp
     ```
  5. **Place the data** in `C:\Users\<you>\signapp\split_dataset\`, next to the `signapp` folder, not inside it: `Config.dataset_dir` is `../split_dataset`, relative to the folder you run from (`--dataset-dir` overrides it).
  6. **Install the environment** (torch is about 2 GB):
     ```powershell
     cd signapp
     uv sync
     ```
  7. **Check the GPU** — should print `True` and the card's name:
     ```powershell
     uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
     ```
  8. **Run the tests:** `uv run pytest -q`, all should pass.
  9. **wandb:** `uv run wandb login` (API key from wandb.ai/authorize), or add `--wandb-mode offline` to the training command.
  10. **Train.** The thesis protocol is signer-group cross-validation over 5 folds (see *Decision: signer-group cross-validation*). One run is one arm on one fold with one seed:
      ```powershell
      uv run python main.py --spatial gcn --temporal transformer --seed 0 --fold 0
      ```
      Every arm on every fold, one seed (20 runs):
      ```powershell
      foreach ($f in 0..4) { foreach ($s in "gcn","gat") { foreach ($t in "transformer","bilstm") { uv run python main.py --spatial $s --temporal $t --seed 0 --fold $f } } }
      ```
      Each run trains, then evaluates its best checkpoint on that fold's test signers. It writes `best.pt`, `history.json`, `summary.json`, `predictions_test.csv` / `.json`, `eval_test.json` and the confusion matrix to `runs\<experiment>\<fold>\<spatial>-<temporal>-s<seed>\`. For a first check of the setup, use `--experiment pilot` so pilot runs stay apart from the real ones.
      **Choosing a GPU:** `--device cuda:0` or `--device cuda:1` (default `auto` = CUDA's current device, normally GPU 0; `cpu` also works). The numbering is CUDA's, which normally matches `nvidia-smi`. With two GPUs, two PowerShell windows can share the grid, e.g. folds 0–2 on `cuda:0` and folds 3–4 on `cuda:1`. A GPU index that does not exist fails at start-up.
  11. **Later code changes:** `git pull`, then `uv sync`.
  12. **Inference cost** (once per arm, not per run; nothing else may be using either GPU):
      ```powershell
      uv run python benchmark.py --device cuda:0
      uv run python benchmark.py --device cpu --threads 1
      uv run python benchmark.py --device cpu --threads 4
      ```
      Results go to `benchmarks\` (`cost.csv`, `summary.csv`, `figures\`); see *Inference cost: `benchmark.py`*. The GPU sweep takes a few minutes; each CPU sweep roughly 5–15 minutes per arm.
- **CPU and GPU runs differ slightly:** the same seed gives slightly different numbers on CPU and GPU, because their floating-point arithmetic differs. Compare arms only within one device.
- **Untested on CUDA:** `deterministic=True`. If a run stops with an error about a missing deterministic implementation, that is a decision to make, not a bug.
- **Splitting the dependencies is still possible:** if training ever moves to a machine where mediapipe is unwanted, split them into two conflicting uv groups (extraction and training). Not needed now: mediapipe 0.10.21 installs on Windows and Linux.

### Models: `models/`

- **`graph.py`**: the 75-node skeleton. Nodes 0–11 are pose, 12–32 face, 33–53 left hand, 54–74 right hand.
  - `edge_groups()` returns the edge groups: `bone` (anatomical edges plus chin↔shoulders and hand wrist↔pose wrist) and four semantic shortcut groups (`intra_hand_fingertips`, `inter_hand`, `hand_to_face`, `wrist_to_shoulder`), all anchored on the **pose** wrist. The `_semantic_groups` docstring records the measured reasons.
  - `build_edges(**flags)` toggles each semantic group on or off (all on by default).
  - `build_adjacency()` returns a binary symmetric matrix with no self-loops.
  - `normalize_adjacency()` computes D^-½(A+I)D^-½.
- **`spatial.py`**: `GCN` and `GAT` built on a shared `_GraphCell`, which handles shape checks, masking, the "every clip has at least one real frame" guard, the `A_hat` buffer and optional learned edge importance.
  - Each cell takes the **raw binary `A`** and normalises it internally. (`_GraphCell._layer` raising `NotImplementedError` is an abstract hook, not a gap.)
  - GCN: fixed normalised adjacency, then ReLU.
  - GAT: masked softmax attention, ELU, no bias, 4 heads averaged so its output width matches GCN.
  - Both are checked against torch-geometric (a dev-only dependency).
- **`temporal.py`**:
  - `TransformerTemporalCell`: Conv1d(k=3) → TransformerEncoderLayer → Conv1d(k=3). The positional encoding is optional; the model adds it on the first block only. Padded positions are set back to zero after every step that could write into them.
  - `BiLSTMTemporalCell`: hidden size = `out_channels // 2`, with no positional encoding, convs, residuals or LayerNorm, by design.
  - Also: `SinusoidalPositionalEncoding`, `expand_mask_to_joints`.
- **`model.py`**: `STModel(spatial_cls, temporal_cls, n_blocks, C_in, hidden, n_classes, A, L_spatial, L_temporal, n_heads, dropout)`.
  - Each block: `x = LayerNorm(proj(x) + temporal(spatial(x)))`, then padded frames are set to zero again.
  - `proj` is a Linear layer only where the widths differ (block 0: `C_in → hidden`).
  - Readout is `masked_max_pool`: mean over joints, then masked max over frames.
  - The forward pass takes `x: [N, T, V, C_in]` and `mask: [N, T]` (bool, True = real frame) and returns logits `[N, n_classes]`.
- **`config.py`**: a `Config` dataclass with batch size 16, lr 1e-3, 100 epochs, `n_blocks` 2, `L_spatial` 1, `L_temporal` 1, `C_in` 4, `V` 75, `hidden` 64, `n_heads` 4, dropout 0.1, `n_classes` 10. **Modules never read `Config`**: only `main.py` should build objects from it.

### Tests: `tests/`, 172 test functions (243 collected with parametrisation)

`test_shapes`, `test_masking`, `test_pos_encoding`, `test_depth`, `test_bilstm`, `test_spatial` (includes `test_graph_matches_pipeline` and `test_graph_is_connected`), `test_gat`, `test_trust_channel`. Some tests execute notebook cells to check that the notebook definitions agree with the `models/` code.

---

## 2. What is still a placeholder

Nothing in the code. `data.py`, `train.py`, `evaluate.py` and `main.py` are implemented. Still open, and not to be picked by an agent: horizontal-flip augmentation (needs a left/right landmark swap in `data.py`), WLASL pretraining, focal loss, length-bucketed batching. The spatial dropout rate is decided (see *Decision: spatial dropout 0.2*); the temporal rate is 0.1, Vaswani et al.'s base-model rate and PyTorch's `TransformerEncoderLayer` default. The evaluation protocol is decided and built: signer-group cross-validation over 5 folds (see *Decision: signer-group cross-validation*). Not built: statistical tests, and a driver that runs the whole grid (the PowerShell loop in the GPU setup does that).

### Stale or inconsistent items, found while preparing this report

1. **Resolved (2026-12-17): the processed data is current.** The full pipeline ran on `videos_dataset`: 2,263 clips, `feature_dim` 300, trust in [0, 1], padding zero, `MAX_LEN` 271.
2. **Resolved: §7 standardisation is retired.** It scrambled the trust channel and the zero-means-missing convention. See **Decision: §7 standardisation is retired**, below.
3. **Fixed: `keypoint_dim` and the §8 comment.** §3 now writes `"keypoint_dim": FEATURE_DIM` (= 300) instead of the literal 291, and the §4 comment says `(n_frames, FEATURE_DIM)`. 291 was the feature size of the notebook's first version (`8341435`: 33 pose × 4 + 11 face × 3 + 2 × 21 × 3); nothing has ever read it. **Consumers should read `feature_dim`** (written by §6), not `keypoint_dim`. The `split_config.json` on disk still says 291, because it describes the stale 237-value data; it is rewritten correctly on the next pipeline run. The stale comment at the top of §8 (which said visibility was dropped) is fixed. It was only a comment: `to_nodes` keeps all four channels, which `test_to_nodes_keeps_four_channels` checks.
4. **Fixed: stale text in `models/graph.py`.** The docstring now says 300 values and lists the four shortcut groups, and the comment about MediaPipe edges points to `tests/test_spatial.py::test_pose_edges_match_mediapipe`.
5. **Resolved: `data.py` reads the pipeline's real format.** It reads `{split}.npz` (never `*_standardized.npz`), trims each clip to `lengths[i]`, and re-pads per batch. The feature width comes from `feature_dim`. Since 2026-12-10, §6 also stores the clip ids (`clips`), so ids no longer depend on `splits.csv` and the `.npz` coming from the same run. They arrive with the next pipeline run; the current `.npz` files on disk lack them and are stale anyway.
6. **The README is out of date.** It says Python 3.11+ while `pyproject.toml` requires ≥3.12, and its project-structure section is stale. `requirements.txt` may not match `pyproject.toml`.

---

## Decision: §7 standardisation is retired

**Decided 2026-12-09 by the user.** Reversible: the code is kept, inert, in *Appendix A* of the notebook. This is a methodology choice the thesis has to defend, so the evidence is recorded here.

**Summary.** §5 already does the normalisation that matters. §7 damaged four things and fixed nothing that was broken. If training turns out unstable, the variant to try is **one mean and std per channel (3 values), computed over detected landmarks only, with trust left alone**. That is not implemented, and it hasn't been decided.

### What §7 did

Per-feature z-score: a separate mean μ and standard deviation σ for each of the 300 columns (one per landmark per channel), computed over real training frames only, then `X = where(real_frame, (X − μ) / σ, 0)` applied to every split. There was no epsilon; the only guard was `σ == 0 → 1`. The trust channel was included. Training-only statistics meant there was **no leakage**.

### How the numbers were measured

The data on disk is still the 237-value layout, so the 300-value layout was rebuilt from the raw `sequences/` files. That rebuild is exact, because face and hand trust is a whole-block detected flag. The notebook's own §5–§7 code was then run on it: all 100 clips, 10,459 frames, of which 7,347 are training frames.

### After §5 (what the model now receives)

Detected landmarks only:

| Channel | Mean | Std | Min | Max |
|---|---|---|---|---|
| x | −0.05 | 0.46 | −1.80 | +1.60 |
| y | −0.13 | 0.95 | −2.00 | +3.23 |
| z | −0.52 | 1.11 | −6.74 | +0.92 |

Per block, mean ± std (detection rate):

| Block | Detected | x | y | z |
|---|---|---|---|---|
| Pose | 100% | −0.04 ± 0.63 | +0.86 ± 0.91 | **−2.39 ± 1.38** |
| Face | 99.9% | −0.03 ± 0.10 | −1.12 ± 0.27 | −0.01 ± 0.04 |
| Left hand | 71.9% | +0.26 ± 0.37 | +0.16 ± 0.53 | −0.10 ± 0.07 |
| Right hand | 61.0% | −0.47 ± 0.39 | +0.23 ± 0.53 | −0.11 ± 0.08 |

x and y are already on a sensible scale, in units of shoulder widths. The one outlier is **pose z**: MediaPipe measures it from the hip midpoint, and the hips are out of frame. It is an open question, separate from this decision. The model also re-normalises with a LayerNorm at every seam.

### The four problems §7 caused

**1. The trust channel was scrambled.** Actual values after §7:

| Block | Detected (1.0) became | Not detected (0.0) became |
|---|---|---|
| Face | **+0.026** | **−38.32** |
| Left hand | +0.625 | −1.601 |
| Right hand | +0.800 | −1.251 |
| Pose (continuous visibility) | range [0.01, 1.00] became [−27.9, +0.91] | |

A detected face read as about 0, i.e. "absent", and "detected" meant a different number for each hand.

**2. "Missing = 0" was lost for coordinates.** Undetected landmarks, stored as exactly 0, became non-zero: left hand −1.09 to +1.29, right hand −0.85 to +1.03, face up to +17.9. These placeholder zeros (28% of left-hand and 39% of right-hand node-frames) were also included when μ and σ were computed, biasing the hand statistics.

**3. The `σ == 0` guard missed near-zero σ.** MediaPipe gives hand z relative to the wrist, so the wrist's own z is about 0 in every frame: σ = 5.7e-7, with raw values under 2.3e-6. §7 scaled that floating-point noise up to unit variance (range about ±4.5).

**4. Joints stopped being comparable to each other.** Per-landmark statistics re-centre every joint on its own mean. §5 pins the shoulders at about ±0.5 (σ = 0.0035); after §7 they became noise spread over ±7.1. More generally, "the hand is near the face" became "the hand is this far from its own average". The graph layers and the `hand_to_face` / `wrist_to_shoulder` shortcut edges exist to compare joints in one shared coordinate frame, and §7 removed that frame.

### Checks done before retiring it

- Padding is exactly 0 in all four channels with or without §7.
- `STModel` ignores padding: filling padded frames with noise ×40 changes the logits by exactly 0.0 in all four configurations.
- So retiring §7 changes the values in real frames only. It doesn't change any padding behaviour.

### The data `data.py` must read

`{split}.npz` from §6: `X [clips, MAX_LEN, 300]`, `y`, `lengths`. On a 16-clip batch of the §6 output, the model receives, over real frames:

| Channel | Mean | Std | Min | Max |
|---|---|---|---|---|
| x | −0.007 | 0.422 | −1.617 | +1.489 |
| y | −0.108 | 0.860 | −1.998 | +2.965 |
| z | −0.431 | 1.041 | −6.386 | +0.629 |
| trust | +0.793 | 0.395 | 0.000 | 1.000 |

Padded frames are exactly 0 in all four channels. Trust is in [0, 1], with face and hand trust exactly in {0, 1}, and missing hand landmarks are exactly 0.

---

## Decision: signer-group cross-validation (decided 2026-12-20)

**Protocol.** The 26 signers are split into 5 disjoint groups. Fold *i* tests on group *i*, validates on group *(i + 1) mod 5*, and trains on the other three. Every signer is tested exactly once, and neither test nor validation signers are seen in training, so early stopping and checkpoint selection happen under the same unseen-signer condition the test measures. This replaces the random clip-level split (`"signer_independent": false` in `split_config.json`), which put every signer in train, val and test and so measured signer-dependent accuracy; that split remains available as `--fold fixed`, for pilots only.

**Why groups, not leave-one-signer-out.** Signers contributed very different amounts: most about 10 clips per sign, but P_30 and P_31 about one (10 and 9 clips), P_02 four per sign (40), P_23 one for six of the signs (46). Testing on one of them alone would give an accuracy from 9 or 10 clips.

**The groups** (`dataset_stats/folds.json`, built by `folds.assign_groups`, deterministic: greedy placement then pairwise swaps that minimise the squared deviation of per-sign clip counts between groups):

| group | signers | clips | per sign |
|---|---|---|---|
| 0 | P_01 P_10 P_11 P_13 P_24 | 470 | 40–50 |
| 1 | P_02 P_08 P_18 P_33 P_34 | 441 | 44–45 |
| 2 | P_03 P_06 P_09 P_19 P_28 | 480 | 40–50 |
| 3 | P_04 P_22 P_29 P_30 P_31 P_32 | 436 | 42–49 |
| 4 | P_07 P_14 P_17 P_23 P_27 | 436 | 40–50 |

Per fold: about 1,340–1,390 training clips (15–16 signers), 436–480 validation, 436–480 test. Every fold uses all 2,263 clips.

**How it is wired.**
- `SkeletonDataset(dataset_dir, split, fold, folds_file)`: for a numbered fold it pools `train.npz`, `val.npz` and `test.npz` and keeps the signers `folds.json` gives that role. Pooling is safe because nothing stored was fitted on a split (§5 normalises per frame; §7 is retired). It refuses a signer that is in no group.
- `Config.fold` / `main.py --fold`; `Config.folds_file` / `--folds-file` (default `dataset_stats/folds.json`, in git, so it reaches the GPU computer).
- The run config logs `train_signers`, `val_signers` and `folds_sha256`; wandb names fold runs `f{fold}-{spatial}-{temporal}-s{seed}` with a `fold-{fold}` tag, in the same group as the other folds and seeds of that configuration.
- `main.py` evaluates the best checkpoint on the fold's test signers after training (`--no-test` skips it).
- `folds.json` is written once by `scripts/dataset_stats.py` and never silently rebuilt: if the signers in the data change, the script stops and asks for `--rebuild-folds`, after which every fold must be retrained.
- Tests: `tests/test_folds.py`.

**Cost.** 4 arms × 5 folds × S seeds = 20·S runs.

## Dataset distribution: `dataset_stats/`

`scripts/dataset_stats.py` (run on the extraction computer: `.venv/Scripts/python scripts/dataset_stats.py`) saves the distribution of the final dataset as CSV tables for graphing, plus charts:

- `clips.csv`, one row per clip: signer, sign, frames, duration, fps, resolution, codec, rotation, file size, signer group.
- `signer_by_sign.csv`, `signs.csv`, `signers.csv`, `groups.csv`, `folds.csv`: the summaries.
- `folds.json`: the folds training reads.
- `figures/`: clips per signer (coloured by group), signer × sign heatmap, clips per sign, clip length (frames and seconds), length by sign, group × sign balance, frame rate and resolution.

Video properties come from `analysis_cache/video_probe.csv` (from `dataset_analysis.ipynb`). P_31's nine videos were replaced on 2026-12-13 after that probe ran (now `Video Project 28/32.mp4`, H.264 1920x1080 at 30 fps, all distinct files), so the script reads those from `videos_dataset/` directly.

## Inference cost: `benchmark.py` (built 2026-12-21)

Cost depends on the architecture only, not on trained weights, fold or seed, so it is measured once per arm by a separate script rather than inside the training runs. Protocol adapted from the user's earlier comparative study (one subprocess per model, warm-up, median of repeat medians, strict FP32, batch 1), with three changes for this project:

- **Clip length is a variable.** Deployment classifies a whole sign once it ends (no arm can answer earlier: BiLSTM backward pass, full attention, pooling over all frames), so latency = one batch-1 forward pass over the full clip, and it depends on T. Every metric is measured on a grid of T = 24, 40, 60, 79, 100, 125, 143, 175, 200, 235, 271 (shortest clip to longest), with random input and every frame real; nothing is clipped or padded. The cost table reports T = 79 (median) and 143 (95th percentile), plus 271 (longest), and the **expected** latency and FLOPs over the dataset's 2,263 clip lengths (curve interpolated, averaged; left empty if the grid does not cover every clip).
- **CPU as well as GPU.** The target is phones; a desktop GPU at batch 1 mostly measures kernel-launch overhead. CPU runs use a fixed thread count (1 and 4) and fewer passes (5 warm-up, 30 timed, 5 repeats; GPU 20/100/5). No real phone measurement: a limitation to state in the thesis.
- **FLOPs with the built-in `FlopCounterMode`**, not fvcore. Convention FLOPs = 2 × MACs (fvcore numbers are half). The counter counts **zero** for the LSTM kernel (`mkldnn_rnn_layer`), the fused Transformer fast path and CPU attention; formulas are registered for the LSTM and attention kernels, counting runs with the fast path off, and it fails if any other matrix-product kernel goes uncounted. `tests/test_benchmark.py` checks the temporal FLOPs against hand formulas at three lengths.

Settings, as deployed: deterministic algorithms off, `cudnn.benchmark` off, strict FP32 (`fp32_precision = "ieee"` for matmuls, cuDNN convolutions and cuDNN RNNs), PyTorch's fused fast paths allowed. Every row records the settings, warm-up/passes/repeats, device name, torch/CUDA/cuDNN versions and git commit. Re-running an arm replaces only that arm's rows.

**Decision (2026-12-21): full FP32 everywhere.** In torch 2.14, `torch.backends.cudnn.conv.fp32_precision` and `torch.backends.cudnn.rnn.fp32_precision` default to `"tf32"` while matmuls default to full FP32, so on the RTX GPU the Transformer arm's `Conv1d` and the BiLSTM would have trained at lower precision than the GCN/GAT products. `runtime.use_strict_fp32()` sets all three to `"ieee"`; training, evaluation and the benchmark all call it, and each run logs the settings (`fp32_matmul`, `fp32_cudnn_conv`, `fp32_cudnn_rnn`). Cost: somewhat slower GPU training.

## Decision: spatial dropout 0.2

**Decided 2026-12-10 by the user,** matching the one sign-language-recognition precedent.

- **Where it is set:** `config.py` → `spatial_dropout = 0.2`. It is passed to whichever spatial cell an arm uses. GCN and GAT have **no default rate**; constructing either without one raises an error, so neither can silently use a rate of its own.
- **Where it applies:**
  - to the input of every spatial layer, all four channels, the trust channel included, with no channel excluded;
  - in GAT, also to the normalised attention coefficients, with the same p, as in Veličković et al.
- **Why it is shared:** dropout is a tuned hyperparameter, not an architectural property. Letting it differ between GCN and GAT would confound regularisation strength with the aggregation rule being compared.
- **What stays asymmetric:** GAT has attention dropout at all; GCN has no coefficients to drop.
- **Temporal cells are separate:** `temporal_dropout` = 0.1, the base-model rate of Vaswani et al. (2017) and PyTorch's default for `nn.TransformerEncoderLayer`. **Verify the paper's value (§5.4, P_drop = 0.1, quoted from memory here) before it reaches the thesis's setup section.** A one-layer BiLSTM applies no dropout at all, because `nn.LSTM` drops only between layers.
- **Tests:**
  - `test_spatial_cells_read_dropout_from_config` sets unusual rates (0.37 spatial, 0.11 temporal) and checks every dropout module, GAT's attention dropout included, in all four configurations;
  - `test_spatial_cells_have_no_default_dropout`;
  - spatial dropout is part of the cross-configuration fingerprint.

## The full dataset: `videos_dataset` (analysed 2026-12-13)

`C:\Users\isabe\signapp\videos_dataset` holds 2,263 clips from 26 signers and 10 glosses. `dataset_analysis.ipynb` (in the repo, re-run after any dataset change) has the numbers, and a dated findings cell for the thesis. In short:
- **Coverage:** every gloss has 24–26 signers, so leave-one-signer-out is safe at the class level.
- **Clips per signer:** 9–115, median 100.
- **Class balance:** max/min ratio 1.17.
- **Signer numbers:** they run P_01–P_34; the 8 absent numbers are participants who never recorded.

Decisions recorded there:
- **Rotation is applied when extracting frames.** 445 clips carry 180° rotation metadata that OpenCV ignores by default, and MediaPipe silently returns inverted skeletons for upside-down frames. §1 of `data_pipeline.ipynb` now sets `CAP_PROP_ORIENTATION_AUTO` and raises if the backend cannot apply it. Verified on real clips: rotated clips are extracted upright (43 of 43 frames, against 0 of 43 before), and unrotated ones are unchanged. Guarded by `tests/test_pipeline_notebook.py`.
- **Recording-device variety is kept on purpose** (decided 2026-12-13). Resolutions run from 480×360 to 4K, and aspect ratios from 4:3 to 21:9. §5's normalisation leaves y scaled by W/H, and this was measured on padded P_09 frames: the same face is 0.81 / 1.08 / 1.42 shoulder widths tall at 4:3 / 16:9 / 21:9. Since the deployed model must work on many phones, it should be indifferent to camera shape, so the variation stays in the training data.
- **Frame rate varies on purpose** (15–60 fps). Signing speed varies anyway.

## Known limitations (for the thesis)

- **Resolved: signers.** The full extraction (2026-12-17) has 26 signers and 2,263 clips; the earlier single-signer figure was an artefact of only `P_09` being extracted.
- **Resolved: evaluation split size.** Each fold now tests on 436–480 clips (about 0.2 accuracy points per clip), and every clip is tested once across the 5 folds.
- **Spatial dropout touches the trust channel.** At p = 0.2, during training about a fifth of trust values are zeroed, which the model may read as "landmark absent". The remaining values are scaled by 1/(1 − p) = 1.25, so during training trust also leaves [0, 1] (a detected face or hand reads 1.25). Coordinates zeroed by dropout look like the zero-means-missing convention too. This interaction is known and accepted.
- **Capacity differs between temporal arms.** At the same width, the Transformer arm has about 3× the BiLSTM arm's temporal parameters (149k vs 50k).
- **Regularisation differs between temporal arms.** The Transformer cell has dropout inside; a one-layer BiLSTM has none.
- **Activations differ between spatial arms.** GCN uses ReLU, GAT uses ELU, each following its paper.

## 3. Next steps, in order

1. **Run the full extraction:** run the notebook **from §1**. `DIR_VIDEOS` already points at `videos_dataset`, and §1 applies rotation.
   - **Estimate:** about 5–6 h. MediaPipe measured 17 / 14 / 13 frames/s on this machine for 480p / 1080p / 4K frames, so about 3.5 h for 189,738 frames, plus about 1.5–2 h for §1.
   - **Resumable:** §1 and §2b write a completion marker per clip (`_frames_done.json`, `_keypoints_done.json`) after the clip's last file. If interrupted, simply re-run: finished clips are skipped, and interrupted or stale ones are cleared and redone. P_09's existing frames and old 237-value keypoints have no markers, so they are redone too. §7 is retired, so the run is 1 → 2a → 2b → 3 → 4 → 5 → 6 → 8 → 9. Check that `split_dataset/*.npz` has `X.shape[-1] == 300`, that trust values are in [0, 1] for real frames, and that `split_config.json` has the right `feature_dim`.
2. ~~Write `data.py`~~ **Done 2026-12-10** (see *Data loading* above). `tests/test_data.py` covers:
   - the exact mask;
   - padding that is zero in all four channels;
   - the round trip: Dataset → collate → trim gives back the original frames;
   - batch invariance through `STModel`;
   - **which file the Dataset opens** (`{split}.npz`, with decoy `*_standardized.npz` files present);
   - a smaller last batch;
   - full forward passes;
   - the guards.
3. ~~Extend `Config`, `main.py`, `train.py`, `evaluate.py`~~ **Done 2026-12-10** (see *Training and evaluation* above).
4. **Sanity checks before any real runs.** Overfit one batch to about 100% accuracy for each of the four configurations. Confirm the loss starts near ln(10) ≈ 2.30.
5. **Experiments:**
   - main grid: {GCN, GAT} × {Transformer, BiLSTM}, several seeds each;
   - edge-set ablation via `build_edges` flags;
   - depth-arrangement ablation, e.g. N=3 with L_t=1 vs. N=1 with L_t=3;
   - trust-channel ablation: C_in=3 by dropping channel 3 in the Dataset.

   Also record cost: parameter count, FLOPs or multiply-accumulates, inference latency.
6. **Statistical caution.** Use several seeds and report mean ± std over folds and seeds. Paired tests run from the per-clip predictions pooled over the 5 folds' test sets (every clip is tested once per configuration and seed): McNemar between configurations on the same clips, Wilcoxon over per-signer accuracies.
7. Housekeeping: update the README.

Commit style used so far: `feat: …` subject lines, one feature per commit, tests in the same commit.
