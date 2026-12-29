# signapp — status report and handoff

**Current status (2026-12-28, branch `test/audit-gaps`, not merged into `main`).** Everything needed for the thesis experiments is built and tested (367 tests pass):
- the full dataset is extracted (2,263 clips, 26 signers);
- the evaluation protocol is decided and implemented (signer-group cross-validation, 5 folds);
- training and evaluation write per-clip predictions;
- a separate benchmark measures inference cost;
- the depth is tuned per arm on validation data under a rule fixed in advance;
- both ablations, the edge set and the trust channel, are wired;
- **the pilot ran all four arms on the GPU** (2026-12-26, see *Pilot run*): CUDA and deterministic mode work, 3.6–5.2 s per epoch, peak memory up to 10.7 GB (gat-transformer);
- **training now uses a fixed budget without early stopping** (decided 2026-12-26, see *Decision: fixed training budget*), **100 epochs** (set 2026-12-28 from the budget pilot);
- **memory caps the depth candidates** (2026-12-28): N4-Ls2-Lt2 needs 42.4 GB on gat-transformer, more than the RTX 5090's 32.6 GB, so candidates are limited to N × `L_spatial` ≤ 4 (see *Pilot run*, step 3b).

**Still to decide:** the depth candidates (within the memory cap) and the number of seeds. **Still to do on the GPU computer:** turn off the driver's system-memory fallback (*Setup on the GPU computer*, step 2b) and confirm it with the step 3b command. **No thesis run has happened yet**: training is meant for the Windows GPU computer (RTX 50-series), following *Setup on the GPU computer* (just before *Pilot run*). This machine's CPU needs about 42 minutes per epoch.

History: written against `89d26f2` (2026-10-17); updated 2026-12-09 (test audit, §7 retired), 2026-12-10 (`data.py`, training, evaluation), 2026-12-13 (dataset analysis), 2026-12-17 (full extraction), 2026-12-20 (cross-validation, dataset statistics), 2026-12-21 (`--device`, benchmark, full FP32, edge-set ablation, depth tuning, trust-channel ablation), 2026-12-26 (GPU setup section, first pilot, fixed budget), 2026-12-28 (memory check, epoch budget set to 100, sysmem fallback).

## Project in one paragraph

Isolated sign language recognition (ISLR) for Panamanian Sign Language (LSP), for a thesis. Input is MediaPipe Holistic keypoints. The thesis compares **2 spatial modules (GCN, GAT) × 2 temporal modules (Transformer, BiLSTM)** inside one interleaved model, `(Spatial → Temporal) × N → pooling → linear head`, and also looks at computational cost.
- **Depth** (`n_blocks`, `L_spatial`, `L_temporal`) is **tuned** per arm on validation data before the main grid; it is not an ablation (see *Depth tuning*).
- **Ablations**, analysis only, run at the chosen depths and both wired:
  - the edge set: bone edges only vs. bone plus semantic shortcuts (`--edges`);
  - the trust channel: on vs. off (`--no-trust`).

**Design rule that runs through the whole codebase:** the four configurations must differ *only* in the module being compared. Shared behaviour (seams, masking, residual, LayerNorm, adjacency) lives in one place so the arms can't drift apart. Keep to this rule; the docstrings explain each case.

### Data

| Item | Value |
|---|---|
| Signers | 26 (P_01–P_34; the 8 missing numbers are participants who never recorded) |
| Clips | 2,263 in 10 classes (208–244 per class); 9–115 per signer, median 100 |
| Clip length | 24–271 frames, median 79 (2.6 s), 95th percentile 143 |
| Feature layout | 75 nodes × 4 channels (x, y, z, trust) = 300 values per frame |
| Evaluation protocol | signer-group cross-validation, 5 folds (see *Decision: signer-group cross-validation*) |
| Pipeline split | the notebook's §3 also writes a random clip-level split (70/15/15, stratified by label, seed 42; train 1,584 / val 340 / test 339). It is signer-dependent and only used as `--fold fixed` for pilots |
| Classes | a_veces, buenos_dias, como_se_dice, cual_es_tu_nombre, cuidado, de_nada, encantado_de_conocerte, poco_a_poco, por_favor, repetir |

Data lives **outside the repo**, under `C:\Users\isabe\signapp\`: `videos_dataset` (the raw videos), `frames`, `keypoints`, `sequences`, `sequences_normalized`, `split_dataset` (what training reads: `train.npz`, `val.npz`, `test.npz`, `split_config.json`, plus `splits.csv`), `analysis_cache` (the video probe from `dataset_analysis.ipynb`) and the old `P_09` folder. The paths are hard-coded in notebook cell 0. A `wlasl/` folder also sits there, but no code uses it; ask the user before using it. The leftover §7 files (`*_standardized.npz`, `feature_stats.npz`) were deleted on 2026-12-19.

---

## 1. What is implemented

### Data pipeline: `data_pipeline.ipynb`

| § | What it does | Output |
|---|---|---|
| 0 | Path constants | |
| 1 | Video → JPEG frames (scaled to 0.75, quality 80). Applies rotation metadata (`CAP_PROP_ORIENTATION_AUTO`). Writes through `cv2.imencode` + Python file I/O, because `cv2.imwrite` fails silently on non-ASCII paths on Windows (it lost `P_32/buenos_dias/Buenos días.mov` once). Writes `_frames_done.json` per clip; skips a clip only if the marker matches the video and the frames are on disk | `frames/` |
| 2a | Landmark definitions and `extract_keypoints`: pose landmarks 11–22 (12), 21 hand-picked face-mesh points, 2 × 21 hand landmarks. **Each landmark has 4 channels: x, y, z, trust.** Trust is the per-landmark visibility for pose; for face and hands it is a 1/0 flag for whether the block was detected. `FEATURE_DIM` = 75 × 4 = **300** | |
| 2b | MediaPipe Holistic (`static_image_mode=True`) on every frame. Reads with `np.fromfile` + `cv2.imdecode` (non-ASCII-safe). Writes `_keypoints_done.json` per clip; skips a clip only if the marker matches and every `.npy` is there | `keypoints/**/*.npy`, one file per frame |
| 3 | Stratified clip-level split | `split_dataset/splits.csv`, `split_config.json` |
| 4 | Stacks each clip's frame files into one `(T, FEATURE_DIM)` array per clip | `sequences/` |
| 5 | Centres on the mid-shoulder point and divides by shoulder width. Applies to channels 0–2 only; trust is left untouched and undetected landmarks stay at 0 | `sequences_normalized/` |
| 6 | Zero-pads every clip to `MAX_LEN` (derived from the data) and stores the true lengths and the clip ids | `{split}.npz` with `X`, `y`, `lengths`, `clips` |
| ~~7~~ | **Retired.** The per-feature z-score now sits inert in *Appendix A* at the end of the notebook, behind `RUN_RETIRED_STANDARDIZATION = False`. It is not a pipeline step. | none |
| 8 | `to_nodes`: flat vector → `(…, 75, 4)`, imported from `layout.py` (shared with `data.py`); asserts §2a's layout equals `layout.py`'s. Reads `{split}.npz` from §6 | |
| 9 | Report on the graph the model uses, imported from `models/graph.py`: edges per group, then degree, connectivity and fingertip-to-fingertip hops for bone-only (82 edges) and the default (118 edges). Saves nothing; the model builds its adjacency at runtime from `models/graph.py`. Until 2026-12-09 this cell kept its own bone-only copy of the graph; it was never loaded by the model | |

**Run order:** 0 → 1 → 2a → 2b → 3 → 4 → 5 → 6 → 8 → 9 (7 is a deliberate gap). §1 and §2b are resumable and skip finished clips. §4 has no skip check and rewrites all sequences (about 75 minutes for 2,263 clips). Last full run: 2026-12-17, verified afterwards: 2,263 unique clips, `feature_dim` 300, `max_len` 271, trust in [0, 1], padding exactly 0, and `SkeletonDataset` loads every split. Tests in `tests/test_pipeline_notebook.py` run §1 and §2b on fake videos (rotation, resume, half-finished clips, non-ASCII names).

### Data loading: `layout.py`, `data.py`

- **`layout.py`**: the single definition of the flat-vector layout. It holds `N_CHANNELS` = 4, `FEATURE_DIM` = 300, the four block column slices, and `to_nodes` (one reshape of the last axis). Node counts come from `models/graph.py`. The notebook's §8 imports `to_nodes` from here.
- **`data.py`**:
  - `SkeletonDataset(dataset_dir, split, fold="fixed", folds_file=None)`. With `fold="fixed"` it reads `{split}.npz`; with a numbered fold it pools all three files and keeps the signers `folds.json` assigns to that role (see *Decision: signer-group cross-validation*). It always reads `split_config.json`.
  - `ds[i]` returns `(clip, label)`: `clip` is a float32 tensor `[T_i, 75, C]`, already trimmed to its real length; `label` is an int. C comes from `feature_dim`.
  - It also exposes `clips`, `signers` (first component of the clip path, e.g. `P_09`), `lengths`, `labels`, `label_names` and `path`.
  - Clip ids come from the `clips` array that §6 stores in each `{split}.npz`, row for row; signer ids are the first component of each path. The Dataset checks every path's label folder against `y`, and rejects an `.npz` without `clips` with "re-run section 6".
  - It also raises on: a clip of length 0, a `feature_dim` that isn't a multiple of 75, an `X` width that disagrees with `feature_dim`, labels out of range, and an unknown split name.
- **`collate_fn(batch)`** returns `x [N, T, V, C]`, zero-padded to the longest clip **in that batch**; `mask [N, T]` bool, built from the lengths and never inferred from values; and `label [N]` long. It raises on an empty clip or mismatched shapes. Nothing here takes `batch_size`.
- **Checked on real data** (2026-12-10, then on the full dataset 2026-12-17 and for every fold 2026-12-20): first a 30-clip subset rebuilt in the 300-value layout, run through the notebook's §3–§9, then Dataset → DataLoader (batch size 8) → `STModel`. Batches padded to their own longest clip (172, 115, 112), every padded value was 0, trust stayed in [0, 1], and all four configurations ran forward with finite output.
- **Not implemented, possible later optimisation: length-bucketed batching.** On the real training lengths, global padding to `MAX_LEN` wastes 39.0% of positions. Per-batch padding in random order still wastes 25.3% (batch size 8), 28.5% (16) or 31.1% (32). Bucketing would cut that further, but it interacts with shuffling.

### Training and evaluation: `config.py`, `runtime.py`, `train.py`, `evaluate.py`, `main.py`

- **`config.py`** holds the settled values:
  - Adam, lr 1e-3, weight decay 0;
  - CosineAnnealingLR with `T_max = epochs` = 100 and `eta_min` 0;
  - a fixed budget of `epochs` (100 until the fixed-budget pilot sets it), **no early stopping** (`early_stopping_patience` None; see *Decision: fixed training budget*);
  - batch size 32, cross-entropy;
  - `spatial_dropout` 0.2 for both spatial cells (decided), `temporal_dropout` 0.1: Vaswani et al. (2017)'s base-model rate and PyTorch's default for `nn.TransformerEncoderLayer` (verify the paper's value, §5.4, before it reaches the thesis).

  It also holds the arms (`spatial`, `temporal`), the depth (`n_blocks`, `L_spatial`, `L_temporal`), the ablation switches (`edges_*`, `trust_channel`), `fold`, `tuning`, `seed`, `deterministic`, paths and the wandb settings. **Every training hyperparameter is shared by the four configurations**; tests check that. The depth is the one deliberate exception: after tuning each arm runs at its own (see *Depth tuning*).
- **`runtime.py`** holds what both entry points need:
  - `seed_everything` seeds Python, NumPy, torch and CUDA, and calls `torch.use_deterministic_algorithms`;
  - `build_model` builds the model from the config, including its edge set (118 edges with every group on);
  - `parameter_counts` gives spatial / temporal / seam / head / total;
  - `git_info` gives the commit and whether the tree had uncommitted changes;
  - `save_checkpoint` and `load_checkpoint` save and load; checkpoints load with `weights_only=True`.
- **`train.py`**:
  - `train(config, logger=None)` runs one configuration.
  - Each epoch it trains, then validates with `evaluate.evaluate`, so validation and test numbers come from the same code.
  - **Checkpoint:** the best validation accuracy, not the last epoch. Ties go to the lower validation loss, then to the earlier epoch.
  - **Early stopping:** off by default, so every run trains all `epochs`. An integer `early_stopping_patience` turns it back on (stop after that many epochs without a strictly new validation-loss minimum).
  - It writes `best.pt`, `history.json` and `summary.json` to `runs/{experiment}/{fold}/{spatial}-{temporal}-{depth}-s{seed}/` (`runtime.run_dir`; depth as `N2-Ls1-Lt1`). Configuration, depth, seed and fold are in the path, so those runs cannot overwrite each other. Edge set and trust are not in the path, which is why each ablation needs its own `--experiment` (`main.py` enforces it).
  - `best.pt` contains the weights, config, epoch, validation metrics, class names, git commit and the training-time computational metrics.
- **`evaluate.py`**:
  - `evaluate(model, loader, device)` returns `(loss, top1, top5)`. Accuracies are exact ratios of integer counts; until 2026-12-10 they were float32 means, which reported 2/3 as 0.6666666865 and disagreed with the predictions file.
  - `evaluate_checkpoint(path, split)` **always** writes `predictions_{split}.csv`, the primary output, next to the checkpoint. It has no option to skip it and no dependency on wandb.
    - **Rows:** one per clip, exactly once; padded frames produce no rows.
    - **Columns:** the run identity (experiment, spatial, temporal, depth, seed, fold, split, checkpoint_epoch, git_commit), `clip_id`, `signer`, `true_label` / `pred_label` (class index) with `true_label_name` / `pred_label_name`, `correct`, and one `logit:<class>` column per class. Logits are written with 9 significant digits, which round-trips float32 exactly, so top-5, calibration and ranking need no checkpoint reload.
    - **Sidecar `predictions_{split}.json`:** the format tag (`signapp-predictions/2`; /2 added the `depth` column), what each column means, the class order, the run identity, the checkpoint, the dataset file, the full training config, headline metrics and package versions. The CSV can be read without the training code.
    - **Exactly once is enforced:** duplicate clip ids are rejected before writing, the file is read back and checked after writing, and `SkeletonDataset` rejects duplicate ids when it loads.
    - **Format choice:** one CSV plus sidecar per (experiment, fold, configuration, seed, split), in the run directory. CSV opens in anything and needs no new dependency, and each row repeats its identity, so files simply concatenate. Logits stay in the same file rather than a separate one: a second file would have to be re-aligned row by row, which is the failure the exactly-once checks exist to prevent, and 10 logit columns keep the file readable.
    - **Loading everything:** `evaluate.load_predictions(root)` gathers every `predictions_*.csv` under a root into one pandas table, with no list of what was run. It checks each sidecar's format and rejects any clip that appears twice for the same (experiment, fold, spatial, temporal, depth, seed, split).
  - It also writes `eval_{split}.json` (per-signer accuracy and computational metrics) and `confusion_{split}.csv` / `.npy` (rows = true class).
  - `fold` comes from `Config.fold`: `"0"`–`"4"` for the signer-group folds, or `"fixed"` for the pipeline's random split (see *Decision: signer-group cross-validation*).
  - Computational metrics: parameters by component, inference latency per clip at batch size 1, and peak GPU memory (None on CPU); the mean epoch time is carried over from training.
  - Command line: `python evaluate.py <best.pt> --split test`. It refuses `--split test` for a depth-tuning checkpoint, and it rebuilds the data the way the checkpoint was trained (fold, trust channel).
- **`main.py`**: `python main.py --spatial gat --temporal bilstm --seed 1 --fold 0`. Options: `--fold` (0–4 or `fixed`, default `fixed`), `--folds-file`, `--device` (`auto`, `cpu`, `cuda`, `cuda:N`; an unknown or missing GPU fails at start-up), `--dataset-dir`, `--output-dir`, `--experiment`, `--edges` (edge-set ablation, see below), `--depth` and `--tuning` (see *Depth tuning*), `--no-trust` (trust-channel ablation, see below), `--wandb-mode`, `--no-test`. After training it evaluates the best checkpoint on the fold's test split (never for `--tuning` runs).
- **wandb:**
  - logged config: all `Config` fields, `t_max`, `edge_set`, `n_edges`, `depth`, the cell class names, the git commit and dirty flag, parameter counts, the device and the torch version, the train and validation signers, the folds file's SHA-256, and the precision settings;
  - per epoch: `train/loss`, `train/acc`, `val/loss`, `val/acc`, `val/top5`, `lr` and epoch times;
  - summary: best val acc and loss, best epoch, epochs run, whether it stopped early, mean epoch time, peak GPU memory and parameter counts.

  **Grouping:**
  - group: `"{experiment}/{spatial}-{temporal}"`, so the seeds of one configuration aggregate and the four groups sit side by side;
  - job_type: the experiment;
  - tags: experiment, spatial, temporal, `fold-{fold}`, `edges-{set}`, `depth-{label}`, `trust-on` / `trust-off`, plus `tuning` for tuning runs;
  - run name: `{spatial}-{temporal}-{depth}-s{seed}`, prefixed `f{fold}-` for a numbered fold.
- **Precision:** `runtime.use_strict_fp32()` (training, evaluation and the benchmark) sets full IEEE FP32 for matmuls, cuDNN convolutions and cuDNN RNNs; see *Decision: full FP32 everywhere*.
- **Determinism:** with `torch.use_deterministic_algorithms(True)`, all four configurations run forward and backward on CPU without any op refusing, and two runs with the same seed give bit-identical histories and weights. **CUDA is untested**: this machine has a CPU-only torch build. `seed_everything` sets `CUBLAS_WORKSPACE_CONFIG`, which CUDA requires for deterministic mode.
- **Checked on real data** (2026-12-10): all four configurations trained for 3 epochs and were evaluated on test, using the 30-clip real subset in the 300-value layout. Mean epoch time on CPU was 17–28 s for 21 training clips. Parameter counts at the default depth (N2-Ls1-Lt1; tuning may change them per arm):

  | Configuration | Spatial | Temporal | Seam | Head | Total |
  |---|---|---|---|---|---|
  | GCN + Transformer | 4,480 | 149,376 | 576 | 650 | 155,082 |
  | GCN + BiLSTM | 4,480 | 50,176 | 576 | 650 | 55,882 |
  | GAT + Transformer | 18,432 | 149,376 | 576 | 650 | 169,034 |
  | GAT + BiLSTM | 18,432 | 50,176 | 576 | 650 | 69,834 |

  The Transformer arm has about 3× the BiLSTM arm's temporal parameters at the same width. That is a capacity difference between arms, not a hyperparameter, but the comparison has to acknowledge it.
- **Checked on the full dataset** (2026-12-20): one epoch of GCN + Transformer on fold 0, on this machine's CPU. Training loss 2.299 (ln 10 = 2.303, as expected at the start), validation accuracy 16.6%, test accuracy 12.3% (chance 10%), test set exactly group 0's five signers. The epoch took 42 minutes, so real training needs the GPU computer.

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

- **Splitting the dependencies is still possible:** if training ever moves to a machine where mediapipe is unwanted, split them into two conflicting uv groups (extraction and training). Not needed now: mediapipe 0.10.21 installs on Windows and Linux.

### Models: `models/`

- **`graph.py`**: the 75-node skeleton. Nodes 0–11 are pose, 12–32 face, 33–53 left hand, 54–74 right hand.
  - `edge_groups()` returns the edge groups: `bone` (82 edges: anatomical edges plus chin↔shoulders and hand wrist↔pose wrist) and four semantic shortcut groups (`intra_hand_fingertips` 20, `inter_hand` 6, `hand_to_face` 8, `wrist_to_shoulder` 2), all anchored on the **pose** wrist. All four are on by default (118 edges). Why each exists, and the measurements behind it: *The graph's shortcut edges*, below, and the comments in `graph.py`.
  - Learnable edge importance exists in the spatial cells but is off (`build_model` does not enable it).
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
- **Architecture settings** (in the top-level `config.py`): depth `n_blocks` 2, `L_spatial` 1, `L_temporal` 1 as defaults, replaced per arm by the depth tuning; identical for all arms: `C_in` 4, `V` 75, `hidden` 64, `n_heads` 4, 10 classes. So the model is spatial → temporal → spatial → temporal → pooling → linear head. **Modules never read `Config`**: only the entry points build objects from it.

### Tests: `tests/`, 367 collected

Run with `.venv/Scripts/python -m pytest -q` on this machine (about 1 minute). `uv run pytest -q` also works, but here it would first install the 2 GB CUDA torch from the lockfile; on the GPU computer use `uv run`. Files: `test_shapes`, `test_masking`, `test_pos_encoding`, `test_depth`, `test_bilstm`, `test_spatial`, `test_gat`, `test_trust_channel`, `test_data`, `test_train`, `test_evaluate`, `test_predictions`, `test_pipeline_notebook`, `test_folds`, `test_benchmark`, `test_dataset_stats`, `test_edge_ablation`, `test_tuning`, `test_trust_ablation`. Some execute notebook cells, so the notebook's own code is what gets tested. New tests were mutation-checked: the code was broken on purpose to confirm each test can fail.

---

## 2. What is still a placeholder

Nothing in the code: extraction, data loading, cross-validation, training, evaluation, per-clip predictions, the cost benchmark, depth tuning and both ablations are implemented and tested. What remains is running them (section 3) and two decisions that wait for the pilot: the depth candidates and the number of seeds.

**Ablation wiring** (all done 2026-12-21; depth became tuning):

| Ablation | Exists | Missing |
|---|---|---|
| Depth arrangement | **Done, as tuning** (not an ablation): `main.py --depth`, `--tuning`, `tuning.py`; see *Depth tuning* | nothing |
| Edge set | **Done.** `Config.edges_<group>` (four flags, all on by default), passed by `runtime.build_model` to `build_edges`; `main.py --edges`; see *Edge-set ablation* | nothing |
| Trust channel | **Done.** `Config.trust_channel`, `SkeletonDataset(trust_channel=False)`, `main.py --no-trust`; see *Trust-channel ablation* | nothing |

Every ablation run needs its own `--experiment` name: the run folder does not encode these settings.

### Edge-set ablation (wired 2026-12-21)

- **Command line:** `--edges all` (default, the main grid), `--edges bone` (bone edges only), or the groups to keep, separated by commas: `intra_hand_fingertips`, `inter_hand`, `hand_to_face`, `wrist_to_shoulder` (e.g. `--edges inter_hand,hand_to_face`).
- **Guard:** a non-default `--edges` under the default experiment name (`main-grid`) is refused, so ablation runs cannot overwrite main-grid runs.
- **Recorded:** the four `edges_*` flags (in the config, hence `summary.json`, the checkpoint and the predictions sidecar), plus `edge_set` (`all`, `bone`, or e.g. `bone+inter_hand`) and `n_edges` in the run config, and a wandb tag `edges-<set>`.
- **Checkpoints:** the adjacency is rebuilt from the config fields; checkpoints saved before the fields existed load with every group on, as they were trained.
- **What does not change:** parameter counts (no parameter depends on the edges) and FLOPs (the spatial cells use a dense 75 × 75 adjacency), so `benchmark.py` needs no re-run for it.
- **Suggested design:** bone only, plus each group removed in turn (all minus one), compared with the main grid's all-on runs: 5 new edge sets. Per edge set: 4 arms × 5 folds × S seeds, or fewer arms to save time (state it in the thesis).
  ```powershell
  foreach ($e in "bone", "inter_hand,hand_to_face,wrist_to_shoulder", "intra_hand_fingertips,hand_to_face,wrist_to_shoulder", "intra_hand_fingertips,inter_hand,wrist_to_shoulder", "intra_hand_fingertips,inter_hand,hand_to_face") {
    $name = "ablation-edges-" + ($e -replace ",", "+")
    foreach ($f in 0..4) { uv run python main.py --spatial gat --temporal transformer --seed 0 --fold $f --edges $e --experiment $name }
  }
  ```
- Tests: `tests/test_edge_ablation.py`.

### Trust-channel ablation (wired 2026-12-21)

- **What it does:** `--no-trust` drops channel 3 (trust) from every clip, so the model sees x, y, z only, with `C_in` 3. Everything else stays the same, including padding and the zeros for undetected landmarks. The model can still notice that an undetected landmark is all zeros. It loses the explicit trust values: pose visibility, and the face and hand detection flags.
- **Guards:**
  - `--no-trust` under `main-grid` is refused (it needs its own `--experiment`).
  - `--no-trust` with `--tuning` is refused (tuning chooses the main configuration, which keeps trust).
  - Training refuses `trust_channel=False` with `C_in` 4; `main.py` sets both.
- **Recorded:** `trust_channel` and `C_in` in the config (`summary.json`, checkpoint, predictions sidecar), and a wandb tag `trust-on` / `trust-off`.
- **Evaluation:** `evaluate.py` rebuilds the data the way the checkpoint was trained. Checkpoints saved before the field existed load with trust on.
- **Cost:** removing one input channel removes a few parameters in the first spatial layer (and the matching FLOPs). `benchmark.py` feeds each model its own channel count.
- **Runs:** at the chosen depths, the same folds and seeds as the main grid, compared with the main grid's trust-on runs:
  ```powershell
  foreach ($f in 0..4) { foreach ($s in "gcn","gat") { foreach ($t in "transformer","bilstm") { uv run python main.py --spatial $s --temporal $t --seed 0 --fold $f --no-trust --experiment ablation-no-trust } } }
  ```
- Tests: `tests/test_trust_ablation.py`.

### Depth tuning (decided and wired 2026-12-21)

Nothing in the literature or the budget fixes `n_blocks`, `L_spatial` and `L_temporal` (the settled 2 / 1 / 1 had no backing), so each arm's depth is **chosen on validation data before the main grid**. This is tuning, not an ablation: its result feeds the main configuration, and the main grid's test numbers are the only ones reported.

**Rule, fixed before any tuning run** (decided 2026-12-21):
- **Per arm.** Each of the four configurations gets its own depth, with the same candidates and the same budget. The main comparison is then "each module at its tuned depth", so the arms differ in depth as well as in the module; report the whole tuning table so a reader sees every arm at every depth.
- **Metric:** the best checkpoint's validation accuracy (`summary.json` `best_val_acc`), averaged over seeds within a fold, then mean and sample std over folds.
- **Choice:** the highest mean. Every candidate within one std (over folds) of the best counts as tied, and the one with the **fewest parameters** wins (then the higher mean).
- **Test signers are never used.** `--tuning` runs skip the test evaluation, and `evaluate.py` refuses `--split test` for a tuning checkpoint.
- **Caveat for the thesis:** each fold's validation group serves both checkpoint selection and the depth choice, so validation accuracy is slightly optimistic; test stays untouched.

**Candidates: not decided yet.** **Memory cap (2026-12-28):** every candidate must have N × `L_spatial` ≤ 4, so that it fits on either GPU, the RTX 5090 included (*Pilot run*, step 3b). Cost = candidates × 4 arms × 5 folds × seeds. Example: N ∈ {1, 2, 3} × `L_spatial` ∈ {1, 2}, `L_temporal` 1 = 6 candidates = 120 runs at one seed. Fix the list in this file before starting.

**Commands:**
```powershell
foreach ($d in "N1-Ls1-Lt1","N2-Ls1-Lt1","N3-Ls1-Lt1","N1-Ls2-Lt1","N2-Ls2-Lt1","N3-Ls2-Lt1") { foreach ($f in 0..4) { foreach ($s in "gcn","gat") { foreach ($t in "transformer","bilstm") {
  uv run python main.py --spatial $s --temporal $t --seed 0 --fold $f --depth $d --tuning --experiment tuning-depth } } } }
uv run python tuning.py --experiment tuning-depth
```
`tuning.py` reads every `summary.json` under `runs\tuning-depth\`. It refuses runs trained without `--tuning`, runs whose other settings differ, and candidates run on different folds (`--allow-incomplete` overrides the last). It writes `tuning\depth_tuning.csv` (every arm × depth: mean, std, folds, parameters) and `tuning\chosen_depths.json` (the choice per arm, the best candidate, the tie threshold, the tied candidates). **Commit both**: the main grid and the benchmark read the choice.

**Afterwards:**
- `main.py --depth chosen` (the default) uses the arm's chosen depth.
- Under `--experiment main-grid`, any other depth is refused, and so is a missing `chosen_depths.json`.
- Pilots and other experiments can pass an explicit `--depth N2-Ls1-Lt1`.
- **Recorded:** the depth is part of the run folder name and of the wandb name; it is also stored as `depth` in `summary.json` and the run config, as a `depth-<label>` wandb tag (`tuning` too for tuning runs), and as a column in the prediction files.
- `benchmark.py` measures each arm at its chosen depth (`--depth N…` for one explicit depth).
- Tests: `tests/test_tuning.py`.

Still open, and not to be picked by an agent: horizontal-flip augmentation (needs a left/right landmark swap in `data.py`), WLASL pretraining, focal loss, length-bucketed batching, statistical tests.

### Stale or inconsistent items

1. **The README is out of date.** It says Python 3.11+ while `pyproject.toml` requires ≥3.12, and its project-structure section is stale (no `folds.py`, `benchmark.py`, `tuning.py`, `scripts/dataset_stats.py`). `requirements.txt` may not match `pyproject.toml`.
2. **Consumers should read `feature_dim`** (written by §6), not `keypoint_dim` (both are 300 now; `keypoint_dim` was a stale 291 until the full run).
3. **`analysis_cache/video_probe.csv` predates P_31's replaced videos** (2026-12-13); `scripts/dataset_stats.py` reads those nine videos directly. Re-running `dataset_analysis.ipynb` would refresh the cache.

Resolved since the first report: the 237-value data on disk (re-extracted 2026-12-17), §7 standardisation (retired), the stale `models/graph.py` text, `data.py` reading the real format with clip ids.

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

**Protocol.** The 26 signers are split into 5 disjoint groups. Fold *i* tests on group *i*, validates on group *(i + 1) mod 5*, and trains on the other three. Every signer is tested exactly once, and neither test nor validation signers are seen in training, so checkpoint selection happens under the same unseen-signer condition the test measures. This replaces the random clip-level split (`"signer_independent": false` in `split_config.json`), which put every signer in train, val and test and so measured signer-dependent accuracy; that split remains available as `--fold fixed`, for pilots only.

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
- `visibility_summary.csv`, `visibility_by_signer.csv`, `visibility_by_clip.csv`: detection and visibility rates from the trust channel (see *The graph's shortcut edges*).
- `figures/`: clips per signer (coloured by group), signer × sign heatmap, clips per sign, clip length (frames and seconds), length by sign, group × sign balance, frame rate and resolution.

Video properties come from `analysis_cache/video_probe.csv` (from `dataset_analysis.ipynb`). P_31's nine videos were replaced on 2026-12-13 after that probe ran (now `Video Project 28/32.mp4`, H.264 1920x1080 at 30 fps, all distinct files), so the script reads those from `videos_dataset/` directly.

## The graph's shortcut edges (defined 2026-10-17, re-checked on the full dataset 2026-12-21)

Bones alone leave related joints far apart, and a graph layer passes information one hop per layer. Hop distances, bone-only (82 edges) → with the four shortcut groups (118 edges):

| Joints | Bones | Shortcuts |
|---|---|---|
| Thumb tip – pinky tip, same hand | 8 | 1 |
| Left index tip – right index tip | 15 | 1 |
| Index tip – nose tip | 12 | 6 |
| Pose wrist – shoulder | 2 | 1 |
| Diameter | 17 | 11 |

The settled configuration (`n_blocks` 2, `L_spatial` 1) mixes joints over **2 hops in total** (the temporal cells process each joint separately). So it relates the face to the hand's position (wrist), not to the fingertips.

**Why each group** (kept separate so the edge-set ablation can test them one by one):
- **Phonological** (handshape, location, movement; the code cites Brentari 1998, to be checked before citing): fingertips pairwise within each hand (handshape); each pose wrist to forehead, nose tip, upper lip and chin (location; the kept face points have no cheek).
- **Task structure:** two-handed signs. Wrist to wrist plus matched fingertip pairs.
- **Shortcut:** wrist to shoulder, bypassing the elbow. First motivated as robustness for WLASL clips with the elbow out of shot; **that reason does not hold here** (below), so it is justified as a shortcut only.

**Measured on all 2,263 clips** (189,162 real frames; `scripts/dataset_stats.py` → `dataset_stats/visibility_*.csv`; threshold 0.5 on MediaPipe visibility; left/right are MediaPipe's labels):

| | Left | Right |
|---|---|---|
| Hand detected | 78.6% | 79.2% |
| Pose wrist visible | 89.8% | 89.8% |
| Elbow visible | 95.1% | 95.8% |
| Elbow low while wrist and shoulder visible (what the wrist–shoulder edge routes around) | 0.4% | 0.5% |
| Pose wrist visible when the hand is missing | 52.8% | 52.2% |
| Pose wrist usable while the hand is missing | 11.3% | 10.9% |
| Neither usable | 10.1% | 10.0% |
| Hand detected but pose wrist low | 0.1% | 0.2% |

Pose 99.7%, face 99.3%, both hands 69.8%, neither hand 12.0%.

- **The pose-wrist anchor is well supported:** usable about 11 points more often than the hand, almost never worse, and it fills in for about half the frames where the hand is lost. The P_09 pilot (the numbers the code first quoted) showed only 3–8 points; P_09 is among the signers with the poorest hand visibility.
- **Poor elbow visibility is rare** and concentrated in a few signers (P_23, P_31, P_18, P_09, P_22, P_11) and some 850×480 / 720×480 recordings.
- **Fingertip edges carry nothing while a hand is undetected:** about 21% of frames per hand; the matched fingertip pairs between hands need both hands, missing in 30.2%. A missing hand is not always a failure: in one-handed signs the other hand may be lowered out of frame.
- **The groups were chosen in advance, not learned from data.** The edge-set ablation (`main.py --edges`, see section 2) is what tests them.

## Inference cost: `benchmark.py` (built 2026-12-21)

Cost depends on the architecture only, not on trained weights, fold or seed, so it is measured once per arm by a separate script rather than inside the training runs. Protocol adapted from the user's earlier comparative study (one subprocess per model, warm-up, median of repeat medians, strict FP32, batch 1), with three changes for this project:

- **Clip length is a variable.** Deployment classifies a whole sign once it ends (no arm can answer earlier: BiLSTM backward pass, full attention, pooling over all frames), so latency = one batch-1 forward pass over the full clip, and it depends on T. Every metric is measured on a grid of T = 24, 40, 60, 79, 100, 125, 143, 175, 200, 235, 271 (shortest clip to longest), with random input and every frame real; nothing is clipped or padded. The cost table reports T = 79 (median) and 143 (95th percentile), plus 271 (longest), and the **expected** latency and FLOPs over the dataset's 2,263 clip lengths (curve interpolated, averaged; left empty if the grid does not cover every clip).
- **CPU as well as GPU.** The target is phones; a desktop GPU at batch 1 mostly measures kernel-launch overhead. CPU runs use a fixed thread count (1 and 4) and fewer passes (5 warm-up, 30 timed, 5 repeats; GPU 20/100/5). No real phone measurement: a limitation to state in the thesis.
- **FLOPs with the built-in `FlopCounterMode`**, not fvcore. Convention FLOPs = 2 × MACs (fvcore numbers are half). The counter counts **zero** for the LSTM kernel (`mkldnn_rnn_layer`), the fused Transformer fast path and CPU attention; formulas are registered for the LSTM and attention kernels, counting runs with the fast path off, and it fails if any other matrix-product kernel goes uncounted. `tests/test_benchmark.py` checks the temporal FLOPs against hand formulas at three lengths.

Settings, as deployed: deterministic algorithms off, `cudnn.benchmark` off, strict FP32 (`fp32_precision = "ieee"` for matmuls, cuDNN convolutions and cuDNN RNNs), PyTorch's fused fast paths allowed. Each arm is measured at its tuned depth (`tuning/chosen_depths.json`; `--depth` overrides). Every row records the depth, the settings, warm-up/passes/repeats, device name, torch/CUDA/cuDNN versions and git commit. Re-running an arm replaces only that arm's rows.

### Decision: full FP32 everywhere (2026-12-21)

In torch 2.14, `torch.backends.cudnn.conv.fp32_precision` and `torch.backends.cudnn.rnn.fp32_precision` default to `"tf32"` while matmuls default to full FP32, so on the RTX GPU the Transformer arm's `Conv1d` and the BiLSTM would have trained at lower precision than the GCN/GAT products. `runtime.use_strict_fp32()` sets all three to `"ieee"`; training, evaluation and the benchmark all call it, and each run logs the settings (`fp32_matmul`, `fp32_cudnn_conv`, `fp32_cudnn_rnn`). Cost: somewhat slower GPU training.

## Decision: fixed training budget, no early stopping (2026-12-26)

**What the first pilot showed.** gcn-transformer, fold 0, 100 epochs, early stopping with patience 10: best validation accuracy 87.1% at epoch 20, stopped at epoch 30. The cosine schedule was laid out over 100 epochs, so at the stop the learning rate was still 81% of its starting value: the low-rate phase, where the weights settle, never happened.

**Why that is a problem:**
- The schedule depended on *when* early stopping fired. A run stopping at epoch 25 trained at about 85% of the starting rate; one stopping at 60 got down to about 35%. Arms and depth candidates that converge at different speeds would have trained under different effective schedules, which confounds both the main comparison and the depth tuning.
- Describing it as "cosine annealing over 100 epochs" would be misleading, since no run got near 100.

**Decision:** every run trains a fixed number of epochs (`Config.epochs`), with the cosine schedule laid out over exactly that budget, and early stopping off. The checkpoint is still the epoch with the best validation accuracy, which is what guards against the overfitting the pilot showed (training accuracy 99.5%, validation loss rising after epoch 20). Every arm and every depth candidate now trains under the identical schedule. Cost: every run goes the full length, affordable at about 4 s per epoch.

**Budget: 100 epochs** (`Config.epochs`, set 2026-12-28 from *Pilot run*, step 4). At 50 epochs gat-bilstm peaked at epoch 47, almost at the end; at 100 it peaked at 61 and then went 39 epochs without improving. `main.py --epochs` exists for pilots only; the main grid and tuning refuse it, so all real runs share one budget.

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
- **Arms differ in depth after tuning.** Each arm runs at its own tuned depth, so the main comparison is "each module at its tuned depth", not "the same model with one module swapped". The tuning table (`tuning/depth_tuning.csv`, every arm at every depth) shows how much depth alone moves accuracy and should go in the thesis.
- **Validation is used twice.** Each fold's validation signers serve checkpoint selection and the depth choice, so the reported validation accuracies are slightly optimistic. Test signers are untouched by both.
- **The no-trust ablation does not hide detection completely.** Undetected landmarks are still 0 in x, y, z, so the model can still infer "missing". What it loses is the graded pose visibility and the explicit face and hand detection flags.
- **Regularisation differs between temporal arms.** The Transformer cell has dropout inside; a one-layer BiLSTM has none.
- **Activations differ between spatial arms.** GCN uses ReLU, GAT uses ELU, each following its paper.
- **No on-device latency.** The target is phones, but cost is measured on a desktop GPU, a desktop CPU at fixed thread counts, and as FLOPs. Only a phone run after export to a mobile runtime would give true on-device latency.
- **Time and memory depend on the hardware.** Compare arms only on the same GPU model. The per-run inference latency in `eval_test.json` is measured on each fold's own test clips, whose lengths differ by fold; use `benchmark.py` for the cost comparison. Compare training epochs with `train_time_s`, since `epoch_time_s` includes validation, whose size differs by fold.
- **Deterministic training on CUDA works** (2026-12-26/28): the pilot ran with `deterministic=True`, and the 100-epoch gcn-transformer run reproduced the earlier pilot exactly (best epoch 20, 87.07%). Results are reproducible on the same GPU model, not across GPU models.
- **Shortcut edges are a design choice to be tested,** not derived from data; the wrist–shoulder edge's original robustness reason does not apply to this dataset (see *The graph's shortcut edges*).

## Setup on the GPU computer (Windows, RTX 50-series)

Set up 2026-12-15. All training runs on the GPU computer: the extraction computer is CPU-only and needs about 42 minutes per epoch. After step 9, continue with *Pilot run* below.

### The torch build

- **The torch build:** PyPI only ships CPU-only torch for Windows, so `pyproject.toml` takes torch from PyTorch's CUDA 13.0 index on Windows (`[tool.uv.sources]`, `pytorch-cu130`), locked as **torch 2.14.1+cu130**. RTX 50-series (Blackwell) cards need CUDA ≥ 12.8; cu130 is the build PyTorch publishes for this version, and it needs an **NVIDIA driver ≥ 580**. Linux keeps PyPI's torch 2.14.0, which bundles CUDA.
- **The extraction computer is affected too:** the next `uv sync` / `uv run` there also installs the CUDA build, a 1.9 GB download. It runs fine on a CPU.

### Step by step

1. **On the extraction computer**, copy the four training files from `C:\Users\isabe\signapp\split_dataset\` (about 160 MB, not in git): `train.npz`, `val.npz`, `test.npz`, `split_config.json`. Nothing else in that folder is needed (`splits.csv` is only a record of the split).
2. **Check the driver:** `nvidia-smi` must show driver version 580 or newer; otherwise update it from NVIDIA.
   
   **2b. Turn off the driver's system-memory fallback** (found 2026-12-28). By default, when a CUDA program needs more memory than the card has, the Windows driver lends it system RAM instead of failing. The run keeps going, but far slower: the step 3b memory test took 2,557 s for one epoch instead of about 20 s. With the fallback off, PyTorch stops within seconds with `torch.OutOfMemoryError`. Runs that fit are unaffected, and so are the display and games.
   - Find the Python executables that use the GPU:
     ```powershell
     uv run python -c "import sys; print('venv:', sys.executable); print('base:', sys._base_executable)"
     ```
     The `.venv` `python.exe` is only a launcher; it starts the base Python as a separate process, which is the one on the GPU. To see which process holds GPU memory, start a short run (e.g. `uv run python main.py --spatial gcn --temporal bilstm --seed 0 --fold 0 --experiment pilot-proc --depth N1-Ls1-Lt1 --epochs 3 --no-test --wandb-mode disabled`) and run `nvidia-smi` in a second window while it trains.
   - NVIDIA Control Panel → Manage 3D Settings → **Program Settings** → add both executables → **CUDA – Sysmem Fallback Policy** = **Prefer No Sysmem Fallback**. Use Program Settings, not Global Settings, if other people use the computer. The default can be restored at any time.
   - Check: the step 3b command (N4-Ls2-Lt2) must now fail with an out-of-memory error on the RTX 5090 instead of running.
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
    This needs `tuning\chosen_depths.json`, written by the depth tuning (see *Depth tuning*), and refuses to run without it. **Order:** pilot (see *Pilot run*) → depth tuning → main grid; see *3. Next steps*.
    Every arm on every fold, one seed (20 runs):
    ```powershell
    foreach ($f in 0..4) { foreach ($s in "gcn","gat") { foreach ($t in "transformer","bilstm") { uv run python main.py --spatial $s --temporal $t --seed 0 --fold $f } } }
    ```
    Each run trains, then evaluates its best checkpoint on that fold's test signers. It writes `best.pt`, `history.json`, `summary.json`, `predictions_test.csv` / `.json`, `eval_test.json` and the confusion matrix to `runs\<experiment>\<fold>\<spatial>-<temporal>-<depth>-s<seed>\` (depth as `N2-Ls1-Lt1`). 
    **Choosing a GPU:** `--device cuda:0` or `--device cuda:1` (default `auto` = CUDA's current device, normally GPU 0; `cpu` also works). The numbering is CUDA's, which normally matches `nvidia-smi`. With two GPUs, two PowerShell windows can share the grid, e.g. folds 0–2 on `cuda:0` and folds 3–4 on `cuda:1`. A GPU index that does not exist fails at start-up.
11. **Later code changes:** `git pull`, then `uv sync`.
12. **Inference cost** (once per arm, not per run; nothing else may be using either GPU):
    ```powershell
    uv run python benchmark.py --device cuda:0
    uv run python benchmark.py --device cpu --threads 1
    uv run python benchmark.py --device cpu --threads 4
    ```
    Each arm is measured at its tuned depth (`tuning\chosen_depths.json`), so run this after the depth tuning. Results go to `benchmarks\` (`cost.csv`, `summary.csv`, `figures\`); see *Inference cost: `benchmark.py`*. The GPU sweep takes a few minutes; each CPU sweep roughly 5–15 minutes per arm.

### Notes

- **CPU and GPU runs differ slightly:** the same seed gives slightly different numbers on CPU and GPU, because their floating-point arithmetic differs. Compare arms only within one device.
- **Deterministic mode works on CUDA** (pilot, 2026-12-26). If a future run stops with an error about a missing deterministic implementation, that is a decision to make, not a bug.
- **The GPUs:** cuda:0 is normally the RTX 5090 (32.6 GB), cuda:1 the RTX A6000 (49.1 GB). Check with `uv run python -c "import torch; print(torch.cuda.get_device_name(0))"`. Times and memory differ between the two cards; compare cost only on one card.

## Pilot run (before the depth tuning)

The pilot comes first on the GPU computer, after setup steps 1–9. It checks that training works on CUDA, measures how long an epoch takes for each arm, and sets the epoch budget. Those decide the depth candidates and the number of seeds. Pilot runs go under their own `--experiment` names, so they never mix with real runs.

**All steps done except step 5** (2026-12-28): steps 3b and 4 results are under each step below. Steps 1–3 ran **on 2026-12-26, all four arms**, under the old setup (100 epochs, early stopping with patience 10), fold 0, seed 0, depth N2-Ls1-Lt1, `--no-test`. Step 1 ran on the GPU with deterministic mode and a first-epoch training loss of 2.28 (expected about 2.30). The gcn-transformer run led to *Decision: fixed training budget*.

| Arm | Epochs run | Best epoch | Time per epoch | Peak GPU memory | Best val acc |
|---|---|---|---|---|---|
| gcn-transformer | 30 | 20 | 4.18 s | 5.7 GB | 87.1% |
| gcn-bilstm | 34 | 24 | 3.62 s | 2.0 GB | 90.0% |
| gat-transformer | 41 | 37 | 5.24 s | 10.7 GB | 84.1% |
| gat-bilstm | 47 | 37 | 4.99 s | 7.4 GB | 91.4% |

What carries over to the fixed budget, and what doesn't:
- **Time per epoch and memory are valid:** they don't depend on the schedule. The BiLSTM is not slower than the Transformer (cuDNN's LSTM kernel is fast). At about 4.5 s per epoch, a run costs about 3.75 min at 50 epochs and 7.5 min at 100.
- **Run length is not valid:** the runs stopped early at different epochs.
- **The accuracies are a sanity check, not a result.** One fold, one seed, the default depth, and each run stopped at a different point of the old schedule (the very confound the fixed budget removes). They show that every arm learns well above chance (10%) on unseen signers, nothing more. Do not use them to compare arms or to shape the tuning.
- **The slowest arm to converge was gat-bilstm** (best at epoch 37 of 47). The epoch budget must suit the slowest arm, which is why step 4 includes it.
- **Memory, not time, is the limit:** gat-transformer peaked at 10.7 GB at the default depth. Both GAT attention (75 × 75 per head, per frame) and Transformer attention (every frame against every frame) grow with depth, so step 3b checks the largest candidate before the grid is fixed.

**Always use `--no-test` for the pilot.** The pilot uses fold 0, and its results feed decisions (candidates, seeds). Without `--no-test`, each run would score fold 0's test signers, and those numbers would then influence the setup.

**Step 1: one run, to check that everything works.**
```powershell
uv run python main.py --spatial gcn --temporal transformer --seed 0 --fold 0 --experiment pilot --depth N2-Ls1-Lt1 --no-test
```
Check:
- **It starts on the GPU.** wandb's config shows `device_type: cuda`. To pick a card, add `--device cuda:0` or `--device cuda:1`.
- **No determinism error.** Deterministic mode has never run on CUDA. If it stops with an error about an operation having no deterministic implementation, write down the operation's name and stop there. Whether to work around it or turn determinism off is a decision to make, not a bug to patch.
- **First-epoch training loss near 2.30** (ln 10, chance level for 10 classes). It's the first entry's `train_loss` in `history.json`. The CPU check gave 2.299. Much higher, or NaN, means something is wrong.
- **The loss goes down** over the epochs, and validation accuracy rises above 10% (chance).

**Step 2: the other three arms**, because their cost differs: GAT costs more than GCN, and the BiLSTM steps through frames one at a time.
```powershell
foreach ($a in @("gcn bilstm", "gat transformer", "gat bilstm")) { $s, $t = $a.Split(" "); uv run python main.py --spatial $s --temporal $t --seed 0 --fold 0 --experiment pilot --depth N2-Ls1-Lt1 --no-test }
```
The two GPUs can split the arms (add `--device cuda:0` / `cuda:1` and run them in two PowerShell windows), but time each arm alone on its GPU. Two runs sharing one card slow each other down.

**Step 3: read the timings.** Each run writes `summary.json` to `runs\pilot\0\<spatial>-<temporal>-N2-Ls1-Lt1-s0\`:
```powershell
Get-ChildItem runs\pilot\0\*\summary.json | ForEach-Object { Get-Content $_ | ConvertFrom-Json } | Select-Object spatial, temporal, epochs_run, stopped_early, mean_epoch_time_s, peak_gpu_memory_mb, best_val_acc, best_epoch | Format-Table
```
- **Run time** under the fixed budget = `Config.epochs` × `mean_epoch_time_s`. The time per epoch from the old-setup runs is still valid; their `epochs_run` is not, since they stopped early.
- **Deeper models take longer.** Time grows roughly with the number of layers, so a 3-block model costs about 1.5× this 2-block one. Use that to estimate the larger candidates.
- `peak_gpu_memory_mb` shows whether memory is a constraint (see step 3b).
- `best_val_acc` here is only a sanity check, not a result: it uses N2-Ls1-Lt1 on one fold.

**Step 3b: check that the largest depth candidate fits in GPU memory.** First the card's memory:
```powershell
nvidia-smi --query-gpu=name,memory.total --format=csv
```
Then the largest candidate under consideration, for one epoch, on gat-transformer (the most memory-hungry arm). One epoch is enough: every epoch passes through the longest clips, where memory peaks.
```powershell
uv run python main.py --spatial gat --temporal transformer --seed 0 --fold 0 --experiment pilot-mem --depth N4-Ls2-Lt2 --epochs 1 --no-test
```
Read `peak_gpu_memory_mb` in its `summary.json`. If it runs out of memory, or leaves little headroom, try the next smaller depth the same way; the largest one that fits caps the candidate grid. A candidate must fit for every arm, or the arms would be tuned over different grids.

**Result (2026-12-28):** cuda:0 is an RTX 5090 (32,607 MiB), cuda:1 an RTX A6000 (49,140 MiB). N4-Ls2-Lt2 on gat-transformer peaked at **42.4 GB** and took **2,557 s for one epoch** (against 5.2 s at N2-Ls1-Lt1). It ran on the 5090, which has less memory than that: the driver's system-memory fallback lent it system RAM, so it ran about 100× slower instead of failing. Hence setup step 2b.

Memory grows roughly with the number of layers: 10.7 GB at N2-Ls1-Lt1 (2 GAT layers, 2 Transformer layers), 42.4 GB at N4-Ls2-Lt2 (8 and 8), so about 5.3 GB per GAT + Transformer layer pair. Estimates for gat-transformer (only the two marked rows are measured):

| Depth | N × `L_spatial` | Peak memory | Fits on the 5090 (32.6 GB)? |
|---|---|---|---|
| N1-Ls1-Lt1 | 1 | ~5 GB | yes |
| N2-Ls1-Lt1 | 2 | 10.7 GB (measured) | yes |
| N3-Ls1-Lt1 | 3 | ~16 GB | yes |
| N2-Ls2-Lt2, N4-Ls1-Lt1 | 4 | ~21 GB | yes |
| N5-Ls1-Lt1 | 5 | ~27 GB | tight |
| N3-Ls2-Lt2 | 6 | ~32 GB | no |
| N4-Ls2-Lt2 | 8 | 42.4 GB (measured) | no |

**Decision: candidates are capped at N × `L_spatial` ≤ 4** so every candidate fits on either card with headroom (peak memory also depends on each fold's longest training clip) and both GPUs can take any run. Running the larger candidates on the A6000 alone was the alternative: 42.4 of 49.1 GB is tight, it is the slower card, and it halves throughput for those runs. With about 1,350 training clips and 10 classes, depths that large are unlikely to be needed. The estimate assumes spatial and temporal layers grow together; a candidate with more Transformer layers than GAT layers (`L_temporal` > `L_spatial`) should be checked the same way. To confirm the estimate, run N2-Ls2-Lt2 the same way after step 2b (expected about 21 GB and 20 s).

**Step 4: choose the epoch budget** (fixed budget, no early stopping). Train two arms at two budgets: gcn-transformer, and gat-bilstm, the slowest to converge in the pilot. Each budget gets its own experiment name, because the run folder does not encode the budget and a second run would overwrite the first:
```powershell
foreach ($e in 50, 100) { foreach ($a in @("gcn transformer", "gat bilstm")) { $s, $t = $a.Split(" "); uv run python main.py --spatial $s --temporal $t --seed 0 --fold 0 --experiment "pilot-e$e" --depth N2-Ls1-Lt1 --epochs $e --no-test } }
```
Four runs, about 25 minutes. Compare `best_val_acc` and `best_epoch`, and the validation curves in wandb. If 100 epochs is not clearly better than 50 for either arm, take the shorter budget, since every run pays for it. Then set `Config.epochs` in `config.py` and commit before the depth tuning.

**Result (2026-12-28):**

| Arm | 50 epochs: best epoch, val acc | 100 epochs: best epoch, val acc |
|---|---|---|
| gcn-transformer | 22, 87.98% | 20, 87.07% |
| gat-bilstm | 47, 90.48% | 61, 91.38% |

Neither difference is meaningful (validation has 441 clips, so one point is about 4–5 clips, and this is one seed on one fold). What decided it is the best epoch: at 50 epochs gat-bilstm peaked 3 epochs before the end, so it had not finished; at 100 it peaked at 61 and then went 39 epochs without improving. gcn-transformer peaks around epoch 20 either way. Deeper tuning candidates are likely to converge more slowly still. **`Config.epochs` = 100.** Side result: the 100-epoch gcn-transformer run reproduced the old pilot exactly (best epoch 20, 87.07%), since both runs follow the same schedule up to the old stop, which confirms that deterministic training on CUDA is reproducible.

**Step 5: size the experiment.** With *t* the average run time per arm in hours, *C* depth candidates, *S* seeds and *G* GPUs:

| Stage | Runs |
|---|---|
| Depth tuning (1 seed) | 4 arms × 5 folds × *C* |
| Main grid | 4 × 5 × *S* = 20 *S* |
| Trust ablation | 20 *S* |
| Edge ablation (5 edge sets) | 100 *S* on all arms, or 50 *S* on 2 arms |

Total hours ≈ (total runs × *t*) / *G*, with *t* = `Config.epochs` × time per epoch. Example at the pilot's average of 4.5 s per epoch, *C* = 16, *S* = 5: 320 + 100 + 100 + 500 = 1,020 runs ≈ 64 hours on 1 GPU and 32 on 2 at 50 epochs, or 128 and 64 at 100. Deeper candidates cost more per epoch, so the tuning part will run somewhat longer than this.

Then **write the depth candidates and the number of seeds into this file** (*Depth tuning* and *3. Next steps*) and commit, before any tuning run starts. That keeps the choice fixed in advance.

**Not built yet: the "overfit one batch" check.** Section 3 lists it as a sanity check: each arm should reach about 100% accuracy when it trains repeatedly on one small batch. No script does this yet. Ask for one before the pilot if you want the check.

## 3. Next steps, in order

Done: pilot and epoch budget of 100 (2026-12-28), fixed training budget (2026-12-26), full extraction (2026-12-17), `data.py`, training and evaluation, per-clip predictions, signer-group cross-validation, dataset statistics, `--device`, the cost benchmark, full FP32, edge-set ablation wiring, depth-tuning wiring, trust-channel ablation wiring.

1. **Set up the GPU computer** (steps 1–9 of *Setup on the GPU computer*), including copying the four files from `split_dataset`.
2. **Pilot run:** done (2026-12-26/28). `Config.epochs` = 100; candidates capped at N × `L_spatial` ≤ 4. Remaining on the GPU computer: turn off the sysmem fallback (setup step 2b) and confirm it with the step 3b command.
3. **Decide the depth candidates (within the cap) and the number of seeds** from the pilot's timings (step 5 of the pilot section), and write them into this file before any tuning run. Optionally, first add and run the overfit-one-batch check (not built yet).
4. **Depth tuning:** run the candidates from step 3 (the rule is already fixed), then `tuning.py`, and commit `tuning/`.
5. **Cost benchmark** (step 12), at the chosen depths, with nothing else running, then commit `benchmarks/`.
6. **Main grid:** {GCN, GAT} × {Transformer, BiLSTM} × 5 folds × S seeds, with `--experiment main-grid`, each arm at its chosen depth (automatic). Two GPUs can share it (`--device cuda:0` / `cuda:1`).
7. **Ablations** (analysis only; they do not change the main configuration): the edge set (`--edges`) and the trust channel (`--no-trust`), both at the chosen depths. Each runs under its own `--experiment`.
8. **Analysis:** accuracy as mean ± std over folds and seeds; paired tests from the per-clip predictions pooled over the 5 folds' test sets (McNemar between configurations on the same clips, Wilcoxon over per-signer accuracies); cost table and Pareto plots from `benchmarks/summary.csv`.
9. **Housekeeping:** update the README; merge `test/audit-gaps` into `main` (e.g. through a pull request).

Commit style used so far: `feat: …` subject lines, one feature per commit, tests in the same commit.
