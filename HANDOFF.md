# signapp — status report and handoff

Written against commit `89d26f2` (2026-10-17); updated 2026-12-09 after the test-suite audit and the decision to retire §7 standardisation (see **Decision: §7 standardisation is retired**, below). Updated again 2026-12-10 when `data.py` was built. Suite: 174 passed (`uv run pytest -q`, ~45 s).

## Project in one paragraph

Isolated sign language recognition (ISLR) for Panamanian Sign Language (LSP), for a thesis. Input is MediaPipe Holistic keypoints. The thesis compares **2 spatial modules (GCN, GAT) × 2 temporal modules (Transformer, BiLSTM)** inside one interleaved model, `(Spatial → Temporal) × N → pooling → linear head`, and also looks at computational cost. Planned ablations:
- the edge set (bone edges only vs. bone plus semantic shortcuts)
- the depth arrangement (`n_blocks` vs. `L_spatial` / `L_temporal`)
- the trust channel (on vs. off)

**Design rule that runs through the whole codebase:** the four configurations must differ *only* in the module being compared. Shared behaviour (seams, masking, residual, LayerNorm, adjacency) lives in one place so the arms can't drift apart. Keep to this rule; the docstrings explain each case.

### Data

| Item | Value |
|---|---|
| Signers | 1 (`P_09`) |
| Clips | 100, in 10 classes, 10 clips per class |
| Frames | 10,459 in total; longest clip 172 frames |
| Split | stratified by label, train/val/test = 70/15/15, seed 42 |
| Signer-independent split | no (only one signer) |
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

### Tests: `tests/`, 122 test functions (174 collected with parametrisation)

`test_shapes`, `test_masking`, `test_pos_encoding`, `test_depth`, `test_bilstm`, `test_spatial` (includes `test_graph_matches_pipeline` and `test_graph_is_connected`), `test_gat`, `test_trust_channel`. Some tests execute notebook cells to check that the notebook definitions agree with the `models/` code.

---

## 2. What is still a placeholder

Every one of these raises `NotImplementedError`. The data path (`data.py`) is done; training and evaluation are not.

| File | Stubs | Contract already written in the docstring |
|---|---|---|
| `train.py` | `train_one_epoch(model, loader, optimizer, criterion, device)`, `train(model, train_loader, val_loader, config, device)` | |
| `evaluate.py` | `evaluate(model, loader, device)` → `(loss, top1, top5)`; `confusion(model, loader, device, n_classes)` | |
| `main.py` | `main()` | Builds every object from `Config` and runs one configuration. Batch size lives only in `Config` and `main.py`. |

`Config` also has no fields yet for choosing the spatial or temporal class, the edge-group flags, `edge_importance`, a seed, weight decay, the device or the data paths.

### Stale or inconsistent items, found while preparing this report

1. **The processed data on disk is out of date. This blocks training.** Every file under `keypoints/`, `sequences*/` and `split_dataset/*.npz` is **237-wide**, the layout from before the trust channel. The code now expects 300 values per frame, `[N, 172, 300]`, which reshapes to `[*, 75, 4]`. The notebook has to be re-run from **§2b** onward; frames already exist, so §1 can be skipped. §2b runs MediaPipe on about 10.5k frames and is slow.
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

## 3. Next steps, in order

1. **Re-run the notebook from §2b**; §7 is retired, so the run is 3 → 4 → 5 → 6 → 8 → 9. Check that `split_dataset/*.npz` has `X.shape[-1] == 300`, that trust values are in [0, 1] for real frames, and that `split_config.json` has the right `feature_dim`.
2. ~~Write `data.py`~~ **Done 2026-12-10** (see *Data loading* above). `tests/test_data.py` covers:
   - the exact mask;
   - padding that is zero in all four channels;
   - the round trip: Dataset → collate → trim gives back the original frames;
   - batch invariance through `STModel`;
   - **which file the Dataset opens** (`{split}.npz`, with decoy `*_standardized.npz` files present);
   - a smaller last batch;
   - full forward passes;
   - the guards.
3. **Extend `Config`** with: spatial and temporal arm choice, the edge-group flags, `edge_importance`, `seed`, `weight_decay`, `device`, the dataset directory (passed to `SkeletonDataset`), the batch size (used only by the DataLoader), optional gradient clipping and early-stopping patience. Keep the rule that modules never read `Config`.
4. **`main.py`**: seed everything → `build_edges(...)` → `build_adjacency(edges)` (pass the raw `A`; cells normalise it themselves) → `STModel(...)` → data loaders → `train` → `evaluate` on test. Log the parameter count for each configuration; computational cost is part of the thesis.
5. **`train.py`**: AdamW, cross-entropy, a scheduler (cosine is a reasonable default), model selection by best validation accuracy or loss, a checkpoint of the best model, per-epoch logs (CSV or JSON). The loop should move `x`, `mask` and `y` to the device and call `model(x, mask)`.
6. **`evaluate.py`**: average loss, top-1, top-5 and a confusion matrix, in `torch.no_grad()` and `model.eval()`. With 10 classes, top-5 says little; report it, but lead with top-1.
7. **Sanity checks before any real runs.** Overfit one batch to about 100% accuracy for each of the four configurations. Confirm the loss starts near ln(10) ≈ 2.30.
8. **Experiments:**
   - main grid: {GCN, GAT} × {Transformer, BiLSTM}, several seeds each;
   - edge-set ablation via `build_edges` flags;
   - depth-arrangement ablation, e.g. N=3 with L_t=1 vs. N=1 with L_t=3;
   - trust-channel ablation: C_in=3 by dropping channel 3 in the Dataset.

   Also record cost: parameter count, FLOPs or multiply-accumulates, inference latency.
9. **Statistical caution.** The test split has 15 clips, so one clip is worth 6.7 accuracy points. Use several seeds, consider repeated stratified splits or k-fold, and report mean ± std. All data comes from one signer, so results say nothing about other signers. State this as a limitation.
10. Housekeeping: update the README.

Commit style used so far: `feat: …` subject lines, one feature per commit, tests in the same commit.
