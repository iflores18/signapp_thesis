# signapp — status report and handoff

Written against commit `89d26f2` (2026-10-17) and committed alongside the test-suite audit (2026-12-09). Suite: 148 passed, 1 expected failure (`uv run pytest -q`, ~40 s). The expected failure is `test_standardisation_keeps_trust_in_unit_range`, which documents item 2 below.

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
| 6 | Zero-pads every clip to `MAX_LEN` (derived from the data) and stores the true lengths | `{split}.npz` with `X`, `y`, `lengths` |
| 7 | Per-feature z-score using train-split statistics, real frames only | `feature_stats.npz`, `{split}_standardized.npz` |
| 8 | `to_nodes`: flat vector → `(…, 75, 4)` | |
| 9 | NumPy skeleton adjacency plus a connectivity check (mirrors `models/graph.py`) | |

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

### Tests: `tests/`, 93 test functions

`test_shapes`, `test_masking`, `test_pos_encoding`, `test_depth`, `test_bilstm`, `test_spatial` (includes `test_graph_matches_pipeline` and `test_graph_is_connected`), `test_gat`, `test_trust_channel`. Some tests execute notebook cells to check that the notebook definitions agree with the `models/` code.

---

## 2. What is still a placeholder

Every one of these raises `NotImplementedError`. As a result, nothing can train or evaluate yet.

| File | Stubs | Contract already written in the docstring |
|---|---|---|
| `data.py` | `SkeletonDataset.__init__(manifest_path, keypoints_dir, split)`, `__len__`, `__getitem__` | Yields `(clip [T_i, V, C], label)`. Clips keep their real length: no resampling. |
| `data.py` | `collate_fn` | Pads to the **longest clip in the batch** and returns `x [N,T,V,C]` (zero-padded), `mask [N,T]` bool, `label [N]` long |
| `train.py` | `train_one_epoch(model, loader, optimizer, criterion, device)`, `train(model, train_loader, val_loader, config, device)` | |
| `evaluate.py` | `evaluate(model, loader, device)` → `(loss, top1, top5)`; `confusion(model, loader, device, n_classes)` | |
| `main.py` | `main()` | Builds every object from `Config` and runs one configuration. Batch size lives only in `Config` and `main.py`. |

`Config` also has no fields yet for choosing the spatial or temporal class, the edge-group flags, `edge_importance`, a seed, weight decay, the device or the data paths.

### Stale or inconsistent items, found while preparing this report

1. **The processed data on disk is out of date. This blocks training.** Every file under `keypoints/`, `sequences*/` and `split_dataset/*.npz` is **237-wide**, the layout from before the trust channel. The code now expects 300 values per frame, `[N, 172, 300]`, which reshapes to `[*, 75, 4]`. The notebook has to be re-run from **§2b** onward; frames already exist, so §1 can be skipped. §2b runs MediaPipe on about 10.5k frames and is slow.
2. **§7 standardisation clashes with the trust channel and with the zero-means-missing convention.** The z-score is applied to all 300 columns, so:
   - trust leaves the [0, 1] range;
   - undetected landmarks stored as exact zeros become `-mean/std`, so "missing" is no longer zero.

   `test_trust_channel` only checks the data before §7. **The user has to choose** one of:
   - (a) standardise only channels 0–2 of detected landmarks and leave trust and missing landmarks alone;
   - (b) skip §7, since §5 already normalises scale;
   - (c) keep §7 as it is, on purpose.

   Make the choice before re-running the pipeline.
3. **Two stale constants and a stale comment in the notebook.** `split_config.json` contains `"keypoint_dim": 291`, hard-coded in §3; it should come from `FEATURE_DIM`. The comment at the top of §8 still says visibility is dropped and that each node has 3 coordinates.
4. **Stale text in `models/graph.py`.** The module docstring still says "No shortcut edges are added", and it refers to a `test_graph.py` that doesn't exist. The check it describes is `tests/test_spatial.py::test_graph_matches_pipeline`.
5. **`data.py` and the pipeline disagree about the data format.** `data.py` expects a manifest plus per-clip files of varying length. The pipeline actually produces clips already padded to the longest clip overall (`MAX_LEN`), in `{split}.npz`, together with `lengths`. Simplest fix: the Dataset loads `{split}[_standardized].npz`, takes `X[i, :lengths[i]]` and reshapes it to `(T, 75, 4)`. That plain reshape gives the same result as `to_nodes`, because the blocks are stored in node order with 4 channels per landmark. `collate_fn` then pads again, to the longest clip in each batch.
6. **The README is out of date.** It says Python 3.11+ while `pyproject.toml` requires ≥3.12, and its project-structure section is stale. `requirements.txt` may not match `pyproject.toml`.

---

## 3. Next steps, in order

1. **Settle the standardisation question (item 2 above) with the user**, fix §3 and §8 (item 3), then **re-run the notebook from §2b**. Check that `split_dataset/*.npz` has `X.shape[-1] == 300`, that trust values are in [0, 1] for real frames, and that `split_config.json` has the right `feature_dim`.
2. **Write `data.py`** to the existing docstring contract (see item 5). Add tests for:
   - output shapes and dtypes;
   - mask = first `lengths[i]` frames True;
   - zeros at padded positions;
   - no clip with zero real frames (`masked_max_pool` and the spatial cells raise if one appears);
   - labels as `long`.
3. **Extend `Config`** with: spatial and temporal arm choice, the edge-group flags, `edge_importance`, `seed`, `weight_decay`, `device`, the data directory and which `.npz` variant to load, optional gradient clipping and early-stopping patience. Keep the rule that modules never read `Config`.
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
10. Housekeeping: fix the docstring in `graph.py` and the README.

Commit style used so far: `feat: …` subject lines, one feature per commit, tests in the same commit.
