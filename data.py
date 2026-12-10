"""Dataset and batching.

Clips keep their real length -- there is no resampling. Sequences are padded to
the longest clip in the batch and a boolean mask travels alongside the tensor so
every downstream component can tell real frames from padding.

Storage format vs. what the model sees
--------------------------------------
Section 6 of the data pipeline stores each split as `{split}.npz`, every clip
zero-padded to the longest clip across *all* splits (MAX_LEN), with the true
lengths stored alongside:

    X        [n_clips, MAX_LEN, feature_dim] float32
    y        [n_clips]                       int64
    lengths  [n_clips]                       int64

That global padding is a storage format only. `SkeletonDataset` trims each clip
back to its real length, and `collate_fn` re-pads to the longest clip in the
batch, so a batch never carries more padding than its own longest clip needs.

The Dataset reads `{split}.npz` and nothing else of the arrays: the retired
section 7 standardisation wrote `{split}_standardized.npz`, which is not read
(see HANDOFF.md, "Decision: §7 standardisation is retired").

Signer ids
----------
`{split}.npz` carries no clip or signer ids. They come from `splits.csv`
(section 3), whose clip paths begin with the signer ("P_09/a_veces/..."). The
npz rows follow that file's order, filtered by split; this is checked row by
row against `lengths` and `y` rather than assumed.

Batch size is not an argument of anything here: it is a runtime choice that
belongs to the DataLoader.
"""

import csv
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from layout import to_nodes
from models.graph import N_NODES

SPLITS = ("train", "val", "test")


class SkeletonDataset(Dataset):
    """Yields (clip, label) with clip a float32 tensor of shape [T_i, V, C].

    T_i is the clip's real length; V = 75 nodes; C is derived from
    `feature_dim` in `split_config.json`.

    Attributes, one entry per clip, in index order:
        clips    clip path from splits.csv, e.g. "P_09/a_veces/a_veces09_10"
        signers  signer id, the first component of the clip path, e.g. "P_09"
        lengths  real number of frames
        labels   class index
    plus `label_names` (index -> class name) and `path` (the .npz file read).
    """

    def __init__(self, dataset_dir, split: str):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        dataset_dir = Path(dataset_dir)
        self.split = split
        self.path = dataset_dir / f"{split}.npz"

        config = json.loads((dataset_dir / "split_config.json").read_text(encoding="utf-8"))
        for key in ("labels", "feature_dim"):
            if key not in config:
                raise ValueError(f"split_config.json has no {key!r}; re-run section 6")
        self.label_names: List[str] = list(config["labels"])
        feature_dim = int(config["feature_dim"])
        if feature_dim % N_NODES:
            raise ValueError(f"feature_dim {feature_dim} is not a multiple of {N_NODES} nodes")
        self.n_channels = feature_dim // N_NODES

        with np.load(self.path) as data:
            missing = {"X", "y", "lengths"} - set(data.files)
            if missing:
                raise ValueError(f"{self.path.name} lacks arrays {sorted(missing)}")
            X, y, lengths = data["X"], data["y"], data["lengths"]

        if X.ndim != 3 or X.shape[-1] != feature_dim:
            raise ValueError(
                f"{self.path.name}: expected X of shape [clips, frames, {feature_dim}] "
                f"(feature_dim from split_config.json), got {X.shape}"
            )
        if not (len(X) == len(y) == len(lengths)):
            raise ValueError(f"{self.path.name}: X, y and lengths disagree on the clip count")
        # A clip with no real frames would reach the model as an all-padding row,
        # which every cell rejects. Fail here, where the cause is visible.
        if len(lengths) and lengths.min() < 1:
            bad = np.flatnonzero(lengths < 1).tolist()
            raise ValueError(
                f"{self.path.name}: every clip must have at least one real frame; "
                f"clips at rows {bad} have length 0"
            )
        if len(lengths) and lengths.max() > X.shape[1]:
            raise ValueError(f"{self.path.name}: a length exceeds the stored {X.shape[1]} frames")
        if len(y) and not (0 <= y.min() and y.max() < len(self.label_names)):
            raise ValueError(f"{self.path.name}: labels outside 0..{len(self.label_names) - 1}")

        self._X = X.astype(np.float32, copy=False)
        self.lengths = lengths.astype(np.int64)
        self.labels = y.astype(np.int64)
        self.clips = self._clip_ids(dataset_dir / "splits.csv")
        self.signers = [clip.split("/")[0] for clip in self.clips]

    def _clip_ids(self, manifest: Path) -> List[str]:
        """Clip paths for this split, in npz row order, verified against it."""
        with open(manifest, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["split"] == self.split]
        label_index = {name: i for i, name in enumerate(self.label_names)}
        aligned = len(rows) == len(self.labels) and all(
            int(r["n_frames"]) == length and label_index.get(r["label"]) == label
            for r, length, label in zip(rows, self.lengths, self.labels)
        )
        if not aligned:
            raise ValueError(
                f"splits.csv does not line up with {self.path.name} row by row "
                f"(clip count, n_frames vs lengths, or label vs y). Both must come "
                f"from the same pipeline run."
            )
        return [r["clip"] for r in rows]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        length = int(self.lengths[index])
        clip = to_nodes(self._X[index, :length])          # [T_i, V, C], storage padding trimmed
        return torch.from_numpy(np.ascontiguousarray(clip)), int(self.labels[index])


def collate_fn(
    batch: List[Tuple[torch.Tensor, int]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad a list of variable-length clips into one batch.

    Returns:
        x:     [N, T, V, C] float, T = longest clip in this batch, padded with zeros
        mask:  [N, T] bool, True = real frame
        label: [N] long
    """
    if not batch:
        raise ValueError("cannot collate an empty batch")
    clips, labels = zip(*batch)
    shape = clips[0].shape[1:]
    for i, clip in enumerate(clips):
        if clip.dim() != 3 or clip.shape[1:] != shape:
            raise ValueError(
                f"clip {i} has shape {tuple(clip.shape)}; every clip must be "
                f"[T_i, {shape[0]}, {shape[1]}]"
            )
        if clip.shape[0] < 1:
            raise ValueError(
                f"every clip must have at least one real frame; clip {i} has none"
            )

    lengths = torch.tensor([clip.shape[0] for clip in clips])
    T = int(lengths.max())
    x = clips[0].new_zeros((len(clips), T, *shape))
    for i, clip in enumerate(clips):
        x[i, : clip.shape[0]] = clip
    # Built from the lengths, never inferred from the values: a real frame may
    # legitimately be all zeros (every landmark undetected).
    mask = torch.arange(T)[None, :] < lengths[:, None]
    label = torch.as_tensor(labels, dtype=torch.long)
    return x, mask, label
