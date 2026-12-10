"""SkeletonDataset and collate_fn.

The data under test is produced by the notebook's own code: real
extract_keypoints on fake MediaPipe results, real normalize_sequence, and
section 6 executed from the notebook. So these tests check that data.py reads
what the pipeline actually writes, not what it is assumed to write.
"""

import inspect
import json

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

import layout
from data import SkeletonDataset, collate_fn
from models.graph import N_NODES, build_adjacency
from models.model import STModel
from models.spatial import GAT, GCN
from models.temporal import BiLSTMTemporalCell, TransformerTemporalCell
from tests.notebook_helpers import DEFAULT_SPEC, write_split_dataset

V, C = N_NODES, layout.N_CHANNELS
SPLITS = ("train", "val", "test")
CONFIGS = [
    pytest.param(s, t, id=f"{s.__name__}-{t.__name__}")
    for s in (GCN, GAT)
    for t in (TransformerTemporalCell, BiLSTMTemporalCell)
]


@pytest.fixture
def written(pipeline, tmp_path):
    """(dataset_dir, sequences): a split_dataset/ written by section 6."""
    return write_split_dataset(pipeline, tmp_path)


def make_model(spatial_cls, temporal_cls, n_classes):
    torch.manual_seed(0)
    model = STModel(
        spatial_cls=spatial_cls, temporal_cls=temporal_cls, n_blocks=2, C_in=C,
        hidden=64, n_classes=n_classes, A=build_adjacency(), n_heads=4, dropout=0.0,
    )
    return model.eval()


def clip_of(T, fill=None, seed=0):
    """A [T, V, C] clip with no zeros anywhere unless `fill` is given."""
    if fill is not None:
        return torch.full((T, V, C), float(fill))
    g = torch.Generator().manual_seed(seed)
    return torch.rand(T, V, C, generator=g) + 0.5


# --- Task 1/2: what the Dataset reads and what it hands out --------------------


def test_reads_section_6_format_and_trims_storage_padding(written):
    """{split}.npz is padded to the global MAX_LEN; each item comes back at its
    real length, as [T_i, V, C] float32, with an int label."""
    out_dir, sequences = written
    config = json.loads((out_dir / "split_config.json").read_text(encoding="utf-8"))
    for split in SPLITS:
        ds = SkeletonDataset(out_dir, split)
        with np.load(out_dir / f"{split}.npz") as raw:
            assert raw["X"].shape[1] == config["max_len"]
        for i in range(len(ds)):
            clip, label = ds[i]
            assert clip.dtype == torch.float32 and clip.shape == (ds.lengths[i], V, C)
            assert isinstance(label, int) and 0 <= label < len(ds.label_names)
            assert ds.label_names[label] == ds.clips[i].split("/")[1]
            assert clip.shape[0] < config["max_len"] or ds.lengths[i] == config["max_len"]
    assert ds.n_channels == config["feature_dim"] // V == C


def test_exposes_clip_and_signer_ids(written):
    """Signer per clip, for GroupKFold and per-signer accuracy later."""
    out_dir, _ = written
    expected = {split: sorted((c for c, s, _ in DEFAULT_SPEC if s == split),
                              key=lambda c: (c.split("/")[1], c))
                for split in SPLITS}
    (out_dir / "splits.csv").unlink()                     # ids come from the npz alone
    for split in SPLITS:
        ds = SkeletonDataset(out_dir, split)
        assert ds.clips == expected[split]
        assert ds.signers == [c.split("/")[0] for c in expected[split]]
    assert set(SkeletonDataset(out_dir, "train").signers) == {"P_01", "P_02"}


def test_section_6_stores_clip_ids_row_for_row(written):
    """Section 6 writes `clips` as a plain unicode array (loadable without
    allow_pickle), one per row, in the same order as X, y and lengths."""
    out_dir, sequences = written
    for split in SPLITS:
        with np.load(out_dir / f"{split}.npz") as raw:   # allow_pickle defaults to False
            clips = raw["clips"]
            assert clips.dtype.kind == "U" and clips.shape == raw["y"].shape
            for clip, length in zip(clips, raw["lengths"]):
                assert length == len(sequences[str(clip)])


# --- Task 5.1-5.2: collate_fn ----------------------------------------------------


def test_collate_mask_is_exact():
    lengths = [3, 7, 1, 5]
    x, mask, label = collate_fn([(clip_of(T, seed=i), i) for i, T in enumerate(lengths)])

    expected = torch.tensor([[t < T for t in range(7)] for T in lengths])
    assert x.shape == (4, 7, V, C)                       # longest in THIS batch, not MAX_LEN
    assert mask.dtype == torch.bool and torch.equal(mask, expected)
    assert label.dtype == torch.long and label.tolist() == [0, 1, 2, 3]


def test_collate_padding_is_zero_in_all_channels_and_real_frames_untouched():
    clips = [clip_of(T, seed=T) for T in (2, 6, 4)]      # no zeros in the inputs
    x, mask, _ = collate_fn([(c, 0) for c in clips])

    assert torch.all(x[~mask] == 0.0)                    # every channel, trust included
    for i, c in enumerate(clips):
        assert torch.equal(x[i, : len(c)], c)


def test_mask_comes_from_lengths_not_values():
    """A real frame can be all zeros (every landmark undetected). The mask must
    still mark it real."""
    clip = clip_of(4)
    clip[1] = 0.0
    clip[3] = 0.0                                         # last real frame all zero
    _, mask, _ = collate_fn([(clip, 0), (clip_of(6), 1)])
    assert mask[0].tolist() == [True, True, True, True, False, False]


def test_collate_rejects_a_clip_with_no_frames():
    with pytest.raises(ValueError, match="at least one real frame"):
        collate_fn([(clip_of(3), 0), (torch.zeros(0, V, C), 1)])


def test_collate_rejects_mismatched_clip_shapes():
    with pytest.raises(ValueError, match="every clip must be"):
        collate_fn([(clip_of(3), 0), (torch.zeros(3, V, C - 1), 1)])


# --- Task 5.3: round trip --------------------------------------------------------


def test_round_trip_dataset_collate_trim(written):
    """Original normalised frames -> section 6 -> Dataset -> collate (next to a
    longer clip) -> trim by mask gives back exactly the original frames."""
    out_dir, sequences = written
    train = SkeletonDataset(out_dir, "train")
    longest = int(np.argmax(train.lengths))
    for split in SPLITS:
        ds = SkeletonDataset(out_dir, split)
        for i in range(len(ds)):
            x, mask, label = collate_fn([ds[i], train[longest]])
            assert mask.shape[1] >= ds.lengths[i]
            original = torch.from_numpy(layout.to_nodes(sequences[ds.clips[i]]))
            assert torch.equal(x[0][mask[0]], original), ds.clips[i]
            assert label[0].item() == ds.labels[i]


# --- Task 5.4: batch invariance end to end -------------------------------------


@pytest.mark.parametrize("spatial_cls, temporal_cls", CONFIGS)
def test_batch_invariance_through_the_model(written, spatial_cls, temporal_cls):
    """The shortest clip alone, and collated next to the longest one, give the
    same logits."""
    out_dir, _ = written
    ds = SkeletonDataset(out_dir, "train")
    short, long_ = int(np.argmin(ds.lengths)), int(np.argmax(ds.lengths))
    assert ds.lengths[short] < ds.lengths[long_]
    model = make_model(spatial_cls, temporal_cls, len(ds.label_names))

    with torch.no_grad():
        x1, m1, _ = collate_fn([ds[short]])
        x2, m2, _ = collate_fn([ds[short], ds[long_]])
        assert x2.shape[1] > x1.shape[1]                  # really padded in the batch
        alone, batched = model(x1, m1)[0], model(x2, m2)[0]

    assert torch.allclose(alone, batched, rtol=1e-5, atol=1e-5), (alone - batched).abs().max()


# --- Task 5.5: the file the Dataset opens ---------------------------------------


def test_dataset_opens_split_npz_and_never_the_standardised_file(written, monkeypatch):
    """The guard for the retired section 7: decoy *_standardized.npz files with
    different contents sit next to the real ones, and the Dataset must open
    {split}.npz only and return its contents."""
    out_dir, _ = written
    for split in SPLITS:
        with np.load(out_dir / f"{split}.npz") as raw:
            np.savez(out_dir / f"{split}_standardized.npz",
                     X=raw["X"] + 999.0, y=raw["y"], lengths=raw["lengths"])

    opened = []
    real_load = np.load
    monkeypatch.setattr(np, "load", lambda path, *a, **k: (opened.append(path), real_load(path, *a, **k))[1])

    for split in SPLITS:
        opened.clear()
        ds = SkeletonDataset(out_dir, split)
        assert [p.name for p in opened] == [f"{split}.npz"]
        assert ds.path == out_dir / f"{split}.npz"
        with real_load(out_dir / f"{split}.npz") as raw:
            for i in range(len(ds)):
                expected = layout.to_nodes(raw["X"][i, : raw["lengths"][i]])
                assert torch.equal(ds[i][0], torch.from_numpy(expected))


# --- Task 5.6-5.7: DataLoader and full forward passes ---------------------------


def test_last_batch_smaller_than_batch_size(written):
    """3 training clips at batch_size 2: the second batch holds one clip, and it
    goes through the model. drop_last stays at its default (False)."""
    out_dir, _ = written
    ds = SkeletonDataset(out_dir, "train")
    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=collate_fn)
    assert loader.drop_last is False

    batches = list(loader)
    assert [len(b[2]) for b in batches] == [2, 1]
    assert sum(int(m.sum()) for _, m, _ in batches) == int(ds.lengths.sum())

    x, mask, _ = batches[-1]
    assert x.shape == (1, ds.lengths[2], V, C)            # padded to its own length only
    logits = make_model(GCN, BiLSTMTemporalCell, len(ds.label_names))(x, mask)
    assert logits.shape == (1, len(ds.label_names)) and torch.isfinite(logits).all()


@pytest.mark.parametrize("spatial_cls, temporal_cls", CONFIGS)
def test_full_forward_pass_on_collated_data(written, spatial_cls, temporal_cls):
    out_dir, _ = written
    ds = SkeletonDataset(out_dir, "train")
    model = make_model(spatial_cls, temporal_cls, len(ds.label_names))
    loader = DataLoader(ds, batch_size=len(ds), shuffle=True, collate_fn=collate_fn,
                        generator=torch.Generator().manual_seed(0))

    x, mask, label = next(iter(loader))
    assert x.shape == (len(ds), int(ds.lengths.max()), V, C)
    logits = model(x, mask)
    assert logits.shape == (len(ds), len(ds.label_names))
    assert torch.isfinite(logits).all()
    torch.nn.functional.cross_entropy(logits, label).backward()


# --- guards ----------------------------------------------------------------------


def test_rejects_a_stored_clip_of_length_zero(written):
    out_dir, _ = written
    with np.load(out_dir / "train.npz") as raw:
        data = dict(raw)
    data["lengths"][1] = 0
    np.savez(out_dir / "train.npz", **data)
    with pytest.raises(ValueError, match="at least one real frame"):
        SkeletonDataset(out_dir, "train")


def test_feature_width_comes_from_split_config(written):
    out_dir, _ = written
    path = out_dir / "split_config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["feature_dim"] = 225                           # 75 x 3: the old channel count
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="feature_dim"):
        SkeletonDataset(out_dir, "train")


def test_rejects_an_npz_without_clip_ids(written):
    """A file from before section 6 stored clip ids must be regenerated, not
    read with the ids guessed."""
    out_dir, _ = written
    with np.load(out_dir / "train.npz") as raw:
        data = {k: raw[k] for k in raw.files if k != "clips"}
    np.savez(out_dir / "train.npz", **data)
    with pytest.raises(ValueError, match="re-run section 6"):
        SkeletonDataset(out_dir, "train")


def test_rejects_clip_ids_out_of_step_with_labels(written):
    """Clip ids that do not match their rows would attach signers to the wrong
    clips; the label folder in each path catches it."""
    out_dir, _ = written
    with np.load(out_dir / "train.npz") as raw:
        data = dict(raw)
    labels = [c.split("/")[1] for c in data["clips"]]
    i, j = 0, labels.index(next(l for l in labels if l != labels[0]))
    data["clips"][[i, j]] = data["clips"][[j, i]]
    np.savez(out_dir / "train.npz", **data)
    with pytest.raises(ValueError, match="does not match its label"):
        SkeletonDataset(out_dir, "train")


def test_unknown_split_is_rejected(written):
    with pytest.raises(ValueError, match="split must be one of"):
        SkeletonDataset(written[0], "training")


def test_batch_size_is_not_a_constructor_argument():
    for fn in (SkeletonDataset.__init__, collate_fn):
        assert "batch_size" not in inspect.signature(fn).parameters
