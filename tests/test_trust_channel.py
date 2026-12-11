"""The fourth input channel: per-landmark trustworthiness.

Channel 3 says how much to believe channels 0-2. The failure modes it guards
against are all silent -- a coordinate MediaPipe extrapolated for an
out-of-frame landmark is numerically indistinguishable from a measured one, so
if this channel is wrong, or gets scaled by the coordinate normalisation, or
gets dropped on the way into the model, nothing errors.
"""

import json
import re

import numpy as np
import pytest
import torch

import layout
from models import graph as graph_module
from models.graph import N_NODES, build_adjacency
from models.model import STModel
from models.spatial import GAT, GCN
from models.temporal import BiLSTMTemporalCell, TransformerTemporalCell
from tests.notebook_helpers import (
    BLOCKS,
    DETECTION_CASES,
    NOTEBOOK,
    REPO,
    fake_results,
    write_split_dataset,
)

C_IN, HIDDEN, N_CLASSES = 4, 64, 10
V = N_NODES

# The `nb` (section 2a definitions) and `pipeline` (extract_keypoints,
# normalize_sequence, to_nodes) fixtures live in conftest.py.


def test_feature_dim_is_four_channels_per_landmark(nb):
    assert nb["N_CHANNELS"] == 4
    n = nb["N_POSE"] + nb["N_FACE"] + 2 * nb["N_HAND"]
    assert nb["FEATURE_DIM"] == n * 4
    assert n == V, "node count must match the graph module"


def test_blocks_are_contiguous_and_cover_the_vector(nb):
    blocks = [nb["POSE"], nb["FACE"], nb["LEFT_HAND"], nb["RIGHT_HAND"]]
    assert blocks[0].start == 0
    for a, b in zip(blocks, blocks[1:]):
        assert a.stop == b.start
    assert blocks[-1].stop == nb["FEATURE_DIM"]


CHANNEL_COUNT_PATTERNS = [
    # reshape(..., N_x, 3) or * 3 on a landmark count
    re.compile(r"reshape\([^)]*,\s*3\s*\)"),
    re.compile(r"N_(POSE|FACE|HAND)\s*\*\s*3\b"),
    # a channel-count name assigned or passed the literal 3
    re.compile(r"\b(C_in|C_IN|N_CHANNELS|N_COORDS|in_channels)\s*(:\s*int\s*)?=\s*3\b"),
]


def channel_count_offenders(text):
    offenders = []
    for line in text.splitlines():
        code = line.split("#")[0]
        if any(p.search(code) for p in CHANNEL_COUNT_PATTERNS):
            offenders.append(line.strip())
    return offenders


def test_scan_catches_known_offenders():
    """The scan must not pass for lack of matching anything."""
    for bad in ["x.reshape(n, N_POSE, 3)", "np.zeros(N_HAND * 3)", "N_CHANNELS = 3",
                "C_in: int = 3", "GCN(in_channels=3, out_channels=64)"]:
        assert channel_count_offenders(bad), f"scan missed {bad!r}"
    assert not channel_count_offenders("points[..., :3]  # x, y, z")


def test_no_hardcoded_three_channel_assumption():
    """Every channel count must come from N_CHANNELS or config, not a literal.
    Scans the notebook and every Python source outside tests."""
    nb_src = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    offenders = []
    for cell in nb_src["cells"]:
        if cell["cell_type"] == "code":
            offenders += channel_count_offenders("".join(cell["source"]))
    sources = sorted((REPO / "models").glob("*.py")) + sorted(REPO.glob("*.py"))
    assert len(sources) > 5, "scan found too few source files"
    for path in sources:
        offenders += [f"{path.name}: {o}"
                      for o in channel_count_offenders(path.read_text(encoding="utf-8"))]
    assert not offenders, f"hardcoded 3-channel assumptions: {offenders}"

    config_src = (REPO / "config.py").read_text(encoding="utf-8")
    assert "C_in: int = 4" in config_src


# --- normalisation must not touch channel 3 ------------------------------------


def synthetic_frames(nb, n_frames=6, seed=0):
    """A sequence with plausible coordinates and a varied trust channel."""
    rng = np.random.default_rng(seed)
    x = np.zeros((n_frames, nb["FEATURE_DIM"]), dtype=np.float32)
    for name, count in [("POSE", nb["N_POSE"]), ("FACE", nb["N_FACE"]),
                        ("LEFT_HAND", nb["N_HAND"]), ("RIGHT_HAND", nb["N_HAND"])]:
        block = nb[name]
        pts = rng.uniform(0.2, 0.8, size=(n_frames, count, 4)).astype(np.float32)
        pts[..., 3] = rng.uniform(0.0, 1.0, size=(n_frames, count))
        x[:, block] = pts.reshape(n_frames, -1)
    # give the shoulders a sane separation so the scale is not degenerate
    pose = x[:, nb["POSE"]].reshape(n_frames, nb["N_POSE"], 4)
    pose[:, nb["L_SHOULDER"], :2] = [0.4, 0.5]
    pose[:, nb["R_SHOULDER"], :2] = [0.6, 0.5]
    x[:, nb["POSE"]] = pose.reshape(n_frames, -1)
    return x


def test_normalisation_leaves_channel_three_untouched(nb):
    """Scaling a trust score by shoulder width would be a silent, plausible bug."""
    ns = dict(nb)
    nbk = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    for cell in nbk["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] == "code" and "def normalize_sequence" in src:
            body = src[src.index("def normalize_sequence") : src.index("for row in splits_df")]
            exec(compile(body, "<nb-normalize>", "exec"), ns)
            break
    assert "normalize_sequence" in ns, "normalize_sequence not found in the notebook"

    x = synthetic_frames(nb)
    before = {
        name: x[:, nb[name]].reshape(len(x), -1, 4)[..., 3].copy()
        for name in ("POSE", "FACE", "LEFT_HAND", "RIGHT_HAND")
    }

    out = ns["normalize_sequence"](x)

    for name, trust in before.items():
        after = out[:, nb[name]].reshape(len(x), -1, 4)[..., 3]
        np.testing.assert_array_equal(after, trust, err_msg=f"{name} channel 3 changed")

    # and the coordinates did change, so the test is not vacuous
    pose_xy = out[:, nb["POSE"]].reshape(len(x), -1, 4)[..., :2]
    assert not np.allclose(pose_xy, x[:, nb["POSE"]].reshape(len(x), -1, 4)[..., :2])


# --- to_nodes keeps all four ---------------------------------------------------


def test_to_nodes_keeps_four_channels(nb, pipeline):
    """Section 8 binds the shared layout.to_nodes, and that regrouping keeps all
    four channels: checked against a block-by-block regrouping built from
    section 2a's own column slices."""
    assert pipeline["to_nodes"] is layout.to_nodes, "section 8 no longer uses layout.to_nodes"
    assert pipeline["N_COORDS"] == 4

    x = synthetic_frames(nb)[None]                     # [1, T, FEATURE_DIM]
    nodes = pipeline["to_nodes"](x)
    assert nodes.shape == (1, len(x[0]), V, 4)

    blockwise = np.concatenate([
        x[..., nb[name]].reshape(1, len(x[0]), -1, nb["N_CHANNELS"]) for name in BLOCKS
    ], axis=-2)
    np.testing.assert_array_equal(nodes, blockwise)


def test_layout_matches_section_2a(nb):
    """layout.py and the notebook describe the same vector."""
    assert (layout.N_CHANNELS, layout.FEATURE_DIM) == (nb["N_CHANNELS"], nb["FEATURE_DIM"])
    for name in BLOCKS:
        assert getattr(layout, name) == nb[name], f"{name} columns differ"
    assert nb["POSE_LANDMARK_IDS"] == graph_module.POSE_LANDMARK_IDS
    assert nb["FACE_LANDMARK_IDS"] == graph_module.FACE_LANDMARK_IDS


@pytest.mark.parametrize("missing", DETECTION_CASES, ids=lambda d: "-".join(d) or "all")
def test_extracted_trust_channel(pipeline, missing):
    """Run the real extract_keypoints: trust in [0, 1] everywhere, a zeroed
    block zero in all four channels, pose trust equal to the visibility, and
    face and hand trust exactly 1.0 when the block was detected."""
    rng = np.random.default_rng(0)
    results = fake_results(rng, **missing)
    vec = pipeline["extract_keypoints"](results)

    assert vec.shape == (pipeline["FEATURE_DIM"],)
    assert np.isfinite(vec).all()
    nodes = pipeline["to_nodes"](vec[None])[0]          # [V, 4]
    assert nodes.shape == (V, 4)
    assert nodes[:, 3].min() >= 0.0 and nodes[:, 3].max() <= 1.0

    present = {"POSE": results.pose_landmarks, "FACE": results.face_landmarks,
               "LEFT_HAND": results.left_hand_landmarks,
               "RIGHT_HAND": results.right_hand_landmarks}
    for name in BLOCKS:
        block = vec[pipeline[name]].reshape(-1, 4)
        if present[name] is None:
            assert np.all(block == 0.0), f"{name}: missing block not all zero"
        elif name == "POSE":
            expected = [present[name].landmark[i].visibility
                        for i in pipeline["POSE_LANDMARK_IDS"]]
            np.testing.assert_array_equal(block[:, 3], expected)
        else:
            assert np.all(block[:, 3] == 1.0), f"{name}: detected block not trust 1.0"


def test_extracted_frames_stack_to_four_channel_nodes(pipeline):
    """[N, T, V, 4] out of the real extraction and to_nodes, trust in [0, 1]."""
    rng = np.random.default_rng(1)
    frames = [pipeline["extract_keypoints"](fake_results(rng, **case))
              for case in DETECTION_CASES]
    nodes = pipeline["to_nodes"](np.stack(frames)[None])

    assert nodes.shape == (1, len(frames), V, 4)
    assert nodes[..., 3].min() >= 0.0 and nodes[..., 3].max() <= 1.0


def test_padded_positions_are_zero_in_all_channels(pipeline, tmp_path):
    """Section 6, the real padding producer: every padded frame is zero in all
    four channels, trust included, and real frames keep trust in [0, 1]. This
    is the data the model reads: section 7 standardisation is retired."""
    out_dir, _ = write_split_dataset(pipeline, tmp_path)

    for split in ("train", "val", "test"):
        data = np.load(out_dir / f"{split}.npz")
        nodes = pipeline["to_nodes"](data["X"])
        for clip, length in zip(nodes, data["lengths"]):
            assert np.all(clip[length:] == 0.0), f"{split}: padding not zero"
            trust = clip[:length, :, 3]
            assert trust.min() >= 0.0 and trust.max() <= 1.0
        if split == "train":
            assert (data["lengths"] < data["X"].shape[1]).any(), (
                "no clip in train is padded, so the check above was vacuous"
            )


# --- the model at C_in = 4 -----------------------------------------------------


@pytest.mark.parametrize("spatial_cls", [GCN, GAT])
@pytest.mark.parametrize("temporal_cls", [TransformerTemporalCell, BiLSTMTemporalCell])
def test_all_configurations_run_at_four_channels(spatial_cls, temporal_cls):
    torch.manual_seed(0)
    model = STModel(
        spatial_cls=spatial_cls,
        temporal_cls=temporal_cls,
        n_blocks=2,
        C_in=C_IN,
        hidden=HIDDEN,
        n_classes=N_CLASSES,
        A=build_adjacency(),
        n_heads=4,
        dropout=0.0,
    )
    model.eval()

    N, T, real = 3, 8, 4
    mask = torch.zeros(N, T, dtype=torch.bool)
    mask[0, :real] = True
    mask[1:, :] = True
    x = torch.randn(N, T, V, C_IN).masked_fill(~mask[:, :, None, None], 0.0)

    logits = model(x, mask)

    assert logits.shape == (N, N_CLASSES)
    assert torch.isfinite(logits).all()


def test_trust_channel_is_zero_at_padded_positions():
    """Padding reads as nothing visible: all four channels zero, channel 3
    included."""
    torch.manual_seed(0)
    cell = GCN(C_IN, HIDDEN, A=build_adjacency(), dropout=0.0)
    cell.eval()

    N, T, real = 2, 10, 4
    mask = torch.zeros(N, T, dtype=torch.bool)
    mask[0, :real] = True
    mask[1, :] = True
    x = torch.rand(N, T, V, C_IN)
    x = x.masked_fill(~mask[:, :, None, None], 0.0)

    assert torch.all(x[0, real:, :, 3] == 0.0), "input trust not zeroed by padding"

    out = cell(x, mask)
    assert torch.all(out[0, real:] == 0.0)


def test_first_spatial_layer_widths_follow_c_in():
    """4 -> hidden, not 3 -> hidden."""
    gcn = GCN(C_IN, HIDDEN, A=build_adjacency(), dropout=0.0)
    assert gcn.weight[0].shape == (C_IN, HIDDEN)

    gat = GAT(C_IN, HIDDEN, A=build_adjacency(), n_heads=4, dropout=0.0)
    assert gat.weight[0].shape == (4, C_IN, HIDDEN)
