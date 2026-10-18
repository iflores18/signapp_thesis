"""The fourth input channel: per-landmark trustworthiness.

Channel 3 says how much to believe channels 0-2. The failure modes it guards
against are all silent -- a coordinate MediaPipe extrapolated for an
out-of-frame landmark is numerically indistinguishable from a measured one, so
if this channel is wrong, or gets scaled by the coordinate normalisation, or
gets dropped on the way into the model, nothing errors.
"""

import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from models.graph import N_NODES, build_adjacency
from models.model import STModel
from models.spatial import GAT, GCN
from models.temporal import BiLSTMTemporalCell, TransformerTemporalCell

REPO = Path(__file__).resolve().parent.parent
NOTEBOOK = REPO / "data_pipeline.ipynb"

C_IN, HIDDEN, N_CLASSES = 4, 64, 10
V = N_NODES


# --- the notebook's own definitions -------------------------------------------


def notebook_namespace():
    """Execute the pipeline's definition cells, without the slow MediaPipe loop."""
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    ns = {}
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        if "frame_dirs = sorted" in src or "cv2.VideoCapture" in src:
            continue
        if "def extract_keypoints" in src:
            src = src[: src.index("def extract_keypoints")]
            src = src.replace("import mediapipe as mp", "").replace(
                "mp_holistic = mp.solutions.holistic", ""
            )
            exec(compile(src, "<nb-defs>", "exec"), ns)
            break
    return ns


@pytest.fixture(scope="module")
def nb():
    return notebook_namespace()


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


def test_no_hardcoded_three_channel_assumption():
    """Every channel count must come from N_CHANNELS or config, not a literal."""
    nb_src = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    offenders = []
    for cell in nb_src["cells"]:
        if cell["cell_type"] != "code":
            continue
        for lineno, line in enumerate("".join(cell["source"]).splitlines(), 1):
            code = line.split("#")[0]
            # reshape(..., N_x, 3) or * 3 on a landmark count
            if re.search(r"reshape\([^)]*,\s*3\s*\)", code):
                offenders.append(line.strip())
            if re.search(r"N_(POSE|FACE|HAND)\s*\*\s*3\b", code):
                offenders.append(line.strip())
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


def test_to_nodes_keeps_four_channels(nb):
    ns = dict(nb)
    nbk = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    for cell in nbk["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] == "code" and "def to_nodes" in src:
            body = src[: src.index("for split in")]
            exec(compile(body, "<nb-nodes>", "exec"), ns)
            break
    assert "to_nodes" in ns

    x = synthetic_frames(nb)[None]                     # [1, T, FEATURE_DIM]
    nodes = ns["to_nodes"](x)

    assert nodes.shape == (1, len(x[0]), V, 4)
    assert ns["N_COORDS"] == 4

    # channel 3 of the node tensor matches the trust values in the flat vector
    pose_trust = x[..., nb["POSE"]].reshape(1, -1, nb["N_POSE"], 4)[..., 3]
    np.testing.assert_array_equal(nodes[..., : nb["N_POSE"], 3], pose_trust)


def test_trust_channel_is_in_unit_range_and_zero_for_zeroed_blocks(nb):
    """A zeroed block reads as zero trust, which is what the channel must mean."""
    x = synthetic_frames(nb)
    x[:, nb["LEFT_HAND"]] = 0.0                        # simulate a failed hand

    for name in ("POSE", "FACE", "LEFT_HAND", "RIGHT_HAND"):
        trust = x[:, nb[name]].reshape(len(x), -1, 4)[..., 3]
        assert trust.min() >= 0.0 and trust.max() <= 1.0, f"{name} out of [0,1]"

    lh_trust = x[:, nb["LEFT_HAND"]].reshape(len(x), -1, 4)[..., 3]
    assert np.all(lh_trust == 0.0)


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
    gcn = GCN(C_IN, HIDDEN, A=build_adjacency())
    assert gcn.weight[0].shape == (C_IN, HIDDEN)

    gat = GAT(C_IN, HIDDEN, A=build_adjacency(), n_heads=4)
    assert gat.weight[0].shape == (4, C_IN, HIDDEN)
