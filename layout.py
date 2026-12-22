"""Feature-vector layout: how one frame's flat vector maps onto graph nodes.

The data pipeline stores each frame as one flat vector of FEATURE_DIM values,
and the model consumes [..., V, C] node tensors. This module is the single
definition of the mapping between the two. The notebook (section 8) and
`data.py` both import it, so the two cannot regroup the vector differently.

Layout of the flat vector, matching section 2a of data_pipeline.ipynb:

    columns              block        nodes
    POSE        0 -  47  pose         0 - 11   12 landmarks x 4 channels
    FACE       48 - 131  face        12 - 32   21 landmarks x 4 channels
    LEFT_HAND 132 - 215  left hand   33 - 53   21 landmarks x 4 channels
    RIGHT_HAND 216 - 299 right hand  54 - 74   21 landmarks x 4 channels

Within each block the values are landmark-major, channel-minor:
(x, y, z, trust) of the first landmark, then of the second, and so on. Node
counts come from `models/graph.py`, which defines the graph over these nodes;
section 8 asserts that its own section-2a slices equal the ones below.
"""

from models.graph import (
    FACE_OFFSET,
    LEFT_HAND_OFFSET,
    N_FACE,
    N_HAND,
    N_NODES,
    N_POSE,
    POSE_OFFSET,
    RIGHT_HAND_OFFSET,
)

# x, y, z plus the trust channel (per-landmark visibility for pose, a
# block-detected flag for face and hands).
N_CHANNELS = 4
TRUST_CHANNEL = 3       # index of the trust channel within a node
FEATURE_DIM = N_NODES * N_CHANNELS


def _columns(node_offset: int, n_landmarks: int) -> slice:
    start = node_offset * N_CHANNELS
    return slice(start, start + n_landmarks * N_CHANNELS)


POSE = _columns(POSE_OFFSET, N_POSE)
FACE = _columns(FACE_OFFSET, N_FACE)
LEFT_HAND = _columns(LEFT_HAND_OFFSET, N_HAND)
RIGHT_HAND = _columns(RIGHT_HAND_OFFSET, N_HAND)


def to_nodes(X):
    """(..., FEATURE_DIM) flat vectors -> (..., N_NODES, N_CHANNELS) nodes.

    Works on NumPy arrays and torch tensors alike. Because the four blocks are
    stored in node order and each is landmark-major with N_CHANNELS values per
    landmark, regrouping is a single reshape of the last axis: no channel is
    dropped or reordered.
    """
    if X.shape[-1] != FEATURE_DIM:
        raise ValueError(
            f"expected {FEATURE_DIM} values per frame ({N_NODES} nodes x "
            f"{N_CHANNELS} channels), got {X.shape[-1]}"
        )
    return X.reshape(*X.shape[:-1], N_NODES, N_CHANNELS)
