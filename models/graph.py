"""Skeleton graph topology.

One graph, fixed for every frame of every clip. It lives here rather than
inside a cell because GCN and GAT must consume exactly the same edge set -- if
the two arms disagreed about the topology, the comparison would measure that
instead of the aggregation rule -- and because the edge set itself is a planned
ablation (bone-only against bone plus semantic shortcuts).

Node layout, matching the 300-value feature vector produced by the data
pipeline (75 nodes x 4 channels: x, y, z, trust):

    pose        0 - 11   MediaPipe pose landmarks 11-22
    face       12 - 32   21 of the 468 face-mesh points
    left hand  33 - 53   MediaPipe hand landmarks 0-20
    right hand 54 - 74   MediaPipe hand landmarks 0-20

Two kinds of edge, kept in separate named groups (see `edge_groups`):

    bone                   anatomical edges, always on
    intra_hand_fingertips  \\
    inter_hand              |  four semantic shortcut groups that shorten paths
    hand_to_face            |  between parts that are not physically attached;
    wrist_to_shoulder      /   each toggles independently for the ablation

`build_edges()` turns all four shortcut groups on by default.
"""

from typing import List, Tuple

import torch

# --- landmark sets, mirroring section 2 of data_pipeline.ipynb ---------------

POSE_LANDMARK_IDS = list(range(11, 23))  # shoulders, elbows, wrists, hand stubs

FACE_LANDMARK_IDS = [
    61, 291, 0, 17,             # mouth: corners, upper lip, lower lip
    33, 263, 133, 362,          # eyes: outer corners, inner corners
    159, 145, 386, 374,         # eyelids: right upper/lower, left upper/lower
    105, 334, 107, 336,         # eyebrows: mid-brow, inner ends
    1, 6, 10, 9, 152,           # nose tip, nose bridge, top of face, forehead, chin
]

N_POSE = len(POSE_LANDMARK_IDS)   # 12
N_FACE = len(FACE_LANDMARK_IDS)   # 21
N_HAND = 21
N_NODES = N_POSE + N_FACE + 2 * N_HAND  # 75

POSE_OFFSET = 0
FACE_OFFSET = N_POSE
LEFT_HAND_OFFSET = FACE_OFFSET + N_FACE
RIGHT_HAND_OFFSET = LEFT_HAND_OFFSET + N_HAND

# --- edge groups -------------------------------------------------------------

# mediapipe.solutions.pose.POSE_CONNECTIONS restricted to landmarks 11-22 and
# re-indexed to 0-11. Hardcoded rather than imported so that building a model
# does not pull in MediaPipe and its TF Lite runtime;
# tests/test_spatial.py::test_pose_edges_match_mediapipe checks this list
# against the library when it is importable.
POSE_EDGES: List[Tuple[int, int]] = [
    (0, 1),           # shoulder - shoulder
    (0, 2), (2, 4),   # left: shoulder - elbow - wrist
    (1, 3), (3, 5),   # right: shoulder - elbow - wrist
    (4, 6), (4, 8), (4, 10), (6, 8),    # left wrist - pinky / index / thumb
    (5, 7), (5, 9), (5, 11), (7, 9),    # right wrist - pinky / index / thumb
]

# mediapipe.solutions.hands.HAND_CONNECTIONS, identical for both hands.
HAND_EDGES: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),            # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),            # index
    (5, 9), (9, 10), (10, 11), (11, 12),       # middle
    (9, 13), (13, 14), (14, 15), (15, 16),     # ring
    (13, 17), (17, 18), (18, 19), (19, 20),    # pinky
    (0, 17),                                   # palm closure
]

# The face mesh is not a bone structure and only 21 of its points are kept, so
# these are defined by hand in MediaPipe face-mesh ids.
FACE_EDGES_BY_ID: List[Tuple[int, int]] = [
    (152, 17), (17, 61), (17, 291), (61, 0), (291, 0),   # chin - lips - corners
    (0, 1), (1, 6),                                      # upper lip - nose tip - bridge
    (6, 133), (6, 362),                                  # bridge - inner eye corners
    (133, 159), (133, 145), (159, 33), (145, 33),        # right eye ring
    (362, 386), (362, 374), (386, 263), (374, 263),      # left eye ring
    (6, 9), (9, 10),                                     # bridge - forehead - crown
    (9, 105), (9, 334), (105, 107), (334, 336),          # forehead - brows - inner ends
]

# Bridges between the four parts. Without them the skeleton is four
# disconnected components and no information reaches the hands from the face.
FACE_TO_SHOULDERS = 152          # the chin, lowest face point, nearest the shoulders
POSE_L_SHOULDER, POSE_R_SHOULDER = 11, 12
POSE_L_WRIST, POSE_R_WRIST = 15, 16
HAND_WRIST = 0


# --- semantic shortcut edges -------------------------------------------------
#
# Edges that no bone licenses, added because the bone graph cannot express
# relationships the task depends on. Measured on the bone-only graph: the two
# index fingertips are 15 hops apart, the diameter is 17, and the deepest
# planned configuration (N=3, L_spatial=2) reaches 6 hops. So no configuration
# in the grid can relate the two hands within a frame at all.
#
# Hop distances, bone-only (82 edges) -> all shortcuts (118 edges):
#     thumb tip - pinky tip, same hand        8 -> 1
#     left index tip - right index tip       15 -> 1
#     index tip - nose tip                   12 -> 6   (face edges attach at the wrist)
#     pose wrist - shoulder                   2 -> 1
#     diameter                               17 -> 11
# The settled configuration (n_blocks=2, L_spatial=1) mixes joints over 2 hops
# in total -- the temporal cells process each joint separately -- so it relates
# the face to the hand's position (the wrist), not to the fingertips.
#
# Groups 1 and 2's fingertip edges carry nothing while a hand is undetected:
# on the full dataset a hand is missing in about 21% of frames per side, and at
# least one hand in 30.2% (dataset_stats/visibility_summary.csv).
#
# Three separate motivations, deliberately kept as separate groups so the
# topology ablation can test them independently rather than as one bundle:
#
#   phonological     Sign language is described by handshape, location and
#                    movement (Brentari 1998; check the citation before the
#                    thesis cites it). Handshape is a relation among the
#                    fingertips, yet thumb tip to pinky tip is 8 hops through
#                    the palm. Location is defined relative to the
#                    face, yet hand-to-face runs up the whole arm and neck.
#                    -> INTRA_HAND_FINGERTIP_EDGES, HAND_TO_FACE_IDS
#
#   task-structural  Two-handed signs need the hands to influence each other.
#                    -> INTER_HAND
#
#   shortcut         Wrist to ipsilateral shoulder, bypassing the elbow, which
#                    shortens hand -> body from 2 hops to 1.
#                    -> WRIST_TO_SHOULDER
#
#                    It was first motivated as robustness: many WLASL clips are
#                    framed with the elbow out of shot, leaving a degraded node
#                    in the middle of hand -> wrist -> elbow -> shoulder. That
#                    reason does not carry over to this dataset. Measured on all
#                    2,263 LSP clips (189,162 frames; dataset_stats/
#                    visibility_summary.csv), the elbow has visibility >= 0.5 in
#                    95.1% (left) / 95.8% (right) of frames, and the case the
#                    edge would route around -- elbow low while wrist and
#                    shoulder are visible -- occurs in 0.4% / 0.5% of frames,
#                    concentrated in a few signers (visibility_by_signer.csv).
#                    Justify the group as a shortcut; the topology ablation
#                    decides whether it helps.
#
#                    Mechanically: MediaPipe extrapolates an out-of-frame
#                    landmark rather than omitting it, so an off-screen elbow
#                    arrives as a low-visibility guess, not as zeros
#                    (`extract_keypoints` zeroes the pose block only when no pose
#                    is found). The trust channel carries that visibility, so the
#                    model can discount the guess.

# Fingertips, as MediaPipe hand landmarks.
HAND_FINGERTIPS = [4, 8, 12, 16, 20]   # thumb, index, middle, ring, pinky

# Group 1: within each hand, all five fingertips pairwise. C(5,2) = 10 per hand.
#
# Cost, accepted deliberately: this lifts a fingertip from degree 1 to degree 5
# (self-loop excluded). Under GCN's 1/sqrt(d_i d_j) every edge that fingertip
# owns is then down-weighted -- including the bone edge into its own finger --
# by roughly sqrt(3). Plain GCN cannot compensate, because its coefficients are
# a function of degree alone; GCN with learnable edge importance and GAT both
# can.
INTRA_HAND_FINGERTIP_EDGES: List[Tuple[int, int]] = [
    (a, b)
    for i, a in enumerate(HAND_FINGERTIPS)
    for b in HAND_FINGERTIPS[i + 1 :]
]

# Group 3: articulation locations on the face. Chosen from the 21 face
# landmarks already kept -- no dropped landmark is reintroduced.
#
# forehead, nose tip, upper lip and chin are all present. A cheek landmark is
# not: the kept set has no cheek point, and the nearest available (33 / 263,
# the outer eye corners) sit by the temples rather than the cheek, so the cheek
# location is simply unavailable at this landmark set.
HAND_TO_FACE_IDS = [9, 1, 0, 152]      # forehead, nose tip, upper lip, chin


def _semantic_groups(pose_local, face_local):
    """The four shortcut groups, as node-index pairs.

    Which wrist
    -----------
    Groups 2, 3 and 4 all attach to the *pose* wrist (landmarks 15 / 16), not
    the hand model's wrist (hand landmark 0), and consistently so.

    The decisive reason is structural, not empirical: the elbow-bypass group
    only means anything from the pose wrist, since the path it shortens is pose
    wrist -> elbow -> shoulder. Groups 2 and 3 then follow it for consistency,
    because a shortcut set that changed anchor between groups would make the
    ablation hard to read.

    The reliability argument holds on the full dataset, more strongly than the
    pilot recordings suggested. Measured over all 2,263 clips (189,162 real
    frames; dataset_stats/visibility_summary.csv), threshold 0.5:

                                        left     right
        hand block detected             78.6%    79.2%
        pose wrist visibility >= 0.5    89.8%    89.8%
        pose block detected             99.7%

    So the pose wrist is usable about 11 points more often than the hand wrist.
    The two failures overlap but are far from identical:

        pose wrist >= 0.5 when the hand IS detected       99.9%    99.7%
        pose wrist >= 0.5 when the hand is NOT detected   52.8%    52.2%
        pose wrist usable while the hand is missing       11.3%    10.9%  of frames
        neither usable                                    10.1%    10.0%  of frames
        hand detected but pose wrist low                   0.1%     0.2%  of frames

    The pose wrist is almost never worse than the hand wrist and fills in for
    about half the frames where the hand detector loses the hand. (The first
    pilot, P_09 alone, gave 71.9% / 61.0% hand detection and a margin of only 3
    to 8 points; P_09 is among the signers with the poorest hand visibility.)

    It also is never zeroed while a pose is found -- it carries a
    low-confidence estimate rather than nothing -- so with the trust channel in
    place the model can discount it rather than aggregate a zero.

    A missing hand is not always a detector failure: in one-handed signs the
    other hand may simply be lowered out of frame.

    Group 1 has no choice at all: fingertips exist only in the hand model, so
    those edges go dead with the hand block. That is a limitation of that group
    rather than of the wrist decision.
    """
    l_wrist = POSE_OFFSET + pose_local[POSE_L_WRIST]
    r_wrist = POSE_OFFSET + pose_local[POSE_R_WRIST]
    l_shoulder = POSE_OFFSET + pose_local[POSE_L_SHOULDER]
    r_shoulder = POSE_OFFSET + pose_local[POSE_R_SHOULDER]

    intra_hand = [
        (offset + a, offset + b)
        for offset in (LEFT_HAND_OFFSET, RIGHT_HAND_OFFSET)
        for a, b in INTRA_HAND_FINGERTIP_EDGES
    ]

    # Matched fingertips only, not all 25 cross pairs: group 1 already connects
    # fingertips within a hand, so left index -> right index (matched) ->
    # right thumb (intra-hand) puts any left fingertip 2 hops from any right
    # one. The other 20 pairs would add density without adding reach.
    inter_hand = [(l_wrist, r_wrist)] + [
        (LEFT_HAND_OFFSET + tip, RIGHT_HAND_OFFSET + tip) for tip in HAND_FINGERTIPS
    ]

    hand_to_face = [
        (wrist, FACE_OFFSET + face_local[face_id])
        for wrist in (l_wrist, r_wrist)
        for face_id in HAND_TO_FACE_IDS
    ]

    wrist_to_shoulder = [(l_wrist, l_shoulder), (r_wrist, r_shoulder)]

    return {
        "intra_hand_fingertips": intra_hand,
        "inter_hand": inter_hand,
        "hand_to_face": hand_to_face,
        "wrist_to_shoulder": wrist_to_shoulder,
    }


def edge_groups() -> dict:
    """Every edge group by name, bone edges included, as node-index pairs.

    The ablation composes from here: bone-only, one semantic group at a time,
    or all on.
    """
    pose_local = {mp_id: i for i, mp_id in enumerate(POSE_LANDMARK_IDS)}
    face_local = {mp_id: i for i, mp_id in enumerate(FACE_LANDMARK_IDS)}

    bone: List[Tuple[int, int]] = []
    bone += [(POSE_OFFSET + a, POSE_OFFSET + b) for a, b in POSE_EDGES]
    bone += [
        (FACE_OFFSET + face_local[a], FACE_OFFSET + face_local[b])
        for a, b in FACE_EDGES_BY_ID
    ]
    for offset in (LEFT_HAND_OFFSET, RIGHT_HAND_OFFSET):
        bone += [(offset + a, offset + b) for a, b in HAND_EDGES]

    chin = FACE_OFFSET + face_local[FACE_TO_SHOULDERS]
    bone += [
        (chin, POSE_OFFSET + pose_local[POSE_L_SHOULDER]),
        (chin, POSE_OFFSET + pose_local[POSE_R_SHOULDER]),
        (LEFT_HAND_OFFSET + HAND_WRIST, POSE_OFFSET + pose_local[POSE_L_WRIST]),
        (RIGHT_HAND_OFFSET + HAND_WRIST, POSE_OFFSET + pose_local[POSE_R_WRIST]),
    ]

    groups = {"bone": bone}
    groups.update(_semantic_groups(pose_local, face_local))
    return groups


def build_edges(
    intra_hand_fingertips: bool = True,
    inter_hand: bool = True,
    hand_to_face: bool = True,
    wrist_to_shoulder: bool = True,
) -> List[Tuple[int, int]]:
    """Undirected edges as node-index pairs. No self-loops -- GCN adds those.

    Bone edges are always included. Each semantic group toggles independently,
    so the topology ablation can run bone-only, each group alone, or all on.
    All four default to on, which is the setting for the main grid.
    """
    groups = edge_groups()
    enabled = {
        "intra_hand_fingertips": intra_hand_fingertips,
        "inter_hand": inter_hand,
        "hand_to_face": hand_to_face,
        "wrist_to_shoulder": wrist_to_shoulder,
    }
    edges = list(groups["bone"])
    for name, on in enabled.items():
        if on:
            edges += groups[name]
    return edges


def build_adjacency(edges: List[Tuple[int, int]] | None = None, n_nodes: int = N_NODES) -> torch.Tensor:
    """Binary, symmetric [V, V] adjacency with a zero diagonal.

    Self-loops are deliberately absent: GCN forms A~ = A + I itself, and adding
    them here would double the diagonal.
    """
    if edges is None:
        edges = build_edges()
    A = torch.zeros(n_nodes, n_nodes, dtype=torch.float32)
    for i, j in edges:
        A[i, j] = A[j, i] = 1.0
    return A


def normalize_adjacency(A: torch.Tensor) -> torch.Tensor:
    """A_hat = D~^-1/2 (A + I) D~^-1/2, Kipf & Welling's propagation rule.

    Self-loops are added *before* the degrees are computed. Normalising first
    and adding I afterwards gives a different matrix -- the diagonal ends up
    unscaled -- and nothing about the result looks wrong, so the ordering is
    asserted in the tests rather than trusted.
    """
    A_tilde = A + torch.eye(A.shape[0], dtype=A.dtype, device=A.device)
    d_inv_sqrt = A_tilde.sum(dim=1).pow(-0.5)
    return d_inv_sqrt.unsqueeze(1) * A_tilde * d_inv_sqrt.unsqueeze(0)
