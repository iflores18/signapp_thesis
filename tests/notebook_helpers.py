"""Run the data pipeline's own notebook code inside tests.

Tests that check what the pipeline produces execute the notebook's cells rather
than re-implementing them, so they test the code that actually runs. Shared by
test_trust_channel.py and test_data.py.
"""

import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

REPO = Path(__file__).resolve().parent.parent
NOTEBOOK = REPO / "data_pipeline.ipynb"


def notebook_cell(marker):
    """Source of the first code cell containing `marker`."""
    nbk = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    for cell in nbk["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] == "code" and marker in src:
            return src
    raise AssertionError(f"no notebook cell contains {marker!r}")


def notebook_namespace():
    """Section 2a's definitions (landmark lists, channel count, column slices),
    without importing MediaPipe."""
    src = notebook_cell("def extract_keypoints")
    src = src[: src.index("def extract_keypoints")]
    src = src.replace("import mediapipe as mp", "").replace(
        "mp_holistic = mp.solutions.holistic", ""
    )
    ns = {}
    exec(compile(src, "<nb-defs>", "exec"), ns)
    return ns


def load_pipeline(nb):
    """The notebook's extract_keypoints (2a), normalize_sequence (5) and the
    section 8 definitions, including to_nodes as section 8 binds it."""
    ns = dict(nb)
    src = notebook_cell("def extract_keypoints")
    body = src[src.index("def extract_keypoints"):]
    exec(compile(body[: body.index("\nprint(")], "<nb-extract>", "exec"), ns)
    src = notebook_cell("def normalize_sequence")
    exec(compile(src[src.index("def normalize_sequence"): src.index("for row in splits_df")],
                 "<nb-normalize>", "exec"), ns)
    src = notebook_cell("# Graph node layout")
    exec(compile(src[: src.index("for split in")], "<nb-nodes>", "exec"), ns)
    return ns


def fake_results(rng, pose=True, face=True, left=True, right=True):
    """Stand-in for a MediaPipe Holistic result with the attributes
    extract_keypoints reads. Face and hand landmarks carry visibility 0.0, as
    the real build does, so a wrong trust source would show up as 0."""

    def landmarks(n, with_visibility):
        return NS(landmark=[
            NS(x=float(a), y=float(b), z=float(c),
               visibility=float(rng.uniform()) if with_visibility else 0.0)
            for a, b, c in rng.uniform(0.1, 0.9, size=(n, 3))
        ])

    return NS(
        pose_landmarks=landmarks(33, True) if pose else None,
        face_landmarks=landmarks(468, False) if face else None,
        left_hand_landmarks=landmarks(21, False) if left else None,
        right_hand_landmarks=landmarks(21, False) if right else None,
    )


BLOCKS = ("POSE", "FACE", "LEFT_HAND", "RIGHT_HAND")
DETECTION_CASES = [
    dict(),
    dict(left=False),
    dict(right=False),
    dict(face=False),
    dict(pose=False),
    dict(pose=False, face=False, left=False, right=False),
]

# (clip path, split, n_frames). Two signers and two classes; train holds a
# clip shorter and a clip longer than the others so padding is never vacuous.
# Train's signer order (P_01, P_02, P_02 after section 3 sorts by label) is
# deliberately not a palindrome, so a reversed or shuffled signer list shows.
DEFAULT_SPEC = [
    ("P_01/sign_0/clip_0", "train", 3),
    ("P_02/sign_1/clip_1", "train", 7),
    ("P_02/sign_0/clip_2", "train", 5),
    ("P_02/sign_1/clip_3", "val", 4),
    ("P_01/sign_0/clip_4", "test", 6),
]


def write_split_dataset(pipeline, tmp_path, spec=DEFAULT_SPEC, seed=2):
    """Produce a split_dataset/ directory the way the pipeline does.

    Frames come from the real extract_keypoints (on fake MediaPipe results,
    with blocks dropping out as in real clips) and the real normalize_sequence.
    splits.csv and the labels in split_config.json are written as section 3
    writes them; section 6 itself is then executed from the notebook.

    Returns (out_dir, sequences): sequences maps clip path to the normalised
    [T, FEATURE_DIM] array that went into section 6.
    """
    import pandas as pd

    rng = np.random.default_rng(seed)
    seq_dir, out_dir = tmp_path / "sequences_normalized", tmp_path / "split_dataset"
    out_dir.mkdir()
    rows, sequences = [], {}
    for i, (clip, split, n_frames) in enumerate(spec):
        frames = [
            pipeline["extract_keypoints"](
                fake_results(rng, **DETECTION_CASES[(i + t) % len(DETECTION_CASES)])
            )
            for t in range(n_frames)
        ]
        sequence = pipeline["normalize_sequence"](np.stack(frames).astype(np.float32))
        path = (seq_dir / clip).with_suffix(".npy")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, sequence)
        sequences[clip] = sequence
        rows.append({"clip": clip, "label": clip.split("/")[1], "n_frames": n_frames,
                     "split": split})

    # section 3's output: sorted manifest, labels in sorted order
    splits_df = pd.DataFrame(rows).sort_values(["split", "label", "clip"]).reset_index(drop=True)
    splits_df.to_csv(out_dir / "splits.csv", index=False)
    labels = sorted({r["label"] for r in rows})
    (out_dir / "split_config.json").write_text(json.dumps({"labels": labels}), encoding="utf-8")

    # section 4 re-reads the manifest; section 6 is run as written
    ns = dict(pipeline, json=json, splits_df=pd.read_csv(out_dir / "splits.csv"),
              DIR_SEQUENCES_NORM=seq_dir, DIR_DATASET=out_dir)
    exec(compile(notebook_cell("MAX_LEN = int("), "<nb-pad>", "exec"), ns)
    return out_dir, sequences
