"""scripts/dataset_stats.py: the detection and visibility rates, on a tiny
dataset whose trust values are set by hand."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models.graph import LEFT_HAND_OFFSET, RIGHT_HAND_OFFSET

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "dataset_stats.py"
spec = importlib.util.spec_from_file_location("dataset_stats", SCRIPT)
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)

L_ELBOW, L_WRIST, L_SHOULDER = 2, 4, 0


def trust_col(node):
    return node * 4 + 3


@pytest.fixture
def dataset(tmp_path):
    """Two clips. Clip A (4 real frames + 2 padded): left elbow low in frames
    0-1 (wrist and shoulder fine) and in frame 3 (wrist low too); left hand
    missing in frames 2-3, with the pose wrist visible in frame 2 only. Clip B
    (2 frames): everything visible and detected."""
    X = np.zeros((2, 6, 300), dtype=np.float32)
    X[:, :, trust_col(1)] = 1.0                      # right shoulder (keeps pose "detected")
    for frames, clip in ((range(4), 0), (range(2), 1)):
        for t in frames:
            for node in range(12):
                X[clip, t, trust_col(node)] = 1.0
            X[clip, t, trust_col(12)] = 1.0          # face
            X[clip, t, trust_col(LEFT_HAND_OFFSET)] = 1.0
            X[clip, t, trust_col(RIGHT_HAND_OFFSET)] = 1.0
    X[0, 0:2, trust_col(L_ELBOW)] = 0.2              # elbow low, wrist + shoulder fine
    X[0, 2:4, trust_col(LEFT_HAND_OFFSET)] = 0.0     # left hand missing
    X[0, 3, trust_col(L_WRIST)] = 0.1                # ... and the pose wrist low in frame 3
    X[0, 3, trust_col(L_ELBOW)] = 0.3                # elbow low too, but so is the wrist
    lengths = np.array([4, 2])
    clips = np.array(["P_01/a/x", "P_02/a/y"])
    for split, rows in (("train", [0]), ("val", [1]), ("test", [])):
        np.savez(tmp_path / f"{split}.npz", X=X[rows], y=np.zeros(len(rows), int),
                 lengths=lengths[rows], clips=clips[rows])
    return tmp_path


def test_rates_count_real_frames_only(dataset):
    frames = stats.frame_trust(dataset)
    assert len(frames) == 6, "padded frames must not be counted"
    r = stats.frame_rates(frames)
    assert r["L_elbow_visible"] == pytest.approx(3 / 6)
    assert r["L_elbow_low_wrist_shoulder_ok"] == pytest.approx(2 / 6)
    assert r["L_hand_detected"] == pytest.approx(4 / 6)
    assert r["L_wrist_visible_when_hand_missing"] == pytest.approx(1 / 2)
    assert r["L_wrist_fills_in_for_hand"] == pytest.approx(1 / 6)
    assert r["L_neither_wrist_nor_hand"] == pytest.approx(1 / 6)
    assert r["R_hand_detected"] == 1.0 and r["neither_hand"] == 0.0
    assert r["both_hands"] == pytest.approx(4 / 6)


def test_tables_split_by_signer_and_clip(dataset):
    frames = stats.frame_trust(dataset)
    clips = pd.DataFrame({"clip_id": ["P_01/a/x", "P_02/a/y"], "signer": ["P_01", "P_02"],
                          "sign": ["a", "a"], "resolution": ["854x480", "1920x1080"]})
    summary, by_signer, by_clip = stats.visibility_tables(frames, clips)
    assert by_signer.loc["P_02", "L_elbow_visible"] == 1.0
    assert by_signer.loc["P_01", "L_elbow_visible"] == pytest.approx(1 / 4)
    assert by_clip.loc["P_01/a/x", "resolution"] == "854x480"
    assert by_clip.loc["P_01/a/x", "frames"] == 4
    assert summary.set_index("metric").loc["frames", "value"] == 6
