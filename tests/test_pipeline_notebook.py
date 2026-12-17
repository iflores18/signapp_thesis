"""data_pipeline.ipynb sections 1 and 2b: rotation, and resuming a long run.

Sections 1 and 2b are executed from the notebook on tiny synthetic videos in a
temp folder, so these test the code that actually runs.
"""

import json
import os

import cv2
import numpy as np
import pytest

from tests.notebook_helpers import notebook_cell

FRAMES_DONE, KEYPOINTS_DONE = "_frames_done.json", "_keypoints_done.json"


def test_section_1_applies_rotation_metadata():
    """Phone clips carry a rotation note (445 clips at 180 degrees in
    videos_dataset). OpenCV ignores it unless CAP_PROP_ORIENTATION_AUTO is set,
    and MediaPipe then returns inverted skeletons without any error. Section 1
    must enable it on every capture before reading, and check that it took."""
    src = notebook_cell("cv2.VideoCapture")
    enable = src.index("cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)")
    assert src.index("cv2.VideoCapture(") < enable < src.index("cap.read()")
    assert "cap.get(cv2.CAP_PROP_ORIENTATION_AUTO) != 1" in src


def test_paths_point_at_the_full_dataset():
    src = notebook_cell("DIR_VIDEOS = ")
    assert 'DIR_VIDEOS = Path(r"C:\\Users\\isabe\\signapp\\videos_dataset")' in src
    assert f'FRAMES_DONE = "{FRAMES_DONE}"' in src and f'KEYPOINTS_DONE = "{KEYPOINTS_DONE}"' in src


# --- resuming ----------------------------------------------------------------------


def write_video(path, n_frames, seed=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    assert writer.isOpened(), "no mp4v encoder in this OpenCV build"
    rng = np.random.default_rng(seed)
    for _ in range(n_frames):
        writer.write(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8))
    writer.release()


@pytest.fixture
def dirs(tmp_path):
    videos = tmp_path / "videos"
    write_video(videos / "P_01" / "a_veces" / "a_veces01_1.mp4", 4, seed=1)
    write_video(videos / "P_02" / "cuidado" / "cuidado02_1.mp4", 3, seed=2)
    return {"DIR_VIDEOS": videos, "DIR_FRAMES": tmp_path / "frames",
            "DIR_KEYPOINTS": tmp_path / "keypoints"}


def run_section_1(dirs):
    ns = {**dirs, "VIDEO_EXTENSIONS": {".mp4", ".avi", ".mov", ".mkv"},
          "FRAMES_DONE": FRAMES_DONE, "print": lambda *a, **k: None}
    exec(compile(notebook_cell("cv2.VideoCapture"), "<section-1>", "exec"), ns)
    return ns["skipped"]


@pytest.fixture(scope="module")
def section_2a():
    """Section 2a as the notebook runs it (MediaPipe imported)."""
    src = notebook_cell("def extract_keypoints")
    ns = {"print": lambda *a, **k: None}
    exec(compile(src, "<section-2a>", "exec"), ns)
    return ns


def run_section_2b(dirs, section_2a):
    ns = {**section_2a, **dirs, "FRAMES_DONE": FRAMES_DONE, "KEYPOINTS_DONE": KEYPOINTS_DONE,
          "print": lambda *a, **k: None}
    exec(compile(notebook_cell("frame_dirs = sorted"), "<section-2b>", "exec"), ns)
    return ns["skipped"]


def clip_dir(root, signer="P_01", gloss="a_veces", clip="a_veces01_1"):
    return root / signer / gloss / clip


def mtimes(folder, pattern):
    return {p.name: p.stat().st_mtime_ns for p in sorted(folder.glob(pattern))}


def test_section_1_skips_finished_clips_and_redoes_the_rest(dirs):
    assert run_section_1(dirs) == 0
    first = clip_dir(dirs["DIR_FRAMES"])
    assert len(list(first.glob("*.jpg"))) == 4
    marker = json.loads((first / FRAMES_DONE).read_text(encoding="utf-8"))
    assert marker["frames"] == 4 and marker["source"]["file"] == "a_veces01_1.mp4"
    before = mtimes(first, "*.jpg")

    assert run_section_1(dirs) == 2                       # everything done: nothing rewritten
    assert mtimes(first, "*.jpg") == before

    # an interrupted clip: no marker, plus a leftover frame that must not survive
    second = clip_dir(dirs["DIR_FRAMES"], "P_02", "cuidado", "cuidado02_1")
    (second / FRAMES_DONE).unlink()
    (second / "cuidado02_1_00099.jpg").write_bytes(b"leftover")
    assert run_section_1(dirs) == 1
    assert sorted(p.name for p in second.glob("*.jpg")) == [f"cuidado02_1_{i:05d}.jpg" for i in range(3)]
    assert (second / FRAMES_DONE).exists()
    assert mtimes(first, "*.jpg") == before


def test_section_1_redoes_a_clip_whose_video_changed(dirs):
    run_section_1(dirs)
    video = dirs["DIR_VIDEOS"] / "P_01" / "a_veces" / "a_veces01_1.mp4"
    write_video(video, 2, seed=9)                         # re-recorded: fewer frames
    os.utime(video, ns=(video.stat().st_atime_ns, video.stat().st_mtime_ns + 10**9))
    assert run_section_1(dirs) == 1
    first = clip_dir(dirs["DIR_FRAMES"])
    assert len(list(first.glob("*.jpg"))) == 2            # old frames 2 and 3 removed
    assert json.loads((first / FRAMES_DONE).read_text(encoding="utf-8"))["frames"] == 2


def test_section_2b_skips_finished_clips_and_redoes_stale_ones(dirs, section_2a):
    run_section_1(dirs)
    assert run_section_2b(dirs, section_2a) == 0
    first = clip_dir(dirs["DIR_KEYPOINTS"])
    assert len(list(first.glob("*.npy"))) == 4
    assert np.load(next(first.glob("*.npy"))).shape == (section_2a["FEATURE_DIM"],)
    before = mtimes(first, "*.npy")

    assert run_section_2b(dirs, section_2a) == 2
    assert mtimes(first, "*.npy") == before

    # keypoints from another layout or version (like the old 237-value files)
    marker = first / KEYPOINTS_DONE
    stale = json.loads(marker.read_text(encoding="utf-8"))
    marker.write_text(json.dumps({**stale, "feature_dim": 237}), encoding="utf-8")
    (first / "a_veces01_1_00099.npy").write_bytes(b"leftover")
    assert run_section_2b(dirs, section_2a) == 1
    assert len(list(first.glob("*.npy"))) == 4
    assert json.loads(marker.read_text(encoding="utf-8")) == stale


def test_section_2b_redoes_keypoints_when_frames_were_re_extracted(dirs, section_2a):
    run_section_1(dirs)
    run_section_2b(dirs, section_2a)
    video = dirs["DIR_VIDEOS"] / "P_01" / "a_veces" / "a_veces01_1.mp4"
    write_video(video, 3, seed=7)
    os.utime(video, ns=(video.stat().st_atime_ns, video.stat().st_mtime_ns + 10**9))
    run_section_1(dirs)
    assert run_section_2b(dirs, section_2a) == 1          # the other clip is skipped
    assert len(list(clip_dir(dirs["DIR_KEYPOINTS"]).glob("*.npy"))) == 3


def test_non_ascii_clip_names_are_extracted(dirs, section_2a):
    """"Buenos días.mov" (a combining accent) lost every frame: cv2.imwrite
    and cv2.imread silently fail on non-ASCII paths on Windows. Both sections
    must handle such a name end to end."""
    name = "Buenos días"
    write_video(dirs["DIR_VIDEOS"] / "P_32" / "buenos_dias" / f"{name}.mp4", 3, seed=5)
    run_section_1(dirs)
    frames = clip_dir(dirs["DIR_FRAMES"], "P_32", "buenos_dias", name)
    assert len(list(frames.glob("*.jpg"))) == 3
    run_section_2b(dirs, section_2a)
    keypoints = clip_dir(dirs["DIR_KEYPOINTS"], "P_32", "buenos_dias", name)
    assert len(list(keypoints.glob("*.npy"))) == 3
    assert (keypoints / KEYPOINTS_DONE).exists()


def test_a_marker_over_missing_files_is_redone(dirs, section_2a):
    """The failure that hid the lost clip: a completion marker with no frames
    behind it. Both sections must check the files, not just the marker."""
    run_section_1(dirs)
    run_section_2b(dirs, section_2a)
    frames = clip_dir(dirs["DIR_FRAMES"])
    for jpg in frames.glob("*.jpg"):
        jpg.unlink()                                      # marker stays, frames gone
    assert run_section_1(dirs) == 1
    assert len(list(frames.glob("*.jpg"))) == 4

    keypoints = clip_dir(dirs["DIR_KEYPOINTS"])
    next(keypoints.glob("*.npy")).unlink()                # marker stays, one file gone
    assert run_section_2b(dirs, section_2a) == 1
    assert len(list(keypoints.glob("*.npy"))) == 4


def test_section_2b_refuses_half_extracted_frames(dirs, section_2a):
    run_section_1(dirs)
    (clip_dir(dirs["DIR_FRAMES"]) / FRAMES_DONE).unlink()
    with pytest.raises(RuntimeError, match="run section 1 to completion"):
        run_section_2b(dirs, section_2a)
