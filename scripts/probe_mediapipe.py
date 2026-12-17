"""Probe the MediaPipe Holistic facts that section 2a of the pipeline rests on.

The trust channel's design depends on what this MediaPipe build actually fills
in, not on its documentation. This script records it on a fixed sample of real
frames, run exactly as section 2b runs it (legacy `mp.solutions.holistic`,
static_image_mode=True, default options), so the findings can be re-checked
whenever the mediapipe version changes.

    python scripts/probe_mediapipe.py probe <frames_dir> <out_prefix>
    python scripts/probe_mediapipe.py compare <prefix_a> <prefix_b>

`probe` writes <out_prefix>.json (summary findings) and <out_prefix>.npz (every
coordinate and score, per frame and block, NaN where a block is missing).
`compare` reports every difference between two probes: the findings, which
blocks were detected on which frames, and how far the coordinates moved.

Findings checked (section 2a):
  * `presence` is never populated (HasField false everywhere, values 0.0)
  * `visibility` is populated for pose landmarks only
  * face and hands are whole blocks: all landmarks present, or the block is None
  * landmark counts: pose 33, face 468, each hand 21
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

BLOCKS = {"pose": 33, "face": 468, "left_hand": 21, "right_hand": 21}


def sample_frames(frames_dir: Path, n_clips: int, per_clip: int):
    """A deterministic sample: n_clips clips spread over the sorted clip list,
    per_clip frames spread evenly over each clip."""
    clips = sorted({p.parent for p in frames_dir.rglob("*.jpg")})
    step = max(1, len(clips) // n_clips)
    frames = []
    for clip in clips[::step][:n_clips]:
        paths = sorted(clip.glob("*.jpg"))
        idx = np.linspace(0, len(paths) - 1, num=min(per_clip, len(paths))).round().astype(int)
        frames += [paths[i] for i in sorted(set(idx))]
    return frames


def probe(frames_dir: Path, out_prefix: Path, n_clips: int, per_clip: int) -> None:
    import cv2
    import mediapipe as mp

    frames = sample_frames(frames_dir, n_clips, per_clip)
    coords = {b: np.full((len(frames), n, 3), np.nan, np.float32) for b, n in BLOCKS.items()}
    vis = {b: np.full((len(frames), n), np.nan, np.float32) for b, n in BLOCKS.items()}
    pres = {b: np.full((len(frames), n), np.nan, np.float32) for b, n in BLOCKS.items()}
    stats = {b: {"detected": 0, "counts": set(), "has_visibility": 0, "has_presence": 0,
                 "landmarks_seen": 0, "presence_nonzero": 0, "visibility_nonzero": 0}
             for b in BLOCKS}

    with mp.solutions.holistic.Holistic(static_image_mode=True) as holistic:
        for i, path in enumerate(frames):
            # np.fromfile + imdecode: cv2.imread fails on non-ASCII paths on Windows
            image = cv2.cvtColor(cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR),
                                 cv2.COLOR_BGR2RGB)
            results = holistic.process(image)
            for block in BLOCKS:
                lms = getattr(results, f"{block}_landmarks")
                if lms is None:
                    continue
                s = stats[block]
                s["detected"] += 1
                s["counts"].add(len(lms.landmark))
                for j, lm in enumerate(lms.landmark):
                    s["landmarks_seen"] += 1
                    s["has_visibility"] += lm.HasField("visibility")
                    s["has_presence"] += lm.HasField("presence")
                    s["visibility_nonzero"] += lm.visibility != 0.0
                    s["presence_nonzero"] += lm.presence != 0.0
                    coords[block][i, j] = (lm.x, lm.y, lm.z)
                    vis[block][i, j] = lm.visibility
                    pres[block][i, j] = lm.presence

    n = len(frames)
    summary = {
        "mediapipe_version": mp.__version__,
        "n_frames": n,
        "frames": [str(p.relative_to(frames_dir)).replace("\\", "/") for p in frames],
        "blocks": {
            b: {
                "detection_rate": s["detected"] / n,
                "landmark_counts": sorted(s["counts"]),
                "visibility_hasfield_fraction": s["has_visibility"] / max(1, s["landmarks_seen"]),
                "presence_hasfield_fraction": s["has_presence"] / max(1, s["landmarks_seen"]),
                "visibility_nonzero_fraction": s["visibility_nonzero"] / max(1, s["landmarks_seen"]),
                "presence_nonzero_fraction": s["presence_nonzero"] / max(1, s["landmarks_seen"]),
            }
            for b, s in stats.items()
        },
    }
    summary["findings"] = findings(summary)
    Path(f"{out_prefix}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez_compressed(f"{out_prefix}.npz",
                        **{f"{b}_xyz": coords[b] for b in BLOCKS},
                        **{f"{b}_visibility": vis[b] for b in BLOCKS},
                        **{f"{b}_presence": pres[b] for b in BLOCKS})
    print(json.dumps({k: summary[k] for k in ("mediapipe_version", "n_frames", "findings")}, indent=2))


def findings(summary: dict) -> dict:
    """The section 2a statements, each as true / false on this probe."""
    b = summary["blocks"]
    return {
        "presence_never_populated": all(
            b[k]["presence_hasfield_fraction"] == 0 and b[k]["presence_nonzero_fraction"] == 0
            for k in BLOCKS),
        "visibility_pose_only": (
            b["pose"]["visibility_hasfield_fraction"] == 1
            and all(b[k]["visibility_hasfield_fraction"] == 0 and b[k]["visibility_nonzero_fraction"] == 0
                    for k in ("face", "left_hand", "right_hand"))),
        "blocks_whole_or_none": all(
            b[k]["landmark_counts"] in ([], [n]) for k, n in BLOCKS.items()),
        "landmark_counts": {k: b[k]["landmark_counts"] for k in BLOCKS},
    }


def compare(prefix_a: str, prefix_b: str) -> int:
    a = json.loads(Path(f"{prefix_a}.json").read_text(encoding="utf-8"))
    b = json.loads(Path(f"{prefix_b}.json").read_text(encoding="utf-8"))
    if a["frames"] != b["frames"]:
        print("the two probes used different frames; not comparable")
        return 2
    na, nb = np.load(f"{prefix_a}.npz"), np.load(f"{prefix_b}.npz")
    print(f"{a['mediapipe_version']} vs {b['mediapipe_version']} on {a['n_frames']} frames\n")

    changed = 0
    print("findings:")
    for key in a["findings"]:
        same = a["findings"][key] == b["findings"][key]
        changed += not same
        print(f"  {key:28s} {a['findings'][key]!s:>8} -> {b['findings'][key]!s:<8} {'' if same else '  <-- CHANGED'}")

    print("\nper block:")
    for block in BLOCKS:
        xa, xb = na[f"{block}_xyz"], nb[f"{block}_xyz"]
        det_a, det_b = ~np.isnan(xa[:, 0, 0]), ~np.isnan(xb[:, 0, 0])
        both = det_a & det_b
        line = (f"  {block:10s} detected {det_a.sum():3d} -> {det_b.sum():3d} frames; "
                f"disagree on {int((det_a != det_b).sum())}")
        if both.any():
            d = np.abs(xa[both] - xb[both])
            line += (f"; |dxyz| mean {np.nanmean(d):.2e} max {np.nanmax(d):.2e}"
                     f" (x,y max {np.nanmax(d[..., :2]):.2e})")
            if block == "pose":
                dv = np.abs(na["pose_visibility"][both] - nb["pose_visibility"][both])
                line += f"; |dvisibility| mean {np.nanmean(dv):.2e} max {np.nanmax(dv):.2e}"
        print(line)
        for key in ("detection_rate", "landmark_counts", "visibility_hasfield_fraction",
                    "presence_hasfield_fraction"):
            if a["blocks"][block][key] != b["blocks"][block][key]:
                print(f"      {key}: {a['blocks'][block][key]} -> {b['blocks'][block][key]}")
    return 1 if changed else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("probe")
    p.add_argument("frames_dir", type=Path)
    p.add_argument("out_prefix")
    p.add_argument("--clips", type=int, default=25)
    p.add_argument("--per-clip", type=int, default=8)
    c = sub.add_parser("compare")
    c.add_argument("prefix_a")
    c.add_argument("prefix_b")
    args = parser.parse_args(argv)
    if args.command == "probe":
        probe(args.frames_dir, args.out_prefix, args.clips, args.per_clip)
        return 0
    return compare(args.prefix_a, args.prefix_b)


if __name__ == "__main__":
    sys.exit(main())
