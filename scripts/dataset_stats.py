"""Save the dataset's distribution as CSV tables and charts, and the signer folds.

    .venv/Scripts/python scripts/dataset_stats.py

Reads the pipeline's final dataset (split_dataset/{train,val,test}.npz and
split_config.json) and, when present, the per-video probe that
dataset_analysis.ipynb caches (analysis_cache/video_probe.csv) for frame rate,
resolution, codec and rotation; videos the cache does not cover are read from
videos_dataset/ directly. Writes to dataset_stats/ in the repository:

    clips.csv                one row per clip: signer, sign, frames, duration,
                             fps, resolution, orientation, codec, rotation,
                             file size, signer group
    signer_by_sign.csv       clip counts, signers x signs, with totals
    signs.csv                clips, signers and frame statistics per sign
    signers.csv              clips, signs covered and frame statistics per signer
    groups.csv               signer groups x signs: clip counts
    folds.csv                per fold and role (train / val / test): signers and clips
    folds.json               the signer-group folds training reads (folds.py)
    visibility_summary.csv   detection and visibility rates over all real frames
                             (the evidence behind the graph's shortcut edges)
    visibility_by_signer.csv the same per signer
    visibility_by_clip.csv   the same per clip, with resolution and fps
    figures/*.png            charts of the above

folds.json is written only if it does not exist yet (or with --rebuild-folds):
once training runs depend on it, it must not change silently. If it exists, the
script checks that it still covers exactly the signers in the data.
"""

import argparse
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from folds import N_FOLDS, ROLES, build_folds, load_folds  # noqa: E402
from models.graph import FACE_OFFSET, LEFT_HAND_OFFSET, RIGHT_HAND_OFFSET  # noqa: E402

SPLITS = ("train", "val", "test")

# Reference palette (dataviz skill, references/palette.md), light mode.
SURFACE, TEXT, TEXT_2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def load_clips(dataset_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    config = json.loads((dataset_dir / "split_config.json").read_text(encoding="utf-8"))
    labels = list(config["labels"])
    rows = []
    for split in SPLITS:
        with np.load(dataset_dir / f"{split}.npz") as data:
            for clip, y, n in zip(data["clips"], data["y"], data["lengths"]):
                clip = str(clip)
                rows.append({"clip_id": clip, "signer": clip.split("/")[0], "sign": labels[int(y)],
                             "label_index": int(y), "n_frames": int(n), "pipeline_split": split})
    return pd.DataFrame(rows).sort_values("clip_id").reset_index(drop=True), labels


def probe_video(clip_id: str, videos_dir: Path) -> list:
    """[rel_path, codec, fps, upright width, upright height, bytes, rotation] for
    the video behind one clip id, read with OpenCV as dataset_analysis does."""
    import cv2

    folder = videos_dir / Path(clip_id).parent
    stem = Path(clip_id).name
    matches = [p for p in folder.glob("*") if nfc(p.stem) == nfc(stem)] if folder.exists() else []
    if len(matches) != 1:
        return [None] * 7
    path = matches[0]
    cap = cv2.VideoCapture(str(path))
    try:
        rotation = int(cap.get(cv2.CAP_PROP_ORIENTATION_META) or 0) % 360
        width, height = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join(chr((fourcc >> 8 * k) & 0xFF) for k in range(4)).strip().lower() or None
        fps = cap.get(cv2.CAP_PROP_FPS)
    finally:
        cap.release()
    if rotation in (90, 270):
        width, height = height, width
    rel = path.relative_to(videos_dir).as_posix()
    return [rel, {"hvc1": "hevc", "hev1": "hevc", "avc1": "h264"}.get(codec, codec),
            fps, width, height, path.stat().st_size, rotation]


def add_video_properties(clips: pd.DataFrame, probe_path: Path, videos_dir: Path) -> pd.DataFrame:
    if not probe_path.exists():
        print(f"no {probe_path}: every video is read directly")
        probe = pd.DataFrame(columns=["rel_path", "codec", "fps", "width", "height",
                                      "size_bytes", "rotation_meta"])
    else:
        probe = pd.read_csv(probe_path)
    probe["key"] = [nfc(str(Path(p).with_suffix("")).replace("\\", "/")) for p in probe["rel_path"]]
    probe = probe.drop_duplicates("key")
    rotation = probe["rotation_meta"].fillna(0).astype(int) % 360
    quarter = rotation.isin([90, 270])
    probe["width_upright"] = np.where(quarter, probe["height"], probe["width"])
    probe["height_upright"] = np.where(quarter, probe["width"], probe["height"])
    keep = probe[["key", "rel_path", "codec", "fps", "width_upright", "height_upright",
                  "size_bytes"]].assign(rotation=rotation)
    clips = clips.assign(key=[nfc(c) for c in clips["clip_id"]]).merge(keep, on="key", how="left")
    missing = clips.index[clips["rel_path"].isna()]
    if len(missing):
        # Videos replaced after the probe ran (P_31's, re-exported 2026-12-13):
        # read the same properties straight from the file.
        print(f"{len(missing)} clips not in {probe_path.name}; reading their videos directly")
        for i in missing:
            clips.loc[i, ["rel_path", "codec", "fps", "width_upright", "height_upright",
                          "size_bytes", "rotation"]] = probe_video(clips.at[i, "key"], videos_dir)
    if clips["rel_path"].isna().any():
        print(f"warning: no video found for {clips['rel_path'].isna().sum()} clips")
    clips = clips.drop(columns="key").rename(columns={"rel_path": "video_file",
                                                      "width_upright": "width",
                                                      "height_upright": "height"})
    clips["duration_s"] = (clips["n_frames"] / clips["fps"]).round(3)
    clips["orientation"] = np.select(
        [clips["height"] > clips["width"], clips["height"] < clips["width"]],
        ["portrait", "landscape"], default="square")
    clips.loc[clips["width"].isna(), "orientation"] = None
    clips["resolution"] = [f"{int(w)}x{int(h)}" if pd.notna(w) else None
                           for w, h in zip(clips["width"], clips["height"])]
    clips["size_mb"] = (clips["size_bytes"] / 1e6).round(3)
    return clips.drop(columns="size_bytes")


# --- detection and visibility ----------------------------------------------------
#
# Read from the trust channel the model receives (channel 3 of every node, which
# section 5 leaves untouched): per-landmark MediaPipe visibility for pose, a
# 1/0 block-detected flag for face and hands. Pose nodes 0-11 are MediaPipe pose
# landmarks 11-22; left / right are MediaPipe's labels.

VISIBLE = 0.5   # the visibility threshold for "usable"
POSE_NODES = {"L_shoulder": 0, "R_shoulder": 1, "L_elbow": 2, "R_elbow": 3,
              "L_wrist": 4, "R_wrist": 5}


def frame_trust(dataset_dir: Path) -> pd.DataFrame:
    """One row per real frame: pose visibilities and block-detected flags."""
    parts = []
    for split in SPLITS:
        with np.load(dataset_dir / f"{split}.npz") as data:
            X, lengths, clip_ids = data["X"], data["lengths"], data["clips"]
        trust = X[..., 3::4]                                   # [clips, T, 75 nodes]
        for i, clip in enumerate(clip_ids):
            t = trust[i, : lengths[i]]
            frame = pd.DataFrame({name: t[:, node] for name, node in POSE_NODES.items()})
            frame["pose"] = (t[:, :12] > 0).any(axis=1)
            frame["face"] = t[:, FACE_OFFSET] > 0
            frame["L_hand"] = t[:, LEFT_HAND_OFFSET] > 0
            frame["R_hand"] = t[:, RIGHT_HAND_OFFSET] > 0
            frame["clip_id"] = str(clip)
            parts.append(frame)
    frames = pd.concat(parts, ignore_index=True)
    frames["signer"] = frames["clip_id"].str.split("/").str[0]
    return frames


def frame_rates(f: pd.DataFrame) -> dict:
    """Shares of frames (0-1) for one set of frames."""
    rates = {"frames": len(f), "pose_detected": f["pose"].mean(), "face_detected": f["face"].mean(),
             "both_hands": (f["L_hand"] & f["R_hand"]).mean(),
             "neither_hand": (~f["L_hand"] & ~f["R_hand"]).mean()}
    for side in "LR":
        hand = f[f"{side}_hand"]
        wrist, elbow, shoulder = (f[f"{side}_{j}"] >= VISIBLE for j in ("wrist", "elbow", "shoulder"))
        rates.update({
            f"{side}_hand_detected": hand.mean(),
            f"{side}_shoulder_visible": shoulder.mean(),
            f"{side}_elbow_visible": elbow.mean(),
            f"{side}_wrist_visible": wrist.mean(),
            # the case the wrist-shoulder shortcut was meant for
            f"{side}_elbow_low_wrist_shoulder_ok": (~elbow & wrist & shoulder).mean(),
            # pose wrist vs hand model, the anchor of the shortcut groups
            f"{side}_wrist_visible_when_hand_missing": wrist[~hand].mean() if (~hand).any() else np.nan,
            f"{side}_wrist_fills_in_for_hand": (wrist & ~hand).mean(),
            f"{side}_neither_wrist_nor_hand": (~wrist & ~hand).mean(),
            f"{side}_hand_but_wrist_low": (~wrist & hand).mean(),
        })
    return rates


def visibility_tables(frames: pd.DataFrame, clips: pd.DataFrame):
    """(summary, by signer, by clip). Rates are shares of real frames (0-1)."""
    overall = frame_rates(frames)
    summary = pd.DataFrame({"metric": list(overall), "value": list(overall.values())})
    by_signer = pd.DataFrame({s: frame_rates(g) for s, g in frames.groupby("signer")}).T
    by_signer.index.name = "signer"
    by_clip = pd.DataFrame({c: frame_rates(g) for c, g in frames.groupby("clip_id")}).T
    by_clip.index.name = "clip_id"
    meta = clips.set_index("clip_id")[[c for c in ("signer", "sign", "resolution", "fps")
                                       if c in clips]]
    by_clip = meta.join(by_clip, how="inner")
    return summary, by_signer, by_clip


def frame_stats(group) -> pd.Series:
    n = group["n_frames"]
    return pd.Series({"clips": len(group), "frames_mean": round(n.mean(), 1),
                      "frames_median": n.median(), "frames_min": n.min(), "frames_max": n.max()})


# --- charts ---------------------------------------------------------------------


def style(plt):
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "text.color": TEXT,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
        "axes.spines.right": False, "font.size": 10, "axes.titlesize": 12,
        "axes.titleweight": "bold", "axes.titlelocation": "left",
    })


def heatmap(ax, table: pd.DataFrame, title: str, annotate):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    values = table.to_numpy(dtype=float)
    image = ax.imshow(values, cmap=cmap, aspect="auto", vmin=0)
    ax.set_xticks(range(table.shape[1]), table.columns, rotation=35, ha="right")
    ax.set_yticks(range(table.shape[0]), table.index)
    ax.grid(False)
    ax.set_xticks(np.arange(-0.5, table.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, table.shape[0]), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    threshold = values.max() * 0.55
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if annotate(values[i, j]):
                ax.text(j, i, f"{values[i, j]:.0f}", ha="center", va="center", fontsize=8,
                        color=SURFACE if values[i, j] > threshold else TEXT)
    ax.set_title(title)
    return image


def draw_figures(clips: pd.DataFrame, labels: list[str], folds: dict, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    style(plt)
    out.mkdir(parents=True, exist_ok=True)
    group_of = {s: int(g) for g, members in folds["groups"].items() for s in members}
    n_groups = len(folds["groups"])
    colors = SERIES[:n_groups]

    # 1. clips per signer, coloured by signer group
    per_signer = clips.groupby("signer").size()
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.bar(per_signer.index, per_signer.values, width=0.72, linewidth=0,
           color=[colors[group_of[s]] for s in per_signer.index])
    ax.set_ylabel("clips")
    ax.set_title(f"Clips per signer ({len(per_signer)} signers, {len(clips):,} clips)")
    ax.tick_params(axis="x", rotation=60)
    ax.grid(axis="x", visible=False)
    for x, (signer, n) in enumerate(per_signer.items()):
        if n < 80:
            ax.text(x, n + 2, str(n), ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.legend(handles=[Patch(color=colors[g], label=f"group {g}") for g in range(n_groups)],
              ncol=n_groups, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    fig.savefig(out / "clips_per_signer.png", dpi=150)
    plt.close(fig)

    # 2. signer x sign counts; only cells that differ from the usual 10 are labelled
    table = pd.crosstab(clips["signer"], clips["sign"]).reindex(columns=labels, fill_value=0)
    fig, ax = plt.subplots(figsize=(9, 10))
    image = heatmap(ax, table, "Clips per signer and sign (labelled where not 10)",
                    annotate=lambda v: v != 10)
    fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02, label="clips")
    fig.tight_layout()
    fig.savefig(out / "signer_by_sign.png", dpi=150)
    plt.close(fig)

    # 3. clips per sign
    per_sign = clips.groupby("sign").size().reindex(labels)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(per_sign.index[::-1], per_sign.values[::-1], height=0.66, color=SERIES[0], linewidth=0)
    for y, n in enumerate(per_sign.values[::-1]):
        ax.text(n + 2, y, str(n), va="center", fontsize=9, color=TEXT)
    ax.set_xlabel("clips")
    ax.set_title("Clips per sign")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out / "clips_per_sign.png", dpi=150)
    plt.close(fig)

    # 4. clip length in frames (what the model sees) and in seconds
    has_duration = "duration_s" in clips and clips["duration_s"].notna().any()
    fig, axes = plt.subplots(1, 2 if has_duration else 1, figsize=(11 if has_duration else 6, 4))
    axes = np.atleast_1d(axes)
    axes[0].hist(clips["n_frames"], bins=40, color=SERIES[0], edgecolor=SURFACE, linewidth=1)
    axes[0].axvline(clips["n_frames"].median(), color=TEXT, linewidth=1, linestyle="--")
    axes[0].set_xlabel("frames per clip")
    axes[0].set_ylabel("clips")
    axes[0].set_title(f"Clip length in frames (median {clips['n_frames'].median():.0f})")
    if has_duration:
        axes[1].hist(clips["duration_s"].dropna(), bins=40, color=SERIES[0], edgecolor=SURFACE,
                     linewidth=1)
        axes[1].axvline(clips["duration_s"].median(), color=TEXT, linewidth=1, linestyle="--")
        axes[1].set_xlabel("seconds per clip")
        axes[1].set_title(f"Clip duration (median {clips['duration_s'].median():.1f} s)")
    for ax in axes:
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(out / "clip_length.png", dpi=150)
    plt.close(fig)

    # 5. frames per clip by sign
    fig, ax = plt.subplots(figsize=(9, 4.5))
    data = [clips.loc[clips["sign"] == s, "n_frames"] for s in labels]
    ax.boxplot(data, tick_labels=labels, widths=0.5, patch_artist=True, showfliers=True,
               boxprops={"facecolor": BLUE_RAMP[1], "edgecolor": SERIES[0]},
               medianprops={"color": TEXT}, whiskerprops={"color": TEXT_2},
               capprops={"color": TEXT_2}, flierprops={"markeredgecolor": TEXT_2, "markersize": 3})
    ax.tick_params(axis="x", rotation=35)
    for tick in ax.get_xticklabels():
        tick.set_ha("right")
    ax.set_ylabel("frames per clip")
    ax.set_title("Clip length by sign")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(out / "length_by_sign.png", dpi=150)
    plt.close(fig)

    # 6. signer groups x signs (fold balance)
    groups = clips.assign(group=clips["signer"].map(group_of))
    table = pd.crosstab(groups["group"], groups["sign"]).reindex(columns=labels, fill_value=0)
    table.index = [f"group {g} ({len(folds['groups'][str(g)])} signers, {table.loc[g].sum()} clips)"
                   for g in table.index]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    image = heatmap(ax, table, "Clips per signer group and sign", annotate=lambda v: True)
    fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02, label="clips")
    fig.tight_layout()
    fig.savefig(out / "groups_by_sign.png", dpi=150)
    plt.close(fig)

    # 7. recording properties: frame rate and resolution (one chart each, one axis each)
    if "fps" in clips and clips["fps"].notna().any():
        resolution = clips["resolution"].value_counts()
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.2]})
        axes[0].hist(clips["fps"].dropna(), bins=np.arange(14.5, 61.5, 1), color=SERIES[0],
                     edgecolor=SURFACE, linewidth=0.5)
        axes[0].set_xlabel("frames per second")
        axes[0].set_ylabel("clips")
        axes[0].set_title(f"Frame rate ({(clips['fps'].round() == 30).mean():.0%} at 30 fps)")
        axes[0].grid(axis="x", visible=False)
        axes[1].barh(resolution.index[::-1], resolution.values[::-1], height=0.66,
                     color=SERIES[0], linewidth=0)
        for y, n in enumerate(resolution.values[::-1]):
            axes[1].text(n + 8, y, f"{n:,}", va="center", fontsize=8, color=TEXT)
        axes[1].set_xlabel("clips")
        axes[1].set_title("Resolution (upright, width x height)")
        axes[1].grid(axis="y", visible=False)
        fig.tight_layout()
        fig.savefig(out / "recording_properties.png", dpi=150)
        plt.close(fig)


# --- main -------------------------------------------------------------------------


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset-dir", default=str(REPO.parent / "split_dataset"))
    parser.add_argument("--probe", default=str(REPO.parent / "analysis_cache" / "video_probe.csv"))
    parser.add_argument("--videos", default=str(REPO.parent / "videos_dataset"))
    parser.add_argument("--out", default=str(REPO / "dataset_stats"))
    parser.add_argument("--rebuild-folds", action="store_true",
                        help="overwrite folds.json (changes which signers every fold uses)")
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    clips, labels = load_clips(Path(args.dataset_dir))
    if clips["clip_id"].duplicated().any():
        raise ValueError("a clip id appears in more than one split file")

    folds_path = out / "folds.json"
    if folds_path.exists() and not args.rebuild_folds:
        folds = load_folds(folds_path)
        in_folds = {s for g in folds["groups"].values() for s in g}
        if in_folds != set(clips["signer"]):
            raise ValueError(f"{folds_path} covers {sorted(in_folds ^ set(clips['signer']))} "
                             "differently from the data; rerun with --rebuild-folds (and "
                             "retrain every fold)")
        print(f"kept existing {folds_path.name}")
    else:
        folds = build_folds(clips["signer"], clips["label_index"], labels, N_FOLDS)
        folds_path.write_text(json.dumps(folds, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {folds_path.name}")
    group_of = {s: int(g) for g, members in folds["groups"].items() for s in members}

    clips = add_video_properties(clips, Path(args.probe), Path(args.videos))
    clips["signer_group"] = clips["signer"].map(group_of)
    clips["test_in_fold"] = clips["signer_group"]
    clips.to_csv(out / "clips.csv", index=False, encoding="utf-8")

    table = pd.crosstab(clips["signer"], clips["sign"]).reindex(columns=labels, fill_value=0)
    table["total"] = table.sum(axis=1)
    table.loc["total"] = table.sum(axis=0)
    table.to_csv(out / "signer_by_sign.csv", encoding="utf-8")

    signs = clips.groupby("sign").apply(frame_stats, include_groups=False).reindex(labels)
    signs.insert(1, "signers", clips.groupby("sign")["signer"].nunique().reindex(labels))
    signs.to_csv(out / "signs.csv", encoding="utf-8")

    signers = clips.groupby("signer").apply(frame_stats, include_groups=False)
    signers.insert(1, "signs_covered", clips.groupby("signer")["sign"].nunique())
    signers.insert(0, "signer_group", signers.index.map(group_of))
    signers.to_csv(out / "signers.csv", encoding="utf-8")

    groups = pd.crosstab(clips["signer_group"], clips["sign"]).reindex(columns=labels, fill_value=0)
    groups.insert(0, "signers", [" ".join(folds["groups"][str(g)]) for g in groups.index])
    groups["total"] = groups[labels].sum(axis=1)
    groups.to_csv(out / "groups.csv", encoding="utf-8")

    rows = []
    for fold, roles in folds["folds"].items():
        for role in ROLES:
            part = clips[clips["signer"].isin(roles[role])]
            rows.append({"fold": int(fold), "role": role, "n_signers": len(roles[role]),
                         "n_clips": len(part), "signers": " ".join(roles[role]),
                         **{s: int((part["sign"] == s).sum()) for s in labels}})
    pd.DataFrame(rows).to_csv(out / "folds.csv", index=False, encoding="utf-8")

    summary, by_signer, by_clip = visibility_tables(frame_trust(Path(args.dataset_dir)), clips)
    summary.to_csv(out / "visibility_summary.csv", index=False, encoding="utf-8")
    by_signer.to_csv(out / "visibility_by_signer.csv", encoding="utf-8")
    by_clip.to_csv(out / "visibility_by_clip.csv", encoding="utf-8")

    draw_figures(clips, labels, folds, out / "figures")
    print(f"{len(clips):,} clips, {clips['signer'].nunique()} signers -> {out}")


if __name__ == "__main__":
    main()
