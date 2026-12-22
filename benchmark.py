"""Inference cost of each architecture: FLOPs, batch-1 latency and peak memory,
as a function of clip length.

    python benchmark.py --device cuda:0             # all four arms on GPU 0
    python benchmark.py --device cpu --threads 1    # all four arms on 1 CPU thread
    python benchmark.py --device cpu --threads 4
    python benchmark.py --summarize                 # rebuild summary + figures only

Each arm is measured at the depth tuning chose for it (tuning/chosen_depths.json),
the depth of the main grid. --depth N2-Ls1-Lt1 measures every arm at one
explicit depth instead (with --out elsewhere, so the final numbers stay intact).

Run it with nothing else using the machine (no training on either GPU), so the
timings measure the model and not contention.

What is measured, and why this way
----------------------------------
Deployment: a phone extracts keypoints while the person signs; when the sign
ends, the model classifies the whole sequence. None of the four arms can answer
before the last frame (the BiLSTM reads backwards, the Transformer attends to
every frame, the readout pools over all frames), so the delay a user notices is
one forward pass over the full clip, at batch 1. That pass is what is measured.
MediaPipe is identical for every arm and is not part of the comparison.

Cost depends on the clip length T, and the arms scale differently (attention is
quadratic in T, the LSTM steps through T sequentially), so every metric is
measured on a grid of lengths covering the dataset (24 to 271 frames), not at
one length. The input is a random [1, T, 75, 4] tensor with every frame real:
no video is clipped or padded. Cost depends on the architecture only, not on
trained weights, fold or seed, so each arm is measured once, untrained.

    FLOPs       torch.utils.flop_counter.FlopCounterMode, convention
                FLOPs = 2 x multiply-accumulates (fvcore-style "GFLOPs" are MACs,
                half these numbers). Counted on CPU with PyTorch's fused
                Transformer fast path off, because the counter has no formula for
                the fused kernels; formulas are registered for the LSTM and CPU
                attention kernels it would otherwise count as zero, and the count
                fails if any other matrix-product kernel goes uncounted.
                Elementwise ops (activations, softmax, norms) are not counted.
    Latency     batch 1, deployed settings: deterministic algorithms OFF,
                cudnn.benchmark off, strict FP32 (TF32 off for matmuls, cuDNN
                convolutions and cuDNN RNNs), fused fast paths as PyTorch chooses.
                GPU: one pair of CUDA events per pass; CPU: perf_counter, with a
                fixed thread count. Per repeat: `warmup` untimed passes, then
                `passes` timed ones, median; reported value = median of the
                repeat medians, with their std and the list.
    Peak memory GPU only: max over repeats of torch.cuda.max_memory_allocated
                around one batch-1 forward pass, in MiB. Includes the weights;
                excludes the CUDA context and the allocator cache.
    Parameters  every parameter of the model.

Each (arm, device, threads) runs in its own subprocess, so no CUDA context,
allocator peak, thread setting or warmed-up kernel carries over between arms.

Outputs, in benchmarks/:
    cost.csv        one row per (arm, device, threads, T): the long format.
                    Re-measuring an arm replaces only that arm's rows.
    summary.csv     per (arm, device, threads): parameters, FLOPs and latency
                    at the median (79) and 95th-percentile (143) clip length,
                    latency at the longest (271), and the expected latency and
                    FLOPs over the dataset's clip lengths (dataset_stats/clips.csv).
    figures/        latency vs T per setting, FLOPs vs T.
"""

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.flop_counter import FlopCounterMode, sdpa_flop_count

from config import SPATIAL_CELLS, TEMPORAL_CELLS, Config
from tuning import CHOSEN_DEPTHS, load_chosen_depth, parse_depth
from runtime import build_model, git_info, resolve_device, resolve_path, use_strict_fp32

REPO = Path(__file__).resolve().parent
ARMS = tuple(f"{s}-{t}" for s in SPATIAL_CELLS for t in TEMPORAL_CELLS)
# 24 and 271 are the shortest and longest clips; 79 the median, 143 the 95th
# percentile (dataset_stats/clips.csv, 2,263 clips).
LENGTHS = (24, 40, 60, 79, 100, 125, 143, 175, 200, 235, 271)
REPORT_LENGTHS = {"median": 79, "p95": 143, "max": 271}
N_CLASSES = 10
V = 75
DEFAULT_COUNTS = {"cuda": (20, 100, 5), "cpu": (5, 30, 5)}   # warmup, passes, repeats
KEY = ("spatial", "temporal", "device_kind", "device_name", "threads", "T")

# Kernels that multiply matrices. If one of these runs and the counter has no
# formula for it, the FLOP count would silently miss it.
HEAVY = ("mm", "conv", "lstm", "rnn", "gru", "attention", "einsum", "linear", "matmul",
         "transformer_encoder", "multi_head")


# --- backend settings ----------------------------------------------------------------


def configure_backend(device: torch.device, threads: int | None) -> dict:
    """Deployed inference settings, applied before anything runs. Returns what
    was set, read back from torch, for the record."""
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False
    # Strict FP32, the same function training uses (runtime.use_strict_fp32).
    use_strict_fp32()
    if device.type == "cpu":
        if threads is None:
            raise ValueError("CPU timing needs a fixed --threads")
        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:          # already set in this process
            pass
    return {
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "fp32_matmul": torch.backends.cuda.matmul.fp32_precision,
        "fp32_cudnn_conv": torch.backends.cudnn.conv.fp32_precision,
        "fp32_cudnn_rnn": torch.backends.cudnn.rnn.fp32_precision,
        "mha_fastpath": torch.backends.mha.get_fastpath_enabled(),
        "threads": torch.get_num_threads() if device.type == "cpu" else None,
    }


# --- FLOPs ------------------------------------------------------------------------------


def _lstm_layer_flops(input_shape, w_ih_shape, w_hh_shape, *args, out_shape=None, **kwargs):
    """One direction of one LSTM layer (aten::mkldnn_rnn_layer): every step
    multiplies the input by W_ih [4h, in] and the state by W_hh [4h, h]."""
    steps = 1
    for s in input_shape[:-1]:          # [T, B, in], or [sum(batch_sizes), in] if packed
        steps *= s
    return 2 * steps * (w_ih_shape[0] * w_ih_shape[1] + w_hh_shape[0] * w_hh_shape[1])


def _sdpa_cpu_flops(q_shape, k_shape, v_shape, *args, out_shape=None, **kwargs):
    return sdpa_flop_count(q_shape, k_shape, v_shape)


CUSTOM_FLOPS = {
    torch.ops.aten.mkldnn_rnn_layer: _lstm_layer_flops,
    torch.ops.aten._scaled_dot_product_flash_attention_for_cpu: _sdpa_cpu_flops,
}


class _OpLog(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops[func.overloadpacket] += 1
        return func(*args, **(kwargs or {}))


def count_flops(model: torch.nn.Module, T: int, custom=None) -> dict:
    """FLOPs of one batch-1 forward pass at length T, total and by component.

    Runs on a CPU copy with the fused Transformer fast path off (the counter
    cannot see inside the fused kernel; the arithmetic is the same either way).
    Raises if a matrix-product kernel ran that the counter has no formula for."""
    import copy

    custom = CUSTOM_FLOPS if custom is None else custom
    cpu_model = copy.deepcopy(model).to("cpu").float().eval()
    x, mask = torch.randn(1, T, V, model.C_in), torch.ones(1, T, dtype=torch.bool)
    fast = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        counter = FlopCounterMode(display=False, depth=None, custom_mapping=custom)
        log = _OpLog()
        with torch.no_grad(), counter, log:
            cpu_model(x, mask)
    finally:
        torch.backends.mha.set_fastpath_enabled(fast)

    uncounted = sorted(str(op) for op in log.ops
                       if op not in counter.flop_registry
                       and any(h in str(op).lower() for h in HEAVY))
    if uncounted:
        raise RuntimeError(f"FLOPs not counted for {uncounted}: register a formula in CUSTOM_FLOPS")

    by_module = {name: sum(ops.values()) for name, ops in counter.get_flop_counts().items()}
    parts = {"spatial": 0, "temporal": 0, "seam": 0, "head": 0}
    for name, flops in by_module.items():
        bits = name.split(".")
        if len(bits) == 3 and bits[0] == "STModel" and bits[2].isdigit():
            part = {"spatial": "spatial", "temporal": "temporal",
                    "seam_proj": "seam", "seam_norm": "seam"}.get(bits[1])
            if part:
                parts[part] += flops
        elif name == "STModel.head":
            parts["head"] += flops
    total = counter.get_total_flops()
    if sum(parts.values()) != total:
        raise RuntimeError(f"FLOP components {parts} do not add up to the total {total}")
    return {"flops": total, **{f"flops_{k}": v for k, v in parts.items()}}


# --- latency and memory ---------------------------------------------------------------


def _forward(model, x, mask):
    return model(x, mask)


def measure_latency(model, T: int, device: torch.device, warmup: int, passes: int,
                    repeats: int) -> dict:
    """Batch-1 latency at length T: median of `passes` timed passes per repeat,
    then median and std over the repeats. Peak GPU memory of one forward pass,
    max over repeats."""
    x = torch.randn(1, T, V, model.C_in, device=device)
    mask = torch.ones(1, T, dtype=torch.bool, device=device)
    cuda = device.type == "cuda"
    medians, peaks = [], []
    with torch.no_grad():
        for _ in range(repeats):
            for _ in range(warmup):
                _forward(model, x, mask)
            if cuda:
                torch.cuda.synchronize(device)
            times = []
            for _ in range(passes):
                if cuda:
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    _forward(model, x, mask)
                    end.record()
                    end.synchronize()
                    times.append(start.elapsed_time(end))
                else:
                    t0 = time.perf_counter()
                    _forward(model, x, mask)
                    times.append((time.perf_counter() - t0) * 1000.0)
            medians.append(float(np.median(times)))
            if cuda:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                _forward(model, x, mask)
                torch.cuda.synchronize(device)
                peaks.append(torch.cuda.max_memory_allocated(device) / 2**20)
    return {
        "latency_median_ms": float(np.median(medians)),
        "latency_repeat_std_ms": float(np.std(medians, ddof=1)) if len(medians) > 1 else 0.0,
        "latency_repeat_medians_ms": json.dumps([round(m, 4) for m in medians]),
        "peak_mem_mib": max(peaks) if peaks else None,
    }


# --- one arm, in this process -------------------------------------------------------


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return platform.processor() or platform.machine()


def measure_arm(spatial: str, temporal: str, device: torch.device, threads: int | None,
                lengths, warmup: int, passes: int, repeats: int, config_overrides=None) -> list:
    """Every row for one arm on one device setting."""
    settings = configure_backend(device, threads)
    torch.manual_seed(0)
    config = Config(spatial=spatial, temporal=temporal, **(config_overrides or {}))
    model = build_model(config, N_CLASSES).float().eval()
    params = sum(p.numel() for p in model.parameters())
    model = model.to(device)
    provenance = git_info()
    common = {
        "spatial": spatial, "temporal": temporal,
        "device_kind": device.type, "device_name": device_name(device),
        "threads": settings["threads"] if device.type == "cpu" else "",
        "params_total": params, "weights_mib": params * 4 / 2**20,
        "depth": config.depth_label, "n_blocks": config.n_blocks, "L_spatial": config.L_spatial,
        "L_temporal": config.L_temporal, "hidden": config.hidden, "n_heads": config.n_heads,
        "warmup": warmup, "passes": passes, "repeats": repeats,
        "timer": "cuda_events" if device.type == "cuda" else "perf_counter",
        **{k: v for k, v in settings.items() if k != "threads"},
        "torch": torch.__version__, "cuda": torch.version.cuda or "",
        "cudnn": torch.backends.cudnn.version() if device.type == "cuda" else "",
        "git_commit": provenance.get("git_commit"), "git_dirty": provenance.get("git_dirty"),
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    rows = []
    for T in lengths:
        rows.append({**common, "T": T, **count_flops(model, T),
                     **measure_latency(model, T, device, warmup, passes, repeats)})
        print(f"  {spatial}-{temporal} T={T:>3}: {rows[-1]['latency_median_ms']:8.3f} ms, "
              f"{rows[-1]['flops'] / 1e9:7.3f} GFLOPs", flush=True)
    return rows


def write_rows(path: Path, rows: list) -> None:
    """Replace this arm's rows (same arm, device, threads), keep everything else."""
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path, dtype={"threads": str, "device_name": str})
        new_keys = set(map(tuple, new[list(KEY[:-1])].astype(str).to_numpy()))
        keep = [tuple(r) not in new_keys for r in old[list(KEY[:-1])].astype(str).fillna("").to_numpy()]
        new = pd.concat([old[keep], new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False, encoding="utf-8")


# --- summary --------------------------------------------------------------------------


def dataset_lengths() -> np.ndarray:
    return pd.read_csv(REPO / "dataset_stats" / "clips.csv")["n_frames"].to_numpy()


def summarize(cost: pd.DataFrame, lengths: np.ndarray) -> pd.DataFrame:
    """One row per (arm, device, threads): the cost table."""
    rows = []
    group_keys = list(KEY[:-1])
    cost = cost.assign(threads=cost["threads"].fillna("").astype(str))
    for key, g in cost.groupby(group_keys, sort=True):
        g = g.sort_values("T")
        T = g["T"].to_numpy(dtype=float)
        row = dict(zip(group_keys, key))
        row["params_total"] = int(g["params_total"].iloc[0])
        if "depth" in g:
            row["depth"] = g["depth"].iloc[0]
        for label, t in REPORT_LENGTHS.items():
            hit = g[g["T"] == t]
            row[f"gflops_T{t}"] = float(hit["flops"].iloc[0]) / 1e9 if len(hit) else np.nan
            row[f"latency_ms_T{t}"] = float(hit["latency_median_ms"].iloc[0]) if len(hit) else np.nan
            row[f"peak_mem_mib_T{t}"] = (float(hit["peak_mem_mib"].iloc[0])
                                         if len(hit) and pd.notna(hit["peak_mem_mib"].iloc[0]) else np.nan)
        # Expected cost per sign: the curve, linearly interpolated, averaged
        # over every clip length in the dataset.
        # Only when the grid spans every clip: np.interp would otherwise clamp
        # lengths outside it to the end values and bias the mean silently.
        inside = (lengths >= T.min()) & (lengths <= T.max())
        covered = bool(inside.all())
        row["expected_latency_ms"] = (float(np.interp(lengths, T, g["latency_median_ms"]).mean())
                                      if covered else np.nan)
        row["expected_gflops"] = (float(np.interp(lengths, T, g["flops"] / 1e9).mean())
                                  if covered else np.nan)
        row["dataset_clips_inside_grid"] = f"{inside.sum()}/{len(lengths)}"
        row["torch"] = g["torch"].iloc[0]
        rows.append(row)
    return pd.DataFrame(rows)


def draw_figures(cost: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Reference palette (dataviz skill), categorical slots 1-4, light mode.
    colors = dict(zip(ARMS, ["#257de0", "#f47230", "#00b894", "#f2a600"]))
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True,
                         "axes.titlelocation": "left", "axes.titleweight": "bold",
                         "axes.edgecolor": "#e6e6e6", "xtick.color": "#666666",
                         "ytick.color": "#666666", "axes.labelcolor": "#666666"})
    out.mkdir(parents=True, exist_ok=True)
    cost = cost.assign(arm=cost["spatial"] + "-" + cost["temporal"],
                       threads=cost["threads"].fillna("").astype(str))

    def lines(ax, data, column, scale=1.0):
        for arm in ARMS:
            d = data[data["arm"] == arm].sort_values("T")
            if len(d):
                ax.plot(d["T"], d[column] * scale, color=colors[arm], linewidth=2,
                        marker="o", markersize=4, label=arm)
                ax.annotate(arm, (d["T"].iloc[-1], d[column].iloc[-1] * scale),
                            xytext=(6, 0), textcoords="offset points", va="center",
                            fontsize=8, color="#191919")
        for t in REPORT_LENGTHS.values():
            ax.axvline(t, color="#9c9c9c", linewidth=0.8, linestyle=":")
        ax.set_xlabel("clip length T (frames)")
        ax.legend(frameon=False, fontsize=8, loc="upper left")

    flops = cost.drop_duplicates(["arm", "T"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    lines(ax, flops, "flops", 1e-9)
    ax.set_ylabel("GFLOPs (2 x MACs)")
    ax.set_title("FLOPs per clip vs clip length (dotted: median, p95, max length)")
    fig.tight_layout()
    fig.savefig(out / "flops_vs_length.png", dpi=150)
    plt.close(fig)

    for (kind, name, threads), d in cost.groupby(["device_kind", "device_name", "threads"]):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        lines(ax, d, "latency_median_ms")
        ax.set_ylabel("batch-1 latency (ms, median)")
        setting = "GPU" if kind == "cuda" else f"CPU, {threads} thread(s)"
        ax.set_title(f"Batch-1 latency vs clip length, {setting}\n", fontsize=11)
        ax.text(0, 1.02, name, transform=ax.transAxes, fontsize=8, color="#666666")
        fig.tight_layout()
        tag = "gpu" if kind == "cuda" else f"cpu{threads}t"
        fig.savefig(out / f"latency_vs_length_{tag}.png", dpi=150)
        plt.close(fig)


def write_summary(out_dir: Path) -> pd.DataFrame:
    cost = pd.read_csv(out_dir / "cost.csv", dtype={"threads": str, "device_name": str})
    summary = summarize(cost, dataset_lengths())
    summary.to_csv(out_dir / "summary.csv", index=False, encoding="utf-8")
    draw_figures(cost, out_dir / "figures")
    return summary


# --- entry point ----------------------------------------------------------------------


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--device", default="cuda:0", help="cuda:N or cpu")
    parser.add_argument("--threads", type=int, default=None, help="CPU threads (required for cpu)")
    parser.add_argument("--arms", default=",".join(ARMS),
                        help=f"comma-separated subset of {', '.join(ARMS)}")
    parser.add_argument("--lengths", default=",".join(map(str, LENGTHS)))
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--passes", type=int)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--depth", default="chosen",
                        help=f"'chosen' (each arm at its tuned depth, {CHOSEN_DEPTHS}) or an "
                             "explicit N<blocks>-Ls<L_spatial>-Lt<L_temporal> for every arm")
    parser.add_argument("--out", default="benchmarks")
    parser.add_argument("--summarize", action="store_true", help="only rebuild summary and figures")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    out_dir = resolve_path(args.out)
    if args.summarize:
        print(write_summary(out_dir).to_string(index=False))
        return

    device = resolve_device(args.device)
    if device.type == "cpu" and args.threads is None:
        parser.error("--device cpu needs --threads (e.g. 1 or 4)")
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    unknown = sorted(set(arms) - set(ARMS))
    if unknown:
        parser.error(f"unknown arms {unknown}; choose from {ARMS}")
    try:
        depths = {arm: (load_chosen_depth(resolve_path(CHOSEN_DEPTHS), arm)
                        if args.depth == "chosen" else parse_depth(args.depth)) for arm in arms}
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    lengths = [int(t) for t in args.lengths.split(",")]
    warmup, passes, repeats = DEFAULT_COUNTS[device.type]
    warmup = args.warmup if args.warmup is not None else warmup
    passes = args.passes if args.passes is not None else passes
    repeats = args.repeats if args.repeats is not None else repeats

    if args.child:
        (arm,) = arms
        spatial, temporal = arm.split("-")
        rows = measure_arm(spatial, temporal, device, args.threads, lengths, warmup, passes,
                           repeats, config_overrides=depths[arm])
        write_rows(out_dir / "cost.csv", rows)
        return

    # Parent: one subprocess per arm, so nothing carries over between arms.
    for arm in arms:
        print(f"{arm} on {args.device}" + (f", {args.threads} thread(s)" if args.threads else ""),
              flush=True)
        command = [sys.executable, str(Path(__file__).resolve()), "--child", "--arms", arm,
                   "--device", args.device, "--lengths", ",".join(map(str, lengths)),
                   "--warmup", str(warmup), "--passes", str(passes), "--repeats", str(repeats),
                   "--out", str(out_dir), "--depth", args.depth]
        if args.threads is not None:
            command += ["--threads", str(args.threads)]
        subprocess.run(command, check=True, env={**os.environ, "PYTHONUNBUFFERED": "1"})
    print(write_summary(out_dir).to_string(index=False))


if __name__ == "__main__":
    main()
