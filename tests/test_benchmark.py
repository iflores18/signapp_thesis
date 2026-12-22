"""benchmark.py: FLOP counting against hand formulas, the deployed backend
settings, latency bookkeeping, the CSV and the summary."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

import benchmark
from config import Config
from runtime import build_model

ARMS = [("gcn", "transformer"), ("gcn", "bilstm"), ("gat", "transformer"), ("gat", "bilstm")]


def model_for(spatial, temporal, seed=0):
    torch.manual_seed(seed)
    return build_model(Config(spatial=spatial, temporal=temporal), benchmark.N_CLASSES).eval()


# --- FLOPs --------------------------------------------------------------------------------


def lstm_flops(T, config=Config()):
    """Hand formula: per block, every joint sequence runs a bidirectional LSTM;
    per step and direction 4h x (in + h) multiply-accumulates; FLOPs = 2 x MACs."""
    d, h = config.hidden, config.hidden // 2
    return config.n_blocks * benchmark.V * 2 * T * 4 * h * (d + h) * 2


def transformer_flops(T, config=Config()):
    """Hand formula, per joint sequence and block: Conv1d(k=3) before and after,
    Q/K/V and output projections, Q K^T and A V, the feed-forward (4d)."""
    d, k, ff = config.hidden, 3, 4 * config.hidden
    macs = (2 * T * d * d * k          # conv_pre, conv_post
            + 3 * T * d * d            # Q, K, V projections
            + 2 * T * T * d            # Q K^T and A V, all heads together
            + T * d * d                # output projection
            + 2 * T * d * ff)          # feed-forward
    return config.n_blocks * benchmark.V * macs * 2


@pytest.mark.parametrize("T", [24, 79, 143])
@pytest.mark.parametrize("spatial", ["gcn", "gat"])
def test_temporal_flops_match_hand_formulas(spatial, T):
    """The two places a counter silently misses work: LSTM kernels and fused
    or CPU attention kernels. Both must match the formula exactly."""
    assert benchmark.count_flops(model_for(spatial, "bilstm"), T)["flops_temporal"] == lstm_flops(T)
    assert (benchmark.count_flops(model_for(spatial, "transformer"), T)["flops_temporal"]
            == transformer_flops(T))


@pytest.mark.parametrize("spatial, temporal", ARMS)
def test_every_component_is_counted_and_adds_up(spatial, temporal):
    flops = benchmark.count_flops(model_for(spatial, temporal), 40)
    parts = [flops[f"flops_{p}"] for p in ("spatial", "temporal", "seam", "head")]
    assert all(p > 0 for p in parts), flops
    assert sum(parts) == flops["flops"]


def test_a_missing_formula_fails_instead_of_counting_zero():
    with pytest.raises(RuntimeError, match="not counted"):
        benchmark.count_flops(model_for("gcn", "bilstm"), 24, custom={})


def test_flops_depend_on_the_architecture_not_the_weights():
    a = benchmark.count_flops(model_for("gat", "transformer", seed=0), 50)
    b = benchmark.count_flops(model_for("gat", "transformer", seed=1), 50)
    assert a == b


def test_counting_restores_the_fast_path_setting():
    before = torch.backends.mha.get_fastpath_enabled()
    benchmark.count_flops(model_for("gcn", "transformer"), 24)
    assert torch.backends.mha.get_fastpath_enabled() == before


# --- backend settings ------------------------------------------------------------------


@pytest.fixture
def restore_backend():
    saved = (torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.deterministic,
             torch.backends.cudnn.benchmark, torch.get_num_threads(),
             torch.backends.cuda.matmul.fp32_precision, torch.backends.cudnn.conv.fp32_precision,
             torch.backends.cudnn.rnn.fp32_precision)
    yield
    torch.use_deterministic_algorithms(saved[0])
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = saved[1], saved[2]
    torch.set_num_threads(saved[3])
    torch.backends.cuda.matmul.fp32_precision = saved[4]
    torch.backends.cudnn.conv.fp32_precision = saved[5]
    torch.backends.cudnn.rnn.fp32_precision = saved[6]


def test_backend_is_deployed_and_strict_fp32(restore_backend):
    torch.use_deterministic_algorithms(True)
    settings = benchmark.configure_backend(torch.device("cpu"), threads=2)
    assert settings["deterministic"] is False and settings["cudnn_benchmark"] is False
    assert (settings["fp32_matmul"], settings["fp32_cudnn_conv"], settings["fp32_cudnn_rnn"]) == (
        "ieee", "ieee", "ieee")
    assert settings["threads"] == torch.get_num_threads() == 2


def test_cpu_needs_a_thread_count(restore_backend):
    with pytest.raises(ValueError, match="threads"):
        benchmark.configure_backend(torch.device("cpu"), threads=None)


# --- latency -----------------------------------------------------------------------------


def test_latency_is_the_median_of_repeat_medians():
    result = benchmark.measure_latency(model_for("gcn", "bilstm"), 24, torch.device("cpu"),
                                       warmup=1, passes=3, repeats=3)
    medians = json.loads(result["latency_repeat_medians_ms"])
    assert len(medians) == 3 and all(m > 0 for m in medians)
    assert result["latency_median_ms"] == pytest.approx(float(np.median(medians)), abs=1e-3)
    assert result["peak_mem_mib"] is None          # CPU: no allocator peak to read


def test_measure_arm_rows(restore_backend):
    rows = benchmark.measure_arm("gat", "bilstm", torch.device("cpu"), 1, [24, 30],
                                 warmup=0, passes=2, repeats=2)
    assert [r["T"] for r in rows] == [24, 30]
    for r in rows:
        assert r["deterministic"] is False and r["fp32_cudnn_rnn"] == "ieee"
        assert r["params_total"] == sum(p.numel() for p in model_for("gat", "bilstm").parameters())
        assert r["flops"] == benchmark.count_flops(model_for("gat", "bilstm"), r["T"])["flops"]
        assert (r["warmup"], r["passes"], r["repeats"], r["timer"]) == (0, 2, 2, "perf_counter")


# --- CSV and summary ---------------------------------------------------------------------


def fake_rows(spatial, temporal, device_name="cpu-x", threads="1", lengths=(24, 79, 143, 271),
              latency=lambda T: float(T)):
    return [{"spatial": spatial, "temporal": temporal, "device_kind": "cpu",
             "device_name": device_name, "threads": threads, "T": T, "params_total": 10,
             "flops": 1e9 * T, "latency_median_ms": latency(T), "peak_mem_mib": None,
             "torch": "x"} for T in lengths]


def test_rerunning_an_arm_replaces_only_its_rows(tmp_path):
    path = tmp_path / "cost.csv"
    benchmark.write_rows(path, fake_rows("gcn", "bilstm"))
    benchmark.write_rows(path, fake_rows("gat", "bilstm"))
    benchmark.write_rows(path, fake_rows("gcn", "bilstm", threads="4"))
    benchmark.write_rows(path, fake_rows("gcn", "bilstm", latency=lambda T: 2.0 * T))
    table = pd.read_csv(path, dtype={"threads": str})
    assert len(table) == 3 * 4
    gcn1 = table[(table["spatial"] == "gcn") & (table["threads"] == "1")]
    assert gcn1["latency_median_ms"].tolist() == [2.0 * T for T in (24, 79, 143, 271)]


def test_summary_reads_the_report_lengths_and_weights_by_the_dataset():
    cost = pd.DataFrame(fake_rows("gcn", "bilstm"))
    lengths = np.array([24, 50, 100, 271])
    row = benchmark.summarize(cost, lengths).iloc[0]
    assert (row["latency_ms_T79"], row["latency_ms_T143"], row["latency_ms_T271"]) == (79, 143, 271)
    # latency = T on a linear curve, so the expected latency is the mean length
    assert row["expected_latency_ms"] == pytest.approx(lengths.mean())
    assert row["expected_gflops"] == pytest.approx(lengths.mean())


def test_summary_refuses_to_extrapolate():
    cost = pd.DataFrame(fake_rows("gcn", "bilstm", lengths=(24, 79)))
    row = benchmark.summarize(cost, np.array([24, 79, 200])).iloc[0]
    assert np.isnan(row["expected_latency_ms"]) and row["dataset_clips_inside_grid"] == "2/3"


def test_default_grid_covers_every_clip_in_the_dataset():
    lengths = benchmark.dataset_lengths()
    assert min(benchmark.LENGTHS) <= lengths.min() and lengths.max() <= max(benchmark.LENGTHS)
    assert set(benchmark.REPORT_LENGTHS.values()) <= set(benchmark.LENGTHS)


def test_parent_runs_each_arm_in_its_own_subprocess(tmp_path, monkeypatch, chosen_depths):
    calls = []
    monkeypatch.setattr(benchmark.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    monkeypatch.setattr(benchmark, "write_summary", lambda out: pd.DataFrame())
    benchmark.main(["--device", "cpu", "--threads", "1", "--out", str(tmp_path)])
    assert len(calls) == len(benchmark.ARMS)
    for cmd, arm in zip(calls, benchmark.ARMS):
        assert "--child" in cmd and cmd[cmd.index("--arms") + 1] == arm
        assert cmd[cmd.index("--threads") + 1] == "1"
