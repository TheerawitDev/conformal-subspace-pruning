"""Unit tests covering every measurement, telemetry, stage-profiling, and correctness fix for exp00."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from experiments.exp00_baseline import _calibrate_fixed_L_full_range, evaluate_setting
from experiments.src.baselines import (
    build_int8_artifacts,
    build_subspace_artifacts,
    inspect_cs_exact_single_query,
    profile_method_stages,
)
from experiments.src.datasets import load_split
from experiments.src.metrics import (
    GroundTruthMIPS,
    collect_exact_method_forensics,
    compute_exact_ground_truth,
    per_query_recall_at_k,
)
from experiments.src.telemetry import (
    GpuSnapshot,
    NVML_REASON_HW_THERMAL_SLOWDOWN,
    NvmlSampler,
    summarize_telemetry_and_stability,
)


MINI_CFG = {
    "kind": "synthetic_anisotropic_mips",
    "dim": 128,
    "n_db": 2048,
    "n_clusters": 16,
    "spectral_decay_beta": 0.85,
    "lognorm_sigma": 0.25,
    "master_seed": 909,
}

MINI_BENCH_YAML_CFG = {
    "top_k": 10,
    "subspace_rank": 16,
    "seed_candidates_k0": 24,
    "pca_fit_max_samples": 1024,
    "target_recalls": [0.95, 0.99],
    "candidate_L_grid": [10, 16, 32, 64, 128, 256, 512, 1024, 2048],
    "timing": {
        "gpu_shared_queries": {1: 32, 8: 32},
        "cpu_shared_queries": {1: 16, 8: 16},
        "warmup_iters_gpu": {1: 1, 8: 1},
        "timed_iters_gpu": {1: 4, 8: 5},
        "warmup_iters_cpu": {1: 1, 8: 1},
        "timed_iters_cpu": {1: 3, 8: 3},
        "stage_profile_warmup": 1,
        "stage_profile_iters": 2,
    },
}


def test_fix1_fix2_fix5_fix8_matched_queries_randomized_order_and_pass_stats() -> None:
    split = load_split("unit_rel_mini", MINI_CFG, seed=42, n_cal=64, n_test=128, rank_r=16)
    gt_cal = compute_exact_ground_truth(split.x_db, split.q_cal, top_k=10, device="cpu")
    gt_test = compute_exact_ground_truth(split.x_db, split.q_test, top_k=10, device="cpu")

    # CPU evaluation: recall on all 128 queries, latency on shared 16 queries
    x32_cpu = torch.from_numpy(split.x_db)
    pca_cpu = build_subspace_artifacts(x32_cpu, rank_r=16, seed=42)
    rp_cpu = build_subspace_artifacts(x32_cpu, rank_r=16, seed=42, use_random_projection=True)
    forensics: list[dict] = []

    recs_cpu = evaluate_setting(
        dataset_name="unit_rel_mini",
        seed=42,
        device_str="cpu",
        selectivity=1.0,
        batch_sizes=[1, 8],
        x_db_np=split.x_db,
        q_cal_np=split.q_cal,
        q_test_np=split.q_test,
        cfg=MINI_BENCH_YAML_CFG,
        gt_cal=gt_cal,
        gt_test=gt_test,
        pfilter_cal=None,
        pfilter_test=None,
        pca_art=pca_cpu,
        rp_art=rp_cpu,
        i8_art=None,
        x32_dev=x32_cpu,
        x16_dev=None,
        nvml_sampler=None,
        forensic_events=forensics,
    )

    for bsz in (1, 8):
        b_rows = [r for r in recs_cpu if r["batch_size"] == bsz]
        assert len(b_rows) == 6  # FP32, CS-Exact, PCA@95/99, RP@95/99
        # Fix 1 & 5: Every method uses full 128 queries for recall and identical 16 shared queries for timing
        assert {r["n_queries_eval_recall"] for r in b_rows} == {128}
        assert {r["n_queries_timed"] for r in b_rows} == {16}
        assert {r["timed_query_slice"] for r in b_rows} == {"0:16"}
        # Fix 2: Randomized execution ranks cover 0..5 cleanly and every pass time is saved
        ranks = [r["method_exec_rank"] for r in b_rows]
        assert sorted(ranks) == list(range(len(b_rows)))
        for r in b_rows:
            assert len(r["pass_times_ms"]) == 3
            assert len(r["pass_us_per_query"]) == 3
            assert r["latency_us_q25"] <= r["latency_us_median"] <= r["latency_us_q75"]
            assert np.isclose(r["latency_us_iqr"], r["latency_us_q75"] - r["latency_us_q25"], atol=1e-3)
            # Fix 8: CPU index_fit_ms matches genuine pca_cpu / rp_cpu fit time
            if r["method"].startswith("PCA") or r["method"] == "CS-Exact":
                assert np.isclose(r["index_fit_ms"], round(pca_cpu.fit_time_ms, 2))


def test_fix3_nvml_telemetry_and_stability_flagging() -> None:
    # Live NVML probe if CUDA present
    if torch.cuda.is_available():
        sampler = NvmlSampler(0)
        snap = sampler.sample()
        sampler.close()
        assert snap.available is True
        assert 15 <= snap.temp_c <= 105
        assert snap.sm_clock_mhz > 0

    # Synthetic stability flagger tests: never deletes data, accurately flags thermal/pstate/clock/jitter
    clean_snaps = [
        GpuSnapshot(True, 62, 1980, 8001, 0, 58.2, 0x4),
        GpuSnapshot(True, 63, 1995, 8001, 0, 60.1, 0x4),
        GpuSnapshot(True, 63, 1980, 8001, 0, 59.5, 0x4),
    ]
    clean_rep = summarize_telemetry_and_stability(clean_snaps, [200.0, 202.0, 199.0, 201.0, 200.5], is_cuda=True)
    assert clean_rep["timing_unstable"] is False
    assert clean_rep["unstable_reasons"] == []

    throttled_snaps = [
        GpuSnapshot(True, 86, 1980, 8001, 0, 95.0, NVML_REASON_HW_THERMAL_SLOWDOWN),
        GpuSnapshot(True, 87, 1450, 8001, 2, 72.0, NVML_REASON_HW_THERMAL_SLOWDOWN),
    ]
    bad_rep = summarize_telemetry_and_stability(throttled_snaps, [200.0, 310.0, 205.0, 320.0], is_cuda=True)
    assert bad_rep["timing_unstable"] is True
    reasons_joined = " | ".join(bad_rep["unstable_reasons"])
    assert "gpu_temp_" in reasons_joined
    assert "nvml_throttle" in reasons_joined
    assert "pstate_transition" in reasons_joined
    assert "sm_clock_drift" in reasons_joined
    assert "latency_rel_iqr" in reasons_joined


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_fix4_separate_four_stage_profiling(device: str) -> None:
    split = load_split("unit_rel_mini", MINI_CFG, seed=43, n_cal=32, n_test=32, rank_r=16)
    dev = torch.device(device)
    x32 = torch.from_numpy(split.x_db).to(dev)
    q32 = torch.from_numpy(split.q_test).to(dev)
    pca = build_subspace_artifacts(x32, rank_r=16, seed=43)

    sb_fp32 = profile_method_stages("fp32", q32, 8, 10, None, None, 1.0, x32=x32, warmup_iters=1, profile_iters=2)
    assert sb_fp32.stage1_scan_us_per_q > 0.0
    assert sb_fp32.candidate_select_us_per_q > 0.0
    assert sb_fp32.gather_us_per_q == 0.0
    assert sb_fp32.rerank_us_per_q == 0.0

    sb_pca = profile_method_stages(
        "subspace_fixed", q32, 8, 10, None, None, 1.0, x32=x32, sub_art=pca, l_cand=64, warmup_iters=1, profile_iters=2
    )
    assert sb_pca.stage1_scan_us_per_q > 0.0
    assert sb_pca.candidate_select_us_per_q > 0.0
    assert sb_pca.gather_us_per_q > 0.0
    assert sb_pca.rerank_us_per_q > 0.0

    sb_cs = profile_method_stages(
        "cs_exact", q32, 8, 10, None, None, 1.0, x32=x32, sub_art=pca, k0_seeds=24, warmup_iters=1, profile_iters=2
    )
    assert sb_cs.stage1_scan_us_per_q > 0.0
    assert sb_cs.candidate_select_us_per_q > 0.0
    assert sb_cs.gather_us_per_q > 0.0
    assert sb_cs.rerank_us_per_q > 0.0

    if device == "cuda":
        i8 = build_int8_artifacts(x32)
        sb_i8 = profile_method_stages(
            "int8_fixed", q32, 8, 10, None, None, 1.0, x32=x32, i8_art=i8, l_cand=32, warmup_iters=1, profile_iters=2
        )
        assert sb_i8.gather_us_per_q > 0.0 and sb_i8.rerank_us_per_q > 0.0


def test_fix6_full_range_calibration_beyond_49152_and_uncalibrated_flag() -> None:
    rng = np.random.default_rng(123)
    n_q, n_db, top_k = 32, 60000, 10
    scores = torch.from_numpy(rng.standard_normal((n_q, n_db)).astype(np.float32))
    gt_idx = rng.integers(0, n_db, size=(n_q, top_k), dtype=np.int64)
    # Ensure distinct ground-truth indices per query
    for i in range(n_q):
        gt_idx[i] = rng.choice(n_db, size=top_k, replace=False)
    gt = GroundTruthMIPS(indices=gt_idx, scores=np.ones((n_q, top_k)), active_counts=np.full(n_q, n_db))

    # On pure uniform random scores, reaching >= 0.99 recall requires L > 49,152 (approx 59,400..60,000)
    l_val, cal_rec, met = _calibrate_fixed_L_full_range(
        scores, gt, valid_mask_cal=None, l_grid=[1024, 16384, 49152, 59500, 60000], target_recall=0.99
    )
    assert l_val > 49152
    assert cal_rec >= 0.99
    assert met is True

    # Impossible target (> 1.0) must honestly report met == False
    _, _, met_imp = _calibrate_fixed_L_full_range(
        scores, gt, valid_mask_cal=None, l_grid=[1024, 60000], target_recall=1.01
    )
    assert met_imp is False


def test_fix7_strict_zero_tie_tol_and_forensic_ulp_collector() -> None:
    # Construct 2 items separated by 1.2e-7 in float64 (previously forgiven by tie_tol=1e-9? No, 1.2e-7 > 1e-9, and even 5e-11 must NOT be forgiven now!)
    x_db = np.array([[1.0, 0.0], [1.0 - 5e-11, 0.0], [0.2, 0.0]], dtype=np.float64)
    q = np.array([[1.0, 0.0]], dtype=np.float64)
    gt = GroundTruthMIPS(
        indices=np.array([[0]], dtype=np.int64),
        scores=np.array([[1.0]], dtype=np.float64),
        active_counts=np.array([3], dtype=np.int64),
    )
    # Returning item 1 (score 1 - 5e-11 < 1.0) must score 0.0 recall under strict tie_tol=0.0
    recs, _ = per_query_recall_at_k(np.array([[1]], dtype=np.int64), x_db, q, gt)
    assert recs[0] == 0.0

    events = collect_exact_method_forensics(
        dataset="synthetic_ulp_test",
        seed=1,
        device="cpu",
        selectivity=1.0,
        batch_size=1,
        method="Exact-FP32",
        pred_indices=np.array([[1]], dtype=np.int64),
        x_db=x_db,
        queries=q,
        gt=gt,
    )
    assert len(events) == 1
    assert events[0]["missed_gt_id"] == 0
    assert events[0]["extra_pred_id"] == 1
    assert np.isclose(events[0]["fp64_gap"], 5e-11, rtol=1e-3)


def test_fix9_exact_mean_vector_energy_ratio_logged() -> None:
    split = load_split("unit_rel_mini", MINI_CFG, seed=42, n_cal=32, n_test=32, rank_r=16)
    assert "mean_vector_energy_ratio" in split.metadata
    assert "effective_rank_centered" in split.metadata
    assert "top_16_energy_ratio_centered" in split.metadata


def test_fix10_paired_table_compiler_flags_noise_vs_signal(tmp_path) -> None:
    import json
    from scripts import build_tables

    orig_raw, orig_tab = build_tables.RAW_DIR, build_tables.TABLES_DIR
    try:
        build_tables.RAW_DIR = tmp_path
        build_tables.TABLES_DIR = tmp_path / "tables"
        raw_records = []
        for s_idx, seed in enumerate([42, 43, 44, 45, 46]):
            for m_name, lat in [
                ("Exact-FP32", 400.0 + s_idx * 2.0),
                ("Exact-FP16", 200.0 + s_idx * 1.5),
                ("Noisy-Tie", 200.0 + ((-1) ** s_idx) * 12.0),
            ]:
                raw_records.append(
                    {
                        "dataset": "mini",
                        "seed": seed,
                        "device": "cuda",
                        "selectivity": 1.0,
                        "batch_size": 8,
                        "method": m_name,
                        "n_db": 1000,
                        "n_queries_eval_recall": 1024,
                        "n_queries_timed": 256,
                        "calibration_met_target": True,
                        "calibration_target": None,
                        "cal_recall": 1.0,
                        "tuned_L": 1000,
                        "timing_unstable": False,
                        "unstable_reasons": [],
                        "latency_us_median": lat,
                        "latency_us_iqr": 2.0,
                        "gpu_temp_c_min": 55,
                        "gpu_temp_c_max": 62,
                        "gpu_sm_clock_mhz_min": 2500,
                        "gpu_sm_clock_mhz_max": 2580,
                        "gpu_power_w_max": 65.0,
                    }
                )
        payload = {
            "script_sha256": "test_sha",
            "dataset_metadata": {
                "mini": {
                    "dim": 128,
                    "pool_rows": 1000,
                    "effective_rank": 5.0,
                    "top_64_energy_ratio": 0.8,
                    "mean_vector_energy_ratio": 0.4,
                    "effective_rank_centered": 20.0,
                    "top_64_energy_ratio_centered": 0.7,
                }
            },
            "aggregated_summary": [],
            "raw_records": raw_records,
        }
        (tmp_path / "unit_stem.json").write_text(json.dumps(payload), encoding="utf-8")
        compiled = build_tables.build_exp00_artifacts("unit_stem")
        pcs = {(c["candidate_method"], c["reference_method"]): c for c in compiled["paired_comparisons"]}
        assert pcs[("Exact-FP16", "Exact-FP32")]["conclusion"] == "faster_than_ref"
        assert pcs[("Noisy-Tie", "Exact-FP16")]["conclusion"] == "indistinguishable_within_95ci"
    finally:
        build_tables.RAW_DIR = orig_raw
        build_tables.TABLES_DIR = orig_tab
