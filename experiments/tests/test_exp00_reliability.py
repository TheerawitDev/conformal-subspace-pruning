"""Unit tests covering measurement, clock-floor retries, P-core pinning, paired-t tables, and provenance."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from experiments.exp00_baseline import (
    _calibrate_fixed_L_full_range,
    _execute_timed_with_retries,
    collect_src_file_hashes,
    evaluate_setting,
    load_verified_recall_cache,
)
from experiments.src import baselines
from experiments.src.baselines import (
    build_int8_artifacts,
    build_subspace_artifacts,
    profile_method_stages,
    run_exact_fp32_batch,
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
    ThreadAffinityGuard,
    get_current_logical_cpu,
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
        "gpu_clock_policy": {
            "lock_mode": "locked_admin_nvidia_smi",
            "sm_clock_lock_target_mhz": 1980,
            "mem_clock_lock_target_mhz": 8001,
            "min_ref_sm_clock_mhz": 1950,
            "min_ref_mem_clock_mhz": 7900,
            "max_safe_temp_c": 85,
            "max_sm_clock_rel_drift": 0.15,
            "max_rel_iqr": 0.20,
            "max_unstable_retries": 2,
            "pin_host_thread_pcore0": True,
            "host_affinity_mask": 1,
        },
        "gpu_shared_queries": {1: 32, 8: 32},
        "pass_repeats_gpu": {1: 1, 8: 2},
        "cpu_shared_queries": {1: 16, 8: 16},
        "pass_repeats_cpu": {1: 1, 8: 2},
        "warmup_iters_gpu": {1: 1, 8: 1},
        "timed_iters_gpu": {1: 4, 8: 5},
        "warmup_iters_cpu": {1: 1, 8: 1},
        "timed_iters_cpu": {1: 3, 8: 3},
        "stage_profile_warmup": 1,
        "stage_profile_iters": 2,
    },
}


def test_fix1_fix2_fix5_fix8_matched_queries_enqueue_times_and_pass_repeats() -> None:
    split = load_split("unit_rel_mini", MINI_CFG, seed=42, n_cal=64, n_test=128, rank_r=16)
    gt_cal = compute_exact_ground_truth(split.x_db, split.q_cal, top_k=10, device="cpu")
    gt_test = compute_exact_ground_truth(split.x_db, split.q_test, top_k=10, device="cpu")

    x32_cpu = torch.from_numpy(split.x_db)
    pca_cpu = build_subspace_artifacts(x32_cpu, rank_r=16, seed=42)
    rp_cpu = build_subspace_artifacts(x32_cpu, rank_r=16, seed=42, use_random_projection=True)
    forensics: list[dict] = []
    attempts_log: list[dict] = []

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
        all_attempt_rows=attempts_log,
    )

    assert len(attempts_log) >= len(recs_cpu)
    for bsz, expected_q_pass in [(1, 16), (8, 32)]:
        b_rows = [r for r in recs_cpu if r["batch_size"] == bsz]
        assert len(b_rows) == 6
        assert {r["n_queries_eval_recall"] for r in b_rows} == {128}
        assert {r["n_queries_timed"] for r in b_rows} == {16}
        assert {r["queries_per_pass"] for r in b_rows} == {expected_q_pass}
        ranks = [r["method_exec_rank"] for r in b_rows]
        assert sorted(ranks) == list(range(len(b_rows)))
        for r in b_rows:
            assert len(r["pass_times_ms"]) == 3
            assert len(r["pass_enqueue_times_ms"]) == 3
            assert r["enqueue_us_median"] > 0.0
            assert r["latency_us_q25"] <= r["latency_us_median"] <= r["latency_us_q75"]
            assert np.isclose(r["latency_us_iqr"], r["latency_us_q75"] - r["latency_us_q25"], atol=1e-3)
            if r["method"].startswith("PCA") or r["method"] == "CS-Exact":
                assert np.isclose(r["index_fit_ms"], round(pca_cpu.fit_time_ms, 2))


def test_constant_low_sm_and_mem_clocks_flagged_and_nvml_telemetry() -> None:
    if torch.cuda.is_available():
        sampler = NvmlSampler(0)
        snap = sampler.sample()
        sampler.close()
        assert snap.available is True
        assert 15 <= snap.temp_c <= 105
        assert snap.sm_clock_mhz > 0

    # Clean run at locked 1980 MHz SM / 8001 MHz memory
    clean_snaps = [
        GpuSnapshot(True, 62, 1980, 8001, 0, 58.2, 0x1),
        GpuSnapshot(True, 63, 1980, 8001, 0, 60.1, 0x1),
        GpuSnapshot(True, 63, 1980, 8001, 0, 59.5, 0x1),
    ]
    clean_rep = summarize_telemetry_and_stability(
        clean_snaps,
        [200.0, 202.0, 199.0, 201.0, 200.5],
        is_cuda=True,
        min_ref_sm_clock_mhz=1950,
        min_ref_mem_clock_mhz=7900,
    )
    assert clean_rep["timing_unstable"] is False
    assert clean_rep["unstable_reasons"] == []
    assert clean_rep["gpu_sm_clock_lock_target_mhz"] == 1980
    assert clean_rep["gpu_mem_clock_lock_target_mhz"] == 8001

    # Constant low SM clock (e.g. 1605..1605 MHz in P0 with zero drift) MUST be flagged!
    const_low_sm = [
        GpuSnapshot(True, 52, 1605, 8001, 0, 25.0, 0x1),
        GpuSnapshot(True, 52, 1605, 8001, 0, 25.0, 0x1),
    ]
    low_sm_rep = summarize_telemetry_and_stability(
        const_low_sm, [100.0, 100.2, 99.9], is_cuda=True, min_ref_sm_clock_mhz=1950, min_ref_mem_clock_mhz=7900
    )
    assert low_sm_rep["timing_unstable"] is True
    assert any("sm_clock_below_ref:1605MHz_lt_1950MHz" in r for r in low_sm_rep["unstable_reasons"])

    # Constant low memory clock (e.g. 7001..7001 MHz in P3 with zero drift) MUST be flagged!
    const_low_mem = [
        GpuSnapshot(True, 50, 1980, 7001, 3, 22.0, 0x1),
        GpuSnapshot(True, 50, 1980, 7001, 3, 22.0, 0x1),
    ]
    low_mem_rep = summarize_telemetry_and_stability(
        const_low_mem, [100.0, 100.1, 100.0], is_cuda=True, min_ref_sm_clock_mhz=1950, min_ref_mem_clock_mhz=7900
    )
    assert low_mem_rep["timing_unstable"] is True
    joined = " | ".join(low_mem_rep["unstable_reasons"])
    assert "mem_clock_below_ref:7001MHz_lt_7900MHz" in joined
    assert "non_p0_pstate:P3" in joined

    # Severe thermal + throttle check
    throttled_snaps = [
        GpuSnapshot(True, 86, 1980, 8001, 0, 95.0, NVML_REASON_HW_THERMAL_SLOWDOWN),
        GpuSnapshot(True, 87, 1450, 8001, 2, 72.0, NVML_REASON_HW_THERMAL_SLOWDOWN),
    ]
    bad_rep = summarize_telemetry_and_stability(throttled_snaps, [200.0, 310.0, 205.0, 320.0], is_cuda=True)
    assert bad_rep["timing_unstable"] is True


def test_bounded_retries_keep_and_label_every_attempt() -> None:
    x32 = torch.randn((256, 32), dtype=torch.float32)
    q32 = torch.randn((16, 32), dtype=torch.float32)

    # Case A: Impossible IQR threshold (max_rel_iqr = -1.0) forces all 1 + 2 = 3 attempts to run and be kept
    res_exhaust, attempts_exhaust, sel_idx, sel_lbl = _execute_timed_with_retries(
        batch_fn=lambda qb, vm: run_exact_fp32_batch(x32, qb, vm, top_k=5),
        queries_dev=q32,
        batch_size=8,
        top_k=5,
        db_keys_dev=None,
        q_starts_dev=None,
        selectivity=1.0,
        warmup_iters=0,
        timed_iters=3,
        pass_repeats=1,
        nvml_sampler=None,
        telemetry_kwargs={"max_rel_iqr": -1.0},
        max_retries=2,
    )
    assert len(attempts_exhaust) == 3
    assert sel_idx == 3
    assert sel_lbl == "selected_after_3_attempts_still_unstable"
    assert [a["attempt_index"] for a in attempts_exhaust] == [1, 2, 3]
    assert [a["is_selected_attempt"] for a in attempts_exhaust] == [False, False, True]
    assert attempts_exhaust[0]["attempt_label"] == "rejected_unstable_attempt_1_retrying"
    assert attempts_exhaust[1]["attempt_label"] == "rejected_unstable_attempt_2_retrying"
    assert res_exhaust.telemetry["timing_unstable"] is True

    # Case B: Normal threshold succeeds on attempt 1 with zero retries
    _, attempts_clean, sel_idx_c, sel_lbl_c = _execute_timed_with_retries(
        batch_fn=lambda qb, vm: run_exact_fp32_batch(x32, qb, vm, top_k=5),
        queries_dev=q32,
        batch_size=8,
        top_k=5,
        db_keys_dev=None,
        q_starts_dev=None,
        selectivity=1.0,
        warmup_iters=1,
        timed_iters=3,
        pass_repeats=1,
        nvml_sampler=None,
        telemetry_kwargs={"max_rel_iqr": 5.0},
        max_retries=2,
    )
    assert len(attempts_clean) == 1
    assert sel_idx_c == 1
    assert sel_lbl_c == "selected_clean_initial"
    assert attempts_clean[0]["is_selected_attempt"] is True


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 SetThreadAffinityMask test")
def test_win32_thread_affinity_guard_verifies_core_and_restores() -> None:
    with ThreadAffinityGuard(affinity_mask=1, enabled=True) as guard:
        assert guard.active is True
        assert guard.prev_mask is not None and guard.prev_mask > 0
        assert guard.confirmed_cpu == 0
        assert get_current_logical_cpu() == 0
    assert guard.active is False


def test_src_file_hashes_and_fast_accuracy_only_removed() -> None:
    file_hashes, bundle_sha = collect_src_file_hashes()
    expected_files = {
        "experiments/src/__init__.py",
        "experiments/src/baselines.py",
        "experiments/src/datasets.py",
        "experiments/src/metrics.py",
        "experiments/src/telemetry.py",
    }
    assert expected_files.issubset(set(file_hashes.keys()))
    assert len(bundle_sha) == 64
    for digest in file_hashes.values():
        assert len(digest) == 64

    # Item 7: Verify fast_accuracy_only is completely absent from all functions in experiments/src/baselines.py
    for _, fn in inspect.getmembers(baselines, inspect.isfunction):
        sig = inspect.signature(fn)
        assert "fast_accuracy_only" not in sig.parameters, f"{fn.__name__} still has fast_accuracy_only!"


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
    for i in range(n_q):
        gt_idx[i] = rng.choice(n_db, size=top_k, replace=False)
    gt = GroundTruthMIPS(indices=gt_idx, scores=np.ones((n_q, top_k)), active_counts=np.full(n_q, n_db))

    l_val, cal_rec, met = _calibrate_fixed_L_full_range(
        scores, gt, valid_mask_cal=None, l_grid=[1024, 16384, 49152, 59500, 60000], target_recall=0.99
    )
    assert l_val > 49152
    assert cal_rec >= 0.99
    assert met is True

    _, _, met_imp = _calibrate_fixed_L_full_range(
        scores, gt, valid_mask_cal=None, l_grid=[1024, 60000], target_recall=1.01
    )
    assert met_imp is False


def test_fix7_strict_zero_tie_tol_and_forensic_ulp_collector() -> None:
    x_db = np.array([[1.0, 0.0], [1.0 - 5e-11, 0.0], [0.2, 0.0]], dtype=np.float64)
    q = np.array([[1.0, 0.0]], dtype=np.float64)
    gt = GroundTruthMIPS(
        indices=np.array([[0]], dtype=np.int64),
        scores=np.array([[1.0]], dtype=np.float64),
        active_counts=np.array([3], dtype=np.int64),
    )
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


def test_recall_reuse_cache_validates_invariants(tmp_path: Path) -> None:
    prior_file = tmp_path / "prior.json"
    prior_payload = {
        "config": {
            "top_k": 10,
            "subspace_rank": 64,
            "seed_candidates_k0": 32,
            "pca_fit_max_samples": 32768,
            "n_cal_queries": 1024,
            "n_test_queries": 1024,
            "target_recalls": [0.95, 0.99],
            "candidate_L_grid": [10, 64],
        },
        "dataset_metadata": {"ds": {"cached_pool_sha256": "abc"}},
        "raw_records": [
            {"dataset": "ds", "seed": 42, "device": "cuda", "selectivity": 1.0, "batch_size": 32, "method": "Exact-FP32"}
        ],
    }
    prior_file.write_text(json.dumps(prior_payload), encoding="utf-8")
    lookup, meta, _ = load_verified_recall_cache(prior_file, prior_payload["config"])
    assert ("ds", 42, "cuda", 1.0, "Exact-FP32") in lookup
    assert meta["prior_dataset_pool_sha256"]["ds"] == "abc"

    bad_cfg = dict(prior_payload["config"], subspace_rank=32)
    with pytest.raises(ValueError, match="subspace_rank"):
        load_verified_recall_cache(prior_file, bad_cfg)


def test_table_compiler_paired_t_separates_unstable_and_b1_unranked(tmp_path: Path) -> None:
    from scripts import build_tables

    orig_raw, orig_tab = build_tables.RAW_DIR, build_tables.TABLES_DIR
    try:
        build_tables.RAW_DIR = tmp_path
        build_tables.TABLES_DIR = tmp_path / "tables"
        raw_records = []
        for s_idx, seed in enumerate([42, 43, 44, 45, 46]):
            # 1) GPU B=8: Exact-FP16 clean & faster than Exact-FP32; Noisy-Tie clean & indistinguishable;
            #    Unstable-Fast has 1 unstable seed so it MUST be routed to unstable_paired_comparisons!
            for m_name, lat, unst, l_val in [
                ("Exact-FP32", 400.0 + s_idx * 2.0, False, 1000),
                ("Exact-FP16", 200.0 + s_idx * 1.5, False, 1000),
                ("Noisy-Tie", 200.0 + ((-1) ** s_idx) * 18.0, False, 1000),
                ("Unstable-Method", 150.0 + s_idx * 1.0, s_idx == 0, 1000),
                ("PCA-TopL@0.95", 90.0 + s_idx * 1.0, False, 128),
                ("PCA-TopL@0.99", 140.0 + s_idx * 1.0, False, 512),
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
                        "n_queries_timed": 1024,
                        "queries_per_pass": 1024,
                        "calibration_met_target": True,
                        "calibration_target": None,
                        "cal_recall": 1.0,
                        "tuned_L": l_val,
                        "timing_unstable": unst,
                        "unstable_reasons": ["sm_clock_below_ref:1605MHz_lt_1950MHz"] if unst else [],
                        "enqueue_us_median": 12.0,
                        "latency_us_median": lat,
                        "latency_us_iqr": 2.0,
                        "gpu_temp_c_min": 55,
                        "gpu_temp_c_max": 62,
                        "gpu_sm_clock_mhz_min": 1605 if unst else 1980,
                        "gpu_sm_clock_mhz_max": 1980,
                        "gpu_mem_clock_mhz_min": 8001,
                        "gpu_mem_clock_mhz_max": 8001,
                        "gpu_power_w_max": 65.0,
                    }
                )
            # 2) GPU B=1: MUST be unranked (not_ranked_cpu_overhead_limited_b1)
            for m_name, lat in [("Exact-FP32", 2500.0 + s_idx), ("Exact-FP16", 1300.0 + s_idx)]:
                raw_records.append(
                    {
                        "dataset": "mini",
                        "seed": seed,
                        "device": "cuda",
                        "selectivity": 1.0,
                        "batch_size": 1,
                        "method": m_name,
                        "n_db": 1000,
                        "n_queries_eval_recall": 1024,
                        "n_queries_timed": 512,
                        "queries_per_pass": 512,
                        "calibration_met_target": True,
                        "calibration_target": None,
                        "cal_recall": 1.0,
                        "tuned_L": 1000,
                        "timing_unstable": False,
                        "unstable_reasons": [],
                        "enqueue_us_median": lat - 0.5,
                        "latency_us_median": lat,
                        "latency_us_iqr": 4.0,
                        "gpu_temp_c_min": 50,
                        "gpu_temp_c_max": 55,
                        "gpu_sm_clock_mhz_min": 1980,
                        "gpu_sm_clock_mhz_max": 1980,
                        "gpu_mem_clock_mhz_min": 8001,
                        "gpu_mem_clock_mhz_max": 8001,
                        "gpu_power_w_max": 25.0,
                    }
                )

        payload = {
            "runner_sha256": "runner_sha",
            "script_sha256": "runner_sha",
            "src_bundle_sha256": "bundle_sha",
            "src_file_sha256": {"experiments/src/baselines.py": "b_sha"},
            "gpu_clock_policy": {"lock_mode": "locked_admin_nvidia_smi", "sm_clock_lock_target_mhz": 1980, "mem_clock_lock_target_mhz": 8001, "min_ref_sm_clock_mhz": 1950, "min_ref_mem_clock_mhz": 7900},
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

        clean_map = {(c["batch_size"], c["candidate_method"], c["reference_method"]): c for c in compiled["clean_paired_comparisons"]}
        unstable_map = {(c["batch_size"], c["candidate_method"], c["reference_method"]): c for c in compiled["unstable_paired_comparisons"]}
        b1_map = {(c["batch_size"], c["candidate_method"], c["reference_method"]): c for c in compiled["b1_unranked_summaries"]}

        assert clean_map[(8, "Exact-FP16", "Exact-FP32")]["conclusion"] == "faster_than_ref"
        assert clean_map[(8, "Noisy-Tie", "Exact-FP16")]["conclusion"] == "indistinguishable_within_95t_ci"
        assert (8, "Unstable-Method", "Exact-FP16") not in clean_map
        assert (8, "Unstable-Method", "Exact-FP16") in unstable_map
        assert unstable_map[(8, "Unstable-Method", "Exact-FP16")]["clean_only_subset"]["n_clean_pairs"] == 4
        assert b1_map[(1, "Exact-FP16", "Exact-FP32")]["conclusion"] == "not_ranked_cpu_overhead_limited_b1"
        assert compiled["pca_monotonicity_audit"]["gpu_b8_b32_raw_inversions"] == 0
        assert compiled["telemetry_and_calibration_overview"]["accepted_gpu_low_clock_violations"] == 0
    finally:
        build_tables.RAW_DIR = orig_raw
        build_tables.TABLES_DIR = orig_tab
