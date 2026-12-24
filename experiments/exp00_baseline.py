#!/usr/bin/env python3
"""Step 1 Publication-Grade Baseline Runner (exp00_baseline.py).

Enforces GEMINI.md and all measurement/correctness invariants:
  1. Identical shared query slices across all methods at each (device, batch_size)
     (>= 256 queries on GPU; shared prefix on CPU; full 1,024 test queries for BOTH GPU & CPU recall).
  2. Randomized method execution order per (dataset, seed, device, selectivity, batch_size)
     with logged seed, fixed warmup & timed pass counts, every pass time saved, and
     median + IQR alongside mean + SD.
  3. In-process NVML GPU telemetry (temperature, SM/mem clocks, P-state, power, throttle bits)
     sampled across timed passes; unstable runs explicitly flagged, never deleted.
  4. Separate 4-stage profiling runs (stage1_scan, candidate_select, gather, rerank) isolated
     from end-to-end timing.
  5. Full-range calibration grid up to N_db with explicit calibration_met_target status.
  6. Strict tie_tol = 0.0 float64 ground-truth evaluation + automatic ULP forensic audit
     of any Exact-FP32 or CS-Exact float32 rounding swap -> results/raw/exp00_fp32_forensics.json.
  7. Genuine device-native index-fitting and calibration timings (CPU timed on CPU, GPU on GPU).
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
from pathlib import Path
import platform
import sys
import time
from typing import Any

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.src.baselines import (  # noqa: E402
    FP16_NEG_INF,
    FP32_NEG_INF,
    Int8Artifacts,
    SubspaceArtifacts,
    _device_filter_mask,
    _int8_stage1_scores,
    _subspace_stage1_scores,
    build_int8_artifacts,
    build_subspace_artifacts,
    compute_query_residual_norms,
    execute_query_stream_detailed,
    inspect_cs_exact_single_query,
    profile_method_stages,
    run_cs_exact_batch,
    run_exact_fp16_batch,
    run_exact_fp32_batch,
    run_int8_refine_batch,
    run_subspace_fixed_L_batch,
    stage_breakdown_to_dict,
)
from experiments.src.datasets import PredicateFilter, load_split  # noqa: E402
from experiments.src.metrics import (  # noqa: E402
    GroundTruthMIPS,
    collect_exact_method_forensics,
    compute_exact_ground_truth,
    metrics_to_dict,
    summarize_retrieval_metrics,
)
from experiments.src.telemetry import NvmlSampler  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _derive_order_seed(dataset: str, seed: int, device: str, selectivity: float, batch_size: int) -> int:
    key = f"{dataset}|seed={seed}|dev={device}|sel={selectivity:.4f}|B={batch_size}"
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)


def _wake_gpu_pstate() -> None:
    """Run a brief untimed GEMM before a randomized method cell so slot-0 does not pay P8->P0 wake latency."""
    with torch.inference_mode():
        a = torch.randn((1024, 1024), device="cuda", dtype=torch.float16)
        for _ in range(4):
            a = a @ a
        torch.cuda.synchronize()


def _calibrate_fixed_L_full_range(
    stage1_scores_cal: torch.Tensor,
    gt_cal: GroundTruthMIPS,
    valid_mask_cal: torch.Tensor | None,
    l_grid: list[int],
    target_recall: float,
    query_chunk: int = 128,
) -> tuple[int, float, bool]:
    """Calibrate smallest L in l_grid (extended to n_db) achieving mean Recall@k >= target_recall on Q_cal.

    Processes calibration queries in memory-safe chunks using exact sorted top-k ordering
    across all N_db items so budgets above 49,152 up to N_db are evaluated accurately.
    """
    n_q, n_db = stage1_scores_cal.shape
    top_k = gt_cal.indices.shape[1]
    grid = sorted({min(n_db, max(top_k, int(v))) for v in l_grid} | {n_db})
    l_max = grid[-1]

    hit_counts_at_grid = np.zeros(len(grid), dtype=np.float64)
    grid_t = torch.tensor(grid, device=stage1_scores_cal.device, dtype=torch.int64)

    with torch.inference_mode():
        gt_idx_all = torch.from_numpy(gt_cal.indices).to(device=stage1_scores_cal.device, dtype=torch.int64)
        for q0 in range(0, n_q, query_chunk):
            q1 = min(n_q, q0 + query_chunk)
            scores_chunk = stage1_scores_cal[q0:q1].clone()
            if valid_mask_cal is not None:
                neg = FP16_NEG_INF if scores_chunk.dtype == torch.float16 else FP32_NEG_INF
                scores_chunk.masked_fill_(~valid_mask_cal[q0:q1], neg)

            _, sorted_idx = torch.topk(scores_chunk, k=l_max, dim=1, largest=True, sorted=True)
            gt_chunk = gt_idx_all[q0:q1]  # [B_c, k]

            hits_pos = torch.zeros((q1 - q0, l_max), device=scores_chunk.device, dtype=torch.int32)
            for c in range(top_k):
                hits_pos += (sorted_idx == gt_chunk[:, c : c + 1]).to(torch.int32)
            cum_hits = hits_pos.cumsum(dim=1)  # [B_c, l_max]
            sampled = torch.index_select(cum_hits, 1, grid_t - 1)  # [B_c, len(grid)]
            hit_counts_at_grid += sampled.sum(dim=0).cpu().numpy().astype(np.float64)

    mean_recalls = hit_counts_at_grid / float(n_q * top_k)
    for l_val, mean_rec in zip(grid, mean_recalls.tolist()):
        if mean_rec >= target_recall:
            return int(l_val), float(mean_rec), True
    return int(grid[-1]), float(mean_recalls[-1]), False


def _compute_stage1_cal_matrix(
    kind: str,
    q_cal_dev: torch.Tensor,
    sub_art: SubspaceArtifacts | None = None,
    i8_art: Int8Artifacts | None = None,
) -> torch.Tensor:
    with torch.inference_mode():
        if kind == "subspace":
            assert sub_art is not None
            return _subspace_stage1_scores(sub_art, q_cal_dev, valid_mask=None)
        if kind == "int8":
            assert i8_art is not None
            return _int8_stage1_scores(i8_art, q_cal_dev, valid_mask=None)
    raise ValueError(f"Unknown stage1 kind: {kind}")


def _effective_bytes_per_query(
    method: str,
    n_db: int,
    dim: int,
    rank_r: int,
    mean_cands: float,
    selectivity: float,
) -> float:
    mask_bytes = 0.0 if selectivity >= 1.0 else float(n_db)
    if method == "Exact-FP32":
        return float(n_db * dim * 4) + mask_bytes
    if method == "Exact-FP16":
        return float(n_db * dim * 2) + mask_bytes
    if method.startswith("INT8-TC-Refine"):
        return float(n_db * dim * 1 + n_db * 4) + float(mean_cands * dim * 4) + mask_bytes
    if method == "CS-Exact":
        return float(n_db * rank_r * 2 + n_db * 4) + float((mean_cands + 32.0) * dim * 4) + mask_bytes
    if method.startswith("PCA-TopL") or method.startswith("RP-TopL"):
        return float(n_db * rank_r * 2) + float(mean_cands * dim * 4) + mask_bytes
    return float(n_db * dim * 4)


def evaluate_setting(
    dataset_name: str,
    seed: int,
    device_str: str,
    selectivity: float,
    batch_sizes: list[int],
    x_db_np: np.ndarray,
    q_cal_np: np.ndarray,
    q_test_np: np.ndarray,
    cfg: dict[str, Any],
    gt_cal: GroundTruthMIPS,
    gt_test: GroundTruthMIPS,
    pfilter_cal: PredicateFilter | None,
    pfilter_test: PredicateFilter | None,
    pca_art: SubspaceArtifacts,
    rp_art: SubspaceArtifacts,
    i8_art: Int8Artifacts | None,
    x32_dev: torch.Tensor,
    x16_dev: torch.Tensor | None,
    nvml_sampler: NvmlSampler | None,
    forensic_events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    dev = x32_dev.device
    is_cuda = device_str == "cuda"
    top_k = int(cfg["top_k"])
    rank_r = int(cfg["subspace_rank"])
    k0_seeds = int(cfg["seed_candidates_k0"])
    l_grid = list(cfg["candidate_L_grid"])
    n_db, dim = x_db_np.shape

    q_cal_dev = torch.from_numpy(q_cal_np).to(device=dev, dtype=torch.float32)
    q_test_dev = torch.from_numpy(q_test_np).to(device=dev, dtype=torch.float32)

    db_keys_cal = torch.from_numpy(pfilter_cal.db_keys).to(dev) if pfilter_cal is not None else None
    q_starts_cal = torch.from_numpy(pfilter_cal.q_starts).to(dev) if pfilter_cal is not None else None
    valid_mask_cal = (
        _device_filter_mask(db_keys_cal, q_starts_cal, selectivity, 0, q_cal_np.shape[0])
        if pfilter_cal is not None
        else None
    )

    db_keys_test = torch.from_numpy(pfilter_test.db_keys).to(dev) if pfilter_test is not None else None
    q_starts_test = torch.from_numpy(pfilter_test.q_starts).to(dev) if pfilter_test is not None else None

    # Genuine device-native calibration on Q_cal (Rule 6 & Rule 8)
    if is_cuda:
        torch.cuda.synchronize()
    t_cal_pca0 = time.perf_counter()
    pca_cal_scores = _compute_stage1_cal_matrix("subspace", q_cal_dev, sub_art=pca_art)
    tuned_L: dict[str, tuple[int, float, bool]] = {}
    for target in cfg["target_recalls"]:
        t_str = f"{target:.2f}"
        tuned_L[f"PCA-TopL@{t_str}"] = _calibrate_fixed_L_full_range(
            pca_cal_scores, gt_cal, valid_mask_cal, l_grid, float(target)
        )
    del pca_cal_scores
    if is_cuda:
        torch.cuda.synchronize()
    cal_ms_pca = (time.perf_counter() - t_cal_pca0) * 1000.0

    t_cal_rp0 = time.perf_counter()
    rp_cal_scores = _compute_stage1_cal_matrix("subspace", q_cal_dev, sub_art=rp_art)
    for target in cfg["target_recalls"]:
        t_str = f"{target:.2f}"
        tuned_L[f"RP-TopL@{t_str}"] = _calibrate_fixed_L_full_range(
            rp_cal_scores, gt_cal, valid_mask_cal, l_grid, float(target)
        )
    del rp_cal_scores
    if is_cuda:
        torch.cuda.synchronize()
    cal_ms_rp = (time.perf_counter() - t_cal_rp0) * 1000.0

    cal_ms_i8 = 0.0
    if is_cuda and i8_art is not None:
        t_cal_i80 = time.perf_counter()
        i8_cal_scores = _compute_stage1_cal_matrix("int8", q_cal_dev, i8_art=i8_art)
        tuned_L["INT8-TC-Refine@0.99"] = _calibrate_fixed_L_full_range(
            i8_cal_scores, gt_cal, valid_mask_cal, [10, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024], 0.99
        )
        del i8_cal_scores
        torch.cuda.synchronize()
        cal_ms_i8 = (time.perf_counter() - t_cal_i80) * 1000.0

    del valid_mask_cal, q_cal_dev

    q_res_norms = compute_query_residual_norms(q_test_np, pca_art.u_r)

    # Build method specifications (exact same kernel used for recall and timing!)
    # Tuple: (name, aux_bytes, fit_ms, cal_ms, batch_fn, stage_profile_kwargs, cal_meta)
    method_specs: list[tuple[str, int, float, float, Any, dict[str, Any], dict[str, Any]]] = [
        (
            "Exact-FP32",
            0,
            0.0,
            0.0,
            lambda qb, vm: run_exact_fp32_batch(x32_dev, qb, vm, top_k=top_k),
            {"method_kind": "fp32"},
            {"tuned_L": n_db, "calibration_target": None, "cal_recall": 1.0, "calibration_met_target": True, "calibration_status": "exact_uncalibrated"},
        ),
    ]
    if is_cuda and x16_dev is not None and i8_art is not None:
        i8_l, i8_rec, i8_met = tuned_L["INT8-TC-Refine@0.99"]
        method_specs.extend(
            [
                (
                    "Exact-FP16",
                    int(x16_dev.numel() * 2),
                    0.0,
                    0.0,
                    lambda qb, vm: run_exact_fp16_batch(x16_dev, qb, vm, top_k=top_k),
                    {"method_kind": "fp16", "x16": x16_dev},
                    {"tuned_L": n_db, "calibration_target": None, "cal_recall": 1.0, "calibration_met_target": True, "calibration_status": "exact_uncalibrated"},
                ),
                (
                    "INT8-TC-Refine@0.99",
                    i8_art.aux_bytes,
                    i8_art.fit_time_ms,
                    cal_ms_i8,
                    lambda qb, vm, lv=i8_l: run_int8_refine_batch(x32_dev, i8_art, qb, vm, l_cand=lv, top_k=top_k),
                    {"method_kind": "int8_fixed", "i8_art": i8_art, "l_cand": i8_l},
                    {
                        "tuned_L": i8_l,
                        "calibration_target": 0.99,
                        "cal_recall": round(i8_rec, 6),
                        "calibration_met_target": bool(i8_met),
                        "calibration_status": "calibrated" if i8_met else "not_calibrated_grid_saturated",
                    },
                ),
            ]
        )

    method_specs.append(
        (
            "CS-Exact",
            pca_art.aux_bytes,
            pca_art.fit_time_ms,
            0.0,
            lambda qb, vm: run_cs_exact_batch(x32_dev, pca_art, qb, vm, top_k=top_k, k0_seeds=k0_seeds),
            {"method_kind": "cs_exact", "sub_art": pca_art, "k0_seeds": k0_seeds},
            {"tuned_L": -1, "calibration_target": None, "cal_recall": 1.0, "calibration_met_target": True, "calibration_status": "exact_uncalibrated"},
        )
    )

    for target in cfg["target_recalls"]:
        t_val = float(target)
        t_str = f"{t_val:.2f}"
        p_name = f"PCA-TopL@{t_str}"
        r_name = f"RP-TopL@{t_str}"
        p_l, p_rec, p_met = tuned_L[p_name]
        r_l, r_rec, r_met = tuned_L[r_name]
        method_specs.append(
            (
                p_name,
                int(pca_art.u_r.numel() * 4 + pca_art.c16.numel() * 2),
                pca_art.fit_time_ms,
                cal_ms_pca,
                lambda qb, vm, lv=p_l: run_subspace_fixed_L_batch(x32_dev, pca_art, qb, vm, l_cand=lv, top_k=top_k),
                {"method_kind": "subspace_fixed", "sub_art": pca_art, "l_cand": p_l},
                {
                    "tuned_L": p_l,
                    "calibration_target": t_val,
                    "cal_recall": round(p_rec, 6),
                    "calibration_met_target": bool(p_met),
                    "calibration_status": "calibrated" if p_met else "not_calibrated_grid_saturated",
                },
            )
        )
        method_specs.append(
            (
                r_name,
                int(rp_art.u_r.numel() * 4 + rp_art.c16.numel() * 2),
                rp_art.fit_time_ms,
                cal_ms_rp,
                lambda qb, vm, lv=r_l: run_subspace_fixed_L_batch(x32_dev, rp_art, qb, vm, l_cand=lv, top_k=top_k),
                {"method_kind": "subspace_fixed", "sub_art": rp_art, "l_cand": r_l},
                {
                    "tuned_L": r_l,
                    "calibration_target": t_val,
                    "cal_recall": round(r_rec, 6),
                    "calibration_met_target": bool(r_met),
                    "calibration_status": "calibrated" if r_met else "not_calibrated_grid_saturated",
                },
            )
        )

    # -----------------------------------------------------------------------
    # Step A: Full 1,024-query Recall & Candidate Evaluation (Rule 5 & Rule 7)
    # -----------------------------------------------------------------------
    eval_bsz = max(batch_sizes)
    eval_cache: dict[str, tuple[dict[str, float], float]] = {}
    for m_name, _, _, _, batch_fn, _, _ in method_specs:
        full_res = execute_query_stream_detailed(
            batch_fn=batch_fn,
            queries_dev=q_test_dev,
            batch_size=eval_bsz,
            top_k=top_k,
            db_keys_dev=db_keys_test,
            q_starts_dev=q_starts_test,
            selectivity=selectivity,
            warmup_iters=0,
            timed_iters=1,
            nvml_sampler=None,
        )
        eval_m = summarize_retrieval_metrics(
            full_res.pred_indices, full_res.cand_counts, x_db_np, q_test_np, gt_test, query_residual_norms=q_res_norms
        )
        eff_bytes = _effective_bytes_per_query(
            m_name, n_db=n_db, dim=dim, rank_r=rank_r, mean_cands=eval_m.mean_candidates, selectivity=selectivity
        )
        eval_cache[m_name] = (metrics_to_dict(eval_m), eff_bytes)

        # Forensic inspection if Exact-FP32 or CS-Exact misses any float64 neighbor across all 1,024 test queries
        if m_name in ("Exact-FP32", "CS-Exact") and eval_m.mean_recall < 1.0:
            cs_checker = None
            if m_name == "CS-Exact":
                def _cs_check(qi: int, mid: int, eid: int) -> dict[str, object]:
                    vm_1d = (
                        _device_filter_mask(db_keys_test, q_starts_test, selectivity, qi, qi + 1)[0]
                        if db_keys_test is not None and q_starts_test is not None
                        else None
                    )
                    return inspect_cs_exact_single_query(
                        x32_dev, pca_art, q_test_dev[qi], vm_1d, top_k=top_k, k0_seeds=k0_seeds, missed_id=mid, extra_id=eid
                    )
                cs_checker = _cs_check

            forensic_events.extend(
                collect_exact_method_forensics(
                    dataset=dataset_name,
                    seed=seed,
                    device=device_str,
                    selectivity=selectivity,
                    batch_size=eval_bsz,
                    method=m_name,
                    pred_indices=full_res.pred_indices,
                    x_db=x_db_np,
                    queries=q_test_np,
                    gt=gt_test,
                    cs_keep_check_fn=cs_checker,
                )
            )

    # -----------------------------------------------------------------------
    # Step B (End-to-End Timing in Randomized Order) + Step C (Separate Stage Profiling)
    # -----------------------------------------------------------------------
    timing_cfg = cfg["timing"]
    records_by_key: dict[tuple[int, str], dict[str, Any]] = {}

    for bsz in batch_sizes:
        if is_cuda:
            n_shared_q = int(timing_cfg["gpu_shared_queries"][bsz])
            w_iters = int(timing_cfg["warmup_iters_gpu"][bsz])
            t_iters = int(timing_cfg["timed_iters_gpu"][bsz])
            _wake_gpu_pstate()
        else:
            n_shared_q = int(timing_cfg["cpu_shared_queries"][bsz])
            w_iters = int(timing_cfg["warmup_iters_cpu"][bsz])
            t_iters = int(timing_cfg["timed_iters_cpu"][bsz])

        n_shared_q = min(n_shared_q, q_test_dev.shape[0])
        q_shared_dev = q_test_dev[:n_shared_q]
        q_starts_shared = q_starts_test[:n_shared_q] if q_starts_test is not None else None
        gt_shared = GroundTruthMIPS(
            indices=gt_test.indices[:n_shared_q],
            scores=gt_test.scores[:n_shared_q],
            active_counts=gt_test.active_counts[:n_shared_q],
        )

        order_seed = _derive_order_seed(dataset_name, seed, device_str, selectivity, bsz)
        perm = np.random.default_rng(order_seed).permutation(len(method_specs)).tolist()

        # Step B: End-to-End Timing ONLY (randomized method order, NVML telemetry, zero internal stage barriers)
        e2e_results: dict[str, tuple[int, Any]] = {}
        for exec_rank, spec_idx in enumerate(perm):
            if is_cuda and nvml_sampler is not None:
                pre_snap = nvml_sampler.sample()
                if pre_snap.available and pre_snap.temp_c >= 80:
                    time.sleep(2.0)
                    _wake_gpu_pstate()
            m_name, _, _, _, batch_fn, _, _ = method_specs[spec_idx]
            t_res = execute_query_stream_detailed(
                batch_fn=batch_fn,
                queries_dev=q_shared_dev,
                batch_size=bsz,
                top_k=top_k,
                db_keys_dev=db_keys_test,
                q_starts_dev=q_starts_shared,
                selectivity=selectivity,
                warmup_iters=w_iters,
                timed_iters=t_iters,
                nvml_sampler=nvml_sampler if is_cuda else None,
            )
            e2e_results[m_name] = (exec_rank, t_res)

            # Check exact-method forensics at this specific batch size B as well (detects cuBLAS B-dependent reductions)
            if m_name in ("Exact-FP32", "CS-Exact") and bsz != eval_bsz:
                slice_m = summarize_retrieval_metrics(
                    t_res.pred_indices, t_res.cand_counts, x_db_np, q_test_np[:n_shared_q], gt_shared
                )
                if slice_m.mean_recall < 1.0:
                    forensic_events.extend(
                        collect_exact_method_forensics(
                            dataset=dataset_name,
                            seed=seed,
                            device=device_str,
                            selectivity=selectivity,
                            batch_size=bsz,
                            method=m_name + "_timed_slice",
                            pred_indices=t_res.pred_indices,
                            x_db=x_db_np,
                            queries=q_test_np[:n_shared_q],
                            gt=gt_shared,
                        )
                    )

        # Step C: Separate 4-Stage Kernel Profiling (after all E2E measurements for this B finish)
        sp_warm = int(timing_cfg["stage_profile_warmup"])
        sp_iters = int(timing_cfg["stage_profile_iters"])
        for m_name, aux_bytes, fit_ms, cal_ms, _, sp_kwargs, cal_meta in method_specs:
            exec_rank, t_res = e2e_results[m_name]
            m_dict, eff_bytes = eval_cache[m_name]
            slice_eval = summarize_retrieval_metrics(
                t_res.pred_indices, t_res.cand_counts, x_db_np, q_test_np[:n_shared_q], gt_shared
            )

            stage_bd = profile_method_stages(
                queries_dev=q_shared_dev,
                batch_size=bsz,
                top_k=top_k,
                db_keys_dev=db_keys_test,
                q_starts_dev=q_starts_shared,
                selectivity=selectivity,
                x32=x32_dev,
                warmup_iters=sp_warm,
                profile_iters=sp_iters,
                **sp_kwargs,
            )

            rec_row: dict[str, Any] = {
                "dataset": dataset_name,
                "dim": dim,
                "n_db": n_db,
                "seed": seed,
                "device": device_str,
                "selectivity": selectivity,
                "batch_size": bsz,
                "method": m_name,
                "subspace_rank": rank_r,
                "n_queries_eval_recall": int(q_test_np.shape[0]),
                "n_queries_timed": t_res.n_queries_timed,
                "timed_query_slice": f"0:{t_res.n_queries_timed}",
                "method_order_seed": order_seed,
                "method_exec_rank": exec_rank,
                "warmup_iters": t_res.warmup_iters,
                "timed_iters": t_res.timed_iters,
                "tuned_L": cal_meta["tuned_L"],
                "calibration_target": cal_meta["calibration_target"],
                "cal_recall": cal_meta["cal_recall"],
                "calibration_met_target": cal_meta["calibration_met_target"],
                "calibration_status": cal_meta["calibration_status"],
                "cal_tune_ms": round(cal_ms, 2),
                "index_fit_ms": round(fit_ms, 2),
                "index_aux_mb": round(aux_bytes / (1024.0 * 1024.0), 3),
                "effective_mb_per_query": round(eff_bytes / (1024.0 * 1024.0), 3),
                "latency_us_median": t_res.latency_us_median,
                "latency_us_iqr": t_res.latency_us_iqr,
                "latency_us_q25": t_res.latency_us_q25,
                "latency_us_q75": t_res.latency_us_q75,
                "latency_us_mean": t_res.latency_us_mean,
                "latency_us_sd": t_res.latency_us_sd,
                "latency_ms_per_query": round(t_res.latency_us_median / 1000.0, 6),
                "batch_latency_ms_median": round((t_res.latency_us_median * bsz) / 1000.0, 4),
                "qps_median": round(1e6 / max(t_res.latency_us_median, 1e-9), 2),
                "peak_vram_mb": t_res.peak_vram_mb,
                "timed_slice_mean_recall": round(slice_eval.mean_recall, 6),
                **stage_breakdown_to_dict(stage_bd),
                **m_dict,
                **t_res.telemetry,
                "pass_times_ms": t_res.pass_times_ms,
                "pass_us_per_query": t_res.pass_us_per_query,
            }
            records_by_key[(bsz, m_name)] = rec_row

    # Return in deterministic canonical order while preserving logged method_exec_rank
    ordered_records: list[dict[str, Any]] = []
    for bsz in batch_sizes:
        for m_name, *_ in method_specs:
            ordered_records.append(records_by_key[(bsz, m_name)])
    return ordered_records


def aggregate_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple, list[dict[str, Any]]] = {}
    for r in records:
        key = (r["dataset"], r["device"], r["selectivity"], r["batch_size"], r["method"])
        grouped.setdefault(key, []).append(r)

    summaries: list[dict[str, Any]] = []
    metric_keys = [
        "latency_us_median",
        "latency_us_iqr",
        "latency_us_mean",
        "qps_median",
        "stage1_scan_us_per_q",
        "candidate_select_us_per_q",
        "gather_us_per_q",
        "rerank_us_per_q",
        "mean_recall",
        "complete_set_rate",
        "p10_recall",
        "hard_decile_mean_recall",
        "mean_candidates",
        "candidate_ratio",
        "effective_mb_per_query",
        "index_fit_ms",
        "cal_tune_ms",
    ]
    for (ds, dev, sel, bsz, meth), rows in grouped.items():
        rows_sorted = sorted(rows, key=lambda x: int(x["seed"]))
        agg: dict[str, Any] = {
            "dataset": ds,
            "device": dev,
            "selectivity": sel,
            "batch_size": bsz,
            "method": meth,
            "n_seeds": len(rows_sorted),
            "n_queries_eval_recall": int(rows_sorted[0]["n_queries_eval_recall"]),
            "n_queries_timed": int(rows_sorted[0]["n_queries_timed"]),
            "n_calibrated_seeds": sum(1 for x in rows_sorted if x["calibration_met_target"]),
            "n_unstable_runs": sum(1 for x in rows_sorted if x["timing_unstable"]),
        }
        for mk in metric_keys:
            vals = np.asarray([float(x[mk]) for x in rows_sorted], dtype=np.float64)
            q25 = float(np.quantile(vals, 0.25))
            q75 = float(np.quantile(vals, 0.75))
            agg[f"{mk}_median"] = round(float(np.median(vals)), 6)
            agg[f"{mk}_iqr"] = round(q75 - q25, 6)
            agg[f"{mk}_mean"] = round(float(np.mean(vals)), 6)
            agg[f"{mk}_sd"] = round(float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0, 6)
        summaries.append(agg)
    return summaries


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute Publication-Grade Step 1 Baseline (exp00_baseline.py)")
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "experiments" / "configs" / "exp00_baseline.yaml"),
        help="Path to declarative YAML config",
    )
    parser.add_argument("--datasets", nargs="*", default=None, help="Optional subset of dataset names (for dry-run validation)")
    parser.add_argument("--seeds", nargs="*", type=int, default=None, help="Optional subset of seeds (for dry-run validation)")
    parser.add_argument("--skip-cpu", action="store_true", help="Skip CPU parity slice")
    parser.add_argument("--output-tag", type=str, default="exp00_baseline", help="Output filename stem in /results/raw/")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    seeds: list[int] = [int(s) for s in (args.seeds if args.seeds else cfg["seeds"])]
    cpu_seeds_set: set[int] = (
        set(seeds) if args.seeds else {int(s) for s in cfg.get("cpu_seeds", seeds[:3])}
    )
    top_k = int(cfg["top_k"])
    rank_r = int(cfg["subspace_rank"])
    n_cal = int(cfg["n_cal_queries"])
    n_test = int(cfg["n_test_queries"])

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for primary Tensor-Core evaluation.")

    selected_datasets = {
        k: v for k, v in cfg["datasets"].items() if (args.datasets is None or k in args.datasets)
    }
    if not selected_datasets:
        raise ValueError(f"No datasets matched --datasets={args.datasets}")

    nvml = NvmlSampler(0)
    t_start = time.perf_counter()
    all_records: list[dict[str, Any]] = []
    forensic_events: list[dict[str, Any]] = []
    dataset_metadata: dict[str, Any] = {}

    try:
        for ds_name, ds_cfg in selected_datasets.items():
            print(f"\n=== Dataset: {ds_name} (N={ds_cfg['n_db']}, d={ds_cfg['dim']}) ===", flush=True)
            for seed in seeds:
                split = load_split(ds_name, ds_cfg, seed=seed, n_cal=n_cal, n_test=n_test, rank_r=rank_r)
                if ds_name not in dataset_metadata:
                    dataset_metadata[ds_name] = split.metadata

                # Precompute exact float64 ground truth for unfiltered queries once per seed
                gt_cal_unfilt = compute_exact_ground_truth(split.x_db, split.q_cal, top_k=top_k, pred_filter=None, device="cuda")
                gt_test_unfilt = compute_exact_ground_truth(split.x_db, split.q_test, top_k=top_k, pred_filter=None, device="cuda")

                # 1. GPU Index Build & Unfiltered Multi-Batch Sweep (B in {1, 8, 32})
                dev_cuda = torch.device("cuda")
                x32_gpu = torch.from_numpy(split.x_db).to(device=dev_cuda, dtype=torch.float32)
                x16_gpu = x32_gpu.to(torch.float16)
                pca_gpu = build_subspace_artifacts(
                    x32_gpu, rank_r=rank_r, seed=seed, max_fit_samples=int(cfg["pca_fit_max_samples"]), use_random_projection=False
                )
                rp_gpu = build_subspace_artifacts(
                    x32_gpu, rank_r=rank_r, seed=seed, max_fit_samples=int(cfg["pca_fit_max_samples"]), use_random_projection=True
                )
                i8_gpu = build_int8_artifacts(x32_gpu)

                recs_unfilt = evaluate_setting(
                    dataset_name=ds_name,
                    seed=seed,
                    device_str="cuda",
                    selectivity=1.0,
                    batch_sizes=[int(b) for b in cfg["batch_sizes"]],
                    x_db_np=split.x_db,
                    q_cal_np=split.q_cal,
                    q_test_np=split.q_test,
                    cfg=cfg,
                    gt_cal=gt_cal_unfilt,
                    gt_test=gt_test_unfilt,
                    pfilter_cal=None,
                    pfilter_test=None,
                    pca_art=pca_gpu,
                    rp_art=rp_gpu,
                    i8_art=i8_gpu,
                    x32_dev=x32_gpu,
                    x16_dev=x16_gpu,
                    nvml_sampler=nvml,
                    forensic_events=forensic_events,
                )
                all_records.extend(recs_unfilt)

                # 2. Predicate-Filtered GPU Sweep (selectivities 0.10 and 0.02 at B = 8)
                for sel in cfg["filter_selectivities"]:
                    sel_f = float(sel)
                    if sel_f >= 1.0:
                        continue
                    pf_cal = PredicateFilter.create(split.x_db.shape[0], n_cal, sel_f, seed=seed + 100)
                    pf_test = PredicateFilter.create(split.x_db.shape[0], n_test, sel_f, seed=seed + 200)
                    gt_cal_f = compute_exact_ground_truth(split.x_db, split.q_cal, top_k=top_k, pred_filter=pf_cal, device="cuda")
                    gt_test_f = compute_exact_ground_truth(split.x_db, split.q_test, top_k=top_k, pred_filter=pf_test, device="cuda")

                    recs_filt = evaluate_setting(
                        dataset_name=ds_name,
                        seed=seed,
                        device_str="cuda",
                        selectivity=sel_f,
                        batch_sizes=[8],
                        x_db_np=split.x_db,
                        q_cal_np=split.q_cal,
                        q_test_np=split.q_test,
                        cfg=cfg,
                        gt_cal=gt_cal_f,
                        gt_test=gt_test_f,
                        pfilter_cal=pf_cal,
                        pfilter_test=pf_test,
                        pca_art=pca_gpu,
                        rp_art=rp_gpu,
                        i8_art=i8_gpu,
                        x32_dev=x32_gpu,
                        x16_dev=x16_gpu,
                        nvml_sampler=nvml,
                        forensic_events=forensic_events,
                    )
                    all_records.extend(recs_filt)

                del x32_gpu, x16_gpu, pca_gpu, rp_gpu, i8_gpu
                torch.cuda.empty_cache()

                # 3. Genuine CPU Index Build, Calibration, Full 1,024-Query Recall & Shared-Slice Timing (Rules 5 & 8)
                if not args.skip_cpu and (seed in cpu_seeds_set):
                    dev_cpu = torch.device("cpu")
                    x32_cpu = torch.from_numpy(split.x_db).to(device=dev_cpu, dtype=torch.float32)
                    pca_cpu = build_subspace_artifacts(
                        x32_cpu, rank_r=rank_r, seed=seed, max_fit_samples=int(cfg["pca_fit_max_samples"]), use_random_projection=False
                    )
                    rp_cpu = build_subspace_artifacts(
                        x32_cpu, rank_r=rank_r, seed=seed, max_fit_samples=int(cfg["pca_fit_max_samples"]), use_random_projection=True
                    )
                    recs_cpu = evaluate_setting(
                        dataset_name=ds_name,
                        seed=seed,
                        device_str="cpu",
                        selectivity=1.0,
                        batch_sizes=[int(b) for b in cfg.get("cpu_batch_sizes", [1, 32])],
                        x_db_np=split.x_db,
                        q_cal_np=split.q_cal,
                        q_test_np=split.q_test,  # ALL 1,024 test queries for CPU recall (Rule 5)
                        cfg=cfg,
                        gt_cal=gt_cal_unfilt,
                        gt_test=gt_test_unfilt,
                        pfilter_cal=None,
                        pfilter_test=None,
                        pca_art=pca_cpu,
                        rp_art=rp_cpu,
                        i8_art=None,
                        x32_dev=x32_cpu,
                        x16_dev=None,
                        nvml_sampler=None,
                        forensic_events=forensic_events,
                    )
                    all_records.extend(recs_cpu)
                    del x32_cpu, pca_cpu, rp_cpu

                b8_fp16 = next(r for r in recs_unfilt if r["method"] == "Exact-FP16" and r["batch_size"] == 8)
                b8_cs = next(r for r in recs_unfilt if r["method"] == "CS-Exact" and r["batch_size"] == 8)
                b8_pca99 = next(r for r in recs_unfilt if r["method"] == "PCA-TopL@0.99" and r["batch_size"] == 8)
                b8_rp99 = next(r for r in recs_unfilt if r["method"] == "RP-TopL@0.99" and r["batch_size"] == 8)
                print(
                    f"  [seed={seed}] B=8 GPU (med+-IQR): "
                    f"FP16={b8_fp16['latency_us_median']:.1f}+-{b8_fp16['latency_us_iqr']:.1f}us "
                    f"(T={b8_fp16['gpu_temp_c_max']}C, {b8_fp16['gpu_sm_clock_mhz_median']}MHz) | "
                    f"CS={b8_cs['latency_us_median']:.1f}us (rec={b8_cs['mean_recall']:.6f}) | "
                    f"PCA99={b8_pca99['latency_us_median']:.1f}us (L={b8_pca99['tuned_L']}, rec={b8_pca99['mean_recall']:.4f}) | "
                    f"RP99={b8_rp99['latency_us_median']:.1f}us (L={b8_rp99['tuned_L']}, cal_ok={b8_rp99['calibration_met_target']}, rec={b8_rp99['mean_recall']:.4f})",
                    flush=True,
                )
    finally:
        nvml.close()

    summaries = aggregate_records(all_records)
    elapsed_s = time.perf_counter() - t_start

    raw_dir = ROOT / "results" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_tag
    json_out = raw_dir / f"{stem}.json"
    csv_out = raw_dir / f"{stem}.csv"
    forensics_out = raw_dir / f"{stem}_fp32_forensics.json"

    env_meta = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_logical_cores": multiprocessing.cpu_count(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda_version": torch.version.cuda,
        "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
    }

    payload = {
        "experiment_id": stem,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(elapsed_s, 2),
        "config_path": str(cfg_path.relative_to(ROOT)),
        "config_sha256": _sha256(cfg_path),
        "script_sha256": _sha256(Path(__file__).resolve()),
        "environment": env_meta,
        "config": cfg,
        "dataset_metadata": dataset_metadata,
        "forensic_ulp_discrepancy_count": len(forensic_events),
        "aggregated_summary": summaries,
        "raw_records": all_records,
    }
    json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    forensics_payload = {
        "experiment_id": stem,
        "timestamp_utc": payload["timestamp_utc"],
        "ground_truth_precision": "IEEE-754 float64 (tie_tol = 0.0)",
        "total_exact_method_discrepancy_events": len(forensic_events),
        "events": forensic_events,
    }
    forensics_out.write_text(json.dumps(forensics_payload, indent=2), encoding="utf-8")

    if all_records:
        # Serialize list fields cleanly as JSON strings in CSV
        csv_rows = []
        for r in all_records:
            flat = {}
            for k, v in r.items():
                flat[k] = json.dumps(v) if isinstance(v, (list, dict)) else v
            csv_rows.append(flat)
        fieldnames = list(csv_rows[0].keys())
        with csv_out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)

    print(
        f"\nSaved {len(all_records)} records -> {json_out}, {csv_out}, and {len(forensic_events)} forensic event(s) -> {forensics_out} in {elapsed_s:.1f}s.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
