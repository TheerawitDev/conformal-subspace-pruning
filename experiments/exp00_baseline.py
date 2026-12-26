#!/usr/bin/env python3
"""Step 1 Publication-Grade Baseline Runner (exp00_baseline.py).

Enforces GEMINI.md and all measurement/correctness invariants:
  1. Identical shared query slices and pass repeats across all methods at each (device, batch_size).
  2. Validated Win32 P-core 0 thread pinning applied equally to all methods and logged per run.
  3. Randomized method execution order per (dataset, seed, device, selectivity, batch_size)
     with logged seed, longer timed passes, enqueue + total pass times saved, and
     median + IQR alongside mean + SD.
  4. In-process NVML GPU telemetry enforcing fixed SM/memory clock reference floors
     (SM >= 1950 MHz, memory >= 7900 MHz under 1980/8001 MHz locked clocks) even when constant,
     with bounded retries where EVERY attempt is kept and labeled.
  5. At GPU batch size 1, enqueue and total times are recorded and latency is explicitly
     labeled as CPU-overhead-limited (excluded from GPU method rankings).
  6. SHA-256 hashes recorded for every file in experiments/src/ as well as runner and config.
  7. Verified recall-reuse mode (--reuse-recall-from) re-running only timing & stage profiling
     when split/algorithm settings match, with runtime recall cross-checks on timed slices.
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
    StreamTimingResult,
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
from experiments.src.telemetry import NvmlSampler, ThreadAffinityGuard  # noqa: E402

RECALL_METRIC_KEYS = (
    "mean_recall",
    "complete_set_rate",
    "p10_recall",
    "p05_recall",
    "min_recall",
    "hard_decile_mean_recall",
    "hard_decile_p10_recall",
    "mean_score_regret",
    "mean_candidates",
    "p95_candidates",
    "candidate_ratio",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect_src_file_hashes(src_dir: Path | None = None) -> tuple[dict[str, str], str]:
    """Compute SHA-256 of every Python source file in experiments/src/ and a bundle digest."""
    target_dir = src_dir if src_dir is not None else (ROOT / "experiments" / "src")
    file_hashes: dict[str, str] = {}
    bundle_hasher = hashlib.sha256()
    for py_file in sorted(target_dir.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        rel = py_file.resolve().relative_to(ROOT.resolve()).as_posix() if py_file.resolve().is_relative_to(ROOT.resolve()) else py_file.name
        digest = _sha256(py_file)
        file_hashes[rel] = digest
        bundle_hasher.update(f"{rel}:{digest}\n".encode("utf-8"))
    return file_hashes, bundle_hasher.hexdigest()


def _derive_order_seed(dataset: str, seed: int, device: str, selectivity: float, batch_size: int) -> int:
    key = f"{dataset}|seed={seed}|dev={device}|sel={selectivity:.4f}|B={batch_size}"
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)


def _wake_gpu_pstate() -> None:
    """Run a brief untimed GEMM before a randomized method cell or retry."""
    with torch.inference_mode():
        a = torch.randn((1024, 1024), device="cuda", dtype=torch.float16)
        for _ in range(6):
            a = a @ a
        torch.cuda.synchronize()


def _build_telemetry_kwargs(cfg: dict[str, Any]) -> dict[str, object]:
    policy = cfg.get("timing", {}).get("gpu_clock_policy", {})
    return {
        "max_safe_temp_c": int(policy.get("max_safe_temp_c", 85)),
        "max_sm_clock_rel_drift": float(policy.get("max_sm_clock_rel_drift", 0.15)),
        "max_rel_iqr": float(policy.get("max_rel_iqr", 0.20)),
        "min_ref_sm_clock_mhz": policy.get("min_ref_sm_clock_mhz", 1950),
        "min_ref_mem_clock_mhz": policy.get("min_ref_mem_clock_mhz", 7900),
        "sm_clock_lock_target_mhz": policy.get("sm_clock_lock_target_mhz", 1980),
        "mem_clock_lock_target_mhz": policy.get("mem_clock_lock_target_mhz", 8001),
        "clock_lock_mode": str(policy.get("lock_mode", "locked_admin_nvidia_smi")),
    }


def _execute_timed_with_retries(
    batch_fn: Any,
    queries_dev: torch.Tensor,
    batch_size: int,
    top_k: int,
    db_keys_dev: torch.Tensor | None,
    q_starts_dev: torch.Tensor | None,
    selectivity: float,
    warmup_iters: int,
    timed_iters: int,
    pass_repeats: int,
    nvml_sampler: NvmlSampler | None,
    telemetry_kwargs: dict[str, object],
    max_retries: int,
) -> tuple[StreamTimingResult, list[dict[str, Any]], int, str]:
    """Run timed passes with bounded retries on instability; keep and label EVERY attempt."""
    is_cuda = queries_dev.device.type == "cuda"
    max_attempts = max(1, 1 + int(max_retries))
    attempts_meta: list[dict[str, Any]] = []
    results_list: list[StreamTimingResult] = []

    selected_idx = 1
    selected_label = "selected_clean_initial"

    for attempt_idx in range(1, max_attempts + 1):
        if is_cuda and nvml_sampler is not None:
            pre_snap = nvml_sampler.sample()
            if pre_snap.available and pre_snap.temp_c >= 80:
                time.sleep(2.0)
            if attempt_idx > 1:
                _wake_gpu_pstate()

        t_res = execute_query_stream_detailed(
            batch_fn=batch_fn,
            queries_dev=queries_dev,
            batch_size=batch_size,
            top_k=top_k,
            db_keys_dev=db_keys_dev,
            q_starts_dev=q_starts_dev,
            selectivity=selectivity,
            warmup_iters=warmup_iters,
            timed_iters=timed_iters,
            pass_repeats=pass_repeats,
            nvml_sampler=nvml_sampler if is_cuda else None,
            telemetry_kwargs=telemetry_kwargs,
        )
        results_list.append(t_res)
        unstable = bool(t_res.telemetry["timing_unstable"])

        if not unstable:
            is_sel = True
            label = "selected_clean_initial" if attempt_idx == 1 else f"selected_clean_retry_{attempt_idx - 1}"
            selected_idx = attempt_idx
            selected_label = label
        elif attempt_idx < max_attempts:
            is_sel = False
            label = f"rejected_unstable_attempt_{attempt_idx}_retrying"
        else:
            is_sel = True
            label = f"selected_after_{max_attempts}_attempts_still_unstable"
            selected_idx = attempt_idx
            selected_label = label

        attempts_meta.append(
            {
                "attempt_index": attempt_idx,
                "max_attempts": max_attempts,
                "is_selected_attempt": is_sel,
                "attempt_label": label,
                "n_queries_timed": t_res.n_queries_timed,
                "pass_repeats": t_res.pass_repeats,
                "queries_per_pass": t_res.queries_per_pass,
                "warmup_iters": t_res.warmup_iters,
                "timed_iters": t_res.timed_iters,
                "latency_us_median": t_res.latency_us_median,
                "latency_us_iqr": t_res.latency_us_iqr,
                "latency_us_mean": t_res.latency_us_mean,
                "latency_us_sd": t_res.latency_us_sd,
                "enqueue_us_median": t_res.enqueue_us_median,
                "enqueue_us_iqr": t_res.enqueue_us_iqr,
                "enqueue_us_mean": t_res.enqueue_us_mean,
                "enqueue_us_sd": t_res.enqueue_us_sd,
                "enqueue_fraction_of_total": t_res.enqueue_fraction_of_total,
                "host_logical_cpu_start": t_res.host_logical_cpu_start,
                "host_logical_cpu_end": t_res.host_logical_cpu_end,
                "pass_times_ms": t_res.pass_times_ms,
                "pass_us_per_query": t_res.pass_us_per_query,
                "pass_enqueue_times_ms": t_res.pass_enqueue_times_ms,
                "pass_enqueue_us_per_query": t_res.pass_enqueue_us_per_query,
                **t_res.telemetry,
            }
        )
        if not unstable:
            break

    return results_list[selected_idx - 1], attempts_meta, selected_idx, selected_label


def _calibrate_fixed_L_full_range(
    stage1_scores_cal: torch.Tensor,
    gt_cal: GroundTruthMIPS,
    valid_mask_cal: torch.Tensor | None,
    l_grid: list[int],
    target_recall: float,
    query_chunk: int = 128,
) -> tuple[int, float, bool]:
    """Calibrate smallest L in l_grid (extended to n_db) achieving mean Recall@k >= target_recall on Q_cal."""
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
            gt_chunk = gt_idx_all[q0:q1]

            hits_pos = torch.zeros((q1 - q0, l_max), device=scores_chunk.device, dtype=torch.int32)
            for c in range(top_k):
                hits_pos += (sorted_idx == gt_chunk[:, c : c + 1]).to(torch.int32)
            cum_hits = hits_pos.cumsum(dim=1)
            sampled = torch.index_select(cum_hits, 1, grid_t - 1)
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


def load_verified_recall_cache(
    prior_json_path: Path,
    cfg: dict[str, Any],
) -> tuple[dict[tuple[str, int, str, float, str], dict[str, Any]], dict[str, str], list[dict[str, Any]]]:
    """Load and verify compatibility of reviewed recall records so timing-only reruns remain exact."""
    if not prior_json_path.exists():
        raise FileNotFoundError(f"--reuse-recall-from file does not exist: {prior_json_path}")

    prior = json.loads(prior_json_path.read_text(encoding="utf-8"))
    prior_cfg = prior.get("config", {})
    invariant_keys = [
        "top_k",
        "subspace_rank",
        "seed_candidates_k0",
        "pca_fit_max_samples",
        "n_cal_queries",
        "n_test_queries",
        "target_recalls",
        "candidate_L_grid",
    ]
    for k in invariant_keys:
        if prior_cfg.get(k) != cfg.get(k):
            raise ValueError(
                f"Cannot reuse recall from {prior_json_path}: config[{k!r}] changed "
                f"({prior_cfg.get(k)!r} != {cfg.get(k)!r})"
            )

    lookup: dict[tuple[str, int, str, float, str], dict[str, Any]] = {}
    for r in prior.get("raw_records", []):
        key = (
            str(r["dataset"]),
            int(r["seed"]),
            str(r["device"]),
            round(float(r["selectivity"]), 4),
            str(r["method"]),
        )
        # Recall & calibration fields are invariant across batch_sizes; keep max batch_size (eval_bsz) record
        prev = lookup.get(key)
        if prev is None or int(r["batch_size"]) >= int(prev["batch_size"]):
            lookup[key] = r

    prior_forensics_path = prior_json_path.with_name(f"{prior_json_path.stem}_fp32_forensics.json")
    prior_events: list[dict[str, Any]] = []
    if prior_forensics_path.exists():
        f_payload = json.loads(prior_forensics_path.read_text(encoding="utf-8"))
        prior_events = list(f_payload.get("events", []))

    source_meta = {
        "recall_reused_from": (
            prior_json_path.resolve().relative_to(ROOT.resolve()).as_posix()
            if prior_json_path.resolve().is_relative_to(ROOT.resolve())
            else str(prior_json_path)
        ),
        "recall_source_sha256": _sha256(prior_json_path),
        "prior_dataset_pool_sha256": {
            ds: str(meta.get("cached_pool_sha256", ""))
            for ds, meta in prior.get("dataset_metadata", {}).items()
        },
    }
    return lookup, source_meta, prior_events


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
    gt_cal: GroundTruthMIPS | None,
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
    reused_lookup: dict[tuple[str, int, str, float, str], dict[str, Any]] | None = None,
    affinity_meta: dict[str, object] | None = None,
    all_attempt_rows: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    dev = x32_dev.device
    is_cuda = device_str == "cuda"
    top_k = int(cfg["top_k"])
    rank_r = int(cfg["subspace_rank"])
    k0_seeds = int(cfg["seed_candidates_k0"])
    l_grid = list(cfg["candidate_L_grid"])
    n_db, dim = x_db_np.shape
    sel_key = round(float(selectivity), 4)

    q_test_dev = torch.from_numpy(q_test_np).to(device=dev, dtype=torch.float32)
    db_keys_test = torch.from_numpy(pfilter_test.db_keys).to(dev) if pfilter_test is not None else None
    q_starts_test = torch.from_numpy(pfilter_test.q_starts).to(dev) if pfilter_test is not None else None

    tuned_L: dict[str, tuple[int, float, bool]] = {}
    if reused_lookup is not None:
        # Reuse reviewed tuned_L and device-native calibration timings without re-running topk(N_db) calibration
        sample_pca = reused_lookup[(dataset_name, seed, device_str, sel_key, f"PCA-TopL@{float(cfg['target_recalls'][0]):.2f}")]
        sample_rp = reused_lookup[(dataset_name, seed, device_str, sel_key, f"RP-TopL@{float(cfg['target_recalls'][0]):.2f}")]
        cal_ms_pca = float(sample_pca["cal_tune_ms"])
        cal_ms_rp = float(sample_rp["cal_tune_ms"])
        for target in cfg["target_recalls"]:
            t_str = f"{float(target):.2f}"
            for prefix in ("PCA-TopL", "RP-TopL"):
                m_key = f"{prefix}@{t_str}"
                ref_row = reused_lookup[(dataset_name, seed, device_str, sel_key, m_key)]
                tuned_L[m_key] = (
                    int(ref_row["tuned_L"]),
                    float(ref_row["cal_recall"]),
                    bool(ref_row["calibration_met_target"]),
                )
        cal_ms_i8 = 0.0
        if is_cuda and i8_art is not None:
            ref_i8 = reused_lookup[(dataset_name, seed, device_str, sel_key, "INT8-TC-Refine@0.99")]
            cal_ms_i8 = float(ref_i8["cal_tune_ms"])
            tuned_L["INT8-TC-Refine@0.99"] = (
                int(ref_i8["tuned_L"]),
                float(ref_i8["cal_recall"]),
                bool(ref_i8["calibration_met_target"]),
            )
    else:
        assert gt_cal is not None
        q_cal_dev = torch.from_numpy(q_cal_np).to(device=dev, dtype=torch.float32)
        db_keys_cal = torch.from_numpy(pfilter_cal.db_keys).to(dev) if pfilter_cal is not None else None
        q_starts_cal = torch.from_numpy(pfilter_cal.q_starts).to(dev) if pfilter_cal is not None else None
        valid_mask_cal = (
            _device_filter_mask(db_keys_cal, q_starts_cal, selectivity, 0, q_cal_np.shape[0])
            if pfilter_cal is not None
            else None
        )

        if is_cuda:
            torch.cuda.synchronize()
        t_cal_pca0 = time.perf_counter()
        pca_cal_scores = _compute_stage1_cal_matrix("subspace", q_cal_dev, sub_art=pca_art)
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

    # Build method specifications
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
    # Step A: Full 1,024-query Recall Evaluation (or Verified Recall Reuse)
    # -----------------------------------------------------------------------
    eval_bsz = max(batch_sizes)
    eval_cache: dict[str, tuple[dict[str, float], float, int]] = {}
    if reused_lookup is not None:
        for m_name, *_ in method_specs:
            ref_row = reused_lookup[(dataset_name, seed, device_str, sel_key, m_name)]
            m_dict = {mk: float(ref_row[mk]) for mk in RECALL_METRIC_KEYS}
            eff_bytes = float(ref_row["effective_mb_per_query"]) * 1024.0 * 1024.0
            n_eval_q = int(ref_row["n_queries_eval_recall"])
            eval_cache[m_name] = (m_dict, eff_bytes, n_eval_q)
    else:
        q_res_norms = compute_query_residual_norms(q_test_np, pca_art.u_r)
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
                pass_repeats=1,
                nvml_sampler=None,
            )
            eval_m = summarize_retrieval_metrics(
                full_res.pred_indices, full_res.cand_counts, x_db_np, q_test_np, gt_test, query_residual_norms=q_res_norms
            )
            eff_bytes = _effective_bytes_per_query(
                m_name, n_db=n_db, dim=dim, rank_r=rank_r, mean_cands=eval_m.mean_candidates, selectivity=selectivity
            )
            eval_cache[m_name] = (metrics_to_dict(eval_m), eff_bytes, int(q_test_np.shape[0]))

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
    # Step B (End-to-End Timing with Retries & Telemetry) + Step C (Separate Stage Profiling)
    # -----------------------------------------------------------------------
    timing_cfg = cfg["timing"]
    telemetry_kwargs = _build_telemetry_kwargs(cfg)
    max_retries = int(timing_cfg.get("gpu_clock_policy", {}).get("max_unstable_retries", 2))
    aff_info = dict(affinity_meta) if affinity_meta is not None else {}
    records_by_key: dict[tuple[int, str], dict[str, Any]] = {}

    for bsz in batch_sizes:
        if is_cuda:
            n_shared_q = int(timing_cfg["gpu_shared_queries"][bsz])
            p_repeats = int(timing_cfg.get("pass_repeats_gpu", {}).get(bsz, 1))
            w_iters = int(timing_cfg["warmup_iters_gpu"][bsz])
            t_iters = int(timing_cfg["timed_iters_gpu"][bsz])
            _wake_gpu_pstate()
        else:
            n_shared_q = int(timing_cfg["cpu_shared_queries"][bsz])
            p_repeats = int(timing_cfg.get("pass_repeats_cpu", {}).get(bsz, 1))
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

        # Step B: End-to-End Timing ONLY (randomized method order, bounded retries, NVML telemetry)
        e2e_results: dict[str, tuple[int, StreamTimingResult, list[dict[str, Any]], int, str]] = {}
        for exec_rank, spec_idx in enumerate(perm):
            m_name, _, _, _, batch_fn, _, _ = method_specs[spec_idx]
            t_res, attempts_meta, sel_att_idx, sel_att_label = _execute_timed_with_retries(
                batch_fn=batch_fn,
                queries_dev=q_shared_dev,
                batch_size=bsz,
                top_k=top_k,
                db_keys_dev=db_keys_test,
                q_starts_dev=q_starts_shared,
                selectivity=selectivity,
                warmup_iters=w_iters,
                timed_iters=t_iters,
                pass_repeats=p_repeats,
                nvml_sampler=nvml_sampler if is_cuda else None,
                telemetry_kwargs=telemetry_kwargs,
                max_retries=max_retries,
            )
            e2e_results[m_name] = (exec_rank, t_res, attempts_meta, sel_att_idx, sel_att_label)

            if all_attempt_rows is not None:
                for att in attempts_meta:
                    all_attempt_rows.append(
                        {
                            "dataset": dataset_name,
                            "seed": seed,
                            "device": device_str,
                            "selectivity": selectivity,
                            "batch_size": bsz,
                            "method": m_name,
                            "method_order_seed": order_seed,
                            "method_exec_rank": exec_rank,
                            **aff_info,
                            **att,
                        }
                    )

            if m_name in ("Exact-FP32", "CS-Exact") and bsz != eval_bsz and reused_lookup is None:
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
            exec_rank, t_res, attempts_meta, sel_att_idx, sel_att_label = e2e_results[m_name]
            m_dict, eff_bytes, n_eval_q = eval_cache[m_name]
            slice_eval = summarize_retrieval_metrics(
                t_res.pred_indices, t_res.cand_counts, x_db_np, q_test_np[:n_shared_q], gt_shared
            )

            # Runtime recall parity verification when reusing recall on full 1,024-query slice
            recall_parity_verified = False
            if reused_lookup is not None and n_shared_q == n_eval_q:
                tol = 2.5e-4 if m_name in ("Exact-FP32", "Exact-FP16") else 1e-5
                if abs(slice_eval.mean_recall - float(m_dict["mean_recall"])) > tol:
                    raise RuntimeError(
                        f"Recall reuse parity check failed on {dataset_name} seed={seed} dev={device_str} "
                        f"sel={selectivity} B={bsz} {m_name}: timed_1024={slice_eval.mean_recall:.6f} "
                        f"vs reused={float(m_dict['mean_recall']):.6f}"
                    )
                recall_parity_verified = True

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

            is_gpu_b1 = is_cuda and (bsz == 1)
            latency_regime = (
                "cpu_overhead_limited_do_not_rank"
                if is_gpu_b1
                else ("gpu_kernel_rankable" if is_cuda else "cpu_native_rankable")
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
                "latency_regime": latency_regime,
                "rankable_latency": not is_gpu_b1,
                "recall_reused": reused_lookup is not None,
                "timed_full_slice_recall_verified": recall_parity_verified,
                "n_queries_eval_recall": n_eval_q,
                "n_queries_timed": t_res.n_queries_timed,
                "pass_repeats": t_res.pass_repeats,
                "queries_per_pass": t_res.queries_per_pass,
                "timed_query_slice": f"0:{t_res.n_queries_timed}",
                "method_order_seed": order_seed,
                "method_exec_rank": exec_rank,
                "warmup_iters": t_res.warmup_iters,
                "timed_iters": t_res.timed_iters,
                "attempt_count": len(attempts_meta),
                "retries_used": len(attempts_meta) - 1,
                "selected_attempt_index": sel_att_idx,
                "selected_attempt_label": sel_att_label,
                **aff_info,
                "host_logical_cpu_start": t_res.host_logical_cpu_start,
                "host_logical_cpu_end": t_res.host_logical_cpu_end,
                "tuned_L": cal_meta["tuned_L"],
                "calibration_target": cal_meta["calibration_target"],
                "cal_recall": cal_meta["cal_recall"],
                "calibration_met_target": cal_meta["calibration_met_target"],
                "calibration_status": cal_meta["calibration_status"],
                "cal_tune_ms": round(cal_ms, 2),
                "index_fit_ms": round(fit_ms, 2),
                "index_aux_mb": round(aux_bytes / (1024.0 * 1024.0), 3),
                "effective_mb_per_query": round(eff_bytes / (1024.0 * 1024.0), 3),
                "enqueue_us_median": t_res.enqueue_us_median,
                "enqueue_us_iqr": t_res.enqueue_us_iqr,
                "enqueue_us_mean": t_res.enqueue_us_mean,
                "enqueue_us_sd": t_res.enqueue_us_sd,
                "enqueue_fraction_of_total": t_res.enqueue_fraction_of_total,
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
                "pass_enqueue_times_ms": t_res.pass_enqueue_times_ms,
                "pass_enqueue_us_per_query": t_res.pass_enqueue_us_per_query,
                "pass_times_ms": t_res.pass_times_ms,
                "pass_us_per_query": t_res.pass_us_per_query,
                "timing_attempts": attempts_meta,
            }
            records_by_key[(bsz, m_name)] = rec_row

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
        "enqueue_us_median",
        "enqueue_fraction_of_total",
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
            "latency_regime": rows_sorted[0].get("latency_regime", "rankable"),
            "rankable_latency": bool(rows_sorted[0].get("rankable_latency", True)),
            "n_seeds": len(rows_sorted),
            "n_queries_eval_recall": int(rows_sorted[0]["n_queries_eval_recall"]),
            "n_queries_timed": int(rows_sorted[0]["n_queries_timed"]),
            "pass_repeats": int(rows_sorted[0].get("pass_repeats", 1)),
            "queries_per_pass": int(rows_sorted[0].get("queries_per_pass", rows_sorted[0]["n_queries_timed"])),
            "n_calibrated_seeds": sum(1 for x in rows_sorted if x["calibration_met_target"]),
            "n_unstable_runs": sum(1 for x in rows_sorted if x["timing_unstable"]),
            "total_retries_used": sum(int(x.get("retries_used", 0)) for x in rows_sorted),
        }
        for mk in metric_keys:
            vals = np.asarray([float(x.get(mk, 0.0)) for x in rows_sorted], dtype=np.float64)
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
    parser.add_argument("--datasets", nargs="*", default=None, help="Optional subset of dataset names (for pilot/dry-run)")
    parser.add_argument("--seeds", nargs="*", type=int, default=None, help="Optional subset of seeds (for pilot/dry-run)")
    parser.add_argument("--skip-cpu", action="store_true", help="Skip CPU parity slice")
    parser.add_argument(
        "--reuse-recall-from",
        type=str,
        default=None,
        help="Path to reviewed exp00_baseline.json to reuse 1,024-query recall & tuned_L while rerunning timing",
    )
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

    reused_lookup: dict[tuple[str, int, str, float, str], dict[str, Any]] | None = None
    reused_meta: dict[str, Any] | None = None
    prior_forensics: list[dict[str, Any]] = []
    if args.reuse_recall_from:
        reused_lookup, reused_meta, prior_forensics = load_verified_recall_cache(Path(args.reuse_recall_from), cfg)

    src_file_hashes, src_bundle_sha256 = collect_src_file_hashes()
    clock_policy = cfg.get("timing", {}).get("gpu_clock_policy", {})
    pin_enabled = bool(clock_policy.get("pin_host_thread_pcore0", True))
    pin_mask = int(clock_policy.get("host_affinity_mask", 1))

    nvml = NvmlSampler(0)
    t_start = time.perf_counter()
    all_records: list[dict[str, Any]] = []
    all_attempt_rows: list[dict[str, Any]] = []
    forensic_events: list[dict[str, Any]] = []
    dataset_metadata: dict[str, Any] = {}

    with ThreadAffinityGuard(affinity_mask=pin_mask, enabled=pin_enabled) as aff_guard:
        aff_meta = aff_guard.to_metadata()
        print(
            f"Host thread affinity policy: {aff_meta} | GPU clock policy: {clock_policy}",
            flush=True,
        )
        try:
            for ds_name, ds_cfg in selected_datasets.items():
                print(f"\n=== Dataset: {ds_name} (N={ds_cfg['n_db']}, d={ds_cfg['dim']}) ===", flush=True)
                for seed in seeds:
                    split = load_split(ds_name, ds_cfg, seed=seed, n_cal=n_cal, n_test=n_test, rank_r=rank_r)
                    if ds_name not in dataset_metadata:
                        dataset_metadata[ds_name] = split.metadata
                    if reused_meta is not None:
                        expected_pool_sha = reused_meta["prior_dataset_pool_sha256"].get(ds_name)
                        actual_pool_sha = str(split.metadata.get("cached_pool_sha256", ""))
                        if expected_pool_sha and expected_pool_sha != actual_pool_sha:
                            raise ValueError(
                                f"Pool SHA256 mismatch on {ds_name}: {actual_pool_sha} != {expected_pool_sha}"
                            )

                    gt_cal_unfilt = (
                        None
                        if reused_lookup is not None
                        else compute_exact_ground_truth(split.x_db, split.q_cal, top_k=top_k, pred_filter=None, device="cuda")
                    )
                    gt_test_unfilt = compute_exact_ground_truth(
                        split.x_db, split.q_test, top_k=top_k, pred_filter=None, device="cuda"
                    )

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
                        reused_lookup=reused_lookup,
                        affinity_meta=aff_meta,
                        all_attempt_rows=all_attempt_rows,
                    )
                    all_records.extend(recs_unfilt)

                    # 2. Predicate-Filtered GPU Sweep (selectivities 0.10 and 0.02 at B = 8)
                    for sel in cfg["filter_selectivities"]:
                        sel_f = float(sel)
                        if sel_f >= 1.0:
                            continue
                        pf_cal = None if reused_lookup is not None else PredicateFilter.create(split.x_db.shape[0], n_cal, sel_f, seed=seed + 100)
                        pf_test = PredicateFilter.create(split.x_db.shape[0], n_test, sel_f, seed=seed + 200)
                        gt_cal_f = (
                            None
                            if reused_lookup is not None
                            else compute_exact_ground_truth(split.x_db, split.q_cal, top_k=top_k, pred_filter=pf_cal, device="cuda")
                        )
                        gt_test_f = compute_exact_ground_truth(
                            split.x_db, split.q_test, top_k=top_k, pred_filter=pf_test, device="cuda"
                        )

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
                            reused_lookup=reused_lookup,
                            affinity_meta=aff_meta,
                            all_attempt_rows=all_attempt_rows,
                        )
                        all_records.extend(recs_filt)

                    del x32_gpu, x16_gpu, pca_gpu, rp_gpu, i8_gpu
                    torch.cuda.empty_cache()

                    # 3. Genuine CPU Index Build & Shared-Slice Timing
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
                            q_test_np=split.q_test,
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
                            reused_lookup=reused_lookup,
                            affinity_meta=aff_meta,
                            all_attempt_rows=all_attempt_rows,
                        )
                        all_records.extend(recs_cpu)
                        del x32_cpu, pca_cpu, rp_cpu

                    if reused_lookup is not None:
                        for pev in prior_forensics:
                            if pev.get("dataset") == ds_name and int(pev.get("seed", -1)) == seed:
                                if args.skip_cpu and pev.get("device") == "cpu":
                                    continue
                                forensic_events.append(pev)

                    b8_fp16 = next(r for r in recs_unfilt if r["method"] == "Exact-FP16" and r["batch_size"] == 8)
                    b8_pca95 = next(r for r in recs_unfilt if r["method"] == "PCA-TopL@0.95" and r["batch_size"] == 8)
                    b8_pca99 = next(r for r in recs_unfilt if r["method"] == "PCA-TopL@0.99" and r["batch_size"] == 8)
                    print(
                        f"  [seed={seed}] B=8 GPU (med+-IQR): "
                        f"FP16={b8_fp16['latency_us_median']:.1f}+-{b8_fp16['latency_us_iqr']:.1f}us "
                        f"(T={b8_fp16['gpu_temp_c_max']}C, SM={b8_fp16['gpu_sm_clock_mhz_min']}..{b8_fp16['gpu_sm_clock_mhz_max']}MHz) | "
                        f"PCA95={b8_pca95['latency_us_median']:.1f}us (L={b8_pca95['tuned_L']}) | "
                        f"PCA99={b8_pca99['latency_us_median']:.1f}us (L={b8_pca99['tuned_L']}, rec={b8_pca99['mean_recall']:.4f})",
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
    attempts_csv_out = raw_dir / f"{stem}_attempts.csv"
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
        **aff_meta,
    }

    runner_sha = _sha256(Path(__file__).resolve())
    payload = {
        "experiment_id": stem,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(elapsed_s, 2),
        "config_path": str(cfg_path.relative_to(ROOT)) if cfg_path.is_relative_to(ROOT) else str(cfg_path),
        "config_sha256": _sha256(cfg_path),
        "runner_sha256": runner_sha,
        "script_sha256": runner_sha,
        "src_bundle_sha256": src_bundle_sha256,
        "src_file_sha256": src_file_hashes,
        "gpu_clock_policy": clock_policy,
        "recall_reuse": {
            "enabled": reused_lookup is not None,
            "source_path": reused_meta["recall_reused_from"] if reused_meta else None,
            "source_sha256": reused_meta["recall_source_sha256"] if reused_meta else None,
        },
        "environment": env_meta,
        "config": cfg,
        "dataset_metadata": dataset_metadata,
        "forensic_ulp_discrepancy_count": len(forensic_events),
        "total_primary_records": len(all_records),
        "total_timing_attempts": len(all_attempt_rows),
        "aggregated_summary": summaries,
        "raw_records": all_records,
        "all_timing_attempts": all_attempt_rows,
    }
    json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    forensics_payload = {
        "experiment_id": stem,
        "timestamp_utc": payload["timestamp_utc"],
        "ground_truth_precision": "IEEE-754 float64 (tie_tol = 0.0)",
        "recall_reused": reused_lookup is not None,
        "total_exact_method_discrepancy_events": len(forensic_events),
        "events": forensic_events,
    }
    forensics_out.write_text(json.dumps(forensics_payload, indent=2), encoding="utf-8")

    def _write_flat_csv(rows: list[dict[str, Any]], out_path: Path, exclude_keys: set[str] | None = None) -> None:
        if not rows:
            return
        skip = exclude_keys or set()
        csv_rows = []
        for r in rows:
            flat = {}
            for k, v in r.items():
                if k in skip:
                    continue
                flat[k] = json.dumps(v) if isinstance(v, (list, dict)) else v
            csv_rows.append(flat)
        fieldnames = list(csv_rows[0].keys())
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)

    _write_flat_csv(all_records, csv_out, exclude_keys={"timing_attempts"})
    _write_flat_csv(all_attempt_rows, attempts_csv_out)

    print(
        f"\nSaved {len(all_records)} records ({len(all_attempt_rows)} total labeled attempts) -> "
        f"{json_out}, {csv_out}, {attempts_csv_out}, and {len(forensic_events)} forensic event(s) -> "
        f"{forensics_out} in {elapsed_s:.1f}s.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
