#!/usr/bin/env python3
"""Step 1 Baseline Runner (exp00_baseline.py) — GEMINI.md Section 4, Step 1 Hard Gate.

Evaluates 8 fairly tuned baseline configurations across:
  - 4 high-dimensional corpora (3 real foundation-model neural embedding benchmarks:
    DBpedia OpenAI-3-Large 1536d, arXiv Instructor-XL 768d, CLIP-ViT-L/14 768d;
    plus 1 controlled variable-norm anisotropic MIPS benchmark 1024d)
  - K = 5 deterministic random seeds [42, 43, 44, 45, 46] with strictly disjoint
    (X_db, Q_cal, Q_test) splits
  - GPU (RTX 4070 Tensor Cores) across batch sizes B in {1, 8, 32} (unfiltered)
    and predicate filter selectivities sigma in {1.0, 0.10, 0.02} (at B = 8)
  - CPU (22-core Intel Core Ultra SIMD) across B in {1, 32} (seeds 42..44)

Writes immutable raw per-seed and aggregated logs to:
  - /results/raw/exp00_baseline.json
  - /results/raw/exp00_baseline.csv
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
    build_int8_artifacts,
    build_subspace_artifacts,
    compute_query_residual_norms,
    execute_query_stream,
    run_cs_exact_batch,
    run_exact_fp16_batch,
    run_exact_fp32_batch,
    run_int8_refine_batch,
    run_subspace_fixed_L_batch,
)
from experiments.src.datasets import PredicateFilter, load_split  # noqa: E402
from experiments.src.metrics import (  # noqa: E402
    GroundTruthMIPS,
    compute_exact_ground_truth,
    metrics_to_dict,
    per_query_recall_at_k,
    summarize_retrieval_metrics,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fast_calibrate_fixed_L(
    stage1_scores_cal: torch.Tensor,
    x_db_np: np.ndarray,
    q_cal_np: np.ndarray,
    gt_cal: GroundTruthMIPS,
    valid_mask_cal: torch.Tensor | None,
    l_grid: list[int],
    target_recall: float,
) -> tuple[int, float]:
    """Tune smallest L in l_grid achieving mean Recall@k >= target_recall on Q_cal in one vectorized pass."""
    del x_db_np, q_cal_np
    _, n_db = stage1_scores_cal.shape
    top_k = gt_cal.indices.shape[1]
    grid = sorted({min(n_db, max(top_k, int(v))) for v in l_grid})
    l_max = grid[-1]

    with torch.inference_mode():
        scores = stage1_scores_cal.clone()
        if valid_mask_cal is not None:
            neg = FP16_NEG_INF if scores.dtype == torch.float16 else FP32_NEG_INF
            scores.masked_fill_(~valid_mask_cal, neg)

        _, top_lmax_idx = torch.topk(scores, k=l_max, dim=1, largest=True, sorted=True)
        gt_idx_dev = torch.from_numpy(gt_cal.indices).to(device=scores.device, dtype=torch.int64)

        # Exact Stage-2 reranking of candidate subset C_L recovers gt neighbor j iff j in C_L
        hits_at_pos = torch.zeros((scores.shape[0], l_max), device=scores.device, dtype=torch.int32)
        for c in range(top_k):
            hits_at_pos += (top_lmax_idx == gt_idx_dev[:, c : c + 1]).to(torch.int32)
        cum_recalls = hits_at_pos.cumsum(dim=1).to(torch.float32) / float(top_k)
        mean_curve = cum_recalls.mean(dim=0).cpu().numpy()

    chosen_l = l_max
    chosen_rec = float(mean_curve[-1])
    for l_val in grid:
        mean_rec = float(mean_curve[l_val - 1])
        chosen_rec = mean_rec
        if mean_rec >= target_recall:
            chosen_l = l_val
            break
    return chosen_l, chosen_rec


def _compute_stage1_cal_matrix(
    kind: str,
    q_cal_dev: torch.Tensor,
    sub_art: SubspaceArtifacts | None = None,
    i8_art: Int8Artifacts | None = None,
) -> torch.Tensor:
    with torch.inference_mode():
        if kind == "subspace":
            assert sub_art is not None
            if q_cal_dev.device.type == "cuda":
                qc16 = (q_cal_dev @ sub_art.u_r).to(torch.float16)
                return qc16 @ sub_art.c16.T
            qc32 = q_cal_dev @ sub_art.u_r
            return qc32 @ sub_art.c16.to(torch.float32).T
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
        # C16 [N, r] + rho16/hi [N] + exact gather on mean_cands + k0=32 seeds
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
    i8_art: Int8Artifacts,
    x32_dev: torch.Tensor,
    x16_dev: torch.Tensor,
    precomputed_tuned_L: dict[str, tuple[int, float]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, tuple[int, float]]]:
    dev = x32_dev.device
    top_k = int(cfg["top_k"])
    rank_r = int(cfg["subspace_rank"])
    k0_seeds = int(cfg["seed_candidates_k0"])
    l_grid = list(cfg["candidate_L_grid"])
    n_db, dim = x_db_np.shape

    # Calibrate fixed-L budgets strictly on Q_cal under matching selectivity (reuse GPU-calibrated L on CPU parity slice)
    t_cal0 = time.perf_counter()
    if precomputed_tuned_L is not None:
        tuned_L = dict(precomputed_tuned_L)
    else:
        q_cal_dev = torch.from_numpy(q_cal_np).to(device=dev, dtype=torch.float32)
        db_keys_cal = torch.from_numpy(pfilter_cal.db_keys).to(dev) if pfilter_cal is not None else None
        q_starts_cal = torch.from_numpy(pfilter_cal.q_starts).to(dev) if pfilter_cal is not None else None
        valid_mask_cal = (
            _device_filter_mask(db_keys_cal, q_starts_cal, selectivity, 0, q_cal_np.shape[0])
            if pfilter_cal is not None
            else None
        )
        pca_cal_scores = _compute_stage1_cal_matrix("subspace", q_cal_dev, sub_art=pca_art)
        rp_cal_scores = _compute_stage1_cal_matrix("subspace", q_cal_dev, sub_art=rp_art)
        i8_cal_scores = _compute_stage1_cal_matrix("int8", q_cal_dev, i8_art=i8_art)

        tuned_L = {}
        for target in cfg["target_recalls"]:
            t_str = f"{target:.2f}"
            tuned_L[f"PCA-TopL@{t_str}"] = _fast_calibrate_fixed_L(
                pca_cal_scores, x_db_np, q_cal_np, gt_cal, valid_mask_cal, l_grid, target
            )
            tuned_L[f"RP-TopL@{t_str}"] = _fast_calibrate_fixed_L(
                rp_cal_scores, x_db_np, q_cal_np, gt_cal, valid_mask_cal, l_grid, target
            )
        tuned_L["INT8-TC-Refine@0.99"] = _fast_calibrate_fixed_L(
            i8_cal_scores, x_db_np, q_cal_np, gt_cal, valid_mask_cal, [10, 16, 24, 32, 48, 64, 96, 128, 256], 0.99
        )
        del pca_cal_scores, rp_cal_scores, i8_cal_scores, valid_mask_cal, q_cal_dev
    cal_ms = (time.perf_counter() - t_cal0) * 1000.0

    q_test_dev = torch.from_numpy(q_test_np).to(device=dev, dtype=torch.float32)
    db_keys_test = torch.from_numpy(pfilter_test.db_keys).to(dev) if pfilter_test is not None else None
    q_starts_test = torch.from_numpy(pfilter_test.q_starts).to(dev) if pfilter_test is not None else None

    q_res_norms = compute_query_residual_norms(q_test_np, pca_art.u_r)
    max_b = max(batch_sizes)
    ws_scores = torch.empty((max_b, n_db), device=dev, dtype=torch.float32)

    # Each entry: (name, aux_bytes, timed_fn, fast_acc_fn, extra_meta)
    methods: list[tuple[str, int, Any, Any, dict[str, Any]]] = [
        (
            "Exact-FP32",
            0,
            lambda qb, vm: run_exact_fp32_batch(x32_dev, qb, vm, top_k=top_k),
            lambda qb, vm: run_exact_fp32_batch(x32_dev, qb, vm, top_k=top_k),
            {"tuned_L": n_db, "cal_recall": 1.0},
        ),
    ]
    if device_str == "cuda":
        methods.extend(
            [
                (
                    "Exact-FP16",
                    int(x16_dev.numel() * 2),
                    lambda qb, vm: run_exact_fp16_batch(x16_dev, qb, vm, top_k=top_k),
                    lambda qb, vm: run_exact_fp16_batch(x16_dev, qb, vm, top_k=top_k),
                    {"tuned_L": n_db, "cal_recall": 1.0},
                ),
                (
                    "INT8-TC-Refine@0.99",
                    i8_art.aux_bytes,
                    lambda qb, vm, lv=tuned_L["INT8-TC-Refine@0.99"][0]: run_int8_refine_batch(
                        x32_dev, i8_art, qb, vm, l_cand=lv, top_k=top_k, fast_accuracy_only=False
                    ),
                    lambda qb, vm, lv=tuned_L["INT8-TC-Refine@0.99"][0]: run_int8_refine_batch(
                        x32_dev, i8_art, qb, vm, l_cand=lv, top_k=top_k, fast_accuracy_only=True
                    ),
                    {
                        "tuned_L": tuned_L["INT8-TC-Refine@0.99"][0],
                        "cal_recall": round(tuned_L["INT8-TC-Refine@0.99"][1], 6),
                    },
                ),
            ]
        )
    methods.append(
        (
            "CS-Exact",
            pca_art.aux_bytes,
            lambda qb, vm: run_cs_exact_batch(
                x32_dev, pca_art, qb, vm, top_k=top_k, k0_seeds=k0_seeds, workspace_scores=ws_scores, fast_accuracy_only=False
            ),
            lambda qb, vm: run_cs_exact_batch(
                x32_dev, pca_art, qb, vm, top_k=top_k, k0_seeds=k0_seeds, workspace_scores=ws_scores, fast_accuracy_only=True
            ),
            {"tuned_L": -1, "cal_recall": 1.0},
        )
    )

    for target in cfg["target_recalls"]:
        t_str = f"{target:.2f}"
        p_name = f"PCA-TopL@{t_str}"
        r_name = f"RP-TopL@{t_str}"
        methods.append(
            (
                p_name,
                int(pca_art.u_r.numel() * 4 + pca_art.c16.numel() * 2),
                lambda qb, vm, lv=tuned_L[p_name][0]: run_subspace_fixed_L_batch(
                    x32_dev, pca_art, qb, vm, l_cand=lv, top_k=top_k, fast_accuracy_only=False
                ),
                lambda qb, vm, lv=tuned_L[p_name][0]: run_subspace_fixed_L_batch(
                    x32_dev, pca_art, qb, vm, l_cand=lv, top_k=top_k, fast_accuracy_only=True
                ),
                {"tuned_L": tuned_L[p_name][0], "cal_recall": round(tuned_L[p_name][1], 6)},
            )
        )
        methods.append(
            (
                r_name,
                int(rp_art.u_r.numel() * 4 + rp_art.c16.numel() * 2),
                lambda qb, vm, lv=tuned_L[r_name][0]: run_subspace_fixed_L_batch(
                    x32_dev, rp_art, qb, vm, l_cand=lv, top_k=top_k, fast_accuracy_only=False
                ),
                lambda qb, vm, lv=tuned_L[r_name][0]: run_subspace_fixed_L_batch(
                    x32_dev, rp_art, qb, vm, l_cand=lv, top_k=top_k, fast_accuracy_only=True
                ),
                {"tuned_L": tuned_L[r_name][0], "cal_recall": round(tuned_L[r_name][1], 6)},
            )
        )

    records: list[dict[str, Any]] = []
    warmup = int(cfg["timing"]["warmup_iters"]) if device_str == "cuda" else 1
    timed_full = int(cfg["timing"]["timed_iters_gpu"]) if device_str == "cuda" else int(cfg["timing"]["timed_iters_cpu"])

    for m_name, aux_bytes, fn_timed, fn_acc, extra in methods:
        # Step A: Evaluate exact accuracy & candidate statistics over ALL N_test queries once (at max_b)
        pred_full, cnt_full, _, _ = execute_query_stream(
            fn_acc,
            q_test_dev,
            batch_size=max_b,
            top_k=top_k,
            db_keys_dev=db_keys_test,
            q_starts_dev=q_starts_test,
            selectivity=selectivity,
            warmup_iters=0,
            timed_iters=1,
        )
        eval_m = summarize_retrieval_metrics(
            pred_full, cnt_full, x_db_np, q_test_np, gt_test, query_residual_norms=q_res_norms
        )
        m_dict = metrics_to_dict(eval_m)
        eff_bytes = _effective_bytes_per_query(
            m_name, n_db=n_db, dim=dim, rank_r=rank_r, mean_cands=eval_m.mean_candidates, selectivity=selectivity
        )

        # Step B: Measure real Stage-2 gather wall-clock latency & peak memory at each requested batch size B
        for bsz in batch_sizes:
            if device_str == "cuda":
                n_time_q = 64 if (bsz == 1 and eval_m.mean_candidates > 8192) else (128 if bsz == 1 else min(256, q_test_dev.shape[0]))
                t_iters = max(3, timed_full // 2) if bsz == 1 else timed_full
            else:
                n_time_q = 8 if (bsz == 1 and eval_m.mean_candidates > 8192) else (16 if bsz == 1 else min(32, q_test_dev.shape[0]))
                t_iters = 2

            _, _, ms_per_q, peak_mb = execute_query_stream(
                fn_timed,
                q_test_dev[:n_time_q],
                batch_size=bsz,
                top_k=top_k,
                db_keys_dev=db_keys_test,
                q_starts_dev=q_starts_test[:n_time_q] if q_starts_test is not None else None,
                selectivity=selectivity,
                warmup_iters=warmup,
                timed_iters=t_iters,
            )

            records.append(
                {
                    "dataset": dataset_name,
                    "dim": dim,
                    "n_db": n_db,
                    "seed": seed,
                    "device": device_str,
                    "selectivity": selectivity,
                    "batch_size": bsz,
                    "method": m_name,
                    "subspace_rank": rank_r,
                    "tuned_L": extra["tuned_L"],
                    "cal_recall": extra["cal_recall"],
                    "cal_tune_ms": round(cal_ms, 2),
                    "index_fit_ms": round(pca_art.fit_time_ms if "RP" not in m_name else rp_art.fit_time_ms, 2),
                    "index_aux_mb": round(aux_bytes / (1024.0 * 1024.0), 3),
                    "effective_mb_per_query": round(eff_bytes / (1024.0 * 1024.0), 3),
                    "latency_ms_per_query": round(ms_per_q, 5),
                    "batch_latency_ms": round(ms_per_q * bsz, 4),
                    "qps": round(1000.0 / max(ms_per_q, 1e-9), 2),
                    "peak_vram_mb": round(peak_mb, 2),
                    **m_dict,
                }
            )

    return records, tuned_L


def aggregate_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple, list[dict[str, Any]]] = {}
    for r in records:
        key = (r["dataset"], r["device"], r["selectivity"], r["batch_size"], r["method"])
        grouped.setdefault(key, []).append(r)

    summaries: list[dict[str, Any]] = []
    metric_keys = [
        "latency_ms_per_query",
        "qps",
        "mean_recall",
        "complete_set_rate",
        "p10_recall",
        "hard_decile_mean_recall",
        "mean_candidates",
        "candidate_ratio",
        "effective_mb_per_query",
    ]
    for (ds, dev, sel, bsz, meth), rows in grouped.items():
        agg: dict[str, Any] = {
            "dataset": ds,
            "device": dev,
            "selectivity": sel,
            "batch_size": bsz,
            "method": meth,
            "n_seeds": len(rows),
        }
        for mk in metric_keys:
            vals = np.asarray([float(x[mk]) for x in rows], dtype=np.float64)
            agg[f"{mk}_mean"] = round(float(np.mean(vals)), 6)
            agg[f"{mk}_sd"] = round(float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0, 6)
        summaries.append(agg)
    return summaries


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute Step 1 Baseline Evaluation (exp00_baseline.py)")
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "experiments" / "configs" / "exp00_baseline.yaml"),
        help="Path to declarative YAML config",
    )
    parser.add_argument("--skip-cpu", action="store_true", help="Skip CPU parity slice")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    seeds: list[int] = [int(s) for s in cfg["seeds"]]
    top_k = int(cfg["top_k"])
    rank_r = int(cfg["subspace_rank"])
    n_cal = int(cfg["n_cal_queries"])
    n_test = int(cfg["n_test_queries"])

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for primary Tensor-Core evaluation but torch.cuda.is_available() is False.")

    t_start = time.perf_counter()
    all_records: list[dict[str, Any]] = []
    dataset_metadata: dict[str, Any] = {}

    for ds_name, ds_cfg in cfg["datasets"].items():
        print(f"\n=== Dataset: {ds_name} (N={ds_cfg['n_db']}, d={ds_cfg['dim']}) ===", flush=True)
        for s_idx, seed in enumerate(seeds):
            split = load_split(ds_name, ds_cfg, seed=seed, n_cal=n_cal, n_test=n_test, rank_r=rank_r)
            if ds_name not in dataset_metadata:
                dataset_metadata[ds_name] = split.metadata

            # Allocate primary database tensors on CUDA once per (dataset, seed)
            dev_cuda = torch.device("cuda")
            x32_gpu = torch.from_numpy(split.x_db).to(device=dev_cuda, dtype=torch.float32)
            x16_gpu = x32_gpu.to(torch.float16)
            pca_gpu = build_subspace_artifacts(
                x32_gpu,
                rank_r=rank_r,
                seed=seed,
                max_fit_samples=int(cfg["pca_fit_max_samples"]),
                use_random_projection=False,
            )
            rp_gpu = build_subspace_artifacts(
                x32_gpu,
                rank_r=rank_r,
                seed=seed,
                max_fit_samples=int(cfg["pca_fit_max_samples"]),
                use_random_projection=True,
            )
            i8_gpu = build_int8_artifacts(x32_gpu)

            # 1. Primary Unfiltered Multi-Batch GPU Sweep (selectivity = 1.0, B in {1, 8, 32})
            gt_cal_unfilt = compute_exact_ground_truth(split.x_db, split.q_cal, top_k=top_k, pred_filter=None, device="cuda")
            gt_test_unfilt = compute_exact_ground_truth(split.x_db, split.q_test, top_k=top_k, pred_filter=None, device="cuda")

            recs_unfilt, tuned_unfilt = evaluate_setting(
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
            )
            all_records.extend(recs_unfilt)

            # 2. Predicate-Filtered GPU Sweep (selectivities 0.10 and 0.02 at online micro-batch B = 8)
            for sel in cfg["filter_selectivities"]:
                sel_f = float(sel)
                if sel_f >= 1.0:
                    continue
                pf_cal = PredicateFilter.create(split.x_db.shape[0], n_cal, sel_f, seed=seed + 100)
                pf_test = PredicateFilter.create(split.x_db.shape[0], n_test, sel_f, seed=seed + 200)
                gt_cal_f = compute_exact_ground_truth(split.x_db, split.q_cal, top_k=top_k, pred_filter=pf_cal, device="cuda")
                gt_test_f = compute_exact_ground_truth(split.x_db, split.q_test, top_k=top_k, pred_filter=pf_test, device="cuda")

                recs_filt, _ = evaluate_setting(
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
                )
                all_records.extend(recs_filt)

            # Move fitted index artifacts to CPU before releasing GPU VRAM if running CPU parity slice
            pca_cpu = (
                SubspaceArtifacts(
                    u_r=pca_gpu.u_r.cpu(),
                    c16=pca_gpu.c16.cpu(),
                    rho16=pca_gpu.rho16.cpu(),
                    rho_hi32=pca_gpu.rho_hi32.cpu(),
                    c_norm32=pca_gpu.c_norm32.cpu(),
                    fit_time_ms=pca_gpu.fit_time_ms,
                    aux_bytes=pca_gpu.aux_bytes,
                )
                if (not args.skip_cpu and s_idx < 3)
                else None
            )
            rp_cpu = (
                SubspaceArtifacts(
                    u_r=rp_gpu.u_r.cpu(),
                    c16=rp_gpu.c16.cpu(),
                    rho16=rp_gpu.rho16.cpu(),
                    rho_hi32=rp_gpu.rho_hi32.cpu(),
                    c_norm32=rp_gpu.c_norm32.cpu(),
                    fit_time_ms=rp_gpu.fit_time_ms,
                    aux_bytes=rp_gpu.aux_bytes,
                )
                if (not args.skip_cpu and s_idx < 3)
                else None
            )

            del x32_gpu, x16_gpu, pca_gpu, rp_gpu, i8_gpu
            torch.cuda.empty_cache()

            # 3. CPU 22-Core Execution Parity Slice (first 3 seeds, B in {1, 32}, unfiltered, 64 test queries)
            if not args.skip_cpu and s_idx < 3 and pca_cpu is not None and rp_cpu is not None:
                dev_cpu = torch.device("cpu")
                x32_cpu = torch.from_numpy(split.x_db).to(device=dev_cpu, dtype=torch.float32)
                x16_cpu = x32_cpu[:1].to(torch.float16)
                i8_cpu = build_int8_artifacts(x32_cpu[:8])

                n_cpu_q = 64
                gt_test_cpu = GroundTruthMIPS(
                    indices=gt_test_unfilt.indices[:n_cpu_q],
                    scores=gt_test_unfilt.scores[:n_cpu_q],
                    active_counts=gt_test_unfilt.active_counts[:n_cpu_q],
                )
                recs_cpu, _ = evaluate_setting(
                    dataset_name=ds_name,
                    seed=seed,
                    device_str="cpu",
                    selectivity=1.0,
                    batch_sizes=[1, 32],
                    x_db_np=split.x_db,
                    q_cal_np=split.q_cal,
                    q_test_np=split.q_test[:n_cpu_q],
                    cfg=cfg,
                    gt_cal=gt_cal_unfilt,
                    gt_test=gt_test_cpu,
                    pfilter_cal=None,
                    pfilter_test=None,
                    pca_art=pca_cpu,
                    rp_art=rp_cpu,
                    i8_art=i8_cpu,
                    x32_dev=x32_cpu,
                    x16_dev=x16_cpu,
                    precomputed_tuned_L=tuned_unfilt,
                )
                all_records.extend(recs_cpu)
                del x32_cpu, x16_cpu, pca_cpu, rp_cpu, i8_cpu

            # Concise progress line per seed
            b8_fp16 = next(r for r in recs_unfilt if r["method"] == "Exact-FP16" and r["batch_size"] == 8)
            b8_cs = next(r for r in recs_unfilt if r["method"] == "CS-Exact" and r["batch_size"] == 8)
            b8_pca99 = next(r for r in recs_unfilt if r["method"] == "PCA-TopL@0.99" and r["batch_size"] == 8)
            print(
                f"  [seed={seed}] B=8 GPU: FP16={b8_fp16['latency_ms_per_query']*1000:.1f}us/q (rec={b8_fp16['mean_recall']:.4f}) | "
                f"CS-Exact={b8_cs['latency_ms_per_query']*1000:.1f}us/q (rec={b8_cs['mean_recall']:.4f}, cand_ratio={b8_cs['candidate_ratio']:.3f}) | "
                f"PCA@0.99={b8_pca99['latency_ms_per_query']*1000:.1f}us/q (L={b8_pca99['tuned_L']}, rec={b8_pca99['mean_recall']:.4f}, hard10_rec={b8_pca99['hard_decile_mean_recall']:.4f})",
                flush=True,
            )

    summaries = aggregate_records(all_records)
    elapsed_s = time.perf_counter() - t_start

    raw_dir = ROOT / "results" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    json_out = raw_dir / "exp00_baseline.json"
    csv_out = raw_dir / "exp00_baseline.csv"

    payload = {
        "experiment_id": "exp00_baseline",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(elapsed_s, 2),
        "config_path": str(cfg_path.relative_to(ROOT)),
        "config_sha256": _sha256(cfg_path),
        "script_sha256": _sha256(Path(__file__).resolve()),
        "environment": {
            "python_version": sys.version,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_logical_cores": multiprocessing.cpu_count(),
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cuda_version": torch.version.cuda,
        },
        "config": cfg,
        "dataset_metadata": dataset_metadata,
        "aggregated_summary": summaries,
        "raw_records": all_records,
    }
    json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if all_records:
        fieldnames = list(all_records[0].keys())
        with csv_out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_records)

    print(f"\nSaved {len(all_records)} raw baseline records to {json_out} and {csv_out} in {elapsed_s:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
