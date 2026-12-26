"""Hardware-vectorized competitive MIPS baselines with stage profiling and NVML telemetry.

Implements:
  1. Exact-FP32       : Full float32 GEMM + masked top-k
  2. Exact-FP16       : Full float16 Tensor-Core GEMM + masked top-k
  3. INT8-TC-Refine   : Per-vector symmetric int8 Tensor-Core GEMM (torch._int_mm) + top-L FP32 refine
  4. CS-Exact         : Deterministic Dual-Space Cauchy-Schwarz Subspace Pruning (lambda = 1.0)
  5. PCA-TopL         : Loki-style fixed-budget Principal-Subspace Filter-and-Refine (lambda = 0.0)
  6. RP-TopL          : Haar-orthogonal Random-Projection Filter-and-Refine at matched rank r

Enforces GEMINI.md & measurement rules:
  - Identical kernel used for both recall and end-to-end timing (zero shortcut divergence).
  - Unperturbed end-to-end timing with all pass times saved, median/IQR + mean/SD, and NVML telemetry.
  - Separate 4-stage profiling runs (stage1_scan, candidate_select, gather, rerank).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Callable

import numpy as np
import torch

from experiments.src.metrics import GroundTruthMIPS, per_query_recall_at_k
from experiments.src.telemetry import (
    GpuSnapshot,
    NvmlSampler,
    get_current_logical_cpu,
    summarize_telemetry_and_stability,
)

FP16_NEG_INF = -65500.0
FP32_NEG_INF = -1e38
MAX_GATHER_PAIRS = 65536


@dataclass
class SubspaceArtifacts:
    u_r: torch.Tensor          # float32 [d, r]
    c16: torch.Tensor          # float16 [N, r]
    rho16: torch.Tensor        # float16 [N] residual norm ||x_i - U_r c_i||_2
    rho_hi32: torch.Tensor     # float32 [N] conservative upper-rounded residual norm for CS-Exact
    c_norm32: torch.Tensor     # float32 [N] ||c_i||_2 for fp16 dot-product ulp slack in CS-Exact
    fit_time_ms: float
    aux_bytes: int


@dataclass
class Int8Artifacts:
    x_i8: torch.Tensor         # int8 [N, d] contiguous (x_i8.t() is column-major [d, N] for _int_mm)
    scale_x: torch.Tensor      # float32 [1, N]
    fit_time_ms: float
    aux_bytes: int


@dataclass
class StreamTimingResult:
    pred_indices: np.ndarray
    cand_counts: np.ndarray
    n_queries_timed: int
    pass_repeats: int
    queries_per_pass: int
    warmup_iters: int
    timed_iters: int
    pass_times_ms: list[float]
    pass_us_per_query: list[float]
    pass_enqueue_times_ms: list[float]
    pass_enqueue_us_per_query: list[float]
    enqueue_us_median: float
    enqueue_us_iqr: float
    enqueue_us_mean: float
    enqueue_us_sd: float
    enqueue_fraction_of_total: float
    latency_us_median: float
    latency_us_iqr: float
    latency_us_q25: float
    latency_us_q75: float
    latency_us_mean: float
    latency_us_sd: float
    peak_vram_mb: float
    host_logical_cpu_start: int | None
    host_logical_cpu_end: int | None
    telemetry: dict[str, object]


@dataclass
class StageBreakdown:
    stage1_scan_us_per_q: float
    candidate_select_us_per_q: float
    gather_us_per_q: float
    rerank_us_per_q: float
    stage_total_us_per_q: float


def build_subspace_artifacts(
    x32: torch.Tensor,
    rank_r: int,
    seed: int,
    max_fit_samples: int = 32768,
    use_random_projection: bool = False,
) -> SubspaceArtifacts:
    """Fit orthonormal basis U_r strictly on X_db (or Haar random projection) on x32.device."""
    dev = x32.device
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    n_db, dim = x32.shape
    r = min(rank_r, dim)

    if use_random_projection:
        gen = torch.Generator(device="cpu").manual_seed(seed + 7001)
        g_mat = torch.randn((dim, r), generator=gen, dtype=torch.float64)
        q_orth, _ = torch.linalg.qr(g_mat, mode="reduced")
        u_r = q_orth.to(device=dev, dtype=torch.float32).contiguous()
    else:
        gen = torch.Generator(device="cpu").manual_seed(seed + 3001)
        n_fit = min(max_fit_samples, n_db)
        perm = torch.randperm(n_db, generator=gen)[:n_fit].to(device=dev)
        x_fit = x32[perm].to(dtype=torch.float32)
        gram = x_fit.T.to(torch.float64) @ x_fit.to(torch.float64)
        _, eigvecs = torch.linalg.eigh(gram)
        u_r = eigvecs[:, -r:].flip(dims=[1]).to(device=dev, dtype=torch.float32).contiguous()

    c16 = torch.empty((n_db, r), device=dev, dtype=torch.float16)
    rho16 = torch.empty(n_db, device=dev, dtype=torch.float16)
    rho_hi32 = torch.empty(n_db, device=dev, dtype=torch.float32)
    c_norm32 = torch.empty(n_db, device=dev, dtype=torch.float32)

    tile = 32768
    for i0 in range(0, n_db, tile):
        i1 = min(n_db, i0 + tile)
        xb = x32[i0:i1]
        cb = xb @ u_r
        c16_b = cb.to(torch.float16)
        c16[i0:i1] = c16_b
        res_b = xb - c16_b.to(torch.float32) @ u_r.T
        rn = torch.linalg.norm(res_b, dim=1)
        rho16[i0:i1] = rn.to(torch.float16)
        rho_hi32[i0:i1] = torch.maximum(rn, rn.to(torch.float16).to(torch.float32)) * (1.0 + 1e-4) + 1e-6
        c_norm32[i0:i1] = torch.linalg.norm(c16_b.to(torch.float32), dim=1)

    if dev.type == "cuda":
        torch.cuda.synchronize()
    fit_ms = (time.perf_counter() - t0) * 1000.0

    aux_bytes = int(u_r.numel() * 4 + c16.numel() * 2 + rho16.numel() * 2)
    return SubspaceArtifacts(
        u_r=u_r,
        c16=c16.contiguous(),
        rho16=rho16.contiguous(),
        rho_hi32=rho_hi32.contiguous(),
        c_norm32=c_norm32.contiguous(),
        fit_time_ms=fit_ms,
        aux_bytes=aux_bytes,
    )


def build_int8_artifacts(x32: torch.Tensor) -> Int8Artifacts:
    dev = x32.device
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    max_abs = x32.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    scale = max_abs / 127.0
    x_i8 = torch.round(x32 / scale).clamp(-127, 127).to(torch.int8).contiguous()
    scale_row = scale.T.contiguous()

    if dev.type == "cuda":
        torch.cuda.synchronize()
    fit_ms = (time.perf_counter() - t0) * 1000.0
    aux_bytes = int(x_i8.numel() * 1 + scale_row.numel() * 4)
    return Int8Artifacts(x_i8=x_i8, scale_x=scale_row, fit_time_ms=fit_ms, aux_bytes=aux_bytes)


def compute_query_residual_norms(queries: np.ndarray, u_r: torch.Tensor) -> np.ndarray:
    q_t = torch.from_numpy(queries).to(device=u_r.device, dtype=torch.float32)
    qc = q_t @ u_r
    q_perp = q_t - qc @ u_r.T
    return torch.linalg.norm(q_perp, dim=1).cpu().numpy()


def _device_filter_mask(
    db_keys_dev: torch.Tensor | None,
    q_starts_dev: torch.Tensor | None,
    selectivity: float,
    q0: int,
    q1: int,
) -> torch.Tensor | None:
    if db_keys_dev is None or q_starts_dev is None:
        return None
    starts = q_starts_dev[q0:q1].unsqueeze(1)
    ends = starts + selectivity
    keys = db_keys_dev.unsqueeze(0)
    return ((keys >= starts) & (keys < torch.clamp(ends, max=1.0))) | (keys < (ends - 1.0))


def _gather_refine_fixed_L(
    x32: torch.Tensor,
    q_batch: torch.Tensor,
    stage1_scores: torch.Tensor,
    valid_mask: torch.Tensor | None,
    l_cand: int,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather top-L candidates per query and compute exact float32 inner products in memory-safe tiles."""
    bsz, n_db = stage1_scores.shape
    l_eff = min(max(l_cand, top_k), n_db)
    _, cand_idx = torch.topk(stage1_scores, k=l_eff, dim=1, largest=True, sorted=False)

    max_pairs = 8192 if x32.device.type == "cpu" else MAX_GATHER_PAIRS
    l_tile = max(top_k, min(l_eff, max(64, max_pairs // max(1, bsz))))
    exact_scores = torch.empty((bsz, l_eff), device=x32.device, dtype=torch.float32)
    q_unsq = q_batch.unsqueeze(2)

    for c0 in range(0, l_eff, l_tile):
        c1 = min(l_eff, c0 + l_tile)
        gathered_x = x32[cand_idx[:, c0:c1]]
        exact_scores[:, c0:c1] = torch.bmm(gathered_x, q_unsq).squeeze(2)

    if valid_mask is not None:
        cand_valid = torch.gather(valid_mask, 1, cand_idx)
        exact_scores.masked_fill_(~cand_valid, FP32_NEG_INF)

    _, local_top = torch.topk(exact_scores, k=top_k, dim=1, largest=True, sorted=True)
    pred_idx = torch.gather(cand_idx, 1, local_top)
    cand_counts = torch.full((bsz,), l_eff, device=x32.device, dtype=torch.int64)
    if valid_mask is not None:
        cand_counts = torch.minimum(cand_counts, valid_mask.sum(dim=1))
    return pred_idx, cand_counts


def run_exact_fp32_batch(
    x32: torch.Tensor,
    q_batch: torch.Tensor,
    valid_mask: torch.Tensor | None,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    scores = q_batch @ x32.T
    if valid_mask is not None:
        scores.masked_fill_(~valid_mask, FP32_NEG_INF)
    _, idx = torch.topk(scores, k=top_k, dim=1, largest=True, sorted=True)
    cands = (
        valid_mask.sum(dim=1)
        if valid_mask is not None
        else torch.full((q_batch.shape[0],), x32.shape[0], device=x32.device, dtype=torch.int64)
    )
    return idx, cands


def run_exact_fp16_batch(
    x16: torch.Tensor,
    q_batch: torch.Tensor,
    valid_mask: torch.Tensor | None,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    scores = q_batch.to(torch.float16) @ x16.T
    if valid_mask is not None:
        scores.masked_fill_(~valid_mask, FP16_NEG_INF)
    _, idx = torch.topk(scores, k=top_k, dim=1, largest=True, sorted=True)
    cands = (
        valid_mask.sum(dim=1)
        if valid_mask is not None
        else torch.full((q_batch.shape[0],), x16.shape[0], device=x16.device, dtype=torch.int64)
    )
    return idx, cands


def _int8_stage1_scores(
    i8_art: Int8Artifacts,
    q_batch: torch.Tensor,
    valid_mask: torch.Tensor | None,
) -> torch.Tensor:
    bsz, dim = q_batch.shape
    q_scale = q_batch.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
    q_i8 = torch.round(q_batch / q_scale).clamp(-127, 127).to(torch.int8).contiguous()

    n_db = i8_art.x_i8.shape[0]
    if q_batch.device.type == "cuda" and (dim % 8 == 0) and (n_db % 8 == 0):
        m_pad = max(24, ((bsz + 7) // 8) * 8)
        if m_pad > bsz:
            q_pad = torch.zeros((m_pad, dim), device=q_batch.device, dtype=torch.int8)
            q_pad[:bsz] = q_i8
        else:
            q_pad = q_i8
        raw_i32 = torch._int_mm(q_pad, i8_art.x_i8.t())[:bsz]
        scores = raw_i32.to(torch.float32) * (q_scale * i8_art.scale_x)
    else:
        scores = (q_i8.to(torch.float32) * q_scale) @ (i8_art.x_i8.to(torch.float32) * i8_art.scale_x.T).T

    if valid_mask is not None:
        scores.masked_fill_(~valid_mask, FP32_NEG_INF)
    return scores


def run_int8_refine_batch(
    x32: torch.Tensor,
    i8_art: Int8Artifacts,
    q_batch: torch.Tensor,
    valid_mask: torch.Tensor | None,
    l_cand: int,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    scores = _int8_stage1_scores(i8_art, q_batch, valid_mask)
    return _gather_refine_fixed_L(x32, q_batch, scores, valid_mask, l_cand=l_cand, top_k=top_k)


def _subspace_stage1_scores(
    sub_art: SubspaceArtifacts,
    q_batch: torch.Tensor,
    valid_mask: torch.Tensor | None,
    c32_cpu_cache: torch.Tensor | None = None,
) -> torch.Tensor:
    if q_batch.device.type == "cuda":
        qc16 = (q_batch @ sub_art.u_r).to(torch.float16)
        s_sub = qc16 @ sub_art.c16.T
        neg = FP16_NEG_INF
    else:
        qc32 = q_batch @ sub_art.u_r
        c32 = c32_cpu_cache if c32_cpu_cache is not None else sub_art.c16.to(torch.float32)
        s_sub = qc32 @ c32.T
        neg = FP32_NEG_INF
    if valid_mask is not None:
        s_sub.masked_fill_(~valid_mask, neg)
    return s_sub


def run_subspace_fixed_L_batch(
    x32: torch.Tensor,
    sub_art: SubspaceArtifacts,
    q_batch: torch.Tensor,
    valid_mask: torch.Tensor | None,
    l_cand: int,
    top_k: int,
    c32_cpu_cache: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    s_sub = _subspace_stage1_scores(sub_art, q_batch, valid_mask, c32_cpu_cache=c32_cpu_cache)
    return _gather_refine_fixed_L(x32, q_batch, s_sub, valid_mask, l_cand=l_cand, top_k=top_k)


def run_cs_exact_batch(
    x32: torch.Tensor,
    sub_art: SubspaceArtifacts,
    q_batch: torch.Tensor,
    valid_mask: torch.Tensor | None,
    top_k: int,
    k0_seeds: int,
    workspace_scores: torch.Tensor | None = None,
    c32_cpu_cache: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic Cauchy-Schwarz Dual-Space Exact Pruning (lambda = 1.0) with fused adaptive bmm."""
    del workspace_scores
    bsz, _ = q_batch.shape
    n_db = x32.shape[0]

    qc32 = q_batch @ sub_art.u_r
    qc16 = qc32.to(torch.float16)
    q_res = q_batch - qc16.to(torch.float32) @ sub_art.u_r.T
    eta_q = torch.linalg.norm(q_res, dim=1)
    q_c_norm = torch.linalg.norm(qc16.to(torch.float32), dim=1)

    if q_batch.device.type == "cuda":
        s_sub = (qc16 @ sub_art.c16.T).to(torch.float32)
    else:
        c32 = c32_cpu_cache if c32_cpu_cache is not None else sub_art.c16.to(torch.float32)
        s_sub = qc16.to(torch.float32) @ c32.T

    fp16_slack = 2.5e-3 * (q_c_norm.unsqueeze(1) * sub_art.c_norm32.unsqueeze(0))
    ub = s_sub + (eta_q.unsqueeze(1) * sub_art.rho_hi32.unsqueeze(0)) + fp16_slack

    if valid_mask is not None:
        s_sub.masked_fill_(~valid_mask, FP32_NEG_INF)
        ub.masked_fill_(~valid_mask, FP32_NEG_INF)

    k0_eff = min(max(k0_seeds, top_k), n_db)
    _, seed_idx = torch.topk(s_sub, k=k0_eff, dim=1, largest=True, sorted=False)
    seed_x = x32[seed_idx]
    seed_exact = torch.bmm(seed_x, q_batch.unsqueeze(2)).squeeze(2)
    if valid_mask is not None:
        seed_valid = torch.gather(valid_mask, 1, seed_idx)
        seed_exact.masked_fill_(~seed_valid, FP32_NEG_INF)

    tau_k = torch.topk(seed_exact, k=top_k, dim=1, largest=True, sorted=True).values[:, -1]
    keep_mask = ub >= (tau_k.unsqueeze(1) - 1e-6)
    keep_mask.scatter_(1, seed_idx, True)
    if valid_mask is not None:
        keep_mask &= valid_mask

    cand_counts = keep_mask.sum(dim=1)
    l_batch = int(cand_counts.max().item())
    l_batch = max(top_k, min(l_batch, n_db))

    ub_keep = torch.where(keep_mask, ub, torch.full_like(ub, FP32_NEG_INF))
    ub_keep.scatter_(1, seed_idx, torch.maximum(torch.gather(ub_keep, 1, seed_idx), tau_k.unsqueeze(1)))
    _, cand_idx = torch.topk(ub_keep, k=l_batch, dim=1, largest=True, sorted=False)

    max_pairs = 8192 if x32.device.type == "cpu" else MAX_GATHER_PAIRS
    l_tile = max(top_k, min(l_batch, max(64, max_pairs // max(1, bsz))))
    exact_scores = torch.empty((bsz, l_batch), device=x32.device, dtype=torch.float32)
    q_unsq = q_batch.unsqueeze(2)
    for c0 in range(0, l_batch, l_tile):
        c1 = min(l_batch, c0 + l_tile)
        exact_scores[:, c0:c1] = torch.bmm(x32[cand_idx[:, c0:c1]], q_unsq).squeeze(2)

    cand_keep = torch.gather(keep_mask, 1, cand_idx)
    exact_scores.masked_fill_(~cand_keep, FP32_NEG_INF)

    _, local_top = torch.topk(exact_scores, k=top_k, dim=1, largest=True, sorted=True)
    pred_idx = torch.gather(cand_idx, 1, local_top)
    return pred_idx, cand_counts


def inspect_cs_exact_single_query(
    x32: torch.Tensor,
    sub_art: SubspaceArtifacts,
    q_vec: torch.Tensor,
    valid_mask_1d: torch.Tensor | None,
    top_k: int,
    k0_seeds: int,
    missed_id: int,
    extra_id: int,
) -> dict[str, object]:
    """Forensic helper verifying whether CS-Exact Stage-1 retained missed_id and reporting exact bounds."""
    with torch.inference_mode():
        qb = q_vec.unsqueeze(0)
        vm = valid_mask_1d.unsqueeze(0) if valid_mask_1d is not None else None
        qc16 = (qb @ sub_art.u_r).to(torch.float16)
        q_res = qb - qc16.to(torch.float32) @ sub_art.u_r.T
        eta_q = torch.linalg.norm(q_res, dim=1)
        q_c_norm = torch.linalg.norm(qc16.to(torch.float32), dim=1)
        s_sub = (qc16.to(torch.float32) @ sub_art.c16.to(torch.float32).T)
        fp16_slack = 2.5e-3 * (q_c_norm.unsqueeze(1) * sub_art.c_norm32.unsqueeze(0))
        ub = s_sub + (eta_q.unsqueeze(1) * sub_art.rho_hi32.unsqueeze(0)) + fp16_slack
        if vm is not None:
            s_sub.masked_fill_(~vm, FP32_NEG_INF)
            ub.masked_fill_(~vm, FP32_NEG_INF)
        k0_eff = min(max(k0_seeds, top_k), x32.shape[0])
        _, seed_idx = torch.topk(s_sub, k=k0_eff, dim=1, largest=True, sorted=False)
        seed_exact = torch.bmm(x32[seed_idx], qb.unsqueeze(2)).squeeze(2)
        if vm is not None:
            seed_exact.masked_fill_(~torch.gather(vm, 1, seed_idx), FP32_NEG_INF)
        tau_k = float(torch.topk(seed_exact, k=top_k, dim=1, largest=True, sorted=True).values[0, -1].item())
        ub_missed = float(ub[0, missed_id].item())
        ub_extra = float(ub[0, extra_id].item()) if extra_id >= 0 else float("nan")
        retained = bool(ub_missed >= tau_k - 1e-6)
        return {
            "cs_stage1_retained_missed_gt": retained,
            "cs_ub_missed_gt": ub_missed,
            "cs_ub_extra_pred": ub_extra,
            "cs_tau_seed": tau_k,
        }


# ---------------------------------------------------------------------------
# Separate 4-Stage Kernel Profiler (Rule 4: never mixed with end-to-end timing)
# ---------------------------------------------------------------------------

def _sync_tick(is_cuda: bool) -> float:
    if is_cuda:
        torch.cuda.synchronize()
    return time.perf_counter()


def profile_method_stages(
    method_kind: str,
    queries_dev: torch.Tensor,
    batch_size: int,
    top_k: int,
    db_keys_dev: torch.Tensor | None,
    q_starts_dev: torch.Tensor | None,
    selectivity: float,
    x32: torch.Tensor,
    x16: torch.Tensor | None = None,
    sub_art: SubspaceArtifacts | None = None,
    i8_art: Int8Artifacts | None = None,
    l_cand: int = 10,
    k0_seeds: int = 32,
    c32_cpu_cache: torch.Tensor | None = None,
    warmup_iters: int = 1,
    profile_iters: int = 3,
) -> StageBreakdown:
    """Measure per-stage latency (stage1_scan, candidate_select, gather, rerank) separately from E2E timing."""
    is_cuda = queries_dev.device.type == "cuda"
    n_q = queries_dev.shape[0]
    n_db = x32.shape[0]

    def _run_profiled_pass() -> tuple[float, float, float, float]:
        t_s1 = 0.0
        t_sel = 0.0
        t_gat = 0.0
        t_rer = 0.0

        for q0 in range(0, n_q, batch_size):
            q1 = min(n_q, q0 + batch_size)
            qb = queries_dev[q0:q1]
            bsz = qb.shape[0]
            vm = _device_filter_mask(db_keys_dev, q_starts_dev, selectivity, q0, q1)

            if method_kind == "fp32":
                a = _sync_tick(is_cuda)
                scores = qb @ x32.T
                if vm is not None:
                    scores.masked_fill_(~vm, FP32_NEG_INF)
                b = _sync_tick(is_cuda)
                _ = torch.topk(scores, k=top_k, dim=1, largest=True, sorted=True)
                c = _sync_tick(is_cuda)
                t_s1 += b - a
                t_sel += c - b

            elif method_kind == "fp16":
                assert x16 is not None
                a = _sync_tick(is_cuda)
                scores = qb.to(torch.float16) @ x16.T
                if vm is not None:
                    scores.masked_fill_(~vm, FP16_NEG_INF)
                b = _sync_tick(is_cuda)
                _ = torch.topk(scores, k=top_k, dim=1, largest=True, sorted=True)
                c = _sync_tick(is_cuda)
                t_s1 += b - a
                t_sel += c - b

            elif method_kind in ("subspace_fixed", "int8_fixed"):
                a = _sync_tick(is_cuda)
                if method_kind == "subspace_fixed":
                    assert sub_art is not None
                    s1 = _subspace_stage1_scores(sub_art, qb, vm, c32_cpu_cache=c32_cpu_cache)
                else:
                    assert i8_art is not None
                    s1 = _int8_stage1_scores(i8_art, qb, vm)
                b = _sync_tick(is_cuda)

                l_eff = min(max(l_cand, top_k), n_db)
                _, cand_idx = torch.topk(s1, k=l_eff, dim=1, largest=True, sorted=False)
                c = _sync_tick(is_cuda)

                max_pairs = 8192 if x32.device.type == "cpu" else MAX_GATHER_PAIRS
                l_tile = max(top_k, min(l_eff, max(64, max_pairs // max(1, bsz))))
                exact_scores = torch.empty((bsz, l_eff), device=x32.device, dtype=torch.float32)
                q_unsq = qb.unsqueeze(2)
                for c0 in range(0, l_eff, l_tile):
                    c1 = min(l_eff, c0 + l_tile)
                    g0 = _sync_tick(is_cuda)
                    gathered_x = x32[cand_idx[:, c0:c1]]
                    g1 = _sync_tick(is_cuda)
                    exact_scores[:, c0:c1] = torch.bmm(gathered_x, q_unsq).squeeze(2)
                    g2 = _sync_tick(is_cuda)
                    t_gat += g1 - g0
                    t_rer += g2 - g1

                r0 = _sync_tick(is_cuda)
                if vm is not None:
                    exact_scores.masked_fill_(~torch.gather(vm, 1, cand_idx), FP32_NEG_INF)
                _, local_top = torch.topk(exact_scores, k=top_k, dim=1, largest=True, sorted=True)
                _ = torch.gather(cand_idx, 1, local_top)
                r1 = _sync_tick(is_cuda)

                t_s1 += b - a
                t_sel += c - b
                t_rer += r1 - r0

            elif method_kind == "cs_exact":
                assert sub_art is not None
                a = _sync_tick(is_cuda)
                qc32 = qb @ sub_art.u_r
                qc16 = qc32.to(torch.float16)
                q_res = qb - qc16.to(torch.float32) @ sub_art.u_r.T
                eta_q = torch.linalg.norm(q_res, dim=1)
                q_c_norm = torch.linalg.norm(qc16.to(torch.float32), dim=1)
                if is_cuda:
                    s_sub = (qc16 @ sub_art.c16.T).to(torch.float32)
                else:
                    c32 = c32_cpu_cache if c32_cpu_cache is not None else sub_art.c16.to(torch.float32)
                    s_sub = qc16.to(torch.float32) @ c32.T
                fp16_slack = 2.5e-3 * (q_c_norm.unsqueeze(1) * sub_art.c_norm32.unsqueeze(0))
                ub = s_sub + (eta_q.unsqueeze(1) * sub_art.rho_hi32.unsqueeze(0)) + fp16_slack
                if vm is not None:
                    s_sub.masked_fill_(~vm, FP32_NEG_INF)
                    ub.masked_fill_(~vm, FP32_NEG_INF)
                b = _sync_tick(is_cuda)

                k0_eff = min(max(k0_seeds, top_k), n_db)
                _, seed_idx = torch.topk(s_sub, k=k0_eff, dim=1, largest=True, sorted=False)
                seed_exact = torch.bmm(x32[seed_idx], qb.unsqueeze(2)).squeeze(2)
                if vm is not None:
                    seed_exact.masked_fill_(~torch.gather(vm, 1, seed_idx), FP32_NEG_INF)
                tau_k = torch.topk(seed_exact, k=top_k, dim=1, largest=True, sorted=True).values[:, -1]
                keep_mask = ub >= (tau_k.unsqueeze(1) - 1e-6)
                keep_mask.scatter_(1, seed_idx, True)
                if vm is not None:
                    keep_mask &= vm
                cand_counts = keep_mask.sum(dim=1)
                l_batch = max(top_k, min(int(cand_counts.max().item()), n_db))
                ub_keep = torch.where(keep_mask, ub, torch.full_like(ub, FP32_NEG_INF))
                ub_keep.scatter_(1, seed_idx, torch.maximum(torch.gather(ub_keep, 1, seed_idx), tau_k.unsqueeze(1)))
                _, cand_idx = torch.topk(ub_keep, k=l_batch, dim=1, largest=True, sorted=False)
                c = _sync_tick(is_cuda)

                max_pairs = 8192 if x32.device.type == "cpu" else MAX_GATHER_PAIRS
                l_tile = max(top_k, min(l_batch, max(64, max_pairs // max(1, bsz))))
                exact_scores = torch.empty((bsz, l_batch), device=x32.device, dtype=torch.float32)
                q_unsq = qb.unsqueeze(2)
                for c0 in range(0, l_batch, l_tile):
                    c1 = min(l_batch, c0 + l_tile)
                    g0 = _sync_tick(is_cuda)
                    gathered_x = x32[cand_idx[:, c0:c1]]
                    g1 = _sync_tick(is_cuda)
                    exact_scores[:, c0:c1] = torch.bmm(gathered_x, q_unsq).squeeze(2)
                    g2 = _sync_tick(is_cuda)
                    t_gat += g1 - g0
                    t_rer += g2 - g1

                r0 = _sync_tick(is_cuda)
                exact_scores.masked_fill_(~torch.gather(keep_mask, 1, cand_idx), FP32_NEG_INF)
                _, local_top = torch.topk(exact_scores, k=top_k, dim=1, largest=True, sorted=True)
                _ = torch.gather(cand_idx, 1, local_top)
                r1 = _sync_tick(is_cuda)

                t_s1 += b - a
                t_sel += c - b
                t_rer += r1 - r0
            else:
                raise ValueError(f"Unknown method_kind: {method_kind}")

        scale = 1e6 / float(n_q)
        return t_s1 * scale, t_sel * scale, t_gat * scale, t_rer * scale

    with torch.inference_mode():
        for _ in range(warmup_iters):
            _run_profiled_pass()
        s1_list, sel_list, gat_list, rer_list = [], [], [], []
        for _ in range(profile_iters):
            s1, sl, gt, rr = _run_profiled_pass()
            s1_list.append(s1)
            sel_list.append(sl)
            gat_list.append(gt)
            rer_list.append(rr)

    m_s1 = float(np.median(s1_list))
    m_sel = float(np.median(sel_list))
    m_gat = float(np.median(gat_list))
    m_rer = float(np.median(rer_list))
    return StageBreakdown(
        stage1_scan_us_per_q=round(m_s1, 3),
        candidate_select_us_per_q=round(m_sel, 3),
        gather_us_per_q=round(m_gat, 3),
        rerank_us_per_q=round(m_rer, 3),
        stage_total_us_per_q=round(m_s1 + m_sel + m_gat + m_rer, 3),
    )


def stage_breakdown_to_dict(sb: StageBreakdown) -> dict[str, float]:
    return asdict(sb)


# ---------------------------------------------------------------------------
# Unperturbed End-to-End Query Stream Executor
# ---------------------------------------------------------------------------

def tune_fixed_L_on_calibration(
    eval_L_fn: Callable[[int], np.ndarray],
    x_db: np.ndarray,
    q_cal: np.ndarray,
    gt_cal: GroundTruthMIPS,
    l_grid: list[int],
    target_recall: float,
) -> tuple[int, float, bool]:
    """Select smallest L in l_grid achieving mean Recall@k >= target_recall on Q_cal."""
    n_db = x_db.shape[0]
    valid_grid = sorted({min(n_db, max(gt_cal.indices.shape[1], int(v))) for v in l_grid} | {n_db})
    best_l = valid_grid[-1]
    best_rec = 0.0
    met = False
    for l_val in valid_grid:
        preds = eval_L_fn(l_val)
        recs, _ = per_query_recall_at_k(preds, x_db, q_cal, gt_cal, tie_tol=0.0)
        mean_rec = float(np.mean(recs))
        best_rec = mean_rec
        if mean_rec >= target_recall:
            best_l = l_val
            met = True
            break
    return best_l, best_rec, met


def execute_query_stream_detailed(
    batch_fn: Callable[[torch.Tensor, torch.Tensor | None], tuple[torch.Tensor, torch.Tensor]],
    queries_dev: torch.Tensor,
    batch_size: int,
    top_k: int,
    db_keys_dev: torch.Tensor | None,
    q_starts_dev: torch.Tensor | None,
    selectivity: float,
    warmup_iters: int = 3,
    timed_iters: int = 9,
    pass_repeats: int = 1,
    nvml_sampler: NvmlSampler | None = None,
    telemetry_kwargs: dict[str, object] | None = None,
) -> StreamTimingResult:
    """Execute fixed warmup + timed passes (zero early-breaks), capturing enqueue + total pass times and NVML snapshots."""
    is_cuda = queries_dev.device.type == "cuda"
    n_q = int(queries_dev.shape[0])
    repeats = max(1, int(pass_repeats))
    queries_per_pass = n_q * repeats
    cpu_start = get_current_logical_cpu()

    def _one_pass() -> tuple[torch.Tensor, torch.Tensor]:
        out_idx = torch.empty((n_q, top_k), device=queries_dev.device, dtype=torch.int64)
        out_cnt = torch.empty(n_q, device=queries_dev.device, dtype=torch.int64)
        for q0 in range(0, n_q, batch_size):
            q1 = min(n_q, q0 + batch_size)
            vmask = _device_filter_mask(db_keys_dev, q_starts_dev, selectivity, q0, q1)
            p_idx, p_cnt = batch_fn(queries_dev[q0:q1], vmask)
            out_idx[q0:q1] = p_idx
            out_cnt[q0:q1] = p_cnt
        return out_idx, out_cnt

    snapshots: list[GpuSnapshot] = []
    with torch.inference_mode():
        for _ in range(warmup_iters):
            for _ in range(repeats):
                _one_pass()
        if is_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        if is_cuda and nvml_sampler is not None:
            snapshots.append(nvml_sampler.sample())

        pass_times_ms: list[float] = []
        pass_enqueue_ms: list[float] = []
        pred_t, cnt_t = None, None
        for _ in range(timed_iters):
            if is_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(repeats):
                pred_t, cnt_t = _one_pass()
            t_enq = time.perf_counter()
            if is_cuda:
                torch.cuda.synchronize()
            t_end = time.perf_counter()
            pass_enqueue_ms.append((t_enq - t0) * 1000.0)
            pass_times_ms.append((t_end - t0) * 1000.0)
            if is_cuda and nvml_sampler is not None:
                snapshots.append(nvml_sampler.sample())

        peak_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0) if is_cuda else 0.0

    cpu_end = get_current_logical_cpu()
    arr_ms = np.asarray(pass_times_ms, dtype=np.float64)
    arr_us_q = (arr_ms * 1000.0) / float(queries_per_pass)
    q25 = float(np.quantile(arr_us_q, 0.25))
    q75 = float(np.quantile(arr_us_q, 0.75))
    med = float(np.median(arr_us_q))
    iqr = q75 - q25
    mean_us = float(np.mean(arr_us_q))
    sd_us = float(np.std(arr_us_q, ddof=1)) if arr_us_q.size > 1 else 0.0

    arr_enq_ms = np.asarray(pass_enqueue_ms, dtype=np.float64)
    arr_enq_us_q = (arr_enq_ms * 1000.0) / float(queries_per_pass)
    enq_q25 = float(np.quantile(arr_enq_us_q, 0.25))
    enq_q75 = float(np.quantile(arr_enq_us_q, 0.75))
    enq_med = float(np.median(arr_enq_us_q))
    enq_iqr = enq_q75 - enq_q25
    enq_mean = float(np.mean(arr_enq_us_q))
    enq_sd = float(np.std(arr_enq_us_q, ddof=1)) if arr_enq_us_q.size > 1 else 0.0
    enq_frac = float(min(1.0, max(0.0, enq_med / max(med, 1e-12))))

    t_kw = dict(telemetry_kwargs) if telemetry_kwargs is not None else {}
    telemetry = summarize_telemetry_and_stability(snapshots, arr_us_q.tolist(), is_cuda=is_cuda, **t_kw)
    assert pred_t is not None and cnt_t is not None
    return StreamTimingResult(
        pred_indices=pred_t.cpu().numpy(),
        cand_counts=cnt_t.cpu().numpy(),
        n_queries_timed=n_q,
        pass_repeats=repeats,
        queries_per_pass=queries_per_pass,
        warmup_iters=warmup_iters,
        timed_iters=timed_iters,
        pass_times_ms=[round(float(x), 4) for x in arr_ms.tolist()],
        pass_us_per_query=[round(float(x), 4) for x in arr_us_q.tolist()],
        pass_enqueue_times_ms=[round(float(x), 4) for x in arr_enq_ms.tolist()],
        pass_enqueue_us_per_query=[round(float(x), 4) for x in arr_enq_us_q.tolist()],
        enqueue_us_median=round(enq_med, 4),
        enqueue_us_iqr=round(enq_iqr, 4),
        enqueue_us_mean=round(enq_mean, 4),
        enqueue_us_sd=round(enq_sd, 4),
        enqueue_fraction_of_total=round(enq_frac, 4),
        latency_us_median=round(med, 4),
        latency_us_iqr=round(iqr, 4),
        latency_us_q25=round(q25, 4),
        latency_us_q75=round(q75, 4),
        latency_us_mean=round(mean_us, 4),
        latency_us_sd=round(sd_us, 4),
        peak_vram_mb=round(peak_mb, 2),
        host_logical_cpu_start=cpu_start,
        host_logical_cpu_end=cpu_end,
        telemetry=telemetry,
    )


def execute_query_stream(
    batch_fn: Callable[[torch.Tensor, torch.Tensor | None], tuple[torch.Tensor, torch.Tensor]],
    queries_dev: torch.Tensor,
    batch_size: int,
    top_k: int,
    db_keys_dev: torch.Tensor | None,
    q_starts_dev: torch.Tensor | None,
    selectivity: float,
    warmup_iters: int = 2,
    timed_iters: int = 5,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Backwards-compatible wrapper returning (pred_idx, cand_counts, median_ms_per_query, peak_vram_mb)."""
    res = execute_query_stream_detailed(
        batch_fn=batch_fn,
        queries_dev=queries_dev,
        batch_size=batch_size,
        top_k=top_k,
        db_keys_dev=db_keys_dev,
        q_starts_dev=q_starts_dev,
        selectivity=selectivity,
        warmup_iters=warmup_iters,
        timed_iters=timed_iters,
        nvml_sampler=None,
    )
    return res.pred_indices, res.cand_counts, res.latency_us_median / 1000.0, res.peak_vram_mb
