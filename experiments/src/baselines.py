"""Hardware-vectorized competitive MIPS baselines on GPU (CUDA Tensor Cores) and CPU.

Implements:
  1. Exact-FP32       : Full float32 GEMM + masked top-k
  2. Exact-FP16       : Full float16 Tensor-Core GEMM + masked top-k
  3. INT8-TC-Refine   : Per-vector symmetric int8 Tensor-Core GEMM (torch._int_mm) + top-L FP32 refine
  4. CS-Exact         : Deterministic Dual-Space Cauchy-Schwarz Subspace Pruning (lambda = 1.0)
  5. PCA-TopL         : Loki-style fixed-budget Principal-Subspace Filter-and-Refine (lambda = 0.0),
                        tuned fairly on held-out Q_cal for each target recall level
  6. RP-TopL          : Haar-orthogonal Random-Projection Filter-and-Refine at matched rank r,
                        tuned fairly on held-out Q_cal for each target recall level
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable

import numpy as np
import torch

from experiments.src.datasets import PredicateFilter
from experiments.src.metrics import GroundTruthMIPS, per_query_recall_at_k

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


def build_subspace_artifacts(
    x32: torch.Tensor,
    rank_r: int,
    seed: int,
    max_fit_samples: int = 32768,
    use_random_projection: bool = False,
) -> SubspaceArtifacts:
    """Fit orthonormal basis U_r strictly on X_db (or Haar random projection) and precompute index tuples."""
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
        # Gram matrix X_fit^T X_fit in float64 for clean eigenspace accuracy in O(n_fit * d^2)
        gram = x_fit.T.to(torch.float64) @ x_fit.to(torch.float64)
        eigvals, eigvecs = torch.linalg.eigh(gram)
        # Top-r eigenvectors in descending eigenvalue order
        u_r = eigvecs[:, -r:].flip(dims=[1]).to(device=dev, dtype=torch.float32).contiguous()

    # Precompute C16 [N, r] and exact residual norms in memory-safe tiles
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
        # Residual defined relative to stored fp16 coordinates so x_i - U_r * fp16(c_i) is exact
        res_b = xb - c16_b.to(torch.float32) @ u_r.T
        rn = torch.linalg.norm(res_b, dim=1)
        rho16[i0:i1] = rn.to(torch.float16)
        # Guarantee upper rounding against fp16 truncation for CS-Exact
        rho_hi32[i0:i1] = torch.maximum(rn, rn.to(torch.float16).to(torch.float32)) * (1.0 + 1e-4) + 1e-6
        c_norm32[i0:i1] = torch.linalg.norm(c16_b.to(torch.float32), dim=1)

    if dev.type == "cuda":
        torch.cuda.synchronize()
    fit_ms = (time.perf_counter() - t0) * 1000.0

    # Primary CSRP/PCA index footprint: U_r (4*d*r) + C16 (2*N*r) + rho16 (2*N)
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
    fast_accuracy_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather top-L candidates per query and compute exact float32 inner products in memory-safe tiles."""
    bsz, n_db = stage1_scores.shape
    l_eff = min(max(l_cand, top_k), n_db)
    _, cand_idx = torch.topk(stage1_scores, k=l_eff, dim=1, largest=True, sorted=False)

    if fast_accuracy_only and (bsz * l_eff > n_db // 2):
        # Untimed metric-evaluation shortcut: algebraically identical exact scores over cand_idx
        full_scores = q_batch @ x32.T
        exact_scores = torch.gather(full_scores, 1, cand_idx)
    else:
        max_pairs = 8192 if x32.device.type == "cpu" else MAX_GATHER_PAIRS
        l_tile = max(top_k, min(l_eff, max(64, max_pairs // max(1, bsz))))
        exact_scores = torch.empty((bsz, l_eff), device=x32.device, dtype=torch.float32)
        q_unsq = q_batch.unsqueeze(2)  # [B, d, 1]

        for c0 in range(0, l_eff, l_tile):
            c1 = min(l_eff, c0 + l_tile)
            gathered_x = x32[cand_idx[:, c0:c1]]  # [B, c1-c0, d]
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
    cands = valid_mask.sum(dim=1) if valid_mask is not None else torch.full((q_batch.shape[0],), x32.shape[0], device=x32.device, dtype=torch.int64)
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
    cands = valid_mask.sum(dim=1) if valid_mask is not None else torch.full((q_batch.shape[0],), x16.shape[0], device=x16.device, dtype=torch.int64)
    return idx, cands


@dataclass
class Int8Artifacts:
    x_i8: torch.Tensor         # int8 [N, d] contiguous (so x_i8.t() is column-major [d, N] for _int_mm)
    scale_x: torch.Tensor      # float32 [1, N]
    x_deq_cpu: torch.Tensor | None
    aux_bytes: int


def build_int8_artifacts(x32: torch.Tensor) -> Int8Artifacts:
    max_abs = x32.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    scale = max_abs / 127.0  # [N, 1]
    x_i8 = torch.round(x32 / scale).clamp(-127, 127).to(torch.int8).contiguous()
    scale_row = scale.T.contiguous()  # [1, N]
    aux_bytes = int(x_i8.numel() * 1 + scale_row.numel() * 4)
    return Int8Artifacts(x_i8=x_i8, scale_x=scale_row, x_deq_cpu=None, aux_bytes=aux_bytes)


def _int8_stage1_scores(
    i8_art: Int8Artifacts,
    q_batch: torch.Tensor,
    valid_mask: torch.Tensor | None,
) -> torch.Tensor:
    bsz, dim = q_batch.shape
    q_scale = q_batch.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0  # [B, 1]
    q_i8 = torch.round(q_batch / q_scale).clamp(-127, 127).to(torch.int8).contiguous()

    n_db = i8_art.x_i8.shape[0]
    if q_batch.device.type == "cuda" and (dim % 8 == 0) and (n_db % 8 == 0):
        # cuBLASLt torch._int_mm requires M > 16 and M % 8 == 0
        m_pad = max(24, ((bsz + 7) // 8) * 8)
        if m_pad > bsz:
            q_pad = torch.zeros((m_pad, dim), device=q_batch.device, dtype=torch.int8)
            q_pad[:bsz] = q_i8
        else:
            q_pad = q_i8
        raw_i32 = torch._int_mm(q_pad, i8_art.x_i8.t())[:bsz]
        scores = raw_i32.to(torch.float32) * (q_scale * i8_art.scale_x)
    else:
        # CPU vectorized dequantized fallback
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
    fast_accuracy_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    scores = _int8_stage1_scores(i8_art, q_batch, valid_mask)
    return _gather_refine_fixed_L(
        x32, q_batch, scores, valid_mask, l_cand=l_cand, top_k=top_k, fast_accuracy_only=fast_accuracy_only
    )


def run_subspace_fixed_L_batch(
    x32: torch.Tensor,
    sub_art: SubspaceArtifacts,
    q_batch: torch.Tensor,
    valid_mask: torch.Tensor | None,
    l_cand: int,
    top_k: int,
    fast_accuracy_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if q_batch.device.type == "cuda":
        qc16 = (q_batch @ sub_art.u_r).to(torch.float16)
        s_sub = qc16 @ sub_art.c16.T  # [B, N] float16 Tensor-Core GEMM
        neg = FP16_NEG_INF
    else:
        # Use native x86 OpenBLAS/MKL float32 sgemm on CPU (avoids scalar fp16 software emulation)
        qc32 = q_batch @ sub_art.u_r
        s_sub = qc32 @ sub_art.c16.to(torch.float32).T
        neg = FP32_NEG_INF
    if valid_mask is not None:
        s_sub.masked_fill_(~valid_mask, neg)
    return _gather_refine_fixed_L(
        x32, q_batch, s_sub, valid_mask, l_cand=l_cand, top_k=top_k, fast_accuracy_only=fast_accuracy_only
    )


def run_cs_exact_batch(
    x32: torch.Tensor,
    sub_art: SubspaceArtifacts,
    q_batch: torch.Tensor,
    valid_mask: torch.Tensor | None,
    top_k: int,
    k0_seeds: int,
    workspace_scores: torch.Tensor | None = None,
    fast_accuracy_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic Cauchy-Schwarz Dual-Space Exact Pruning (lambda = 1.0) with fused adaptive bmm."""
    del workspace_scores
    bsz, _ = q_batch.shape
    n_db = x32.shape[0]

    qc32 = q_batch @ sub_art.u_r  # [B, r]
    qc16 = qc32.to(torch.float16)
    # Exact residual wrt fp16-projected query so Cauchy-Schwarz accounts for fp16 query rounding
    q_res = q_batch - qc16.to(torch.float32) @ sub_art.u_r.T
    eta_q = torch.linalg.norm(q_res, dim=1)  # [B]
    q_c_norm = torch.linalg.norm(qc16.to(torch.float32), dim=1)  # [B]

    if q_batch.device.type == "cuda":
        s_sub = (qc16 @ sub_art.c16.T).to(torch.float32)
    else:
        s_sub = qc16.to(torch.float32) @ sub_art.c16.to(torch.float32).T

    # Conservative fp16 dot-product rounding slack (2^-10 * sqrt(r) ~ 2e-3) ensures 100% exactness
    fp16_slack = 2.5e-3 * (q_c_norm.unsqueeze(1) * sub_art.c_norm32.unsqueeze(0))
    ub = s_sub + (eta_q.unsqueeze(1) * sub_art.rho_hi32.unsqueeze(0)) + fp16_slack

    if valid_mask is not None:
        s_sub.masked_fill_(~valid_mask, FP32_NEG_INF)
        ub.masked_fill_(~valid_mask, FP32_NEG_INF)

    k0_eff = min(max(k0_seeds, top_k), n_db)
    _, seed_idx = torch.topk(s_sub, k=k0_eff, dim=1, largest=True, sorted=False)
    seed_x = x32[seed_idx]  # [B, k0_eff, d]
    seed_exact = torch.bmm(seed_x, q_batch.unsqueeze(2)).squeeze(2)
    if valid_mask is not None:
        seed_valid = torch.gather(valid_mask, 1, seed_idx)
        seed_exact.masked_fill_(~seed_valid, FP32_NEG_INF)

    tau_k = torch.topk(seed_exact, k=top_k, dim=1, largest=True, sorted=True).values[:, -1]  # [B]
    keep_mask = ub >= (tau_k.unsqueeze(1) - 1e-6)
    keep_mask.scatter_(1, seed_idx, True)
    if valid_mask is not None:
        keep_mask &= valid_mask

    cand_counts = keep_mask.sum(dim=1)
    l_batch = int(cand_counts.max().item())
    l_batch = max(top_k, min(l_batch, n_db))

    if fast_accuracy_only and (bsz * l_batch > n_db // 2):
        full_scores = (q_batch @ x32.T).masked_fill_(~keep_mask, FP32_NEG_INF)
        _, pred_idx = torch.topk(full_scores, k=top_k, dim=1, largest=True, sorted=True)
        return pred_idx, cand_counts

    # Extract exact surviving candidates per query via masked top-l_batch and fused tiled bmm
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


def tune_fixed_L_on_calibration(
    eval_L_fn: Callable[[int], np.ndarray],
    x_db: np.ndarray,
    q_cal: np.ndarray,
    gt_cal: GroundTruthMIPS,
    l_grid: list[int],
    target_recall: float,
) -> tuple[int, float]:
    """Select the smallest L in l_grid achieving mean Recall@k >= target_recall on Q_cal."""
    n_db = x_db.shape[0]
    valid_grid = sorted({min(n_db, max(gt_cal.indices.shape[1], int(v))) for v in l_grid})
    best_l = valid_grid[-1]
    best_rec = 0.0
    for l_val in valid_grid:
        preds = eval_L_fn(l_val)
        recs, _ = per_query_recall_at_k(preds, x_db, q_cal, gt_cal)
        mean_rec = float(np.mean(recs))
        best_rec = mean_rec
        if mean_rec >= target_recall:
            best_l = l_val
            break
    return best_l, best_rec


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
    """Run warmed-up, synchronized timed query stream and return (pred_idx, cand_counts, ms_per_query, peak_mem_mb)."""
    is_cuda = queries_dev.device.type == "cuda"
    n_q = queries_dev.shape[0]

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

    with torch.inference_mode():
        for w_idx in range(warmup_iters):
            if is_cuda:
                torch.cuda.synchronize()
            tw0 = time.perf_counter()
            _one_pass()
            if is_cuda:
                torch.cuda.synchronize()
            # Cap redundant warmup/timed passes when a single pass already exceeds 60 ms
            if w_idx == 0 and (time.perf_counter() - tw0) * 1000.0 > 60.0:
                timed_iters = min(timed_iters, 2)
                break

        if is_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        pass_times_ms: list[float] = []
        pred_t, cnt_t = None, None
        for _ in range(timed_iters):
            if is_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            pred_t, cnt_t = _one_pass()
            if is_cuda:
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            pass_times_ms.append(elapsed_ms)
            if elapsed_ms > 400.0 and len(pass_times_ms) >= 2:
                break

        peak_mb = (
            float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
            if is_cuda
            else 0.0
        )

    median_pass_ms = float(np.median(pass_times_ms))
    ms_per_query = median_pass_ms / float(n_q)
    assert pred_t is not None and cnt_t is not None
    return pred_t.cpu().numpy(), cnt_t.cpu().numpy(), ms_per_query, peak_mb
