"""Stronger CRC baselines and diagnostic metrics for exp01b (Recall & Candidate Counts Only).

Implements (without modifying any exp00 or exp01 files):
  1. Exact integer-L Conformal Risk Control calibration for PCA-TopL (L in {top_k..n_db}),
     verified and evaluated by actually running the two-stage search.
  2. PCA-TopL-EtaBin: 5 query bins by residual norm eta_q, with bin edges fixed from
     database vectors X_db ONLY (20/40/60/80th percentiles of eta_db), calibrating one
     integer L per bin via CRC on that bin's calibration queries without relaxing CRC.
  3. Constant-margin: keep candidate i iff s_i + m + fp16_slack >= tau_k(q) - 1e-6 or
     i is in the 32 subspace seeds, with m calibrated by CRC on a fixed margin grid.
  4. Extended non-circular test metrics:
     - Recall in each of the 10 deciles of query residual norm eta_q.
     - Recall on the 10% hardest queries defined WITHOUT eta_q: smallest exact score gap
       Delta_{10,11}(q) = s_(10)(q) - s_(11)(q) between the 10th and 11th exact neighbors.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
from scipy import stats
import torch

from experiments.src.baselines import (
    FP16_NEG_INF,
    FP32_NEG_INF,
    MAX_GATHER_PAIRS,
    SubspaceArtifacts,
    _device_filter_mask,
    _subspace_stage1_scores,
    run_subspace_fixed_L_batch,
)
from experiments.src.csrp import (
    CalibrationSelection,
    conformal_risk_control_select,
    crc_risk_from_losses,
    run_batch_fn_stream,
)
from experiments.src.datasets import PredicateFilter
from experiments.src.metrics import GroundTruthMIPS, compute_exact_ground_truth, per_query_recall_at_k


@dataclass(frozen=True)
class IntegerLSelection:
    selected_L: int
    stage1_mono_L: int
    qualified: bool
    calibration_status: str
    alpha: float
    target_recall: float
    n_cal: int
    cal_mean_loss: float
    cal_mean_recall: float
    cal_crc_risk: float


@dataclass(frozen=True)
class EtaBinCalibrationResult:
    alpha: float
    target_recall: float
    num_bins: int
    interior_edges: list[float]       # length num_bins - 1 (from X_db ONLY)
    db_min_eta: float
    db_max_eta: float
    bin_cal_sizes: list[int]
    bin_tuned_L: list[int]
    bin_stage1_mono_L: list[int]
    bin_qualified: list[bool]
    bin_status: list[str]
    bin_cal_mean_loss: list[float]
    bin_cal_mean_recall: list[float]
    bin_cal_crc_risk: list[float]
    all_bins_qualified: bool
    n_unqualified_bins: int
    unqualified_bins: list[int]


def build_constant_margin_grid(segments: Sequence[dict[str, float]]) -> np.ndarray:
    """Build deterministic piecewise-uniform margin grid from YAML segment definitions."""
    parts: list[np.ndarray] = []
    for seg in segments:
        start = float(seg["start"])
        stop = float(seg["stop"])
        step = float(seg["step"])
        if step <= 0.0 or stop < start or start < 0.0:
            raise ValueError(f"Invalid margin grid segment: {seg}")
        n_pts = int(round((stop - start) / step)) + 1
        vals = start + step * np.arange(n_pts, dtype=np.float64)
        vals[-1] = stop
        parts.append(np.round(vals, 10))
    if not parts:
        raise ValueError("constant_margin_grid segments must be non-empty.")
    merged = np.unique(np.concatenate(parts))
    if np.any(np.diff(merged) <= 0):
        raise ValueError("Margin grid must be strictly increasing.")
    return merged


def compute_db_residual_norms_batched(
    x32: torch.Tensor,
    u_r: torch.Tensor,
    tile_size: int = 32768,
) -> np.ndarray:
    """Compute ||x_i - U_r (U_r^T x_i)||_2 for database vectors strictly using the same operator as eta_q."""
    n_db = int(x32.shape[0])
    out = np.empty(n_db, dtype=np.float32)
    with torch.inference_mode():
        for i0 in range(0, n_db, tile_size):
            i1 = min(n_db, i0 + tile_size)
            xb = x32[i0:i1]
            xc = xb @ u_r
            x_perp = xb - xc @ u_r.T
            out[i0:i1] = torch.linalg.norm(x_perp, dim=1).cpu().numpy()
    return out


def build_db_eta_bin_edges(
    eta_db: np.ndarray,
    quantiles: Sequence[float] = (0.20, 0.40, 0.60, 0.80),
) -> tuple[np.ndarray, float, float]:
    """Compute fixed interior residual-norm bin edges strictly from database vectors X_db."""
    arr = np.asarray(eta_db, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("eta_db must be a non-empty 1D array.")
    q_list = [float(q) for q in quantiles]
    if any(not (0.0 < q < 1.0) for q in q_list) or sorted(q_list) != q_list:
        raise ValueError(f"quantiles must be sorted in (0, 1), got {q_list}")
    edges = np.quantile(arr, q_list).astype(np.float64)
    return edges, float(np.min(arr)), float(np.max(arr))


def assign_eta_bins(eta_values: np.ndarray, interior_edges: np.ndarray) -> np.ndarray:
    """Assign each vector's residual norm to bin 0..B-1 using fixed X_db interior edges."""
    vals = np.asarray(eta_values, dtype=np.float64)
    edges = np.asarray(interior_edges, dtype=np.float64)
    return np.searchsorted(edges, vals, side="right").astype(np.int64)


def compute_stage1_gt_positions(
    sub_art: SubspaceArtifacts,
    q_cal_np: np.ndarray,
    gt_cal: GroundTruthMIPS,
    db_keys_cal_dev: torch.Tensor | None = None,
    q_starts_cal_dev: torch.Tensor | None = None,
    selectivity: float = 1.0,
    query_chunk: int = 64,
) -> np.ndarray:
    """Compute exact 1-indexed stage-1 rank position [n_cal, top_k] in {1..n_db} on Q_cal."""
    dev = sub_art.u_r.device
    n_q = int(q_cal_np.shape[0])
    n_db = int(sub_art.c16.shape[0])
    top_k = int(gt_cal.indices.shape[1])
    pos_out = np.empty((n_q, top_k), dtype=np.int32)

    with torch.inference_mode():
        q_cal_dev = torch.from_numpy(q_cal_np).to(device=dev, dtype=torch.float32)
        gt_idx_dev = torch.from_numpy(gt_cal.indices).to(device=dev, dtype=torch.int64)
        c32_cpu = sub_art.c16.to(torch.float32) if dev.type == "cpu" else None
        ranks_1d = torch.arange(1, n_db + 1, device=dev, dtype=torch.int32)

        for q0 in range(0, n_q, query_chunk):
            q1 = min(n_q, q0 + query_chunk)
            bsz = q1 - q0
            vm_chunk = _device_filter_mask(db_keys_cal_dev, q_starts_cal_dev, selectivity, q0, q1)
            scores_chunk = _subspace_stage1_scores(
                sub_art, q_cal_dev[q0:q1], valid_mask=vm_chunk, c32_cpu_cache=c32_cpu
            )
            _, sorted_idx = torch.topk(scores_chunk, k=n_db, dim=1, largest=True, sorted=True)
            inv_rank = torch.empty((bsz, n_db), device=dev, dtype=torch.int32)
            inv_rank.scatter_(1, sorted_idx, ranks_1d.unsqueeze(0).expand(bsz, n_db))
            pos_chunk = torch.gather(inv_rank, 1, gt_idx_dev[q0:q1])
            pos_out[q0:q1] = pos_chunk.cpu().numpy()

    return pos_out


def _analytical_smallest_crc_integer_L(
    pos_sub: np.ndarray,
    alpha: float,
    top_k: int,
    n_db: int,
) -> tuple[int, bool]:
    """Return smallest integer L in [top_k, n_db] satisfying monotone stage-1 CRC on pos_sub [n, top_k]."""
    n = int(pos_sub.shape[0])
    if n <= 0:
        return int(n_db), False
    # At zero loss, CRC risk is 1 / (n + 1). If 1 / (n + 1) > alpha, CRC is mathematically infeasible.
    if (1.0 / (n + 1.0)) > float(alpha):
        return int(n_db), False

    # (n/(n+1)) * mean_loss + 1/(n+1) <= alpha <=> sum_q loss_q <= alpha * (n + 1) - 1
    max_sum_loss = float(alpha) * (n + 1.0) - 1.0
    max_missed_items = int(np.floor(max_sum_loss * float(top_k) + 1e-11))
    total_items = n * top_k
    hits_needed = total_items - max_missed_items
    if hits_needed <= 0:
        l_cand = top_k
    elif hits_needed > total_items:
        return int(n_db), False
    else:
        flat_sorted = np.sort(pos_sub.ravel())
        l_cand = max(top_k, min(n_db, int(flat_sorted[hits_needed - 1])))

    # Double-check exact floating-point CRC inequality without tolerance loosening
    while l_cand <= n_db:
        hits = int(np.sum(pos_sub <= l_cand))
        mean_loss = 1.0 - (hits / float(total_items))
        if float(crc_risk_from_losses(mean_loss, n_cal=n, bound_b=1.0)) <= float(alpha):
            return int(l_cand), True
        l_cand += 1
    return int(n_db), False


def calibrate_pca_topl_any_integer_crc(
    x32: torch.Tensor,
    x_db_np: np.ndarray,
    sub_art: SubspaceArtifacts,
    q_cal_sub_np: np.ndarray,
    gt_cal_sub: GroundTruthMIPS,
    pos_cal_sub: np.ndarray,
    alpha: float,
    batch_size: int,
    top_k: int = 10,
    db_keys_cal_dev: torch.Tensor | None = None,
    q_starts_cal_sub_dev: torch.Tensor | None = None,
    selectivity: float = 1.0,
) -> IntegerLSelection:
    """Calibrate smallest integer L in {top_k..n_db} via CRC, verified by actually running search."""
    n_sub = int(q_cal_sub_np.shape[0])
    n_db = int(x32.shape[0])
    a_f = float(alpha)
    t_rec = round(1.0 - a_f, 6)

    if n_sub == 0:
        return IntegerLSelection(
            selected_L=n_db,
            stage1_mono_L=n_db,
            qualified=False,
            calibration_status="not_calibrated_empty_bin",
            alpha=a_f,
            target_recall=t_rec,
            n_cal=0,
            cal_mean_loss=1.0,
            cal_mean_recall=0.0,
            cal_crc_risk=1.0,
        )

    dev = x32.device
    q_sub_dev = torch.from_numpy(q_cal_sub_np).to(device=dev, dtype=torch.float32)
    c32_cpu = sub_art.c16.to(torch.float32) if dev.type == "cpu" else None

    def _direct_search_eval(l_val: int) -> tuple[float, float]:
        preds, _ = run_batch_fn_stream(
            batch_fn=lambda qb, vm, lv=int(l_val): run_subspace_fixed_L_batch(
                x32, sub_art, qb, vm, l_cand=lv, top_k=top_k, c32_cpu_cache=c32_cpu
            ),
            queries_dev=q_sub_dev,
            batch_size=batch_size,
            top_k=top_k,
            db_keys_dev=db_keys_cal_dev,
            q_starts_dev=q_starts_cal_sub_dev,
            selectivity=selectivity,
        )
        recs, _ = per_query_recall_at_k(preds, x_db_np, q_cal_sub_np, gt_cal_sub)
        m_loss = float(np.mean(1.0 - recs))
        c_risk = float(crc_risk_from_losses(m_loss, n_cal=n_sub, bound_b=1.0))
        return m_loss, c_risk

    l_mono, mono_ok = _analytical_smallest_crc_integer_L(
        pos_sub=pos_cal_sub, alpha=a_f, top_k=top_k, n_db=n_db
    )
    if not mono_ok:
        loss_max, crc_max = _direct_search_eval(n_db)
        status = (
            "not_calibrated_crc_sample_size_infeasible"
            if (1.0 / (n_sub + 1.0)) > a_f
            else "not_calibrated_crc_infeasible"
        )
        return IntegerLSelection(
            selected_L=n_db,
            stage1_mono_L=n_db,
            qualified=False,
            calibration_status=status,
            alpha=a_f,
            target_recall=t_rec,
            n_cal=n_sub,
            cal_mean_loss=loss_max,
            cal_mean_recall=float(1.0 - loss_max),
            cal_crc_risk=crc_max,
        )

    loss_0, crc_0 = _direct_search_eval(l_mono)
    if crc_0 <= a_f:
        return IntegerLSelection(
            selected_L=l_mono,
            stage1_mono_L=l_mono,
            qualified=True,
            calibration_status="calibrated_crc_integer_L",
            alpha=a_f,
            target_recall=t_rec,
            n_cal=n_sub,
            cal_mean_loss=loss_0,
            cal_mean_recall=float(1.0 - loss_0),
            cal_crc_risk=crc_0,
        )

    # If float16 topk(sorted=False) tie-breaking or float32 Stage-2 required a slightly larger L,
    # verify feasibility at n_db first, then bracket exponentially and binary-search to exact integer L.
    loss_end, crc_end = _direct_search_eval(n_db)
    if crc_end > a_f:
        return IntegerLSelection(
            selected_L=n_db,
            stage1_mono_L=l_mono,
            qualified=False,
            calibration_status="not_calibrated_crc_infeasible",
            alpha=a_f,
            target_recall=t_rec,
            n_cal=n_sub,
            cal_mean_loss=loss_end,
            cal_mean_recall=float(1.0 - loss_end),
            cal_crc_risk=crc_end,
        )

    lo = l_mono
    step = 1
    hi = min(n_db, lo + step)
    hi_loss, hi_crc = _direct_search_eval(hi)
    while hi_crc > a_f and hi < n_db:
        lo = hi
        step *= 2
        hi = min(n_db, lo + step)
        hi_loss, hi_crc = _direct_search_eval(hi)

    best_l, best_loss, best_crc = hi, hi_loss, hi_crc
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        m_loss, m_crc = _direct_search_eval(mid)
        if m_crc <= a_f:
            hi = mid
            best_l, best_loss, best_crc = mid, m_loss, m_crc
        else:
            lo = mid

    return IntegerLSelection(
        selected_L=best_l,
        stage1_mono_L=l_mono,
        qualified=True,
        calibration_status="calibrated_crc_integer_L",
        alpha=a_f,
        target_recall=t_rec,
        n_cal=n_sub,
        cal_mean_loss=best_loss,
        cal_mean_recall=float(1.0 - best_loss),
        cal_crc_risk=best_crc,
    )


def _slice_ground_truth(gt: GroundTruthMIPS, mask: np.ndarray) -> GroundTruthMIPS:
    return GroundTruthMIPS(
        indices=np.ascontiguousarray(gt.indices[mask]),
        scores=np.ascontiguousarray(gt.scores[mask]),
        active_counts=np.ascontiguousarray(gt.active_counts[mask]),
    )


def calibrate_pca_topl_etabin_crc(
    x32: torch.Tensor,
    x_db_np: np.ndarray,
    sub_art: SubspaceArtifacts,
    q_cal_np: np.ndarray,
    gt_cal: GroundTruthMIPS,
    pos_cal: np.ndarray,
    eta_cal: np.ndarray,
    interior_edges: np.ndarray,
    db_min_eta: float,
    db_max_eta: float,
    alpha: float,
    batch_size: int,
    top_k: int = 10,
    db_keys_cal_dev: torch.Tensor | None = None,
    q_starts_cal_dev: torch.Tensor | None = None,
    selectivity: float = 1.0,
) -> EtaBinCalibrationResult:
    """Calibrate one integer L per X_db-fixed eta_q bin via CRC on that bin's calibration queries."""
    num_bins = int(interior_edges.size) + 1
    cal_bins = assign_eta_bins(eta_cal, interior_edges)

    bin_cal_sizes: list[int] = []
    bin_tuned_L: list[int] = []
    bin_mono_L: list[int] = []
    bin_qualified: list[bool] = []
    bin_status: list[str] = []
    bin_loss: list[float] = []
    bin_rec: list[float] = []
    bin_crc: list[float] = []

    for b in range(num_bins):
        b_mask = cal_bins == b
        n_b = int(np.sum(b_mask))
        bin_cal_sizes.append(n_b)

        q_sub = np.ascontiguousarray(q_cal_np[b_mask])
        gt_sub = _slice_ground_truth(gt_cal, b_mask)
        pos_sub = np.ascontiguousarray(pos_cal[b_mask])
        q_starts_sub = (
            q_starts_cal_dev[torch.from_numpy(np.where(b_mask)[0]).to(q_starts_cal_dev.device)]
            if q_starts_cal_dev is not None
            else None
        )

        sel_b = calibrate_pca_topl_any_integer_crc(
            x32=x32,
            x_db_np=x_db_np,
            sub_art=sub_art,
            q_cal_sub_np=q_sub,
            gt_cal_sub=gt_sub,
            pos_cal_sub=pos_sub,
            alpha=alpha,
            batch_size=batch_size,
            top_k=top_k,
            db_keys_cal_dev=db_keys_cal_dev,
            q_starts_cal_sub_dev=q_starts_sub,
            selectivity=selectivity,
        )
        bin_tuned_L.append(int(sel_b.selected_L))
        bin_mono_L.append(int(sel_b.stage1_mono_L))
        bin_qualified.append(bool(sel_b.qualified))
        bin_status.append(str(sel_b.calibration_status))
        bin_loss.append(round(float(sel_b.cal_mean_loss), 6))
        bin_rec.append(round(float(sel_b.cal_mean_recall), 6))
        bin_crc.append(round(float(sel_b.cal_crc_risk), 6))

    unqual = [b for b, ok in enumerate(bin_qualified) if not ok]
    return EtaBinCalibrationResult(
        alpha=float(alpha),
        target_recall=round(1.0 - float(alpha), 6),
        num_bins=num_bins,
        interior_edges=[round(float(e), 6) for e in interior_edges.tolist()],
        db_min_eta=round(float(db_min_eta), 6),
        db_max_eta=round(float(db_max_eta), 6),
        bin_cal_sizes=bin_cal_sizes,
        bin_tuned_L=bin_tuned_L,
        bin_stage1_mono_L=bin_mono_L,
        bin_qualified=bin_qualified,
        bin_status=bin_status,
        bin_cal_mean_loss=bin_loss,
        bin_cal_mean_recall=bin_rec,
        bin_cal_crc_risk=bin_crc,
        all_bins_qualified=len(unqual) == 0,
        n_unqualified_bins=len(unqual),
        unqualified_bins=unqual,
    )


def run_pca_topl_etabin_stream(
    x32: torch.Tensor,
    sub_art: SubspaceArtifacts,
    queries_np: np.ndarray,
    eta_queries: np.ndarray,
    interior_edges: np.ndarray,
    bin_L: Sequence[int],
    batch_size: int,
    top_k: int = 10,
    db_keys_dev: torch.Tensor | None = None,
    q_starts_dev: torch.Tensor | None = None,
    selectivity: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Run actual two-stage PCA-TopL search per query using its X_db-fixed eta_q bin budget L_b.

    Preserves exact original query ordering 0..N_q-1 so sequential batch-8 and batch-32
    maxima reflect unbucketed query arrivals across mixed eta_q bins.
    """
    n_q = int(queries_np.shape[0])
    num_bins = int(interior_edges.size) + 1
    if len(bin_L) != num_bins:
        raise ValueError(f"Expected len(bin_L)={num_bins}, got {len(bin_L)}")

    q_bins = assign_eta_bins(eta_queries, interior_edges)
    dev = x32.device
    q_dev = torch.from_numpy(queries_np).to(device=dev, dtype=torch.float32)
    c32_cpu = sub_art.c16.to(torch.float32) if dev.type == "cpu" else None

    preds_all = np.empty((n_q, top_k), dtype=np.int64)
    cands_all = np.empty(n_q, dtype=np.int64)
    bin_test_sizes: list[int] = []

    for b in range(num_bins):
        idx_np = np.where(q_bins == b)[0]
        bin_test_sizes.append(int(idx_np.size))
        if idx_np.size == 0:
            continue
        idx_t = torch.from_numpy(idx_np).to(device=dev, dtype=torch.int64)
        q_sub_dev = q_dev[idx_t]
        q_starts_sub = q_starts_dev[idx_t] if q_starts_dev is not None else None
        l_b = int(bin_L[b])

        p_sub, c_sub = run_batch_fn_stream(
            batch_fn=lambda qb, vm, lv=l_b: run_subspace_fixed_L_batch(
                x32, sub_art, qb, vm, l_cand=lv, top_k=top_k, c32_cpu_cache=c32_cpu
            ),
            queries_dev=q_sub_dev,
            batch_size=batch_size,
            top_k=top_k,
            db_keys_dev=db_keys_dev,
            q_starts_dev=q_starts_sub,
            selectivity=selectivity,
        )
        preds_all[idx_np] = p_sub
        cands_all[idx_np] = c_sub

    return preds_all, cands_all, bin_test_sizes


def run_constant_margin_batch(
    x32: torch.Tensor,
    sub_art: SubspaceArtifacts,
    q_batch: torch.Tensor,
    valid_mask: torch.Tensor | None,
    margin: float,
    top_k: int = 10,
    k0_seeds: int = 32,
    c32_cpu_cache: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Constant-margin baseline: keep i iff (s_i + m) + fp16_slack >= tau_k(q) - 1e-6 or i in seeds.

    Uses the exact same 32 subspace seeds, exact seed scoring, FP16 slack, and Stage-2
    float32 refinement as CSRP, replacing only lambda * eta_q * rho_i with scalar m >= 0.
    At m = 0.0, matches CSRP(lambda = 0.0) bit-for-bit.
    """
    m_f = float(margin)
    if m_f < 0.0:
        raise ValueError(f"margin must be >= 0.0, got {margin}")

    bsz, _ = q_batch.shape
    n_db = x32.shape[0]

    qc32 = q_batch @ sub_art.u_r
    qc16 = qc32.to(torch.float16)
    q_c_norm = torch.linalg.norm(qc16.to(torch.float32), dim=1)

    if q_batch.device.type == "cuda":
        s_sub = (qc16 @ sub_art.c16.T).to(torch.float32)
    else:
        c32 = c32_cpu_cache if c32_cpu_cache is not None else sub_art.c16.to(torch.float32)
        s_sub = qc16.to(torch.float32) @ c32.T

    fp16_slack = 2.5e-3 * (q_c_norm.unsqueeze(1) * sub_art.c_norm32.unsqueeze(0))
    ub = (s_sub + m_f) + fp16_slack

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


def compute_constant_margin_calibration_losses(
    x32: torch.Tensor,
    sub_art: SubspaceArtifacts,
    q_cal_np: np.ndarray,
    gt_cal: GroundTruthMIPS,
    margin_grid: np.ndarray,
    batch_size: int,
    top_k: int = 10,
    k0_seeds: int = 32,
    db_keys_cal_dev: torch.Tensor | None = None,
    q_starts_cal_dev: torch.Tensor | None = None,
    selectivity: float = 1.0,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Compute monotone per-query calibration losses [G_m, n_cal] for Constant-margin on Q_cal.

    By the Top-k Subset Hit Equivalence theorem, a unique exact top-k neighbor g in GT_k(q)
    ranks in the top-k of Stage-2 over C(q; m) iff g in C(q; m); direct kernel execution
    in calibrate_constant_margin_crc_verified cross-verifies any float32 ULP boundary ties.
    """
    margins = np.asarray(margin_grid, dtype=np.float64)
    if margins.ndim != 1 or margins.size == 0 or np.any(np.diff(margins) < 0) or margins[0] < 0.0:
        raise ValueError("margin_grid must be a sorted non-negative 1D array.")

    n_q = int(q_cal_np.shape[0])
    n_grid = int(margins.size)
    cal_losses = np.empty((n_grid, n_q), dtype=np.float64)

    dev = x32.device
    c32_cpu = sub_art.c16.to(torch.float32) if dev.type == "cpu" else None

    with torch.inference_mode():
        q_cal_dev = torch.from_numpy(q_cal_np).to(device=dev, dtype=torch.float32)
        gt_idx_dev = torch.from_numpy(gt_cal.indices).to(device=dev, dtype=torch.int64)
        n_db = x32.shape[0]
        k0_eff = min(max(k0_seeds, top_k), n_db)

        for q0 in range(0, n_q, batch_size):
            q1 = min(n_q, q0 + batch_size)
            qb = q_cal_dev[q0:q1]
            bsz = q1 - q0
            vm = _device_filter_mask(db_keys_cal_dev, q_starts_cal_dev, selectivity, q0, q1)

            qc32 = qb @ sub_art.u_r
            qc16 = qc32.to(torch.float16)
            q_c_norm = torch.linalg.norm(qc16.to(torch.float32), dim=1)

            if dev.type == "cuda":
                s_sub = (qc16 @ sub_art.c16.T).to(torch.float32)
            else:
                assert c32_cpu is not None
                s_sub = qc16.to(torch.float32) @ c32_cpu.T

            fp16_slack = 2.5e-3 * (q_c_norm.unsqueeze(1) * sub_art.c_norm32.unsqueeze(0))
            s_sub_masked = s_sub.clone()
            if vm is not None:
                s_sub_masked.masked_fill_(~vm, FP32_NEG_INF)

            _, seed_idx = torch.topk(s_sub_masked, k=k0_eff, dim=1, largest=True, sorted=False)
            seed_exact = torch.bmm(x32[seed_idx], qb.unsqueeze(2)).squeeze(2)
            if vm is not None:
                seed_valid = torch.gather(vm, 1, seed_idx)
                seed_exact.masked_fill_(~seed_valid, FP32_NEG_INF)
            tau_k = torch.topk(seed_exact, k=top_k, dim=1, largest=True, sorted=True).values[:, -1]

            gt_b = gt_idx_dev[q0:q1]  # [bsz, top_k]
            s_sub_gt = torch.gather(s_sub, 1, gt_b)
            slack_gt = torch.gather(fp16_slack, 1, gt_b)
            is_seed_gt = (gt_b.unsqueeze(2) == seed_idx.unsqueeze(1)).any(dim=2)
            valid_gt = torch.gather(vm, 1, gt_b) if vm is not None else torch.ones_like(is_seed_gt)
            thresh_b = tau_k.unsqueeze(1) - 1e-6

            batch_hits_dev = torch.empty((n_grid, bsz), device=dev, dtype=torch.int32)
            for g_idx, m_val in enumerate(margins.tolist()):
                ub_gt = (s_sub_gt + float(m_val)) + slack_gt
                kept_gt = ((ub_gt >= thresh_b) | is_seed_gt) & valid_gt
                batch_hits_dev[g_idx] = kept_gt.sum(dim=1, dtype=torch.int32)

            cal_losses[:, q0:q1] = 1.0 - (batch_hits_dev.cpu().numpy().astype(np.float64) / float(top_k))

    loss_diffs = np.diff(cal_losses, axis=0)
    diag: dict[str, float | int] = {
        "max_per_query_loss_increase": float(np.max(loss_diffs)) if loss_diffs.size > 0 else 0.0,
        "num_per_query_loss_increases": int(np.sum(loss_diffs > 1e-12)),
    }
    return cal_losses, diag


def calibrate_constant_margin_crc_verified(
    x32: torch.Tensor,
    x_db_np: np.ndarray,
    sub_art: SubspaceArtifacts,
    q_cal_np: np.ndarray,
    gt_cal: GroundTruthMIPS,
    margin_grid: np.ndarray,
    alphas: Sequence[float],
    batch_size: int,
    top_k: int = 10,
    k0_seeds: int = 32,
    db_keys_cal_dev: torch.Tensor | None = None,
    q_starts_cal_dev: torch.Tensor | None = None,
    selectivity: float = 1.0,
) -> tuple[dict[float, CalibrationSelection], np.ndarray, dict[str, float | int]]:
    """Calibrate Constant-margin m via CRC on Q_cal and cross-verify by actually running search."""
    cal_losses, diag = compute_constant_margin_calibration_losses(
        x32=x32,
        sub_art=sub_art,
        q_cal_np=q_cal_np,
        gt_cal=gt_cal,
        margin_grid=margin_grid,
        batch_size=batch_size,
        top_k=top_k,
        k0_seeds=k0_seeds,
        db_keys_cal_dev=db_keys_cal_dev,
        q_starts_cal_dev=q_starts_cal_dev,
        selectivity=selectivity,
    )

    n_cal = int(q_cal_np.shape[0])
    q_cal_dev = torch.from_numpy(q_cal_np).to(device=x32.device, dtype=torch.float32)
    c32_cpu = sub_art.c16.to(torch.float32) if x32.device.type == "cpu" else None
    m_list = [float(v) for v in margin_grid.tolist()]
    selections: dict[float, CalibrationSelection] = {}

    def _eval_direct(m_try: float) -> tuple[float, float]:
        preds_cal, _ = run_batch_fn_stream(
            batch_fn=lambda qb, vm, mv=m_try: run_constant_margin_batch(
                x32, sub_art, qb, vm, margin=mv, top_k=top_k, k0_seeds=k0_seeds, c32_cpu_cache=c32_cpu
            ),
            queries_dev=q_cal_dev,
            batch_size=batch_size,
            top_k=top_k,
            db_keys_dev=db_keys_cal_dev,
            q_starts_dev=q_starts_cal_dev,
            selectivity=selectivity,
        )
        recs_cal, _ = per_query_recall_at_k(preds_cal, x_db_np, q_cal_np, gt_cal)
        d_loss = float(np.mean(1.0 - recs_cal))
        d_crc = float(crc_risk_from_losses(d_loss, n_cal=n_cal, bound_b=1.0))
        return d_loss, d_crc

    for alpha in alphas:
        a_f = float(alpha)
        sel = conformal_risk_control_select(m_list, cal_losses, alpha=a_f)
        if sel.qualified:
            idx = sel.selected_index
            # If exact float64 ties allowed idx - 1 to qualify, step back only while direct CRC <= alpha
            while idx > 0:
                prev_loss, prev_crc = _eval_direct(float(m_list[idx - 1]))
                if prev_crc <= a_f:
                    idx -= 1
                else:
                    break
            verified = False
            while idx < len(m_list):
                m_try = float(m_list[idx])
                d_loss, d_crc = _eval_direct(m_try)
                if d_crc <= a_f:
                    sel = CalibrationSelection(
                        selected_param=m_try,
                        selected_index=idx,
                        qualified=True,
                        calibration_status="calibrated_crc",
                        alpha=a_f,
                        target_recall=round(1.0 - a_f, 6),
                        n_cal=n_cal,
                        cal_mean_loss=d_loss,
                        cal_mean_recall=float(1.0 - d_loss),
                        cal_crc_risk=d_crc,
                        rule="crc",
                    )
                    verified = True
                    break
                idx += 1

            if not verified:
                m_last = float(m_list[-1])
                d_loss, d_crc = _eval_direct(m_last)
                sel = CalibrationSelection(
                    selected_param=m_last,
                    selected_index=len(m_list) - 1,
                    qualified=False,
                    calibration_status="not_calibrated_crc_infeasible",
                    alpha=a_f,
                    target_recall=round(1.0 - a_f, 6),
                    n_cal=n_cal,
                    cal_mean_loss=d_loss,
                    cal_mean_recall=float(1.0 - d_loss),
                    cal_crc_risk=d_crc,
                    rule="crc",
                )
        selections[a_f] = sel

    return selections, cal_losses, diag


def compute_gt_top_k_with_boundary_gaps(
    x_db: np.ndarray,
    queries: np.ndarray,
    top_k: int = 10,
    pred_filter: PredicateFilter | None = None,
    device: str = "cuda",
) -> tuple[GroundTruthMIPS, np.ndarray]:
    """Compute exact IEEE-754 float64 top-k ground truth AND exact (k)-th minus (k+1)-th score gaps.

    Because compute_exact_ground_truth uses superset_m = min(n_db, max(512, 32 * k)), for top_k = 10
    and top_k + 1 = 11 both use superset_m = 512, so top-10 indices and scores are bit-for-bit identical.
    """
    if x_db.shape[0] <= top_k:
        gt_k = compute_exact_ground_truth(x_db, queries, top_k=top_k, pred_filter=pred_filter, device=device)
        return gt_k, np.full(queries.shape[0], np.inf, dtype=np.float64)

    gt_k1 = compute_exact_ground_truth(x_db, queries, top_k=top_k + 1, pred_filter=pred_filter, device=device)
    gt_k = GroundTruthMIPS(
        indices=np.ascontiguousarray(gt_k1.indices[:, :top_k]),
        scores=np.ascontiguousarray(gt_k1.scores[:, :top_k]),
        active_counts=np.ascontiguousarray(gt_k1.active_counts),
    )
    gaps = np.where(
        gt_k1.active_counts > top_k,
        np.maximum(0.0, gt_k1.scores[:, top_k - 1] - gt_k1.scores[:, top_k]),
        np.inf,
    )
    return gt_k, gaps


def build_eta_decile_masks(eta_test: np.ndarray) -> list[np.ndarray]:
    """Partition test queries into 10 deciles of eta_q (D1 lowest .. D10 highest).

    Decile 10 uses eta_test >= quantile(eta_test, 0.90), matching exp00/exp01 hard_decile_mean_recall
    bit-for-bit, while D1..D9 partition the lower 9 deciles cleanly.
    """
    eta = np.asarray(eta_test, dtype=np.float64)
    if eta.ndim != 1 or eta.size < 10:
        raise ValueError(f"eta_test must be 1D with length >= 10, got {eta.shape}")

    edges = np.quantile(eta, np.linspace(0.0, 1.0, 11))
    if np.unique(edges).size == 11:
        masks: list[np.ndarray] = []
        for d in range(9):
            if d == 0:
                m = eta < edges[1]
            else:
                m = (eta >= edges[d]) & (eta < edges[d + 1])
            masks.append(m)
        masks.append(eta >= edges[9])
        if all(np.any(m) for m in masks) and int(sum(int(np.sum(m)) for m in masks)) == eta.size:
            return masks

    # Deterministic rank-split fallback only when degenerate ties collapse quantile edges
    order = np.argsort(eta, kind="mergesort")
    splits = np.array_split(order, 10)
    fallback_masks: list[np.ndarray] = []
    for idx_grp in splits:
        m = np.zeros(eta.size, dtype=bool)
        m[idx_grp] = True
        fallback_masks.append(m)
    return fallback_masks


def build_gap_hard_decile_mask(score_gaps_k_k1: np.ndarray) -> tuple[np.ndarray, float]:
    """Identify the 10% hardest test queries WITHOUT eta_q: smallest 10% exact score gap s_(k) - s_(k+1)."""
    gaps = np.asarray(score_gaps_k_k1, dtype=np.float64)
    if gaps.ndim != 1 or gaps.size == 0:
        raise ValueError("score_gaps_k_k1 must be a non-empty 1D array.")
    q10 = float(np.quantile(gaps, 0.10))
    mask = gaps <= q10
    return mask, q10


def summarize_exp01b_query_slices(
    per_query_recalls: np.ndarray,
    eta_decile_masks: Sequence[np.ndarray],
    gap_hard_mask: np.ndarray,
) -> dict[str, float]:
    """Compute recall in each of the 10 eta_q deciles plus the non-eta_q smallest-gap hard decile."""
    recs = np.asarray(per_query_recalls, dtype=np.float64)
    if len(eta_decile_masks) != 10:
        raise ValueError(f"Expected 10 eta decile masks, got {len(eta_decile_masks)}")
    out: dict[str, float] = {}
    for idx, mask in enumerate(eta_decile_masks, start=1):
        out[f"eta_decile_{idx:02d_recall}" if False else f"eta_decile_{idx:02d}_recall"] = round(
            float(np.mean(recs[mask])), 6
        )
    out["gap_hard_decile_recall"] = round(float(np.mean(recs[gap_hard_mask])), 6)
    return out


def compute_gap_vs_eta_diagnostics(
    eta_test: np.ndarray,
    score_gaps: np.ndarray,
    eta_decile_10_mask: np.ndarray,
    gap_hard_mask: np.ndarray,
) -> dict[str, float | int]:
    """Quantify correlation and overlap between eta_q hardness and score-gap hardness."""
    finite = np.isfinite(score_gaps)
    if int(np.sum(finite)) >= 3 and np.unique(eta_test[finite]).size > 1 and np.unique(score_gaps[finite]).size > 1:
        sp = stats.spearmanr(eta_test[finite], score_gaps[finite])
        spearman_r = float(sp.statistic)
    else:
        spearman_r = 0.0
    overlap = int(np.sum(eta_decile_10_mask & gap_hard_mask))
    n_gap = max(1, int(np.sum(gap_hard_mask)))
    return {
        "eta_vs_gap_spearman_r": round(spearman_r, 5),
        "eta_top10_and_gap_bottom10_overlap_count": overlap,
        "eta_top10_and_gap_bottom10_overlap_frac": round(overlap / float(n_gap), 5),
    }


def eta_bin_cal_to_dict(res: EtaBinCalibrationResult) -> dict[str, Any]:
    return asdict(res)
