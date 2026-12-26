"""Conformal Subspace-Residual Pruning (CSRP) — Stage A (Recall & Candidate Counts Only).

Implements:
  1. Conformal Risk Control (Angelopoulos et al., ICLR 2024) selection on a fixed
     monotone grid without tolerance relaxation:
         (n / (n + 1)) * mean_cal_loss + 1 / (n + 1) <= alpha
  2. Empirical mean-risk selection (matching exp00 PCA-TopL calibration):
         mean_cal_loss <= alpha
  3. CSRP retention and exact Stage-2 float32 refinement with explicit FP16 slack,
     lambda-invariant top-k0 seed set (k0 = 32, seeds always kept), and bit-for-bit
     parity with CS-Exact (run_cs_exact_batch) at lambda = 1.0.
  4. Strict calibration/test split isolation (calibration helpers accept Q_cal only)
     and detailed candidate-volume distribution summaries including padded-batch
     maxima (batch sizes 8 and 32).

No latency timing is performed in Stage A.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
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
from experiments.src.metrics import GroundTruthMIPS, per_query_recall_at_k


@dataclass(frozen=True)
class CalibrationSelection:
    selected_param: float | int
    selected_index: int
    qualified: bool
    calibration_status: str
    alpha: float
    target_recall: float
    n_cal: int
    cal_mean_loss: float
    cal_mean_recall: float
    cal_crc_risk: float
    rule: str


@dataclass(frozen=True)
class CandidateDistribution:
    cand_mean: float
    cand_median: float
    cand_p90: float
    cand_p99: float
    cand_max: int
    batch8_max_mean: float
    batch32_max_mean: float
    cand_ratio: float
    batch8_max_ratio: float
    batch32_max_ratio: float


def build_lambda_grid(min_val: float = 0.0, max_val: float = 1.0, num_points: int = 201) -> np.ndarray:
    """Build deterministic uniform lambda grid in [0, 1] including endpoints."""
    if num_points < 2:
        raise ValueError(f"num_points must be >= 2, got {num_points}")
    if not (0.0 <= min_val < max_val <= 1.0):
        raise ValueError(f"Expected 0.0 <= min_val < max_val <= 1.0, got [{min_val}, {max_val}]")
    grid = np.linspace(float(min_val), float(max_val), int(num_points), dtype=np.float64)
    grid[0] = float(min_val)
    grid[-1] = float(max_val)
    return np.round(grid, 10)


def crc_risk_from_losses(mean_loss: float | np.ndarray, n_cal: int, bound_b: float = 1.0) -> float | np.ndarray:
    """Compute finite-sample Conformal Risk Control upper quantity:
    (n / (n + 1)) * R_hat_n(lambda) + B / (n + 1), with B = 1 for Recall@k loss in [0, 1].
    """
    if n_cal <= 0:
        raise ValueError(f"n_cal must be positive, got {n_cal}")
    n = float(n_cal)
    return (n / (n + 1.0)) * mean_loss + (float(bound_b) / (n + 1.0))


def conformal_risk_control_select(
    param_grid: Sequence[float | int],
    cal_losses: np.ndarray,
    alpha: float,
) -> CalibrationSelection:
    """Select the smallest grid parameter satisfying (n/(n+1)) * R_hat_n + 1/(n+1) <= alpha.

    Does NOT relax the inequality if no parameter on param_grid qualifies; instead sets
    qualified=False and calibration_status='not_calibrated_crc_infeasible', returning
    the conservative upper grid endpoint solely for diagnostic logging.
    """
    losses = np.asarray(cal_losses, dtype=np.float64)
    if losses.ndim != 2:
        raise ValueError(f"cal_losses must have shape [G, n_cal], got {losses.shape}")
    n_grid, n_cal = losses.shape
    if n_grid == 0 or n_cal == 0:
        raise ValueError("param_grid and n_cal must be non-empty.")
    if len(param_grid) != n_grid:
        raise ValueError(f"len(param_grid)={len(param_grid)} != cal_losses.shape[0]={n_grid}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if np.any(losses < -1e-12) or np.any(losses > 1.0 + 1e-12):
        raise ValueError("Per-query losses must lie in [0, 1].")

    mean_losses = np.mean(losses, axis=1)
    crc_risks = np.asarray(crc_risk_from_losses(mean_losses, n_cal=n_cal, bound_b=1.0), dtype=np.float64)

    qualifying = np.where(crc_risks <= float(alpha))[0]
    if qualifying.size > 0:
        idx = int(qualifying[0])
        return CalibrationSelection(
            selected_param=param_grid[idx],
            selected_index=idx,
            qualified=True,
            calibration_status="calibrated_crc",
            alpha=float(alpha),
            target_recall=round(1.0 - float(alpha), 6),
            n_cal=int(n_cal),
            cal_mean_loss=float(mean_losses[idx]),
            cal_mean_recall=float(1.0 - mean_losses[idx]),
            cal_crc_risk=float(crc_risks[idx]),
            rule="crc",
        )

    last_idx = n_grid - 1
    return CalibrationSelection(
        selected_param=param_grid[last_idx],
        selected_index=last_idx,
        qualified=False,
        calibration_status="not_calibrated_crc_infeasible",
        alpha=float(alpha),
        target_recall=round(1.0 - float(alpha), 6),
        n_cal=int(n_cal),
        cal_mean_loss=float(mean_losses[last_idx]),
        cal_mean_recall=float(1.0 - mean_losses[last_idx]),
        cal_crc_risk=float(crc_risks[last_idx]),
        rule="crc",
    )


def empirical_risk_select(
    param_grid: Sequence[float | int],
    cal_losses: np.ndarray,
    alpha: float,
) -> CalibrationSelection:
    """Select smallest grid parameter satisfying empirical calibration risk R_hat_n <= alpha (as in exp00)."""
    losses = np.asarray(cal_losses, dtype=np.float64)
    if losses.ndim != 2:
        raise ValueError(f"cal_losses must have shape [G, n_cal], got {losses.shape}")
    n_grid, n_cal = losses.shape
    if len(param_grid) != n_grid or n_grid == 0 or n_cal == 0:
        raise ValueError("Invalid param_grid / cal_losses dimensions.")

    mean_losses = np.mean(losses, axis=1)
    crc_risks = np.asarray(crc_risk_from_losses(mean_losses, n_cal=n_cal, bound_b=1.0), dtype=np.float64)

    # Match exp00 criterion mean_recall >= target_recall <=> 1.0 - mean_loss >= 1.0 - alpha
    target_recall = 1.0 - float(alpha)
    mean_recalls = 1.0 - mean_losses
    qualifying = np.where(mean_recalls >= target_recall)[0]
    if qualifying.size > 0:
        idx = int(qualifying[0])
        return CalibrationSelection(
            selected_param=param_grid[idx],
            selected_index=idx,
            qualified=True,
            calibration_status="calibrated_empirical",
            alpha=float(alpha),
            target_recall=round(target_recall, 6),
            n_cal=int(n_cal),
            cal_mean_loss=float(mean_losses[idx]),
            cal_mean_recall=float(mean_recalls[idx]),
            cal_crc_risk=float(crc_risks[idx]),
            rule="empirical",
        )

    last_idx = n_grid - 1
    return CalibrationSelection(
        selected_param=param_grid[last_idx],
        selected_index=last_idx,
        qualified=False,
        calibration_status="not_calibrated_grid_saturated",
        alpha=float(alpha),
        target_recall=round(target_recall, 6),
        n_cal=int(n_cal),
        cal_mean_loss=float(mean_losses[last_idx]),
        cal_mean_recall=float(mean_recalls[last_idx]),
        cal_crc_risk=float(crc_risks[last_idx]),
        rule="empirical",
    )


def run_csrp_batch(
    x32: torch.Tensor,
    sub_art: SubspaceArtifacts,
    q_batch: torch.Tensor,
    valid_mask: torch.Tensor | None,
    lam: float,
    top_k: int = 10,
    k0_seeds: int = 32,
    c32_cpu_cache: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Conformal Subspace-Residual Pruning (CSRP) batch kernel.

    Keeps candidate i iff:
        s_i + fp16_slack(q, i) + (lam * eta_q) * rho_hi32_i >= tau_k(q) - 1e-6
    or i is in the lambda-invariant top-k0 subspace seed set (k0 = 32).
    At lam = 1.0, every tensor operation matches run_cs_exact_batch bit-for-bit.
    """
    lam_f = float(lam)
    if not (0.0 <= lam_f <= 1.0):
        raise ValueError(f"lam must lie in [0.0, 1.0], got {lam}")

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
    scaled_eta = eta_q if lam_f == 1.0 else (eta_q * lam_f)
    ub = s_sub + (scaled_eta.unsqueeze(1) * sub_art.rho_hi32.unsqueeze(0)) + fp16_slack

    if valid_mask is not None:
        s_sub.masked_fill_(~valid_mask, FP32_NEG_INF)
        ub.masked_fill_(~valid_mask, FP32_NEG_INF)

    # Seed set depends strictly on s_sub (and valid_mask), NEVER on lambda.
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


def run_batch_fn_stream(
    batch_fn,
    queries_dev: torch.Tensor,
    batch_size: int,
    top_k: int,
    db_keys_dev: torch.Tensor | None = None,
    q_starts_dev: torch.Tensor | None = None,
    selectivity: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a batch retrieval callable across a full query tensor (Stage A: no latency timing)."""
    n_q = int(queries_dev.shape[0])
    pred_out = torch.empty((n_q, top_k), device=queries_dev.device, dtype=torch.int64)
    cand_out = torch.empty(n_q, device=queries_dev.device, dtype=torch.int64)

    with torch.inference_mode():
        for q0 in range(0, n_q, batch_size):
            q1 = min(n_q, q0 + batch_size)
            vm = _device_filter_mask(db_keys_dev, q_starts_dev, selectivity, q0, q1)
            p_idx, c_cnt = batch_fn(queries_dev[q0:q1], vm)
            pred_out[q0:q1] = p_idx
            cand_out[q0:q1] = c_cnt

    return pred_out.cpu().numpy(), cand_out.cpu().numpy()


def compute_csrp_calibration_losses(
    x32: torch.Tensor,
    x_db_np: np.ndarray,
    sub_art: SubspaceArtifacts,
    q_cal_np: np.ndarray,
    gt_cal: GroundTruthMIPS,
    lambda_grid: np.ndarray,
    batch_size: int,
    top_k: int = 10,
    k0_seeds: int = 32,
    db_keys_cal_dev: torch.Tensor | None = None,
    q_starts_cal_dev: torch.Tensor | None = None,
    selectivity: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | int]]:
    """Compute per-query calibration losses [G, n_cal] and candidate counts [G, n_cal] on Q_cal ONLY.

    Precomputes lambda-invariant Stage-1 quantities and the lambda=1.0 candidate superset per
    calibration batch, evaluates exact scores once on C(q; 1.0), and evaluates every lambda
    in lambda_grid over C(q; 1.0) in exact float32 arithmetic.
    """
    lams = np.asarray(lambda_grid, dtype=np.float64)
    if lams.ndim != 1 or lams.size == 0:
        raise ValueError("lambda_grid must be a non-empty 1D array.")
    if np.any(np.diff(lams) < 0):
        raise ValueError("lambda_grid must be sorted in ascending order.")
    if lams[0] < 0.0 or lams[-1] > 1.0:
        raise ValueError("lambda_grid values must lie in [0, 1].")

    n_q = int(q_cal_np.shape[0])
    if gt_cal.indices.shape != (n_q, top_k):
        raise ValueError(f"gt_cal.indices shape {gt_cal.indices.shape} != {(n_q, top_k)}")

    n_grid = int(lams.size)
    cal_losses = np.empty((n_grid, n_q), dtype=np.float64)
    cal_cands = np.empty((n_grid, n_q), dtype=np.int64)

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
            q_res = qb - qc16.to(torch.float32) @ sub_art.u_r.T
            eta_q = torch.linalg.norm(q_res, dim=1)
            q_c_norm = torch.linalg.norm(qc16.to(torch.float32), dim=1)

            if dev.type == "cuda":
                s_sub = (qc16 @ sub_art.c16.T).to(torch.float32)
            else:
                assert c32_cpu is not None
                s_sub = qc16.to(torch.float32) @ c32_cpu.T

            fp16_slack = 2.5e-3 * (q_c_norm.unsqueeze(1) * sub_art.c_norm32.unsqueeze(0))
            ub_1 = s_sub + (eta_q.unsqueeze(1) * sub_art.rho_hi32.unsqueeze(0)) + fp16_slack

            s_sub_masked = s_sub.clone()
            if vm is not None:
                s_sub_masked.masked_fill_(~vm, FP32_NEG_INF)
                ub_1.masked_fill_(~vm, FP32_NEG_INF)

            _, seed_idx = torch.topk(s_sub_masked, k=k0_eff, dim=1, largest=True, sorted=False)
            seed_exact = torch.bmm(x32[seed_idx], qb.unsqueeze(2)).squeeze(2)
            if vm is not None:
                seed_valid = torch.gather(vm, 1, seed_idx)
                seed_exact.masked_fill_(~seed_valid, FP32_NEG_INF)

            tau_k = torch.topk(seed_exact, k=top_k, dim=1, largest=True, sorted=True).values[:, -1]
            keep_1 = ub_1 >= (tau_k.unsqueeze(1) - 1e-6)
            keep_1.scatter_(1, seed_idx, True)
            if vm is not None:
                keep_1 &= vm

            # Full seed membership mask [bsz, n_db] so seeds are guaranteed kept for every lambda
            seed_full_mask = torch.zeros((bsz, n_db), device=dev, dtype=torch.bool)
            seed_full_mask.scatter_(1, seed_idx, True)
            if vm is not None:
                seed_full_mask &= vm

            l_sup = int(keep_1.sum(dim=1).max().item())
            l_sup = max(top_k, min(l_sup, n_db))

            ub_keep_1 = torch.where(keep_1, ub_1, torch.full_like(ub_1, FP32_NEG_INF))
            ub_keep_1.scatter_(1, seed_idx, torch.maximum(torch.gather(ub_keep_1, 1, seed_idx), tau_k.unsqueeze(1)))
            _, cand_idx_1 = torch.topk(ub_keep_1, k=l_sup, dim=1, largest=True, sorted=False)

            # Pre-gather Stage-1 components on the lambda=1.0 superset [bsz, l_sup]
            s_sub_1 = torch.gather(s_sub, 1, cand_idx_1)
            slack_1 = torch.gather(fp16_slack, 1, cand_idx_1)
            rho_1 = sub_art.rho_hi32[cand_idx_1]
            valid_1 = torch.gather(keep_1, 1, cand_idx_1)
            is_seed_1 = torch.gather(seed_full_mask, 1, cand_idx_1)

            max_pairs = 8192 if dev.type == "cpu" else MAX_GATHER_PAIRS
            l_tile = max(top_k, min(l_sup, max(64, max_pairs // max(1, bsz))))
            exact_scores_1 = torch.empty((bsz, l_sup), device=dev, dtype=torch.float32)
            q_unsq = qb.unsqueeze(2)
            for c0 in range(0, l_sup, l_tile):
                c1 = min(l_sup, c0 + l_tile)
                exact_scores_1[:, c0:c1] = torch.bmm(x32[cand_idx_1[:, c0:c1]], q_unsq).squeeze(2)
            exact_scores_1.masked_fill_(~valid_1, FP32_NEG_INF)

            # Check GT membership on GPU; inspect exact float64 dot products only for near-boundary candidates
            gt_b = gt_idx_dev[q0:q1]  # [bsz, top_k]
            is_gt_1 = (cand_idx_1.unsqueeze(2) == gt_b.unsqueeze(1)).any(dim=2) & valid_1
            tau_true_f32 = torch.from_numpy(gt_cal.scores[q0:q1, -1].astype(np.float32)).to(device=dev)
            near_tie_mask = valid_1 & (~is_gt_1) & (exact_scores_1 >= (tau_true_f32.unsqueeze(1) - 1e-3))
            if bool(near_tie_mask.any().item()):
                near_coords = torch.nonzero(near_tie_mask, as_tuple=False).cpu().numpy()
                cand_np_1 = cand_idx_1.cpu().numpy()
                is_gt_extra = np.zeros((bsz, l_sup), dtype=bool)
                for b_i, c_pos in near_coords:
                    c_id = int(cand_np_1[b_i, c_pos])
                    s64_val = float(
                        np.dot(x_db_np[c_id].astype(np.float64), q_cal_np[q0 + int(b_i)].astype(np.float64))
                    )
                    if s64_val >= float(gt_cal.scores[q0 + int(b_i), -1]):
                        is_gt_extra[int(b_i), int(c_pos)] = True
                if np.any(is_gt_extra):
                    is_gt_1 = is_gt_1 | torch.from_numpy(is_gt_extra).to(device=dev, dtype=torch.bool)

            thresh_b = tau_k.unsqueeze(1) - 1e-6
            neg_scores = torch.full_like(exact_scores_1, FP32_NEG_INF)
            batch_cands_dev = torch.empty((n_grid, bsz), device=dev, dtype=torch.int64)
            batch_hits_dev = torch.empty((n_grid, bsz), device=dev, dtype=torch.int32)

            for g_idx, lam_val in enumerate(lams.tolist()):
                lam_f = float(lam_val)
                scaled_eta = eta_q if lam_f == 1.0 else (eta_q * lam_f)
                ub_g = s_sub_1 + (scaled_eta.unsqueeze(1) * rho_1) + slack_1
                keep_g = ((ub_g >= thresh_b) | is_seed_1) & valid_1
                batch_cands_dev[g_idx] = keep_g.sum(dim=1)

                scores_g = torch.where(keep_g, exact_scores_1, neg_scores)
                _, top_loc = torch.topk(scores_g, k=top_k, dim=1, largest=True, sorted=True)
                batch_hits_dev[g_idx] = torch.gather(is_gt_1, 1, top_loc).sum(dim=1, dtype=torch.int32)

            cal_cands[:, q0:q1] = batch_cands_dev.cpu().numpy()
            cal_losses[:, q0:q1] = 1.0 - (batch_hits_dev.cpu().numpy().astype(np.float64) / float(top_k))

    loss_diffs = np.diff(cal_losses, axis=0)
    mean_loss_diffs = np.diff(np.mean(cal_losses, axis=1))
    cand_diffs = np.diff(cal_cands, axis=0)
    diagnostics: dict[str, float | int] = {
        "max_per_query_loss_increase": float(np.max(loss_diffs)) if loss_diffs.size > 0 else 0.0,
        "num_per_query_loss_increases": int(np.sum(loss_diffs > 1e-12)),
        "max_mean_loss_increase": float(np.max(mean_loss_diffs)) if mean_loss_diffs.size > 0 else 0.0,
        "min_per_query_cand_diff": int(np.min(cand_diffs)) if cand_diffs.size > 0 else 0,
    }
    return cal_losses, cal_cands, diagnostics


def calibrate_csrp_crc_verified(
    x32: torch.Tensor,
    x_db_np: np.ndarray,
    sub_art: SubspaceArtifacts,
    q_cal_np: np.ndarray,
    gt_cal: GroundTruthMIPS,
    lambda_grid: np.ndarray,
    alphas: Sequence[float],
    batch_size: int,
    top_k: int = 10,
    k0_seeds: int = 32,
    db_keys_cal_dev: torch.Tensor | None = None,
    q_starts_cal_dev: torch.Tensor | None = None,
    selectivity: float = 1.0,
) -> tuple[dict[float, CalibrationSelection], np.ndarray, np.ndarray, dict[str, float | int]]:
    """Calibrate CSRP via Conformal Risk Control on Q_cal and cross-verify direct kernel execution."""
    cal_losses, cal_cands, diag = compute_csrp_calibration_losses(
        x32=x32,
        x_db_np=x_db_np,
        sub_art=sub_art,
        q_cal_np=q_cal_np,
        gt_cal=gt_cal,
        lambda_grid=lambda_grid,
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
    lams_list = [float(v) for v in lambda_grid.tolist()]
    selections: dict[float, CalibrationSelection] = {}

    for alpha in alphas:
        sel = conformal_risk_control_select(lams_list, cal_losses, alpha=float(alpha))
        if sel.qualified:
            # Verify direct run_csrp_batch kernel on Q_cal at selected_index (advance only if tile rounding differs)
            idx = sel.selected_index
            verified = False
            while idx < len(lams_list):
                lam_try = float(lams_list[idx])
                preds_cal, _ = run_batch_fn_stream(
                    batch_fn=lambda qb, vm, lv=lam_try: run_csrp_batch(
                        x32, sub_art, qb, vm, lam=lv, top_k=top_k, k0_seeds=k0_seeds, c32_cpu_cache=c32_cpu
                    ),
                    queries_dev=q_cal_dev,
                    batch_size=batch_size,
                    top_k=top_k,
                    db_keys_dev=db_keys_cal_dev,
                    q_starts_dev=q_starts_cal_dev,
                    selectivity=selectivity,
                )
                recs_cal, _ = per_query_recall_at_k(preds_cal, x_db_np, q_cal_np, gt_cal)
                direct_mean_loss = float(np.mean(1.0 - recs_cal))
                direct_crc = float(crc_risk_from_losses(direct_mean_loss, n_cal=n_cal, bound_b=1.0))
                if direct_crc <= float(alpha):
                    sel = CalibrationSelection(
                        selected_param=lam_try,
                        selected_index=idx,
                        qualified=True,
                        calibration_status="calibrated_crc",
                        alpha=float(alpha),
                        target_recall=round(1.0 - float(alpha), 6),
                        n_cal=n_cal,
                        cal_mean_loss=direct_mean_loss,
                        cal_mean_recall=float(1.0 - direct_mean_loss),
                        cal_crc_risk=direct_crc,
                        rule="crc",
                    )
                    verified = True
                    break
                idx += 1

            if not verified:
                lam_last = float(lams_list[-1])
                preds_cal, _ = run_batch_fn_stream(
                    batch_fn=lambda qb, vm: run_csrp_batch(
                        x32, sub_art, qb, vm, lam=lam_last, top_k=top_k, k0_seeds=k0_seeds, c32_cpu_cache=c32_cpu
                    ),
                    queries_dev=q_cal_dev,
                    batch_size=batch_size,
                    top_k=top_k,
                    db_keys_dev=db_keys_cal_dev,
                    q_starts_dev=q_starts_cal_dev,
                    selectivity=selectivity,
                )
                recs_cal, _ = per_query_recall_at_k(preds_cal, x_db_np, q_cal_np, gt_cal)
                direct_mean_loss = float(np.mean(1.0 - recs_cal))
                direct_crc = float(crc_risk_from_losses(direct_mean_loss, n_cal=n_cal, bound_b=1.0))
                sel = CalibrationSelection(
                    selected_param=lam_last,
                    selected_index=len(lams_list) - 1,
                    qualified=False,
                    calibration_status="not_calibrated_crc_infeasible",
                    alpha=float(alpha),
                    target_recall=round(1.0 - float(alpha), 6),
                    n_cal=n_cal,
                    cal_mean_loss=direct_mean_loss,
                    cal_mean_recall=float(1.0 - direct_mean_loss),
                    cal_crc_risk=direct_crc,
                    rule="crc",
                )
        selections[float(alpha)] = sel

    return selections, cal_losses, cal_cands, diag


def compute_pca_topl_calibration_losses(
    sub_art: SubspaceArtifacts,
    q_cal_np: np.ndarray,
    gt_cal: GroundTruthMIPS,
    l_grid: Sequence[int],
    db_keys_cal_dev: torch.Tensor | None = None,
    q_starts_cal_dev: torch.Tensor | None = None,
    selectivity: float = 1.0,
    query_chunk: int = 128,
) -> tuple[list[int], np.ndarray]:
    """Compute monotone per-query calibration losses [G_L, n_cal] for PCA-TopL on Q_cal ONLY.

    Matches exp00_baseline._calibrate_fixed_L_full_range exactly so empirical_risk_select
    reproduces exp00's tuned_L bit-for-bit, while conformal_risk_control_select applies
    the exact CRC finite-sample correction on the identical monotone calibration loss matrix.
    """
    dev = sub_art.u_r.device
    n_q = int(q_cal_np.shape[0])
    n_db = int(sub_art.c16.shape[0])
    top_k = int(gt_cal.indices.shape[1])

    grid = sorted({min(n_db, max(top_k, int(v))) for v in l_grid} | {n_db})
    l_max = grid[-1]
    cal_losses = np.empty((len(grid), n_q), dtype=np.float64)

    with torch.inference_mode():
        q_cal_dev = torch.from_numpy(q_cal_np).to(device=dev, dtype=torch.float32)
        c32_cpu = sub_art.c16.to(torch.float32) if dev.type == "cpu" else None
        stage1_scores = _subspace_stage1_scores(sub_art, q_cal_dev, valid_mask=None, c32_cpu_cache=c32_cpu)
        grid_t = torch.tensor(grid, device=dev, dtype=torch.int64)
        gt_idx_all = torch.from_numpy(gt_cal.indices).to(device=dev, dtype=torch.int64)

        for q0 in range(0, n_q, query_chunk):
            q1 = min(n_q, q0 + query_chunk)
            scores_chunk = stage1_scores[q0:q1].clone()
            if db_keys_cal_dev is not None and q_starts_cal_dev is not None:
                vm_chunk = _device_filter_mask(db_keys_cal_dev, q_starts_cal_dev, selectivity, q0, q1)
                if vm_chunk is not None:
                    neg = FP16_NEG_INF if scores_chunk.dtype == torch.float16 else FP32_NEG_INF
                    scores_chunk.masked_fill_(~vm_chunk, neg)

            _, sorted_idx = torch.topk(scores_chunk, k=l_max, dim=1, largest=True, sorted=True)
            gt_chunk = gt_idx_all[q0:q1]

            hits_pos = torch.zeros((q1 - q0, l_max), device=dev, dtype=torch.int32)
            for c in range(top_k):
                hits_pos += (sorted_idx == gt_chunk[:, c : c + 1]).to(torch.int32)
            cum_hits = hits_pos.cumsum(dim=1)
            sampled = torch.index_select(cum_hits, 1, grid_t - 1)  # [chunk, G_L]
            rec_chunk = (sampled.to(torch.float64) / float(top_k)).T.cpu().numpy()
            cal_losses[:, q0:q1] = 1.0 - rec_chunk

    return grid, cal_losses


def calibrate_pca_topl_both(
    x32: torch.Tensor,
    x_db_np: np.ndarray,
    sub_art: SubspaceArtifacts,
    q_cal_np: np.ndarray,
    gt_cal: GroundTruthMIPS,
    l_grid: Sequence[int],
    alphas: Sequence[float],
    batch_size: int,
    top_k: int = 10,
    db_keys_cal_dev: torch.Tensor | None = None,
    q_starts_cal_dev: torch.Tensor | None = None,
    selectivity: float = 1.0,
) -> tuple[dict[float, CalibrationSelection], dict[float, CalibrationSelection], list[int], np.ndarray]:
    """Calibrate PCA-TopL in two ways on Q_cal:
      1. Empirical mean risk (as in exp00)
      2. Conformal Risk Control (main baseline)
    """
    del x32, x_db_np, batch_size, top_k  # PCA-TopL calibration uses Stage-1 subspace ranks on Q_cal
    grid, cal_losses = compute_pca_topl_calibration_losses(
        sub_art=sub_art,
        q_cal_np=q_cal_np,
        gt_cal=gt_cal,
        l_grid=l_grid,
        db_keys_cal_dev=db_keys_cal_dev,
        q_starts_cal_dev=q_starts_cal_dev,
        selectivity=selectivity,
    )
    emp_sel: dict[float, CalibrationSelection] = {}
    crc_sel: dict[float, CalibrationSelection] = {}
    for alpha in alphas:
        a_f = float(alpha)
        emp_sel[a_f] = empirical_risk_select(grid, cal_losses, alpha=a_f)
        crc_sel[a_f] = conformal_risk_control_select(grid, cal_losses, alpha=a_f)
    return emp_sel, crc_sel, grid, cal_losses


def mean_padded_batch_max(cand_counts: np.ndarray, batch_size: int) -> float:
    """Compute mean over sequential batches B of max_{q in B} cand_counts[q]."""
    cands = np.asarray(cand_counts, dtype=np.float64)
    if cands.ndim != 1 or cands.size == 0:
        raise ValueError("cand_counts must be a non-empty 1D array.")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    batch_maxima = [float(np.max(cands[i : i + batch_size])) for i in range(0, cands.size, batch_size)]
    return float(np.mean(batch_maxima))


def summarize_candidate_distribution(
    cand_counts: np.ndarray,
    active_counts: np.ndarray,
) -> CandidateDistribution:
    """Compute mean, median, p90, p99, max, and padded-batch max means (B=8 and B=32)."""
    cands = np.asarray(cand_counts, dtype=np.float64)
    active = np.maximum(1.0, np.asarray(active_counts, dtype=np.float64))
    if cands.shape != active.shape or cands.ndim != 1:
        raise ValueError(f"Shape mismatch between cand_counts {cands.shape} and active_counts {active.shape}")

    mean_active = float(np.mean(active))
    b8_max = mean_padded_batch_max(cands, batch_size=8)
    b32_max = mean_padded_batch_max(cands, batch_size=32)

    return CandidateDistribution(
        cand_mean=float(np.mean(cands)),
        cand_median=float(np.median(cands)),
        cand_p90=float(np.quantile(cands, 0.90)),
        cand_p99=float(np.quantile(cands, 0.99)),
        cand_max=int(np.max(cands)),
        batch8_max_mean=b8_max,
        batch32_max_mean=b32_max,
        cand_ratio=float(np.mean(cands / active)),
        batch8_max_ratio=float(b8_max / max(mean_active, 1.0)),
        batch32_max_ratio=float(b32_max / max(mean_active, 1.0)),
    )


def candidate_dist_to_dict(cd: CandidateDistribution) -> dict[str, float | int]:
    out = asdict(cd)
    for k, v in list(out.items()):
        if isinstance(v, float):
            out[k] = round(v, 4) if not k.endswith("_ratio") else round(v, 6)
    return out
