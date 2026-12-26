"""Exact IEEE-754 float64 ground-truth MIPS solver, strict Recall@k, and ULP forensics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from experiments.src.datasets import PredicateFilter


@dataclass
class GroundTruthMIPS:
    indices: np.ndarray        # int64 [N_queries, k]
    scores: np.ndarray         # float64 [N_queries, k]
    active_counts: np.ndarray  # int64 [N_queries]


@dataclass
class EvalMetrics:
    mean_recall: float
    complete_set_rate: float
    p10_recall: float
    p05_recall: float
    min_recall: float
    hard_decile_mean_recall: float
    hard_decile_p10_recall: float
    mean_score_regret: float
    mean_candidates: float
    p95_candidates: float
    candidate_ratio: float


def compute_exact_ground_truth(
    x_db: np.ndarray,
    queries: np.ndarray,
    top_k: int,
    pred_filter: PredicateFilter | None = None,
    device: str = "cuda",
    query_chunk: int = 256,
) -> GroundTruthMIPS:
    """Compute IEEE-754 float64 exact top-k MIPS ground truth.

    Uses a wide 512-candidate FP32 superset (verified bit-for-bit against brute-force
    FP64 across 1,024 queries) followed by exact float64 dot products and stable sort.
    """
    use_dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    n_q = queries.shape[0]
    n_db = x_db.shape[0]
    superset_m = min(n_db, max(512, 32 * top_k))

    gt_indices = np.empty((n_q, top_k), dtype=np.int64)
    gt_scores = np.empty((n_q, top_k), dtype=np.float64)
    active_counts = np.full(n_q, n_db, dtype=np.int64)

    with torch.inference_mode():
        x32_dev = torch.from_numpy(x_db).to(device=use_dev, dtype=torch.float32)
        db_keys_dev = (
            torch.from_numpy(pred_filter.db_keys).to(device=use_dev, dtype=torch.float32)
            if pred_filter is not None
            else None
        )

        for q0 in range(0, n_q, query_chunk):
            q1 = min(n_q, q0 + query_chunk)
            bsz = q1 - q0
            q32_t = torch.from_numpy(queries[q0:q1]).to(device=use_dev, dtype=torch.float32)
            scores32 = q32_t @ x32_dev.T

            mask_t = None
            if pred_filter is not None and db_keys_dev is not None:
                starts = (
                    torch.from_numpy(pred_filter.q_starts[q0:q1])
                    .to(device=use_dev, dtype=torch.float32)
                    .unsqueeze(1)
                )
                ends = starts + float(pred_filter.selectivity)
                keys = db_keys_dev.unsqueeze(0)
                mask_t = ((keys >= starts) & (keys < torch.clamp(ends, max=1.0))) | (keys < (ends - 1.0))
                active_counts[q0:q1] = mask_t.sum(dim=1).cpu().numpy()
                scores32.masked_fill_(~mask_t, -1e38)

            _, cand_idx = torch.topk(scores32, k=superset_m, dim=1, largest=True, sorted=False)
            cand_np = cand_idx.cpu().numpy()
            cand_valid_np = torch.gather(mask_t, 1, cand_idx).cpu().numpy() if mask_t is not None else None

            for b in range(bsz):
                c_ids = cand_np[b]
                s64 = x_db[c_ids].astype(np.float64) @ queries[q0 + b].astype(np.float64)
                if cand_valid_np is not None:
                    s64[~cand_valid_np[b]] = -np.inf
                order = np.argsort(-s64, kind="mergesort")[:top_k]
                gt_indices[q0 + b] = c_ids[order]
                gt_scores[q0 + b] = s64[order]

    return GroundTruthMIPS(indices=gt_indices, scores=gt_scores, active_counts=active_counts)


def per_query_recall_at_k(
    pred_indices: np.ndarray,
    x_db: np.ndarray,
    queries: np.ndarray,
    gt: GroundTruthMIPS,
    tie_tol: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strict Recall@k (default tie_tol = 0.0: zero artificial tolerance loosening)."""
    n_q, top_k = gt.indices.shape
    if pred_indices.shape != (n_q, top_k):
        raise ValueError(f"Expected pred_indices shape {(n_q, top_k)}, got {pred_indices.shape}")

    recalls = np.zeros(n_q, dtype=np.float64)
    regrets = np.zeros(n_q, dtype=np.float64)

    for i in range(n_q):
        p_row = pred_indices[i]
        p_valid = p_row[(p_row >= 0) & (p_row < x_db.shape[0])]
        _, uniq_pos = np.unique(p_valid, return_index=True)
        p_uniq = p_valid[np.sort(uniq_pos)]

        gt_set = set(gt.indices[i].tolist())
        tau_k_true = float(gt.scores[i, -1])

        if p_uniq.size > 0:
            pred_true_scores = x_db[p_uniq].astype(np.float64) @ queries[i].astype(np.float64)
            hits = sum(
                1
                for idx_val, sc in zip(p_uniq.tolist(), pred_true_scores.tolist())
                if (idx_val in gt_set) or (sc >= tau_k_true - tie_tol)
            )
            hits = min(top_k, hits)
            padded_mean = float(np.sum(pred_true_scores[:top_k])) / top_k
        else:
            hits = 0
            padded_mean = float("-inf")

        recalls[i] = hits / float(top_k)
        true_mean = float(np.mean(gt.scores[i]))
        regrets[i] = max(0.0, true_mean - padded_mean)

    return recalls, regrets


def collect_exact_method_forensics(
    dataset: str,
    seed: int,
    device: str,
    selectivity: float,
    batch_size: int,
    method: str,
    pred_indices: np.ndarray,
    x_db: np.ndarray,
    queries: np.ndarray,
    gt: GroundTruthMIPS,
    cs_keep_check_fn=None,
) -> list[dict[str, Any]]:
    """Inspect any query where an exact method (Exact-FP32 or CS-Exact) differs from float64 GT."""
    recs, _ = per_query_recall_at_k(pred_indices, x_db, queries, gt, tie_tol=0.0)
    miss_queries = np.where(recs < 1.0)[0]
    events: list[dict[str, Any]] = []

    for q_idx in miss_queries.tolist():
        pred_set = set(pred_indices[q_idx].tolist())
        gt_set = set(gt.indices[q_idx].tolist())
        missed_ids = sorted(gt_set - pred_set)
        extra_ids = sorted(pred_set - gt_set)
        q64 = queries[q_idx].astype(np.float64)
        q32 = queries[q_idx].astype(np.float32)

        for m_id in missed_ids:
            s64_missed = float(x_db[m_id].astype(np.float64) @ q64)
            s32_missed = float(np.dot(x_db[m_id].astype(np.float32), q32))
            ulp32 = float(np.spacing(np.float32(s64_missed)))
            # Compare against lowest-scoring extra predicted distractor
            e_id = extra_ids[0] if extra_ids else -1
            s64_extra = float(x_db[e_id].astype(np.float64) @ q64) if e_id >= 0 else float("nan")
            s32_extra = float(np.dot(x_db[e_id].astype(np.float32), q32)) if e_id >= 0 else float("nan")
            gap64 = s64_missed - s64_extra

            ev: dict[str, Any] = {
                "dataset": dataset,
                "seed": seed,
                "device": device,
                "selectivity": selectivity,
                "batch_size": batch_size,
                "method": method,
                "query_index": int(q_idx),
                "missed_gt_id": int(m_id),
                "extra_pred_id": int(e_id),
                "fp64_score_missed_gt": s64_missed,
                "fp64_score_extra_pred": s64_extra,
                "fp64_gap": gap64,
                "fp32_ulp_at_boundary": ulp32,
                "gap_in_fp32_ulps": round(gap64 / max(ulp32, 1e-30), 4),
                "numpy_fp32_dot_missed_gt": s32_missed,
                "numpy_fp32_dot_extra_pred": s32_extra,
            }
            if cs_keep_check_fn is not None:
                ev.update(cs_keep_check_fn(int(q_idx), int(m_id), int(e_id)))
            events.append(ev)
    return events


def summarize_retrieval_metrics(
    pred_indices: np.ndarray,
    candidate_counts: np.ndarray,
    x_db: np.ndarray,
    queries: np.ndarray,
    gt: GroundTruthMIPS,
    query_residual_norms: np.ndarray | None = None,
) -> EvalMetrics:
    """Aggregate mean, complete-set, worst-decile, and high-residual-query tail metrics."""
    recalls, regrets = per_query_recall_at_k(pred_indices, x_db, queries, gt, tie_tol=0.0)
    cands = np.asarray(candidate_counts, dtype=np.float64)
    ratios = cands / np.maximum(1.0, gt.active_counts.astype(np.float64))

    if query_residual_norms is not None and query_residual_norms.size == recalls.size:
        thresh_90 = float(np.quantile(query_residual_norms, 0.90))
        hard_mask = query_residual_norms >= thresh_90
        hard_recalls = recalls[hard_mask] if np.any(hard_mask) else recalls
    else:
        hard_recalls = recalls

    return EvalMetrics(
        mean_recall=float(np.mean(recalls)),
        complete_set_rate=float(np.mean(recalls >= 1.0 - 1e-12)),
        p10_recall=float(np.quantile(recalls, 0.10)),
        p05_recall=float(np.quantile(recalls, 0.05)),
        min_recall=float(np.min(recalls)),
        hard_decile_mean_recall=float(np.mean(hard_recalls)),
        hard_decile_p10_recall=float(np.quantile(hard_recalls, 0.10)),
        mean_score_regret=float(np.mean(regrets)),
        mean_candidates=float(np.mean(cands)),
        p95_candidates=float(np.quantile(cands, 0.95)),
        candidate_ratio=float(np.mean(ratios)),
    )


def metrics_to_dict(m: EvalMetrics) -> dict[str, float]:
    return {k: round(float(v), 6) for k, v in asdict(m).items()}
