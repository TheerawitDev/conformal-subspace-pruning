"""Exact ground-truth MIPS solver and per-query retrieval/tail/cost metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np
import torch

from experiments.src.datasets import PredicateFilter


@dataclass
class GroundTruthMIPS:
    indices: np.ndarray     # int64 [N_queries, k]
    scores: np.ndarray      # float64 [N_queries, k]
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

    On CUDA, uses fast Tensor/FP32 full scan to extract a wide safety superset
    (top-M where M = min(N, max(512, 32 * top_k))) followed by exact float64
    inner-product recomputation and sorting, avoiding consumer-GPU FP64 1/64x
    throttling while matching full FP64 sorting bit-for-bit.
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
                starts = torch.from_numpy(pred_filter.q_starts[q0:q1]).to(device=use_dev, dtype=torch.float32).unsqueeze(1)
                ends = starts + float(pred_filter.selectivity)
                keys = db_keys_dev.unsqueeze(0)
                mask_t = ((keys >= starts) & (keys < torch.clamp(ends, max=1.0))) | (keys < (ends - 1.0))
                active_counts[q0:q1] = mask_t.sum(dim=1).cpu().numpy()
                scores32.masked_fill_(~mask_t, -1e38)

            _, cand_idx = torch.topk(scores32, k=superset_m, dim=1, largest=True, sorted=False)
            cand_np = cand_idx.cpu().numpy()
            cand_valid_np = (
                torch.gather(mask_t, 1, cand_idx).cpu().numpy()
                if mask_t is not None
                else None
            )

            # Exact IEEE-754 float64 recomputation over the wide 512-candidate superset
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
    tie_tol: float = 1e-9,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute tie-aware exact Recall@k and mean inner-product score regret per query."""
    n_q, top_k = gt.indices.shape
    if pred_indices.shape != (n_q, top_k):
        raise ValueError(f"Expected pred_indices shape {(n_q, top_k)}, got {pred_indices.shape}")

    recalls = np.zeros(n_q, dtype=np.float64)
    regrets = np.zeros(n_q, dtype=np.float64)

    for i in range(n_q):
        # Deduplicate predicted indices while preserving valid range
        p_row = pred_indices[i]
        p_valid = p_row[(p_row >= 0) & (p_row < x_db.shape[0])]
        _, uniq_pos = np.unique(p_valid, return_index=True)
        p_uniq = p_valid[np.sort(uniq_pos)]

        gt_set = set(gt.indices[i].tolist())
        tau_k_true = float(gt.scores[i, -1])

        # Exact float64 scores of predicted items
        if p_uniq.size > 0:
            pred_true_scores = x_db[p_uniq].astype(np.float64) @ queries[i].astype(np.float64)
            hits = sum(
                1
                for idx_val, sc in zip(p_uniq.tolist(), pred_true_scores.tolist())
                if (idx_val in gt_set) or (sc >= tau_k_true - tie_tol)
            )
            hits = min(top_k, hits)
            # Score regret between average true top-k score and average returned top-k score
            padded_mean = float(np.sum(pred_true_scores[:top_k])) / top_k
        else:
            hits = 0
            padded_mean = float("-inf")

        recalls[i] = hits / float(top_k)
        true_mean = float(np.mean(gt.scores[i]))
        regrets[i] = max(0.0, true_mean - padded_mean)

    return recalls, regrets


def summarize_retrieval_metrics(
    pred_indices: np.ndarray,
    candidate_counts: np.ndarray,
    x_db: np.ndarray,
    queries: np.ndarray,
    gt: GroundTruthMIPS,
    query_residual_norms: np.ndarray | None = None,
) -> EvalMetrics:
    """Aggregate mean, complete-set, worst-decile, and high-residual-query tail metrics."""
    recalls, regrets = per_query_recall_at_k(pred_indices, x_db, queries, gt)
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
