#!/usr/bin/env python3
"""Deterministic statistical testing utilities for GEMINI.md Section 3.4 & 4.

Provides:
  - Paired Student's t 95% confidence intervals (authoritative for small K = 3..5 seeds)
  - Secondary diagnostic percentile bootstrap intervals
  - Paired Wilcoxon signed-rank test & paired Student's t-test
  - Effect sizes (paired Cohen's d_z and rank-biserial correlation)
  - Holm-Bonferroni step-down p-value adjustment for multiple comparisons
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Sequence

import numpy as np
from scipy import stats


@dataclass
class PairedComparisonResult:
    n_pairs: int
    df: int
    mean_a: float
    mean_b: float
    mean_delta: float
    sd_delta: float
    se_delta: float
    t_crit: float
    ci95_low: float
    ci95_high: float
    bootstrap_ci95_low: float
    bootstrap_ci95_high: float
    wilcoxon_p: float
    ttest_p: float
    cohens_dz: float
    rank_biserial: float


def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 20261223,
    stat_fn=np.mean,
) -> tuple[float, float]:
    """Compute deterministic percentile bootstrap (1 - alpha) CI (secondary diagnostic only)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("bootstrap_ci requires non-empty input.")
    if arr.size == 1:
        val = float(arr[0])
        return val, val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_stats = stat_fn(arr[idx], axis=1)
    low = float(np.quantile(boot_stats, alpha / 2.0))
    high = float(np.quantile(boot_stats, 1.0 - alpha / 2.0))
    return low, high


def paired_t_ci(
    deltas: Sequence[float],
    alpha: float = 0.05,
) -> tuple[float, float, float, float, int]:
    """Compute two-sided (1 - alpha) paired Student's t CI: (low, high, se, t_crit, df)."""
    arr = np.asarray(deltas, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError("paired_t_ci requires 1D array of length >= 2.")
    n = int(arr.size)
    df = n - 1
    mean_d = float(np.mean(arr))
    sd_d = float(np.std(arr, ddof=1))
    se_d = sd_d / math.sqrt(float(n))
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df))
    half_width = t_crit * se_d
    return mean_d - half_width, mean_d + half_width, se_d, t_crit, df


def paired_comparison(
    a: Sequence[float],
    b: Sequence[float],
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 20261223,
) -> PairedComparisonResult:
    """Compare paired measurements (a - b) across matched seeds using paired-t 95% CIs."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape or arr_a.ndim != 1 or arr_a.size < 2:
        raise ValueError("paired_comparison requires 1D arrays of equal length >= 2.")

    deltas = arr_a - arr_b
    mean_delta = float(np.mean(deltas))
    sd_delta = float(np.std(deltas, ddof=1))
    ci_low, ci_high, se_delta, t_crit, df = paired_t_ci(deltas, alpha=alpha)
    boot_low, boot_high = bootstrap_ci(deltas, n_boot=n_boot, alpha=alpha, seed=seed)

    if np.allclose(deltas, 0.0):
        wilcoxon_p = 1.0
        ttest_p = 1.0
        cohens_dz = 0.0
        rank_biserial = 0.0
    else:
        ttest_res = stats.ttest_rel(arr_a, arr_b)
        ttest_p = float(ttest_res.pvalue) if not math.isnan(ttest_res.pvalue) else 1.0
        cohens_dz = float(mean_delta / sd_delta) if sd_delta > 0 else float("inf")

        nonzero = deltas[np.abs(deltas) > 0]
        if nonzero.size >= 5:
            w_res = stats.wilcoxon(nonzero, alternative="two-sided", method="auto")
            wilcoxon_p = float(w_res.pvalue)
        else:
            w_res = stats.wilcoxon(nonzero, alternative="two-sided", zero_method="wilcox")
            wilcoxon_p = float(w_res.pvalue)

        ranks = stats.rankdata(np.abs(nonzero))
        total_rank = float(np.sum(ranks))
        pos_rank = float(np.sum(ranks[nonzero > 0]))
        neg_rank = float(np.sum(ranks[nonzero < 0]))
        rank_biserial = (pos_rank - neg_rank) / total_rank if total_rank > 0 else 0.0

    return PairedComparisonResult(
        n_pairs=int(arr_a.size),
        df=df,
        mean_a=float(np.mean(arr_a)),
        mean_b=float(np.mean(arr_b)),
        mean_delta=mean_delta,
        sd_delta=sd_delta,
        se_delta=se_delta,
        t_crit=t_crit,
        ci95_low=ci_low,
        ci95_high=ci_high,
        bootstrap_ci95_low=boot_low,
        bootstrap_ci95_high=boot_high,
        wilcoxon_p=wilcoxon_p,
        ttest_p=ttest_p,
        cohens_dz=cohens_dz,
        rank_biserial=rank_biserial,
    )


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Adjust p-values using Holm-Bonferroni step-down family-wise error control."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        adj = min(1.0, p_val * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def to_dict(result: PairedComparisonResult) -> dict:
    return asdict(result)
