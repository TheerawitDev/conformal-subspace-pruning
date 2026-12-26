"""Unit tests for /scripts/stats_tests.py (paired-t 95% CI, bootstrap diagnostic, Holm-Bonferroni)."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import stats_tests  # noqa: E402


def test_paired_comparison_uses_exact_student_t_ci() -> None:
    a = [10.2, 10.5, 10.1, 10.4, 10.3]
    b = [8.1, 8.3, 8.0, 8.2, 8.1]
    res = stats_tests.paired_comparison(a, b, n_boot=2000, seed=42)
    deltas = np.asarray(a) - np.asarray(b)
    expected_mean = float(np.mean(deltas))
    expected_sd = float(np.std(deltas, ddof=1))
    expected_se = expected_sd / math.sqrt(5.0)
    expected_t = float(stats.t.ppf(0.975, df=4))

    assert res.n_pairs == 5
    assert res.df == 4
    assert np.isclose(res.t_crit, expected_t)
    assert np.isclose(res.ci95_low, expected_mean - expected_t * expected_se)
    assert np.isclose(res.ci95_high, expected_mean + expected_t * expected_se)
    # For K = 3..5 seeds, paired-t CI must strictly exceed the narrow percentile bootstrap interval
    assert (res.ci95_high - res.ci95_low) > (res.bootstrap_ci95_high - res.bootstrap_ci95_low)
    assert res.ttest_p < 0.001
    assert res.rank_biserial == 1.0


def test_paired_t_ci_three_seeds_df2_width() -> None:
    # With 3 CPU seeds, t_{0.975, 2} = 4.30265 prevents false significance on noisy triples
    a = [100.0, 112.0, 96.0]
    b = [95.0, 101.0, 97.0]
    res = stats_tests.paired_comparison(a, b, n_boot=2000, seed=7)
    assert res.df == 2
    assert np.isclose(res.t_crit, stats.t.ppf(0.975, df=2), rtol=1e-5)
    assert res.ci95_low < 0.0 < res.ci95_high


def test_holm_bonferroni_monotonicity() -> None:
    raw_p = [0.04, 0.001, 0.015, 0.20]
    adj = stats_tests.holm_bonferroni(raw_p)
    assert np.isclose(adj[1], 0.004)
    assert np.isclose(adj[2], 0.045)
    assert np.isclose(adj[0], 0.08)
    assert np.isclose(adj[3], 0.20)
