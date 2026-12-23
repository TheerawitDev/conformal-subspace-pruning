"""Unit tests for /scripts/stats_tests.py (bootstrap CI, paired Wilcoxon, Holm-Bonferroni)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import stats_tests  # noqa: E402


def test_paired_comparison_and_bootstrap_ci() -> None:
    a = [10.2, 10.5, 10.1, 10.4, 10.3, 10.6]
    b = [8.1, 8.3, 8.0, 8.2, 8.1, 8.4]
    res = stats_tests.paired_comparison(a, b, n_boot=2000, seed=42)
    assert res.n_pairs == 6
    assert res.mean_delta > 2.0
    assert res.ci95_low > 1.9
    assert res.wilcoxon_p < 0.05
    assert res.ttest_p < 0.001
    assert res.rank_biserial == 1.0


def test_holm_bonferroni_monotonicity() -> None:
    raw_p = [0.04, 0.001, 0.015, 0.20]
    adj = stats_tests.holm_bonferroni(raw_p)
    assert np.isclose(adj[1], 0.004)
    assert np.isclose(adj[2], 0.045)
    assert np.isclose(adj[0], 0.08)
    assert np.isclose(adj[3], 0.20)
