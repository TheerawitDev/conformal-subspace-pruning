"""Check that the untimed accuracy path returns the same results as the timed path."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from experiments.src.baselines import (
    _device_filter_mask,
    build_int8_artifacts,
    build_subspace_artifacts,
    run_cs_exact_batch,
    run_int8_refine_batch,
    run_subspace_fixed_L_batch,
)
from experiments.src.datasets import PredicateFilter

N_DB, DIM, N_QUERIES, TOP_K = 2048, 64, 16, 10
# N_QUERIES * L_CAND > N_DB / 2, so the full-scan shortcut is taken.
L_CAND = 256


@pytest.mark.parametrize("selectivity", [1.0, 0.15])
@pytest.mark.parametrize("method", ["pca", "random_projection", "int8", "cauchy_schwarz"])
def test_accuracy_path_matches_timed_path(method: str, selectivity: float) -> None:
    rng = np.random.default_rng(7)
    spectrum = np.arange(1, DIM + 1, dtype=np.float32) ** -0.5
    x = torch.from_numpy(rng.standard_normal((N_DB, DIM), dtype=np.float32) * spectrum)
    q = torch.from_numpy(rng.standard_normal((N_QUERIES, DIM), dtype=np.float32) * spectrum)

    mask = None
    pfilter = PredicateFilter.create(N_DB, N_QUERIES, selectivity, seed=7)
    if pfilter is not None:
        mask = _device_filter_mask(
            torch.from_numpy(pfilter.db_keys), torch.from_numpy(pfilter.q_starts), selectivity, 0, N_QUERIES
        )

    if method == "int8":
        art = build_int8_artifacts(x)

        def run(fast: bool):
            return run_int8_refine_batch(x, art, q, mask, l_cand=L_CAND, top_k=TOP_K, fast_accuracy_only=fast)

    elif method == "cauchy_schwarz":
        art = build_subspace_artifacts(x, rank_r=8, seed=7)

        def run(fast: bool):
            return run_cs_exact_batch(x, art, q, mask, top_k=TOP_K, k0_seeds=32, fast_accuracy_only=fast)

    else:
        art = build_subspace_artifacts(x, rank_r=8, seed=7, use_random_projection=method == "random_projection")

        def run(fast: bool):
            return run_subspace_fixed_L_batch(x, art, q, mask, l_cand=L_CAND, top_k=TOP_K, fast_accuracy_only=fast)

    timed_idx, timed_counts = run(False)
    fast_idx, fast_counts = run(True)

    assert N_QUERIES * int(timed_counts.max()) > N_DB // 2 or method != "cauchy_schwarz"
    torch.testing.assert_close(fast_counts, timed_counts, rtol=0, atol=0)
    # Compare sorted sets: the two kernels may order near-equal scores differently.
    assert torch.equal(fast_idx.sort(dim=1).values, timed_idx.sort(dim=1).values)
