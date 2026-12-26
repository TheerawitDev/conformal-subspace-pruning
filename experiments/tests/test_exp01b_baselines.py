"""Unit tests for exp01b: stronger CRC baselines and non-eta_q hardness metrics.

Covers:
  1. PCA-TopL-CRC-AnyL exact integer L selection in {top_k..n_db} verified by running search.
  2. PCA-TopL-EtaBin X_db-only bin edges, per-bin CRC calibration, sequential query order,
     and honest reporting of uncalibratable bins without rule relaxation.
  3. Constant-margin bit-for-bit parity with CSRP(lambda=0) at m=0, monotone loss &
     candidate counts in m, 32-seed retention floor, and strict filter compliance.
  4. Strict Q_test isolation across all 4 methods (corrupting Q_test cannot alter any
     calibrated parameter or bin edge).
  5. Exact 10th-minus-11th float64 score-gap calculation, smallest-gap 10% hard-query slice
     (defined without eta_q), 10-decile eta_q partitioning, and paired-t / worse-metric
     table compilation.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.exp01b_baselines import _sha256_arrays, evaluate_exp01b_split_selectivity  # noqa: E402
from experiments.src.baselines import (  # noqa: E402
    build_subspace_artifacts,
    compute_query_residual_norms,
    run_subspace_fixed_L_batch,
)
from experiments.src.csrp import (  # noqa: E402
    build_lambda_grid,
    crc_risk_from_losses,
    run_batch_fn_stream,
    run_csrp_batch,
)
from experiments.src.datasets import DatasetSplit, PredicateFilter  # noqa: E402
from experiments.src.exp01b_methods import (  # noqa: E402
    build_constant_margin_grid,
    build_db_eta_bin_edges,
    build_eta_decile_masks,
    build_gap_hard_decile_mask,
    calibrate_pca_topl_any_integer_crc,
    calibrate_pca_topl_etabin_crc,
    compute_constant_margin_calibration_losses,
    compute_db_residual_norms_batched,
    compute_gt_top_k_with_boundary_gaps,
    compute_stage1_gt_positions,
    run_constant_margin_batch,
    run_pca_topl_etabin_stream,
)
from experiments.src.metrics import (  # noqa: E402
    compute_exact_ground_truth,
    per_query_recall_at_k,
    summarize_retrieval_metrics,
)
from scripts.build_exp01b_tables import build_exp01b_tables_for_stem  # noqa: E402


def _make_split(
    seed: int = 42,
    n_db: int = 1600,
    n_cal: int = 160,
    n_test: int = 100,
    dim: int = 96,
) -> DatasetSplit:
    rng = np.random.default_rng(seed + 8100)
    m_tot = n_db + n_cal + n_test
    # Moderate spectral decay so PCA rank-16 leaves nontrivial residual energy
    spectrum = (np.arange(1, dim + 1, dtype=np.float32)) ** (-0.45)
    z = rng.standard_normal((m_tot, dim), dtype=np.float32) * spectrum[None, :]
    z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-7)
    radii = np.exp(rng.normal(0.0, 0.25, size=(m_tot, 1))).astype(np.float32)
    pool = np.ascontiguousarray(z * radii, dtype=np.float32)

    perm = rng.permutation(m_tot)
    idx_db = np.sort(perm[:n_db])
    idx_cal = perm[n_db : n_db + n_cal]
    idx_test = perm[n_db + n_cal : m_tot]
    return DatasetSplit(
        name="unit_exp01b_synth",
        seed=seed,
        x_db=np.ascontiguousarray(pool[idx_db], dtype=np.float32),
        q_cal=np.ascontiguousarray(pool[idx_cal], dtype=np.float32),
        q_test=np.ascontiguousarray(pool[idx_test], dtype=np.float32),
        idx_db=idx_db,
        idx_cal=idx_cal,
        idx_test=idx_test,
        metadata={"cached_pool_sha256": "unit_in_memory"},
    )


def _devices() -> list[str]:
    return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


@pytest.mark.parametrize("device_str", _devices())
def test_pca_topl_any_integer_crc_exact_minimality_and_search_verification(device_str: str) -> None:
    """Selected integer L must satisfy CRC under actual search, and L - 1 (when L > top_k) must fail Stage-1 CRC."""
    split = _make_split(seed=11, n_db=1200, n_cal=150, n_test=64, dim=96)
    dev = torch.device(device_str)
    x32 = torch.from_numpy(split.x_db).to(device=dev, dtype=torch.float32)
    sub_art = build_subspace_artifacts(x32, rank_r=12, seed=11, max_fit_samples=1200)
    gt_cal = compute_exact_ground_truth(split.x_db, split.q_cal, top_k=10, device=device_str)
    pos_cal = compute_stage1_gt_positions(sub_art, split.q_cal, gt_cal)

    sel = calibrate_pca_topl_any_integer_crc(
        x32=x32,
        x_db_np=split.x_db,
        sub_art=sub_art,
        q_cal_sub_np=split.q_cal,
        gt_cal_sub=gt_cal,
        pos_cal_sub=pos_cal,
        alpha=0.05,
        batch_size=16,
        top_k=10,
    )
    assert sel.qualified is True
    assert 10 < sel.selected_L < 1200
    assert sel.cal_crc_risk <= 0.05

    # Verify by independent direct search execution on Q_cal
    q_cal_dev = torch.from_numpy(split.q_cal).to(device=dev, dtype=torch.float32)
    c32_cpu = sub_art.c16.to(torch.float32) if dev.type == "cpu" else None
    preds_at_l, _ = run_batch_fn_stream(
        batch_fn=lambda qb, vm: run_subspace_fixed_L_batch(
            x32, sub_art, qb, vm, l_cand=sel.selected_L, top_k=10, c32_cpu_cache=c32_cpu
        ),
        queries_dev=q_cal_dev,
        batch_size=16,
        top_k=10,
    )
    recs_at_l, _ = per_query_recall_at_k(preds_at_l, split.x_db, split.q_cal, gt_cal)
    crc_at_l = float(crc_risk_from_losses(float(np.mean(1.0 - recs_at_l)), n_cal=150))
    assert crc_at_l <= 0.05
    assert crc_at_l == pytest.approx(sel.cal_crc_risk, abs=1e-12)

    # Verify stage1_mono_L - 1 strictly fails monotone stage-1 CRC
    prev_l = sel.stage1_mono_L - 1
    hits_prev = int(np.sum(pos_cal <= prev_l))
    loss_prev = 1.0 - (hits_prev / float(150 * 10))
    assert float(crc_risk_from_losses(loss_prev, n_cal=150)) > 0.05


def test_etabin_db_only_edges_and_uncalibratable_bins_reported_honestly() -> None:
    """X_db-fixed bin edges must ignore queries, and small-n bins must report unqualified without relaxing CRC."""
    # n_cal = 120 split across 5 bins => ~24 queries per bin.
    # At alpha = 0.05: 1 / (24 + 1) = 0.04 <= 0.05 => calibratable!
    # At alpha = 0.01: 1 / (24 + 1) = 0.04 >  0.01 => EVERY bin with n_b < 99 MUST fail CRC!
    split = _make_split(seed=22, n_db=1000, n_cal=120, n_test=80, dim=80)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x32 = torch.from_numpy(split.x_db).to(device=dev, dtype=torch.float32)
    sub_art = build_subspace_artifacts(x32, rank_r=12, seed=22, max_fit_samples=1000)

    eta_db = compute_db_residual_norms_batched(x32, sub_art.u_r)
    edges_1, db_min, db_max = build_db_eta_bin_edges(eta_db, quantiles=(0.2, 0.4, 0.6, 0.8))
    # Edges come strictly from X_db
    assert edges_1.shape == (4,)
    assert np.all(np.diff(edges_1) > 0)

    eta_cal = compute_query_residual_norms(split.q_cal, sub_art.u_r)
    eta_test = compute_query_residual_norms(split.q_test, sub_art.u_r)
    gt_cal = compute_exact_ground_truth(split.x_db, split.q_cal, top_k=10, device=str(dev.type))
    pos_cal = compute_stage1_gt_positions(sub_art, split.q_cal, gt_cal)

    res_05 = calibrate_pca_topl_etabin_crc(
        x32=x32,
        x_db_np=split.x_db,
        sub_art=sub_art,
        q_cal_np=split.q_cal,
        gt_cal=gt_cal,
        pos_cal=pos_cal,
        eta_cal=eta_cal,
        interior_edges=edges_1,
        db_min_eta=db_min,
        db_max_eta=db_max,
        alpha=0.05,
        batch_size=16,
        top_k=10,
    )
    assert sum(res_05.bin_cal_sizes) == 120
    assert res_05.all_bins_qualified is True
    assert res_05.n_unqualified_bins == 0
    assert all(r <= 0.05 for r in res_05.bin_cal_crc_risk)

    res_01 = calibrate_pca_topl_etabin_crc(
        x32=x32,
        x_db_np=split.x_db,
        sub_art=sub_art,
        q_cal_np=split.q_cal,
        gt_cal=gt_cal,
        pos_cal=pos_cal,
        eta_cal=eta_cal,
        interior_edges=edges_1,
        db_min_eta=db_min,
        db_max_eta=db_max,
        alpha=0.01,
        batch_size=16,
        top_k=10,
    )
    # With n_cal = 120 across 5 quintile bins, each bin has < 99 queries, so CRC at alpha=0.01 is impossible!
    assert all(sz < 99 for sz in res_01.bin_cal_sizes)
    assert res_01.all_bins_qualified is False
    assert res_01.n_unqualified_bins == 5
    assert res_01.unqualified_bins == [0, 1, 2, 3, 4]

    # Verify test execution preserves sequential query order and exact per-query budget assignment
    preds_eb, cands_eb, bin_test_sizes = run_pca_topl_etabin_stream(
        x32=x32,
        sub_art=sub_art,
        queries_np=split.q_test,
        eta_queries=eta_test,
        interior_edges=edges_1,
        bin_L=res_05.bin_tuned_L,
        batch_size=16,
        top_k=10,
    )
    assert sum(bin_test_sizes) == 80
    q_bins_test = np.searchsorted(edges_1, eta_test, side="right")
    expected_cands = np.asarray([res_05.bin_tuned_L[int(b)] for b in q_bins_test], dtype=np.int64)
    assert np.array_equal(cands_eb, expected_cands)
    assert preds_eb.shape == (80, 10)


@pytest.mark.parametrize("device_str", _devices())
def test_constant_margin_m0_parity_monotonicity_and_filters(device_str: str) -> None:
    """Constant-margin must match CSRP(lam=0) at m=0, stay monotone in m, keep 32 seeds, and obey filters."""
    split = _make_split(seed=33, n_db=1500, n_cal=64, n_test=64, dim=96)
    dev = torch.device(device_str)
    x32 = torch.from_numpy(split.x_db).to(device=dev, dtype=torch.float32)
    sub_art = build_subspace_artifacts(x32, rank_r=16, seed=33, max_fit_samples=1500)
    q_dev = torch.from_numpy(split.q_test).to(device=dev, dtype=torch.float32)
    c32_cpu = sub_art.c16.to(torch.float32) if dev.type == "cpu" else None

    for sel in [1.0, 0.10]:
        pf = PredicateFilter.create(split.x_db.shape[0], split.q_test.shape[0], sel, seed=533)
        db_keys = torch.from_numpy(pf.db_keys).to(dev) if pf is not None else None
        q_starts = torch.from_numpy(pf.q_starts).to(dev) if pf is not None else None

        p_cm0, c_cm0 = run_batch_fn_stream(
            batch_fn=lambda qb, vm: run_constant_margin_batch(
                x32, sub_art, qb, vm, margin=0.0, top_k=10, k0_seeds=32, c32_cpu_cache=c32_cpu
            ),
            queries_dev=q_dev,
            batch_size=8,
            top_k=10,
            db_keys_dev=db_keys,
            q_starts_dev=q_starts,
            selectivity=sel,
        )
        p_csrp0, c_csrp0 = run_batch_fn_stream(
            batch_fn=lambda qb, vm: run_csrp_batch(
                x32, sub_art, qb, vm, lam=0.0, top_k=10, k0_seeds=32, c32_cpu_cache=c32_cpu
            ),
            queries_dev=q_dev,
            batch_size=8,
            top_k=10,
            db_keys_dev=db_keys,
            q_starts_dev=q_starts,
            selectivity=sel,
        )
        assert np.array_equal(c_cm0, c_csrp0)
        assert np.array_equal(p_cm0, p_csrp0)

        gt = compute_exact_ground_truth(split.x_db, split.q_test, top_k=10, pred_filter=pf, device=device_str)
        m_grid = np.array([0.0, 0.05, 0.15, 0.40, 1.50, 4.00], dtype=np.float64)
        cal_losses, diag = compute_constant_margin_calibration_losses(
            x32=x32,
            sub_art=sub_art,
            q_cal_np=split.q_test,
            gt_cal=gt,
            margin_grid=m_grid,
            batch_size=8,
            top_k=10,
            k0_seeds=32,
            db_keys_cal_dev=db_keys,
            q_starts_cal_dev=q_starts,
            selectivity=sel,
        )
        assert diag["num_per_query_loss_increases"] == 0
        assert np.all(np.diff(cal_losses, axis=0) <= 1e-12)
        assert np.allclose(cal_losses[-1], 0.0)

        # Direct kernel monotonicity & filter check
        direct_cands = []
        direct_losses = []
        mask_np = pf.batch_mask_numpy(0, split.q_test.shape[0]) if pf is not None else None
        for mv in m_grid.tolist():
            p_m, c_m = run_batch_fn_stream(
                batch_fn=lambda qb, vm, m_val=mv: run_constant_margin_batch(
                    x32, sub_art, qb, vm, margin=m_val, top_k=10, k0_seeds=32, c32_cpu_cache=c32_cpu
                ),
                queries_dev=q_dev,
                batch_size=8,
                top_k=10,
                db_keys_dev=db_keys,
                q_starts_dev=q_starts,
                selectivity=sel,
            )
            recs_m, _ = per_query_recall_at_k(p_m, split.x_db, split.q_test, gt)
            direct_cands.append(c_m)
            direct_losses.append(1.0 - recs_m)
            if mask_np is not None:
                active = mask_np.sum(axis=1)
                assert np.all(c_m <= active)
                assert np.all(c_m >= np.minimum(32, active))
                for qi in range(split.q_test.shape[0]):
                    assert np.all(mask_np[qi, p_m[qi, : min(10, int(active[qi]))]])

        assert np.all(np.diff(np.vstack(direct_cands), axis=0) >= 0)
        assert np.all(np.diff(np.vstack(direct_losses), axis=0) <= 1e-12)


def test_gap_hard_deciles_test_isolation_and_table_compiler(tmp_path: Path) -> None:
    """Verify exact 10th-11th score gaps, decile partitions, Q_test isolation across all 4 methods, and tables."""
    split_a = _make_split(seed=44, n_db=1024, n_cal=240, n_test=100, dim=64)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Verify compute_gt_top_k_with_boundary_gaps against brute-force float64 numpy matrix product
    gt_k, gaps = compute_gt_top_k_with_boundary_gaps(
        split_a.x_db, split_a.q_test, top_k=10, pred_filter=None, device=str(dev.type)
    )
    brute_s64 = split_a.q_test.astype(np.float64) @ split_a.x_db.astype(np.float64).T
    brute_sorted = -np.sort(-brute_s64, axis=1)
    expected_gaps = brute_sorted[:, 9] - brute_sorted[:, 10]
    assert np.allclose(gt_k.scores, brute_sorted[:, :10], atol=1e-12)
    assert np.allclose(gaps, expected_gaps, atol=1e-12)

    gap_mask, _ = build_gap_hard_decile_mask(gaps)
    assert int(np.sum(gap_mask)) == 10  # 10% of 100 test queries

    x32 = torch.from_numpy(split_a.x_db).to(device=dev, dtype=torch.float32)
    pca_art = build_subspace_artifacts(x32, rank_r=16, seed=44, max_fit_samples=1024)
    eta_test_a = compute_query_residual_norms(split_a.q_test, pca_art.u_r)
    dec_masks = build_eta_decile_masks(eta_test_a)
    assert len(dec_masks) == 10
    assert sum(int(np.sum(m)) for m in dec_masks) == 100
    # Pairwise disjointness
    stacked = np.vstack(dec_masks)
    assert np.all(stacked.sum(axis=0) == 1)

    # Verify Decile 10 matches summarize_retrieval_metrics.hard_decile_mean_recall identically
    dummy_preds = gt_k.indices.copy()
    dummy_preds[::3, -1] = (dummy_preds[::3, -1] + 1) % 1024
    ret_m = summarize_retrieval_metrics(
        dummy_preds, np.full(100, 32), split_a.x_db, split_a.q_test, gt_k, query_residual_norms=eta_test_a
    )
    per_q_r, _ = per_query_recall_at_k(dummy_preds, split_a.x_db, split_a.q_test, gt_k)
    assert float(np.mean(per_q_r[dec_masks[-1]])) == pytest.approx(ret_m.hard_decile_mean_recall, abs=1e-12)

    # 2. Verify poisoning Q_test leaves ALL 4 methods' calibrated parameters unchanged
    rng_p = np.random.default_rng(777)
    poison_q_test = rng_p.uniform(-25.0, 25.0, size=split_a.q_test.shape).astype(np.float32)
    split_b = DatasetSplit(
        name=split_a.name,
        seed=split_a.seed,
        x_db=split_a.x_db.copy(),
        q_cal=split_a.q_cal.copy(),
        q_test=poison_q_test,
        idx_db=split_a.idx_db.copy(),
        idx_cal=split_a.idx_cal.copy(),
        idx_test=split_a.idx_test.copy(),
        metadata=dict(split_a.metadata),
    )

    cfg = {
        "top_k": 10,
        "subspace_rank": 16,
        "seed_candidates_k0": 32,
        "alphas": [0.05],
        "eval_batch_size_unfiltered": 16,
        "eval_batch_size_filtered": 8,
    }
    lam_grid = build_lambda_grid(0.0, 1.0, num_points=21)
    m_grid = build_constant_margin_grid(
        [{"start": 0.0, "stop": 0.30, "step": 0.01}, {"start": 0.35, "stop": 2.00, "step": 0.05}]
    )
    eta_db = compute_db_residual_norms_batched(x32, pca_art.u_r)
    db_edges, db_min, db_max = build_db_eta_bin_edges(eta_db)
    eta_cal = compute_query_residual_norms(split_a.q_cal, pca_art.u_r)
    eta_test_b = compute_query_residual_norms(split_b.q_test, pca_art.u_r)
    gt_cal = compute_exact_ground_truth(split_a.x_db, split_a.q_cal, top_k=10, device=str(dev.type))
    gt_test_b, gaps_b = compute_gt_top_k_with_boundary_gaps(
        split_b.x_db, split_b.q_test, top_k=10, device=str(dev.type)
    )

    recs_a, _, _ = evaluate_exp01b_split_selectivity(
        split=split_a,
        selectivity=1.0,
        cfg=cfg,
        lambda_grid=lam_grid,
        margin_grid=m_grid,
        x32_dev=x32,
        pca_art=pca_art,
        eta_cal=eta_cal,
        eta_test=eta_test_a,
        db_interior_edges=db_edges,
        db_min_eta=db_min,
        db_max_eta=db_max,
        gt_cal=gt_cal,
        gt_test=gt_k,
        test_score_gaps_k_k1=gaps,
        pfilter_cal=None,
        pfilter_test=None,
        split_indices_sha256=_sha256_arrays(split_a.idx_db, split_a.idx_cal, split_a.idx_test),
        exp01_csrp_lookup={},
    )
    recs_b, _, _ = evaluate_exp01b_split_selectivity(
        split=split_b,
        selectivity=1.0,
        cfg=cfg,
        lambda_grid=lam_grid,
        margin_grid=m_grid,
        x32_dev=x32,
        pca_art=pca_art,
        eta_cal=eta_cal,
        eta_test=eta_test_b,
        db_interior_edges=db_edges,
        db_min_eta=db_min,
        db_max_eta=db_max,
        gt_cal=gt_cal,
        gt_test=gt_test_b,
        test_score_gaps_k_k1=gaps_b,
        pfilter_cal=None,
        pfilter_test=None,
        split_indices_sha256=_sha256_arrays(split_b.idx_db, split_b.idx_cal, split_b.idx_test),
        exp01_csrp_lookup={},
    )
    for ra, rb in zip(recs_a, recs_b):
        assert ra["method_family"] == rb["method_family"]
        assert ra["tuned_lambda"] == rb["tuned_lambda"]
        assert ra["tuned_L"] == rb["tuned_L"]
        assert ra["tuned_margin"] == rb["tuned_margin"]
        assert ra["eta_bin_tuned_L"] == rb["eta_bin_tuned_L"]
        assert ra["eta_bin_interior_edges"] == rb["eta_bin_interior_edges"]
        assert ra["cal_crc_risk"] == rb["cal_crc_risk"]

    # 3. Multi-seed table compiler & worse-metric ledger test
    all_recs = []
    all_eb = []
    for s_val in [44, 45, 46]:
        sp_s = _make_split(seed=s_val, n_db=1024, n_cal=240, n_test=100, dim=64)
        x32_s = torch.from_numpy(sp_s.x_db).to(device=dev, dtype=torch.float32)
        pca_s = build_subspace_artifacts(x32_s, rank_r=16, seed=s_val, max_fit_samples=1024)
        edb_s = compute_db_residual_norms_batched(x32_s, pca_s.u_r)
        edges_s, emin_s, emax_s = build_db_eta_bin_edges(edb_s)
        ecal_s = compute_query_residual_norms(sp_s.q_cal, pca_s.u_r)
        etest_s = compute_query_residual_norms(sp_s.q_test, pca_s.u_r)
        gtc_s = compute_exact_ground_truth(sp_s.x_db, sp_s.q_cal, top_k=10, device=str(dev.type))
        gtt_s, gaps_s = compute_gt_top_k_with_boundary_gaps(
            sp_s.x_db, sp_s.q_test, top_k=10, device=str(dev.type)
        )
        r_s, eb_s, _ = evaluate_exp01b_split_selectivity(
            split=sp_s,
            selectivity=1.0,
            cfg=cfg,
            lambda_grid=lam_grid,
            margin_grid=m_grid,
            x32_dev=x32_s,
            pca_art=pca_s,
            eta_cal=ecal_s,
            eta_test=etest_s,
            db_interior_edges=edges_s,
            db_min_eta=emin_s,
            db_max_eta=emax_s,
            gt_cal=gtc_s,
            gt_test=gtt_s,
            test_score_gaps_k_k1=gaps_s,
            pfilter_cal=None,
            pfilter_test=None,
            split_indices_sha256=_sha256_arrays(sp_s.idx_db, sp_s.idx_cal, sp_s.idx_test),
            exp01_csrp_lookup={},
        )
        all_recs.extend(r_s)
        all_eb.extend(eb_s)

    raw_dir = tmp_path / "raw"
    tab_dir = tmp_path / "tables"
    raw_dir.mkdir()
    (raw_dir / "unit_exp01b.json").write_text(
        json.dumps(
            {
                "experiment_id": "unit_exp01b",
                "latency_measured": False,
                "config_sha256": "1" * 64,
                "runner_sha256": "2" * 64,
                "src_bundle_sha256": "3" * 64,
                "lambda_grid_num_points": 21,
                "margin_grid_num_points": int(m_grid.size),
                "etabin_diagnostics": all_eb,
                "exp01_csrp_parity_checks": [],
                "raw_records": all_recs,
            }
        ),
        encoding="utf-8",
    )
    out_md, out_sum = build_exp01b_tables_for_stem("unit_exp01b", raw_dir=raw_dir, tables_dir=tab_dir)
    assert out_md.exists()
    assert out_sum.exists()
    parsed = json.loads(out_sum.read_text(encoding="utf-8"))
    assert len(parsed["paired_t_comparisons"]) == 3
    assert len(parsed["etabin_summaries"]) == 1
