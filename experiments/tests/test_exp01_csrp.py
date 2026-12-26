"""Unit tests for exp01 Stage A: Conformal Subspace-Residual Pruning (CSRP).

Covers every required correctness and methodological invariant:
  1. Per-query loss 1 - Recall@10(q; lambda) is non-increasing in lambda (and
     candidate count is non-decreasing in lambda), with fixed 32-seed floor.
  2. At lambda = 1.0, CSRP matches CS-Exact bit-for-bit (unfiltered and filtered,
     CPU and CUDA when available).
  3. Conformal Risk Control (CRC) rule matches hand-computed examples, including
     rejection of empirical-passing points that fail the 1/(n+1) correction and
     honest non-qualification (qualified=False) without rule relaxation.
  4. Strict calibration/test split isolation: test queries never reach calibration
     and perturbing/corrupting Q_test cannot alter calibrated lambda or L.
  5. Predicate filters are strictly obeyed across all selectivities and lambdas.
  6. Deterministic repeatability for a fixed seed, plus padded-batch max metrics
     (batch8_max_mean, batch32_max_mean) and programmatic table building.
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

from experiments.exp01_main import _sha256_arrays, evaluate_split_selectivity  # noqa: E402
from experiments.src.baselines import (  # noqa: E402
    _device_filter_mask,
    build_subspace_artifacts,
    run_cs_exact_batch,
)
from experiments.src.csrp import (  # noqa: E402
    build_lambda_grid,
    calibrate_csrp_crc_verified,
    calibrate_pca_topl_both,
    compute_csrp_calibration_losses,
    conformal_risk_control_select,
    empirical_risk_select,
    run_batch_fn_stream,
    run_csrp_batch,
    summarize_candidate_distribution,
)
from experiments.src.datasets import DatasetSplit, PredicateFilter  # noqa: E402
from experiments.src.metrics import compute_exact_ground_truth, per_query_recall_at_k  # noqa: E402
from scripts.build_exp01_tables import build_tables_for_stem  # noqa: E402


def _make_synthetic_anisotropic_split(
    seed: int = 42,
    n_db: int = 2048,
    n_cal: int = 128,
    n_test: int = 128,
    dim: int = 128,
) -> DatasetSplit:
    """Build an in-memory strictly disjoint anisotropic MIPS DatasetSplit without touching disk cache."""
    rng = np.random.default_rng(seed + 5000)
    m_tot = n_db + n_cal + n_test
    spectrum = (np.arange(1, dim + 1, dtype=np.float32)) ** (-0.8)
    z = rng.standard_normal((m_tot, dim), dtype=np.float32) * spectrum[None, :]
    z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-7)
    radii = np.exp(rng.normal(0.0, 0.3, size=(m_tot, 1))).astype(np.float32)
    pool = np.ascontiguousarray(z * radii, dtype=np.float32)

    perm = rng.permutation(m_tot)
    idx_db = np.sort(perm[:n_db])
    idx_cal = perm[n_db : n_db + n_cal]
    idx_test = perm[n_db + n_cal : m_tot]
    return DatasetSplit(
        name="unit_synth_csrp",
        seed=seed,
        x_db=np.ascontiguousarray(pool[idx_db], dtype=np.float32),
        q_cal=np.ascontiguousarray(pool[idx_cal], dtype=np.float32),
        q_test=np.ascontiguousarray(pool[idx_test], dtype=np.float32),
        idx_db=idx_db,
        idx_cal=idx_cal,
        idx_test=idx_test,
        metadata={"cached_pool_sha256": "in_memory_unit_test"},
    )


def _available_devices() -> list[str]:
    return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


@pytest.mark.parametrize("device_str", _available_devices())
def test_loss_and_candidates_monotone_in_lambda(device_str: str) -> None:
    """Per-query loss 1 - Recall@10(q; lam) must be non-increasing and candidates non-decreasing in lam."""
    split = _make_synthetic_anisotropic_split(seed=101, n_db=2048, n_cal=96, n_test=64, dim=128)
    dev = torch.device(device_str)
    x32 = torch.from_numpy(split.x_db).to(device=dev, dtype=torch.float32)
    sub_art = build_subspace_artifacts(x32, rank_r=24, seed=101, max_fit_samples=2048)
    gt_cal = compute_exact_ground_truth(split.x_db, split.q_cal, top_k=10, device=device_str)

    grid = build_lambda_grid(0.0, 1.0, num_points=41)
    cal_losses, cal_cands, diag = compute_csrp_calibration_losses(
        x32=x32,
        x_db_np=split.x_db,
        sub_art=sub_art,
        q_cal_np=split.q_cal,
        gt_cal=gt_cal,
        lambda_grid=grid,
        batch_size=16,
        top_k=10,
        k0_seeds=32,
    )

    assert diag["num_per_query_loss_increases"] == 0
    assert float(diag["max_per_query_loss_increase"]) <= 0.0
    assert int(diag["min_per_query_cand_diff"]) >= 0
    assert np.all(np.diff(cal_losses, axis=0) <= 1e-12)
    assert np.all(np.diff(cal_cands, axis=0) >= 0)
    # Seed count = 32 is always kept, even at lambda = 0.0
    assert np.all(cal_cands[0] >= 32)
    # At lambda = 1.0, loss must vanish
    assert np.allclose(cal_losses[-1], 0.0)

    # Also verify direct run_csrp_batch calls across a coarse grid match monotonicity
    q_cal_dev = torch.from_numpy(split.q_cal).to(device=dev, dtype=torch.float32)
    c32_cpu = sub_art.c16.to(torch.float32) if dev.type == "cpu" else None
    direct_losses = []
    direct_cands = []
    for lam in [0.0, 0.25, 0.50, 0.75, 1.0]:
        preds, cands = run_batch_fn_stream(
            batch_fn=lambda qb, vm, lv=lam: run_csrp_batch(
                x32, sub_art, qb, vm, lam=lv, top_k=10, k0_seeds=32, c32_cpu_cache=c32_cpu
            ),
            queries_dev=q_cal_dev,
            batch_size=16,
            top_k=10,
        )
        recs, _ = per_query_recall_at_k(preds, split.x_db, split.q_cal, gt_cal)
        direct_losses.append(1.0 - recs)
        direct_cands.append(cands)

    direct_losses_arr = np.vstack(direct_losses)
    direct_cands_arr = np.vstack(direct_cands)
    assert np.all(np.diff(direct_losses_arr, axis=0) <= 1e-12)
    assert np.all(np.diff(direct_cands_arr, axis=0) >= 0)


@pytest.mark.parametrize("device_str", _available_devices())
@pytest.mark.parametrize("selectivity", [1.0, 0.10, 0.05])
def test_lambda_one_matches_cs_exact_bit_for_bit(device_str: str, selectivity: float) -> None:
    """At lambda = 1.0, run_csrp_batch must match run_cs_exact_batch bit-for-bit."""
    split = _make_synthetic_anisotropic_split(seed=202, n_db=2500, n_cal=64, n_test=80, dim=128)
    dev = torch.device(device_str)
    x32 = torch.from_numpy(split.x_db).to(device=dev, dtype=torch.float32)
    sub_art = build_subspace_artifacts(x32, rank_r=32, seed=202, max_fit_samples=2500)
    q_test_dev = torch.from_numpy(split.q_test).to(device=dev, dtype=torch.float32)
    c32_cpu = sub_art.c16.to(torch.float32) if dev.type == "cpu" else None

    pfilter = PredicateFilter.create(split.x_db.shape[0], split.q_test.shape[0], selectivity, seed=402)
    db_keys_dev = torch.from_numpy(pfilter.db_keys).to(dev) if pfilter is not None else None
    q_starts_dev = torch.from_numpy(pfilter.q_starts).to(dev) if pfilter is not None else None

    preds_csrp, cands_csrp = run_batch_fn_stream(
        batch_fn=lambda qb, vm: run_csrp_batch(
            x32, sub_art, qb, vm, lam=1.0, top_k=10, k0_seeds=32, c32_cpu_cache=c32_cpu
        ),
        queries_dev=q_test_dev,
        batch_size=16,
        top_k=10,
        db_keys_dev=db_keys_dev,
        q_starts_dev=q_starts_dev,
        selectivity=selectivity,
    )
    preds_cs, cands_cs = run_batch_fn_stream(
        batch_fn=lambda qb, vm: run_cs_exact_batch(
            x32, sub_art, qb, vm, top_k=10, k0_seeds=32, c32_cpu_cache=c32_cpu
        ),
        queries_dev=q_test_dev,
        batch_size=16,
        top_k=10,
        db_keys_dev=db_keys_dev,
        q_starts_dev=q_starts_dev,
        selectivity=selectivity,
    )

    assert np.array_equal(cands_csrp, cands_cs)
    assert np.array_equal(preds_csrp, preds_cs)

    gt = compute_exact_ground_truth(split.x_db, split.q_test, top_k=10, pred_filter=pfilter, device=device_str)
    recs, _ = per_query_recall_at_k(preds_csrp, split.x_db, split.q_test, gt)
    assert float(np.mean(recs)) == pytest.approx(1.0, abs=1e-12)


def test_crc_rule_matches_hand_computed_examples() -> None:
    """Verify exact Conformal Risk Control arithmetic (n/(n+1))*R_hat + 1/(n+1) <= alpha and non-relaxation."""
    # Hand-computed Example 1: n = 99 => n + 1 = 100.
    # For alpha = 0.05, CRC requires (sum_j loss_j + 1) / 100 <= 0.05 <=> sum_j loss_j <= 4.0.
    # Construct 4 grid points:
    #   lam=0.00: sum = 10.0 => mean = 10/99 = 0.101010, CRC = 11/100 = 0.110 (fails both)
    #   lam=0.25: sum =  4.5 => mean = 4.5/99 = 0.045455 <= 0.05 (PASSES empirical!), CRC = 5.5/100 = 0.055 > 0.05 (FAILS CRC!)
    #   lam=0.50: sum =  4.0 => mean = 4.0/99 = 0.040404, CRC = 5.0/100 = 0.050 <= 0.05 (FIRST qualifying CRC point!)
    #   lam=1.00: sum =  0.0 => mean = 0.0,               CRC = 1.0/100 = 0.010 <= 0.05
    grid = [0.0, 0.25, 0.50, 1.0]
    losses = np.zeros((4, 99), dtype=np.float64)
    losses[0, :10] = 1.0
    losses[1, :4] = 1.0
    losses[1, 4] = 0.5
    losses[2, :4] = 1.0
    # losses[3] is all zeros

    emp = empirical_risk_select(grid, losses, alpha=0.05)
    assert emp.qualified is True
    assert emp.selected_param == pytest.approx(0.25)
    assert emp.selected_index == 1
    assert emp.cal_mean_loss == pytest.approx(4.5 / 99.0)

    crc05 = conformal_risk_control_select(grid, losses, alpha=0.05)
    assert crc05.qualified is True
    assert crc05.selected_param == pytest.approx(0.50)
    assert crc05.selected_index == 2
    assert crc05.cal_mean_loss == pytest.approx(4.0 / 99.0)
    assert crc05.cal_crc_risk == pytest.approx(0.05)

    # At alpha = 0.01 with n = 99, only sum_j loss_j <= 0.0 qualifies (lam = 1.0 -> CRC = 1/100 = 0.01)
    crc01 = conformal_risk_control_select(grid, losses, alpha=0.01)
    assert crc01.qualified is True
    assert crc01.selected_param == pytest.approx(1.0)
    assert crc01.cal_crc_risk == pytest.approx(0.01)

    # Hand-computed Example 2 (No qualifying lambda): n = 10, alpha = 0.05 => minimum possible CRC is 1/11 = 0.0909 > 0.05.
    # Rule must NOT be relaxed; must report qualified = False.
    zero_losses_small_n = np.zeros((4, 10), dtype=np.float64)
    infeasible = conformal_risk_control_select(grid, zero_losses_small_n, alpha=0.05)
    assert infeasible.qualified is False
    assert infeasible.calibration_status == "not_calibrated_crc_infeasible"
    assert infeasible.cal_crc_risk == pytest.approx(1.0 / 11.0)


def test_test_queries_never_reach_calibration() -> None:
    """Perturbing or completely corrupting Q_test must leave calibrated lambda and L unchanged."""
    split_a = _make_synthetic_anisotropic_split(seed=303, n_db=1536, n_cal=128, n_test=64, dim=96)
    rng_poison = np.random.default_rng(999999)
    poisoned_q_test = rng_poison.uniform(-50.0, 50.0, size=split_a.q_test.shape).astype(np.float32)
    split_b = DatasetSplit(
        name=split_a.name,
        seed=split_a.seed,
        x_db=split_a.x_db.copy(),
        q_cal=split_a.q_cal.copy(),
        q_test=poisoned_q_test,
        idx_db=split_a.idx_db.copy(),
        idx_cal=split_a.idx_cal.copy(),
        idx_test=split_a.idx_test.copy(),
        metadata=dict(split_a.metadata),
    )

    cfg = {
        "top_k": 10,
        "subspace_rank": 24,
        "seed_candidates_k0": 32,
        "alphas": [0.05, 0.01],
        "candidate_L_grid": [10, 16, 32, 64, 128, 256, 512, 1024, 1536],
        "eval_batch_size_unfiltered": 16,
        "eval_batch_size_filtered": 8,
    }
    lam_grid = build_lambda_grid(0.0, 1.0, num_points=51)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x32 = torch.from_numpy(split_a.x_db).to(device=dev, dtype=torch.float32)
    pca_art = build_subspace_artifacts(x32, rank_r=24, seed=303, max_fit_samples=1536)

    gt_cal = compute_exact_ground_truth(split_a.x_db, split_a.q_cal, top_k=10, device=str(dev.type))
    gt_test_a = compute_exact_ground_truth(split_a.x_db, split_a.q_test, top_k=10, device=str(dev.type))
    gt_test_b = compute_exact_ground_truth(split_b.x_db, split_b.q_test, top_k=10, device=str(dev.type))

    recs_a, _ = evaluate_split_selectivity(
        split=split_a,
        selectivity=1.0,
        cfg=cfg,
        lambda_grid=lam_grid,
        x32_dev=x32,
        pca_art=pca_art,
        gt_cal=gt_cal,
        gt_test=gt_test_a,
        pfilter_cal=None,
        pfilter_test=None,
        split_indices_sha256=_sha256_arrays(split_a.idx_db, split_a.idx_cal, split_a.idx_test),
        exp00_lookup={},
    )
    recs_b, _ = evaluate_split_selectivity(
        split=split_b,
        selectivity=1.0,
        cfg=cfg,
        lambda_grid=lam_grid,
        x32_dev=x32,
        pca_art=pca_art,
        gt_cal=gt_cal,
        gt_test=gt_test_b,
        pfilter_cal=None,
        pfilter_test=None,
        split_indices_sha256=_sha256_arrays(split_b.idx_db, split_b.idx_cal, split_b.idx_test),
        exp00_lookup={},
    )

    assert len(recs_a) == len(recs_b)
    for ra, rb in zip(recs_a, recs_b):
        assert ra["method"] == rb["method"]
        assert ra["tuned_lambda"] == rb["tuned_lambda"]
        assert ra["tuned_L"] == rb["tuned_L"]
        assert ra["cal_mean_loss"] == rb["cal_mean_loss"]
        assert ra["cal_crc_risk"] == rb["cal_crc_risk"]
        assert ra["calibration_qualified"] == rb["calibration_qualified"]


@pytest.mark.parametrize("device_str", _available_devices())
def test_predicate_filters_strictly_obeyed(device_str: str) -> None:
    """Every returned neighbor must satisfy the per-query predicate filter and cand_counts <= active_counts."""
    split = _make_synthetic_anisotropic_split(seed=404, n_db=3000, n_cal=64, n_test=64, dim=96)
    dev = torch.device(device_str)
    x32 = torch.from_numpy(split.x_db).to(device=dev, dtype=torch.float32)
    sub_art = build_subspace_artifacts(x32, rank_r=24, seed=404, max_fit_samples=3000)
    q_test_dev = torch.from_numpy(split.q_test).to(device=dev, dtype=torch.float32)
    c32_cpu = sub_art.c16.to(torch.float32) if dev.type == "cpu" else None

    for sel in [0.10, 0.02]:
        pf = PredicateFilter.create(split.x_db.shape[0], split.q_test.shape[0], sel, seed=604)
        assert pf is not None
        full_mask_np = pf.batch_mask_numpy(0, split.q_test.shape[0])
        active_counts = full_mask_np.sum(axis=1)
        db_keys_dev = torch.from_numpy(pf.db_keys).to(dev)
        q_starts_dev = torch.from_numpy(pf.q_starts).to(dev)

        # Verify GPU/CPU _device_filter_mask matches PredicateFilter.batch_mask_numpy exactly
        dev_mask_np = _device_filter_mask(db_keys_dev, q_starts_dev, sel, 0, split.q_test.shape[0]).cpu().numpy()
        assert np.array_equal(dev_mask_np, full_mask_np)

        for lam in [0.0, 0.35, 1.0]:
            preds, cands = run_batch_fn_stream(
                batch_fn=lambda qb, vm, lv=lam: run_csrp_batch(
                    x32, sub_art, qb, vm, lam=lv, top_k=10, k0_seeds=32, c32_cpu_cache=c32_cpu
                ),
                queries_dev=q_test_dev,
                batch_size=8,
                top_k=10,
                db_keys_dev=db_keys_dev,
                q_starts_dev=q_starts_dev,
                selectivity=sel,
            )
            assert np.all(cands <= active_counts)
            assert np.all(cands >= np.minimum(32, active_counts))
            for q_idx in range(split.q_test.shape[0]):
                n_check = min(10, int(active_counts[q_idx]))
                chosen = preds[q_idx, :n_check]
                assert np.all(full_mask_np[q_idx, chosen]), (
                    f"Filter violated at sel={sel}, lam={lam}, q={q_idx}"
                )


def test_determinism_candidate_summary_and_table_compiler(tmp_path: Path) -> None:
    """Verify fixed-seed determinism, hand-computed batch8/batch32 max means, and table compilation."""
    # 1. Hand-computed padded batch maxima on 64 queries (8 batches of 8, 2 batches of 32)
    cands = np.arange(1, 65, dtype=np.int64)  # [1..64]
    active = np.full(64, 100, dtype=np.int64)
    cd = summarize_candidate_distribution(cands, active)
    # Batch-8 maxima are [8, 16, 24, 32, 40, 48, 56, 64] -> mean = 36.0
    # Batch-32 maxima are [32, 64] -> mean = 48.0
    assert cd.cand_mean == pytest.approx(32.5)
    assert cd.cand_median == pytest.approx(32.5)
    assert cd.cand_max == 64
    assert cd.batch8_max_mean == pytest.approx(36.0)
    assert cd.batch32_max_mean == pytest.approx(48.0)
    assert cd.batch32_max_ratio == pytest.approx(0.48)

    # 2. Fixed-seed determinism across two independent runs + table builder verification
    cfg = {
        "top_k": 10,
        "subspace_rank": 16,
        "seed_candidates_k0": 32,
        "alphas": [0.05, 0.01],
        "candidate_L_grid": [10, 16, 32, 64, 128, 256, 512, 1024],
        "eval_batch_size_unfiltered": 16,
        "eval_batch_size_filtered": 8,
    }
    lam_grid = build_lambda_grid(0.0, 1.0, num_points=21)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _run_once(seed_val: int) -> list[dict]:
        sp = _make_synthetic_anisotropic_split(seed=seed_val, n_db=1024, n_cal=96, n_test=64, dim=64)
        x32_loc = torch.from_numpy(sp.x_db).to(device=dev, dtype=torch.float32)
        pca_loc = build_subspace_artifacts(x32_loc, rank_r=16, seed=seed_val, max_fit_samples=1024)
        gtc = compute_exact_ground_truth(sp.x_db, sp.q_cal, top_k=10, device=str(dev.type))
        gtt = compute_exact_ground_truth(sp.x_db, sp.q_test, top_k=10, device=str(dev.type))
        recs, _ = evaluate_split_selectivity(
            split=sp,
            selectivity=1.0,
            cfg=cfg,
            lambda_grid=lam_grid,
            x32_dev=x32_loc,
            pca_art=pca_loc,
            gt_cal=gtc,
            gt_test=gtt,
            pfilter_cal=None,
            pfilter_test=None,
            split_indices_sha256=_sha256_arrays(sp.idx_db, sp.idx_cal, sp.idx_test),
            exp00_lookup={},
        )
        return recs

    r1 = _run_once(505)
    r2 = _run_once(505)
    assert r1 == r2

    # Build multi-seed synthetic raw JSON and verify build_tables_for_stem
    multi_seed_records = []
    for s in [505, 506, 507]:
        multi_seed_records.extend(_run_once(s))

    raw_dir = tmp_path / "raw"
    tab_dir = tmp_path / "tables"
    raw_dir.mkdir()
    (raw_dir / "unit_stage_a.json").write_text(
        json.dumps(
            {
                "experiment_id": "unit_stage_a",
                "latency_measured": False,
                "config_sha256": "a" * 64,
                "runner_sha256": "b" * 64,
                "src_bundle_sha256": "c" * 64,
                "exp00_parity_checks": [],
                "raw_records": multi_seed_records,
            }
        ),
        encoding="utf-8",
    )
    out_md, out_sum = build_tables_for_stem("unit_stage_a", raw_dir=raw_dir, tables_dir=tab_dir)
    assert out_md.exists()
    assert out_sum.exists()
    summary_payload = json.loads(out_sum.read_text(encoding="utf-8"))
    assert len(summary_payload["paired_t_comparisons"]) > 0
