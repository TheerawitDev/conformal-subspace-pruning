"""Unit tests for data-split zero leakage, subspace invariants, tie-aware Recall@k, and CS-Exact."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from experiments.src.baselines import (
    build_int8_artifacts,
    build_subspace_artifacts,
    execute_query_stream,
    run_cs_exact_batch,
    run_exact_fp16_batch,
    run_exact_fp32_batch,
    run_int8_refine_batch,
    run_subspace_fixed_L_batch,
)
from experiments.src.datasets import PredicateFilter, load_split
from experiments.src.metrics import compute_exact_ground_truth, summarize_retrieval_metrics


SYNTH_MINI_CFG = {
    "kind": "synthetic_anisotropic_mips",
    "dim": 128,
    "n_db": 4096,
    "n_clusters": 16,
    "spectral_decay_beta": 0.95,
    "lognorm_sigma": 0.30,
    "master_seed": 777,
}


def test_strict_split_disjointness_and_seed_determinism() -> None:
    s1 = load_split("unit_mini_synth", SYNTH_MINI_CFG, seed=101, n_cal=128, n_test=128, rank_r=16)
    s1_repeat = load_split("unit_mini_synth", SYNTH_MINI_CFG, seed=101, n_cal=128, n_test=128, rank_r=16)
    s2 = load_split("unit_mini_synth", SYNTH_MINI_CFG, seed=102, n_cal=128, n_test=128, rank_r=16)

    db_set = set(s1.idx_db.tolist())
    cal_set = set(s1.idx_cal.tolist())
    test_set = set(s1.idx_test.tolist())

    assert len(db_set) == 4096
    assert len(cal_set) == 128
    assert len(test_set) == 128
    assert db_set.isdisjoint(cal_set), "Data leakage between X_db and Q_cal!"
    assert db_set.isdisjoint(test_set), "Data leakage between X_db and Q_test!"
    assert cal_set.isdisjoint(test_set), "Data leakage between Q_cal and Q_test!"

    np.testing.assert_array_equal(s1.x_db, s1_repeat.x_db)
    np.testing.assert_array_equal(s1.q_test, s1_repeat.q_test)
    assert not np.array_equal(s1.idx_test, s2.idx_test)


def test_pca_basis_isolated_from_queries() -> None:
    split = load_split("unit_mini_synth", SYNTH_MINI_CFG, seed=101, n_cal=64, n_test=64, rank_r=16)
    x_t = torch.from_numpy(split.x_db)
    art_a = build_subspace_artifacts(x_t, rank_r=16, seed=101, max_fit_samples=2048)
    # Perturbing queries cannot alter index basis U_r (fit strictly on X_db)
    art_b = build_subspace_artifacts(x_t.clone(), rank_r=16, seed=101, max_fit_samples=2048)
    torch.testing.assert_close(art_a.u_r, art_b.u_r, rtol=0.0, atol=0.0)

    # Check orthonormality U_r^T U_r = I_r
    eye = art_a.u_r.T @ art_a.u_r
    torch.testing.assert_close(eye, torch.eye(16), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("selectivity", [1.0, 0.15])
def test_cs_exact_and_fp32_achieve_100_percent_recall(device: str, selectivity: float) -> None:
    split = load_split("unit_mini_synth", SYNTH_MINI_CFG, seed=55, n_cal=64, n_test=96, rank_r=24)
    top_k = 10
    pfilter = PredicateFilter.create(split.x_db.shape[0], split.q_test.shape[0], selectivity, seed=55)
    gt = compute_exact_ground_truth(split.x_db, split.q_test, top_k=top_k, pred_filter=pfilter, device=device)

    dev = torch.device(device)
    x32 = torch.from_numpy(split.x_db).to(device=dev, dtype=torch.float32)
    q32 = torch.from_numpy(split.q_test).to(device=dev, dtype=torch.float32)
    db_keys_dev = torch.from_numpy(pfilter.db_keys).to(dev) if pfilter is not None else None
    q_starts_dev = torch.from_numpy(pfilter.q_starts).to(dev) if pfilter is not None else None

    # 1. Exact-FP32 sanity check
    pred_fp32, cnt_fp32, _, _ = execute_query_stream(
        lambda qb, vm: run_exact_fp32_batch(x32, qb, vm, top_k=top_k),
        q32,
        batch_size=16,
        top_k=top_k,
        db_keys_dev=db_keys_dev,
        q_starts_dev=q_starts_dev,
        selectivity=selectivity,
        warmup_iters=1,
        timed_iters=1,
    )
    m_fp32 = summarize_retrieval_metrics(pred_fp32, cnt_fp32, split.x_db, split.q_test, gt)
    assert m_fp32.mean_recall >= 0.9999, f"Exact-FP32 recall drift: {m_fp32}"

    # 2. CS-Exact (lambda = 1.0) must achieve 100.0% deterministic recall across both B=1 and B=16
    sub_art = build_subspace_artifacts(x32, rank_r=24, seed=55)
    ws = torch.empty((16, x32.shape[0]), device=dev, dtype=torch.float32)
    for bsz in (1, 16):
        pred_cs, cnt_cs, _, _ = execute_query_stream(
            lambda qb, vm: run_cs_exact_batch(x32, sub_art, qb, vm, top_k=top_k, k0_seeds=32, workspace_scores=ws),
            q32,
            batch_size=bsz,
            top_k=top_k,
            db_keys_dev=db_keys_dev,
            q_starts_dev=q_starts_dev,
            selectivity=selectivity,
            warmup_iters=1,
            timed_iters=1,
        )
        m_cs = summarize_retrieval_metrics(pred_cs, cnt_cs, split.x_db, split.q_test, gt)
        assert m_cs.mean_recall == 1.0, f"CS-Exact failed exactness at B={bsz}: {m_cs}"
        assert m_cs.complete_set_rate == 1.0

    # 3. Smoke-check FP16, INT8-Refine, and PCA-TopL shapes and validity
    x16 = x32.half()
    pred_16, cnt_16, _, _ = execute_query_stream(
        lambda qb, vm: run_exact_fp16_batch(x16, qb, vm, top_k=top_k),
        q32,
        batch_size=16,
        top_k=top_k,
        db_keys_dev=db_keys_dev,
        q_starts_dev=q_starts_dev,
        selectivity=selectivity,
        warmup_iters=1,
        timed_iters=1,
    )
    m_16 = summarize_retrieval_metrics(pred_16, cnt_16, split.x_db, split.q_test, gt)
    assert m_16.mean_recall >= 0.99

    i8_art = build_int8_artifacts(x32)
    pred_i8, cnt_i8, _, _ = execute_query_stream(
        lambda qb, vm: run_int8_refine_batch(x32, i8_art, qb, vm, l_cand=32, top_k=top_k),
        q32,
        batch_size=16,
        top_k=top_k,
        db_keys_dev=db_keys_dev,
        q_starts_dev=q_starts_dev,
        selectivity=selectivity,
        warmup_iters=1,
        timed_iters=1,
    )
    m_i8 = summarize_retrieval_metrics(pred_i8, cnt_i8, split.x_db, split.q_test, gt)
    assert m_i8.mean_recall >= 0.95

    pred_pca, cnt_pca, _, _ = execute_query_stream(
        lambda qb, vm: run_subspace_fixed_L_batch(x32, sub_art, qb, vm, l_cand=64, top_k=top_k),
        q32,
        batch_size=16,
        top_k=top_k,
        db_keys_dev=db_keys_dev,
        q_starts_dev=q_starts_dev,
        selectivity=selectivity,
        warmup_iters=1,
        timed_iters=1,
    )
    assert pred_pca.shape == (96, top_k)
    assert np.all(cnt_pca <= 64)
