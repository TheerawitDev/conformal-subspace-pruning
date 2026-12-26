#!/usr/bin/env python3
"""exp01b Runner: Stronger CRC Baselines for CSRP (Recall & Candidate Counts Only).

Scope (no latency timing; zero modifications to exp00 or exp01 files):
  Compares on identical splits, seeds, rank 64, filters, and alphas (0.05, 0.01):
    1. CSRP                : lambda in [0, 1] on 201-point grid (as in exp01)
    2. PCA-TopL-CRC-AnyL   : integer L in {10..n_db} via CRC, verified and evaluated
                             by actually running the search
    3. PCA-TopL-EtaBin     : 5 bins of eta_q fixed from X_db quintiles ONLY, one
                             integer L per bin calibrated by CRC on that bin's Q_cal
                             (never relaxing CRC; bin sizes and uncalibrated bins logged)
    4. Constant-margin     : keep i if (s_i + m) + fp16_slack >= tau_k(q) - 1e-6 or
                             i in 32 seeds, m calibrated by CRC on fixed 501-pt grid

Saves atomically after every (dataset, seed) with full config/source/split SHA-256 hashes.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
from typing import Any

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.src.baselines import (  # noqa: E402
    SubspaceArtifacts,
    build_subspace_artifacts,
    compute_query_residual_norms,
    run_subspace_fixed_L_batch,
)
from experiments.src.csrp import (  # noqa: E402
    build_lambda_grid,
    calibrate_csrp_crc_verified,
    candidate_dist_to_dict,
    run_batch_fn_stream,
    run_csrp_batch,
    summarize_candidate_distribution,
)
from experiments.src.datasets import DatasetSplit, PredicateFilter, load_split  # noqa: E402
from experiments.src.exp01b_methods import (  # noqa: E402
    build_constant_margin_grid,
    build_db_eta_bin_edges,
    build_eta_decile_masks,
    build_gap_hard_decile_mask,
    calibrate_constant_margin_crc_verified,
    calibrate_pca_topl_any_integer_crc,
    calibrate_pca_topl_etabin_crc,
    compute_db_residual_norms_batched,
    compute_gap_vs_eta_diagnostics,
    compute_gt_top_k_with_boundary_gaps,
    compute_stage1_gt_positions,
    eta_bin_cal_to_dict,
    run_constant_margin_batch,
    run_pca_topl_etabin_stream,
    summarize_exp01b_query_slices,
)
from experiments.src.metrics import (  # noqa: E402
    GroundTruthMIPS,
    compute_exact_ground_truth,
    metrics_to_dict,
    per_query_recall_at_k,
    summarize_retrieval_metrics,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_arrays(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for arr in arrays:
        contig = np.ascontiguousarray(arr)
        h.update(f"{contig.dtype}:{contig.shape}:".encode("utf-8"))
        h.update(contig.view(np.uint8).tobytes())
    return h.hexdigest()


def collect_src_file_hashes(src_dir: Path | None = None) -> tuple[dict[str, str], str]:
    """Compute SHA-256 of every Python source file in experiments/src/ and a bundle digest."""
    target_dir = src_dir if src_dir is not None else (ROOT / "experiments" / "src")
    file_hashes: dict[str, str] = {}
    bundle_hasher = hashlib.sha256()
    for py_file in sorted(target_dir.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        rel = (
            py_file.resolve().relative_to(ROOT.resolve()).as_posix()
            if py_file.resolve().is_relative_to(ROOT.resolve())
            else py_file.name
        )
        digest = _sha256_file(py_file)
        file_hashes[rel] = digest
        bundle_hasher.update(f"{rel}:{digest}\n".encode("utf-8"))
    return file_hashes, bundle_hasher.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _atomic_write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    csv_rows: list[dict[str, Any]] = []
    for r in rows:
        flat: dict[str, Any] = {}
        for k, v in r.items():
            if isinstance(v, (list, dict)):
                flat[k] = json.dumps(v, separators=(",", ":"))
            else:
                flat[k] = v
        csv_rows.append(flat)
    fieldnames = list(csv_rows[0].keys())
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)
    tmp.replace(path)


def _load_exp01_csrp_reference(exp01_path: Path) -> dict[tuple[str, int, float, float], dict[str, Any]]:
    """Load read-only exp01 Stage A CSRP records (if present) to verify exact CSRP reproduction."""
    if not exp01_path.exists():
        return {}
    payload = json.loads(exp01_path.read_text(encoding="utf-8"))
    lookup: dict[tuple[str, int, float, float], dict[str, Any]] = {}
    for row in payload.get("raw_records", []):
        if str(row.get("method_family")) != "CSRP" or row.get("alpha") is None:
            continue
        key = (
            str(row["dataset"]),
            int(row["seed"]),
            round(float(row["selectivity"]), 4),
            round(float(row["alpha"]), 4),
        )
        lookup[key] = row
    return lookup


def evaluate_exp01b_split_selectivity(
    split: DatasetSplit,
    selectivity: float,
    cfg: dict[str, Any],
    lambda_grid: np.ndarray,
    margin_grid: np.ndarray,
    x32_dev: torch.Tensor,
    pca_art: SubspaceArtifacts,
    eta_cal: np.ndarray,
    eta_test: np.ndarray,
    db_interior_edges: np.ndarray,
    db_min_eta: float,
    db_max_eta: float,
    gt_cal: GroundTruthMIPS,
    gt_test: GroundTruthMIPS,
    test_score_gaps_k_k1: np.ndarray,
    pfilter_cal: PredicateFilter | None,
    pfilter_test: PredicateFilter | None,
    split_indices_sha256: str,
    exp01_csrp_lookup: dict[tuple[str, int, float, float], dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Calibrate all 4 methods strictly on Q_cal (with X_db bin edges) and evaluate once on Q_test."""
    dev = x32_dev.device
    dataset_name = split.name
    seed = split.seed
    n_db, dim = split.x_db.shape
    top_k = int(cfg["top_k"])
    rank_r = int(cfg["subspace_rank"])
    k0_seeds = int(cfg["seed_candidates_k0"])
    alphas = [float(a) for a in cfg["alphas"]]
    eval_bsz = (
        int(cfg.get("eval_batch_size_unfiltered", 32))
        if selectivity >= 1.0
        else int(cfg.get("eval_batch_size_filtered", 8))
    )

    db_keys_cal_dev = torch.from_numpy(pfilter_cal.db_keys).to(dev) if pfilter_cal is not None else None
    q_starts_cal_dev = torch.from_numpy(pfilter_cal.q_starts).to(dev) if pfilter_cal is not None else None
    db_keys_test_dev = torch.from_numpy(pfilter_test.db_keys).to(dev) if pfilter_test is not None else None
    q_starts_test_dev = torch.from_numpy(pfilter_test.q_starts).to(dev) if pfilter_test is not None else None

    pf_cal_sha = (
        _sha256_arrays(pfilter_cal.db_keys, pfilter_cal.q_starts) if pfilter_cal is not None else "unfiltered"
    )
    pf_test_sha = (
        _sha256_arrays(pfilter_test.db_keys, pfilter_test.q_starts) if pfilter_test is not None else "unfiltered"
    )

    # -----------------------------------------------------------------------
    # Phase 1: Strictly isolated calibration on Q_cal ONLY (zero Q_test access)
    # -----------------------------------------------------------------------
    csrp_sels, _, _, csrp_cal_diag = calibrate_csrp_crc_verified(
        x32=x32_dev,
        x_db_np=split.x_db,
        sub_art=pca_art,
        q_cal_np=split.q_cal,
        gt_cal=gt_cal,
        lambda_grid=lambda_grid,
        alphas=alphas,
        batch_size=eval_bsz,
        top_k=top_k,
        k0_seeds=k0_seeds,
        db_keys_cal_dev=db_keys_cal_dev,
        q_starts_cal_dev=q_starts_cal_dev,
        selectivity=selectivity,
    )

    pos_cal = compute_stage1_gt_positions(
        sub_art=pca_art,
        q_cal_np=split.q_cal,
        gt_cal=gt_cal,
        db_keys_cal_dev=db_keys_cal_dev,
        q_starts_cal_dev=q_starts_cal_dev,
        selectivity=selectivity,
    )

    pca_anyl_sels = {
        a: calibrate_pca_topl_any_integer_crc(
            x32=x32_dev,
            x_db_np=split.x_db,
            sub_art=pca_art,
            q_cal_sub_np=split.q_cal,
            gt_cal_sub=gt_cal,
            pos_cal_sub=pos_cal,
            alpha=a,
            batch_size=eval_bsz,
            top_k=top_k,
            db_keys_cal_dev=db_keys_cal_dev,
            q_starts_cal_sub_dev=q_starts_cal_dev,
            selectivity=selectivity,
        )
        for a in alphas
    }

    pca_etabin_sels = {
        a: calibrate_pca_topl_etabin_crc(
            x32=x32_dev,
            x_db_np=split.x_db,
            sub_art=pca_art,
            q_cal_np=split.q_cal,
            gt_cal=gt_cal,
            pos_cal=pos_cal,
            eta_cal=eta_cal,
            interior_edges=db_interior_edges,
            db_min_eta=db_min_eta,
            db_max_eta=db_max_eta,
            alpha=a,
            batch_size=eval_bsz,
            top_k=top_k,
            db_keys_cal_dev=db_keys_cal_dev,
            q_starts_cal_dev=q_starts_cal_dev,
            selectivity=selectivity,
        )
        for a in alphas
    }

    cm_sels, _, cm_cal_diag = calibrate_constant_margin_crc_verified(
        x32=x32_dev,
        x_db_np=split.x_db,
        sub_art=pca_art,
        q_cal_np=split.q_cal,
        gt_cal=gt_cal,
        margin_grid=margin_grid,
        alphas=alphas,
        batch_size=eval_bsz,
        top_k=top_k,
        k0_seeds=k0_seeds,
        db_keys_cal_dev=db_keys_cal_dev,
        q_starts_cal_dev=q_starts_cal_dev,
        selectivity=selectivity,
    )

    # -----------------------------------------------------------------------
    # Phase 2: Single final evaluation on Q_test
    # -----------------------------------------------------------------------
    q_test_dev = torch.from_numpy(split.q_test).to(device=dev, dtype=torch.float32)
    c32_cpu = pca_art.c16.to(torch.float32) if dev.type == "cpu" else None

    eta_decile_masks = build_eta_decile_masks(eta_test)
    gap_hard_mask, gap_q10_thresh = build_gap_hard_decile_mask(test_score_gaps_k_k1)
    gap_eta_diag = compute_gap_vs_eta_diagnostics(
        eta_test=eta_test,
        score_gaps=test_score_gaps_k_k1,
        eta_decile_10_mask=eta_decile_masks[-1],
        gap_hard_mask=gap_hard_mask,
    )

    records: list[dict[str, Any]] = []
    etabin_diagnostics: list[dict[str, Any]] = []
    parity_checks: list[dict[str, Any]] = []

    def _assemble_record(
        method_family: str,
        method_label: str,
        alpha_val: float,
        qualified: bool,
        cal_status: str,
        param_kind: str,
        param_summary: str,
        tuned_lambda: float | None,
        tuned_L: int | None,
        tuned_margin: float | None,
        bin_meta: dict[str, Any] | None,
        cal_mean_loss: float,
        cal_mean_recall: float,
        cal_crc_risk: float,
        preds: np.ndarray,
        cands: np.ndarray,
        cal_max_loss_inc: float = 0.0,
        cal_num_loss_inc: int = 0,
    ) -> dict[str, Any]:
        ret_m = summarize_retrieval_metrics(
            pred_indices=preds,
            candidate_counts=cands,
            x_db=split.x_db,
            queries=split.q_test,
            gt=gt_test,
            query_residual_norms=eta_test,
        )
        per_q_recs, _ = per_query_recall_at_k(preds, split.x_db, split.q_test, gt_test, tie_tol=0.0)
        slice_dict = summarize_exp01b_query_slices(per_q_recs, eta_decile_masks, gap_hard_mask)
        cand_d = summarize_candidate_distribution(cands, gt_test.active_counts)

        ret_dict = metrics_to_dict(ret_m)
        cand_dict = candidate_dist_to_dict(cand_d)
        target_rec = round(1.0 - alpha_val, 6)

        row: dict[str, Any] = {
            "dataset": dataset_name,
            "dim": dim,
            "n_db": n_db,
            "seed": seed,
            "device": str(dev.type),
            "selectivity": float(selectivity),
            "eval_batch_size": eval_bsz,
            "subspace_rank": rank_r,
            "seed_candidates_k0": k0_seeds,
            "n_cal_queries": int(split.q_cal.shape[0]),
            "n_test_queries": int(split.q_test.shape[0]),
            "alpha": alpha_val,
            "target_recall": target_rec,
            "method_family": method_family,
            "method": method_label,
            "calibration_qualified": bool(qualified),
            "calibration_status": cal_status,
            "param_kind": param_kind,
            "param_summary": param_summary,
            "tuned_lambda": round(float(tuned_lambda), 6) if tuned_lambda is not None else None,
            "tuned_L": int(tuned_L) if tuned_L is not None else None,
            "tuned_margin": round(float(tuned_margin), 6) if tuned_margin is not None else None,
            "n_unqualified_bins": int(bin_meta["n_unqualified_bins"]) if bin_meta is not None else 0,
            "unqualified_bins": list(bin_meta["unqualified_bins"]) if bin_meta is not None else [],
            "eta_bin_interior_edges": list(bin_meta["interior_edges"]) if bin_meta is not None else None,
            "eta_bin_cal_sizes": list(bin_meta["bin_cal_sizes"]) if bin_meta is not None else None,
            "eta_bin_test_sizes": list(bin_meta["bin_test_sizes"]) if bin_meta is not None else None,
            "eta_bin_tuned_L": list(bin_meta["bin_tuned_L"]) if bin_meta is not None else None,
            "eta_bin_qualified": list(bin_meta["bin_qualified"]) if bin_meta is not None else None,
            "cal_mean_loss": round(float(cal_mean_loss), 6),
            "cal_mean_recall": round(float(cal_mean_recall), 6),
            "cal_crc_risk": round(float(cal_crc_risk), 6),
            "test_below_target": bool(ret_m.mean_recall < target_rec),
            "mean_recall": ret_dict["mean_recall"],
            "complete_set_rate": ret_dict["complete_set_rate"],
            "hard_decile_mean_recall": ret_dict["hard_decile_mean_recall"],
            **slice_dict,
            "p10_recall": ret_dict["p10_recall"],
            "p05_recall": ret_dict["p05_recall"],
            "min_recall": ret_dict["min_recall"],
            "mean_score_regret": ret_dict["mean_score_regret"],
            **cand_dict,
            "gap10_11_q10_threshold": round(float(gap_q10_thresh), 8),
            **gap_eta_diag,
            "cal_max_per_query_loss_increase": round(float(cal_max_loss_inc), 8),
            "cal_num_per_query_loss_increases": int(cal_num_loss_inc),
            "split_indices_sha256": split_indices_sha256,
            "pfilter_cal_sha256": pf_cal_sha,
            "pfilter_test_sha256": pf_test_sha,
        }
        return row

    sel_key = round(float(selectivity), 4)

    for alpha in alphas:
        a_str = f"{alpha:.2f}"
        a_key = round(float(alpha), 4)

        # 1. CSRP (as in exp01)
        sel_csrp = csrp_sels[alpha]
        lam_hat = float(sel_csrp.selected_param)
        preds_csrp, cands_csrp = run_batch_fn_stream(
            batch_fn=lambda qb, vm, lv=lam_hat: run_csrp_batch(
                x32_dev, pca_art, qb, vm, lam=lv, top_k=top_k, k0_seeds=k0_seeds, c32_cpu_cache=c32_cpu
            ),
            queries_dev=q_test_dev,
            batch_size=eval_bsz,
            top_k=top_k,
            db_keys_dev=db_keys_test_dev,
            q_starts_dev=q_starts_test_dev,
            selectivity=selectivity,
        )
        csrp_row = _assemble_record(
            method_family="CSRP",
            method_label=f"CSRP@a{a_str}",
            alpha_val=alpha,
            qualified=sel_csrp.qualified,
            cal_status=sel_csrp.calibration_status,
            param_kind="lambda",
            param_summary=f"lam={lam_hat:.3f}",
            tuned_lambda=lam_hat,
            tuned_L=None,
            tuned_margin=None,
            bin_meta=None,
            cal_mean_loss=sel_csrp.cal_mean_loss,
            cal_mean_recall=sel_csrp.cal_mean_recall,
            cal_crc_risk=sel_csrp.cal_crc_risk,
            preds=preds_csrp,
            cands=cands_csrp,
            cal_max_loss_inc=float(csrp_cal_diag["max_per_query_loss_increase"]),
            cal_num_loss_inc=int(csrp_cal_diag["num_per_query_loss_increases"]),
        )
        records.append(csrp_row)

        if (dataset_name, seed, sel_key, a_key) in exp01_csrp_lookup:
            ref = exp01_csrp_lookup[(dataset_name, seed, sel_key, a_key)]
            parity_ok = (
                abs(float(csrp_row["tuned_lambda"]) - float(ref["tuned_lambda"])) <= 1e-6
                and abs(float(csrp_row["mean_recall"]) - float(ref["mean_recall"])) <= 1e-6
                and abs(float(csrp_row["complete_set_rate"]) - float(ref["complete_set_rate"])) <= 1e-6
                and abs(float(csrp_row["cand_mean"]) - float(ref["cand_mean"])) <= 1e-3
            )
            if not parity_ok:
                raise RuntimeError(
                    f"CSRP mismatch vs exp01_csrp_stage_a.json on {dataset_name} seed={seed} "
                    f"sel={selectivity} alpha={alpha}: got {csrp_row['tuned_lambda']}/{csrp_row['mean_recall']} "
                    f"vs {ref['tuned_lambda']}/{ref['mean_recall']}"
                )
            parity_checks.append(
                {
                    "dataset": dataset_name,
                    "seed": seed,
                    "selectivity": float(selectivity),
                    "alpha": alpha,
                    "matched_exp01_csrp": True,
                }
            )

        # 2. PCA-TopL-CRC-AnyL (integer L in {10..n_db}, evaluated by actually running the search)
        sel_anyl = pca_anyl_sels[alpha]
        l_hat = int(sel_anyl.selected_L)
        preds_anyl, cands_anyl = run_batch_fn_stream(
            batch_fn=lambda qb, vm, lv=l_hat: run_subspace_fixed_L_batch(
                x32_dev, pca_art, qb, vm, l_cand=lv, top_k=top_k, c32_cpu_cache=c32_cpu
            ),
            queries_dev=q_test_dev,
            batch_size=eval_bsz,
            top_k=top_k,
            db_keys_dev=db_keys_test_dev,
            q_starts_dev=q_starts_test_dev,
            selectivity=selectivity,
        )
        records.append(
            _assemble_record(
                method_family="PCA-TopL-CRC-AnyL",
                method_label=f"PCA-TopL-CRC-AnyL@a{a_str}",
                alpha_val=alpha,
                qualified=sel_anyl.qualified,
                cal_status=sel_anyl.calibration_status,
                param_kind="L_any_int",
                param_summary=f"L={l_hat}",
                tuned_lambda=None,
                tuned_L=l_hat,
                tuned_margin=None,
                bin_meta=None,
                cal_mean_loss=sel_anyl.cal_mean_loss,
                cal_mean_recall=sel_anyl.cal_mean_recall,
                cal_crc_risk=sel_anyl.cal_crc_risk,
                preds=preds_anyl,
                cands=cands_anyl,
            )
        )

        # 3. PCA-TopL-EtaBin (5 bins from X_db only, 1 integer L per bin via CRC)
        sel_eb = pca_etabin_sels[alpha]
        preds_eb, cands_eb, bin_test_sizes = run_pca_topl_etabin_stream(
            x32=x32_dev,
            sub_art=pca_art,
            queries_np=split.q_test,
            eta_queries=eta_test,
            interior_edges=db_interior_edges,
            bin_L=sel_eb.bin_tuned_L,
            batch_size=eval_bsz,
            top_k=top_k,
            db_keys_dev=db_keys_test_dev,
            q_starts_dev=q_starts_test_dev,
            selectivity=selectivity,
        )
        eb_meta = {**eta_bin_cal_to_dict(sel_eb), "bin_test_sizes": bin_test_sizes}
        etabin_diagnostics.append(
            {
                "dataset": dataset_name,
                "seed": seed,
                "selectivity": float(selectivity),
                **eb_meta,
            }
        )
        total_cal_n = max(1, sum(sel_eb.bin_cal_sizes))
        weighted_cal_loss = sum(
            sz * ls for sz, ls in zip(sel_eb.bin_cal_sizes, sel_eb.bin_cal_mean_loss)
        ) / float(total_cal_n)
        max_bin_crc = max(sel_eb.bin_cal_crc_risk) if sel_eb.bin_cal_crc_risk else 1.0
        eb_status = (
            "calibrated_all_bins_crc"
            if sel_eb.all_bins_qualified
            else f"partial_uncalibrated_{sel_eb.n_unqualified_bins}_of_{sel_eb.num_bins}_bins"
        )
        records.append(
            _assemble_record(
                method_family="PCA-TopL-EtaBin",
                method_label=f"PCA-TopL-EtaBin@a{a_str}",
                alpha_val=alpha,
                qualified=sel_eb.all_bins_qualified,
                cal_status=eb_status,
                param_kind="L_per_eta_bin",
                param_summary="L_bins=" + "/".join(str(v) for v in sel_eb.bin_tuned_L),
                tuned_lambda=None,
                tuned_L=None,
                tuned_margin=None,
                bin_meta=eb_meta,
                cal_mean_loss=weighted_cal_loss,
                cal_mean_recall=1.0 - weighted_cal_loss,
                cal_crc_risk=max_bin_crc,
                preds=preds_eb,
                cands=cands_eb,
            )
        )

        # 4. Constant-margin (s_i + m + fp16_slack >= tau_k(q) - 1e-6, same 32 seeds & slack)
        sel_cm = cm_sels[alpha]
        m_hat = float(sel_cm.selected_param)
        preds_cm, cands_cm = run_batch_fn_stream(
            batch_fn=lambda qb, vm, mv=m_hat: run_constant_margin_batch(
                x32_dev, pca_art, qb, vm, margin=mv, top_k=top_k, k0_seeds=k0_seeds, c32_cpu_cache=c32_cpu
            ),
            queries_dev=q_test_dev,
            batch_size=eval_bsz,
            top_k=top_k,
            db_keys_dev=db_keys_test_dev,
            q_starts_dev=q_starts_test_dev,
            selectivity=selectivity,
        )
        records.append(
            _assemble_record(
                method_family="Constant-margin",
                method_label=f"Constant-margin@a{a_str}",
                alpha_val=alpha,
                qualified=sel_cm.qualified,
                cal_status=sel_cm.calibration_status,
                param_kind="margin",
                param_summary=f"m={m_hat:.3f}",
                tuned_lambda=None,
                tuned_L=None,
                tuned_margin=m_hat,
                bin_meta=None,
                cal_mean_loss=sel_cm.cal_mean_loss,
                cal_mean_recall=sel_cm.cal_mean_recall,
                cal_crc_risk=sel_cm.cal_crc_risk,
                preds=preds_cm,
                cands=cands_cm,
                cal_max_loss_inc=float(cm_cal_diag["max_per_query_loss_increase"]),
                cal_num_loss_inc=int(cm_cal_diag["num_per_query_loss_increases"]),
            )
        )

    return records, etabin_diagnostics, parity_checks


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute exp01b: stronger CRC baselines for CSRP (no latency)")
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "experiments" / "configs" / "exp01b_baselines.yaml"),
        help="Path to declarative YAML config",
    )
    parser.add_argument("--datasets", nargs="*", default=None, help="Optional subset of dataset names")
    parser.add_argument("--seeds", nargs="*", type=int, default=None, help="Optional subset of seeds")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--resume", action="store_true", help="Resume from verified per-(dataset, seed) shards")
    parser.add_argument(
        "--output-tag",
        type=str,
        default="exp01b_baselines",
        help="Output filename stem in results/raw/ (must not collide with exp00 or exp01)",
    )
    args = parser.parse_args()

    protected_prefixes = ("exp00_baseline", "exp01_csrp_stage_a", "exp01_l_grid_check")
    if any(args.output_tag == p or args.output_tag.startswith(p + ".") for p in protected_prefixes):
        raise ValueError(f"Refusing to overwrite protected exp00/exp01 artifact stem: {args.output_tag}")

    cfg_path = Path(args.config)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested --device cuda, but torch.cuda.is_available() is False.")

    dev = torch.device(args.device)
    seeds = [int(s) for s in (args.seeds if args.seeds else cfg["seeds"])]
    selected_datasets = {
        k: v for k, v in cfg["datasets"].items() if (args.datasets is None or k in args.datasets)
    }
    if not selected_datasets:
        raise ValueError(f"No datasets matched --datasets={args.datasets}")

    lg_cfg = cfg["lambda_grid"]
    lambda_grid = build_lambda_grid(
        min_val=float(lg_cfg["min"]),
        max_val=float(lg_cfg["max"]),
        num_points=int(lg_cfg["num_points"]),
    )
    margin_grid = build_constant_margin_grid(cfg["constant_margin_grid"]["segments"])
    db_quantiles = [float(q) for q in cfg["eta_bins"]["db_quantiles"]]

    config_sha256 = _sha256_file(cfg_path)
    runner_sha256 = _sha256_file(Path(__file__))
    src_file_hashes, src_bundle_sha256 = collect_src_file_hashes()

    exp01_ref_path = ROOT / "results" / "raw" / "exp01_csrp_stage_a.json"
    exp01_csrp_lookup = _load_exp01_csrp_reference(exp01_ref_path) if dev.type == "cuda" else {}

    raw_dir = ROOT / "results" / "raw"
    shard_dir = raw_dir / f"{args.output_tag}_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    out_json = raw_dir / f"{args.output_tag}.json"
    out_csv = raw_dir / f"{args.output_tag}.csv"

    top_k = int(cfg["top_k"])
    rank_r = int(cfg["subspace_rank"])
    n_cal = int(cfg["n_cal_queries"])
    n_test = int(cfg["n_test_queries"])
    selectivities = [float(s) for s in cfg["filter_selectivities"]]

    all_records: list[dict[str, Any]] = []
    all_etabin_diag: list[dict[str, Any]] = []
    all_parity_checks: list[dict[str, Any]] = []
    split_provenance: list[dict[str, Any]] = []
    dataset_metadata: dict[str, Any] = {}

    def _build_top_payload(completed_pairs: int, total_pairs: int) -> dict[str, Any]:
        return {
            "experiment_id": str(cfg["experiment_id"]),
            "stage": "exp01b_stronger_baselines_recall_and_candidates_only",
            "latency_measured": False,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "config_path": cfg_path.resolve().relative_to(ROOT.resolve()).as_posix(),
            "config_sha256": config_sha256,
            "runner_sha256": runner_sha256,
            "src_bundle_sha256": src_bundle_sha256,
            "src_file_sha256": src_file_hashes,
            "exp01_reference_sha256": _sha256_file(exp01_ref_path) if exp01_ref_path.exists() else None,
            "margin_grid_num_points": int(margin_grid.size),
            "lambda_grid_num_points": int(lambda_grid.size),
            "environment": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "torch": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "device_used": str(dev),
                "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            },
            "progress": {
                "completed_dataset_seed_pairs": completed_pairs,
                "total_dataset_seed_pairs": total_pairs,
                "is_complete": completed_pairs == total_pairs,
            },
            "config": cfg,
            "dataset_metadata": dataset_metadata,
            "split_provenance": split_provenance,
            "etabin_diagnostics": all_etabin_diag,
            "exp01_csrp_parity_checks": all_parity_checks,
            "raw_records": all_records,
        }

    total_pairs = len(selected_datasets) * len(seeds)
    completed_pairs = 0

    for ds_name, ds_cfg in selected_datasets.items():
        print(f"\n=== [exp01b] Dataset: {ds_name} (N={ds_cfg['n_db']}, d={ds_cfg['dim']}) ===", flush=True)
        for seed in seeds:
            split = load_split(ds_name, ds_cfg, seed=seed, n_cal=n_cal, n_test=n_test, rank_r=rank_r)
            if ds_name not in dataset_metadata:
                dataset_metadata[ds_name] = split.metadata

            split_sha = _sha256_arrays(split.idx_db, split.idx_cal, split.idx_test)
            pool_sha = str(split.metadata.get("cached_pool_sha256", ""))
            shard_path = shard_dir / f"{ds_name}_seed{seed}.json"

            if args.resume and shard_path.exists():
                cached_shard = json.loads(shard_path.read_text(encoding="utf-8"))
                if (
                    cached_shard.get("config_sha256") == config_sha256
                    and cached_shard.get("runner_sha256") == runner_sha256
                    and cached_shard.get("src_bundle_sha256") == src_bundle_sha256
                    and cached_shard.get("split_indices_sha256") == split_sha
                    and cached_shard.get("cached_pool_sha256") == pool_sha
                ):
                    print(f"  [Resume] Loaded verified shard {shard_path.name}", flush=True)
                    all_records.extend(cached_shard["records"])
                    all_etabin_diag.extend(cached_shard.get("etabin_diagnostics", []))
                    all_parity_checks.extend(cached_shard.get("exp01_csrp_parity_checks", []))
                    split_provenance.append(cached_shard["split_info"])
                    completed_pairs += 1
                    _atomic_write_json(out_json, _build_top_payload(completed_pairs, total_pairs))
                    _atomic_write_csv(out_csv, all_records)
                    continue

            x32_dev = torch.from_numpy(split.x_db).to(device=dev, dtype=torch.float32)
            pca_art = build_subspace_artifacts(
                x32_dev,
                rank_r=rank_r,
                seed=seed,
                max_fit_samples=int(cfg["pca_fit_max_samples"]),
                use_random_projection=False,
            )

            # Fix 5-bin residual-norm edges strictly from database vectors X_db ONLY
            eta_db = compute_db_residual_norms_batched(x32_dev, pca_art.u_r)
            db_interior_edges, db_min_eta, db_max_eta = build_db_eta_bin_edges(eta_db, quantiles=db_quantiles)
            eta_cal = compute_query_residual_norms(split.q_cal, pca_art.u_r)
            eta_test = compute_query_residual_norms(split.q_test, pca_art.u_r)

            seed_records: list[dict[str, Any]] = []
            seed_eb_diag: list[dict[str, Any]] = []
            seed_parity: list[dict[str, Any]] = []

            for sel in selectivities:
                if sel >= 1.0:
                    pf_cal = None
                    pf_test = None
                else:
                    pf_cal = PredicateFilter.create(split.x_db.shape[0], n_cal, sel, seed=seed + 100)
                    pf_test = PredicateFilter.create(split.x_db.shape[0], n_test, sel, seed=seed + 200)

                gt_cal = compute_exact_ground_truth(
                    split.x_db, split.q_cal, top_k=top_k, pred_filter=pf_cal, device=str(dev.type)
                )
                gt_test, test_gaps = compute_gt_top_k_with_boundary_gaps(
                    split.x_db, split.q_test, top_k=top_k, pred_filter=pf_test, device=str(dev.type)
                )

                recs_sel, eb_sel, parity_sel = evaluate_exp01b_split_selectivity(
                    split=split,
                    selectivity=sel,
                    cfg=cfg,
                    lambda_grid=lambda_grid,
                    margin_grid=margin_grid,
                    x32_dev=x32_dev,
                    pca_art=pca_art,
                    eta_cal=eta_cal,
                    eta_test=eta_test,
                    db_interior_edges=db_interior_edges,
                    db_min_eta=db_min_eta,
                    db_max_eta=db_max_eta,
                    gt_cal=gt_cal,
                    gt_test=gt_test,
                    test_score_gaps_k_k1=test_gaps,
                    pfilter_cal=pf_cal,
                    pfilter_test=pf_test,
                    split_indices_sha256=split_sha,
                    exp01_csrp_lookup=exp01_csrp_lookup,
                )
                seed_records.extend(recs_sel)
                seed_eb_diag.extend(eb_sel)
                seed_parity.extend(parity_sel)

                for r in recs_sel:
                    print(
                        f"  seed={seed} sel={sel:.2f} a={r['alpha']:.2f} | {r['method_family']:<18} "
                        f"{r['param_summary']:<28} qual={str(r['calibration_qualified']):<5} "
                        f"rec={r['mean_recall']:.4f} comp={r['complete_set_rate']:.4f} "
                        f"etaD10={r['eta_decile_10_recall']:.4f} gap10={r['gap_hard_decile_recall']:.4f} "
                        f"cand={r['cand_mean']:.1f} b8={r['batch8_max_mean']:.1f} b32={r['batch32_max_mean']:.1f}",
                        flush=True,
                    )

            split_info = {
                "dataset": ds_name,
                "seed": seed,
                "n_db": int(split.x_db.shape[0]),
                "n_cal": int(split.q_cal.shape[0]),
                "n_test": int(split.q_test.shape[0]),
                "cached_pool_sha256": pool_sha,
                "split_indices_sha256": split_sha,
                "db_eta_interior_edges": [round(float(x), 6) for x in db_interior_edges.tolist()],
            }
            shard_payload = {
                "dataset": ds_name,
                "seed": seed,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "config_sha256": config_sha256,
                "runner_sha256": runner_sha256,
                "src_bundle_sha256": src_bundle_sha256,
                "cached_pool_sha256": pool_sha,
                "split_indices_sha256": split_sha,
                "split_info": split_info,
                "etabin_diagnostics": seed_eb_diag,
                "exp01_csrp_parity_checks": seed_parity,
                "records": seed_records,
            }
            _atomic_write_json(shard_path, shard_payload)

            all_records.extend(seed_records)
            all_etabin_diag.extend(seed_eb_diag)
            all_parity_checks.extend(seed_parity)
            split_provenance.append(split_info)
            completed_pairs += 1

            _atomic_write_json(out_json, _build_top_payload(completed_pairs, total_pairs))
            _atomic_write_csv(out_csv, all_records)
            print(
                f"  [Saved checkpoint {completed_pairs}/{total_pairs}] -> {shard_path.name} & {out_json.name}",
                flush=True,
            )

            del x32_dev, pca_art
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    print(f"\nCompleted exp01b: {len(all_records)} records written to {out_json} and {out_csv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
