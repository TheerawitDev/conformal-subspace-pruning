#!/usr/bin/env python3
"""Stage A Experiment Runner for Conformal Subspace-Residual Pruning (exp01_main.py).

Scope (Stage A ONLY — zero latency measurement):
  - Evaluates CSRP (Conformal Risk Control calibrated lambda in [0, 1]) against:
      1. PCA-TopL-CRC (MAIN BASELINE: Conformal Risk Control calibrated L)
      2. PCA-TopL-Emp (exp00-matched empirical mean-recall calibrated L)
      3. CS-Exact     (uncalibrated exact Cauchy-Schwarz anchor, lambda = 1.0)
  - Uses identical datasets, seeds, splits, rank r = 64, seed count k0 = 32, and
    deterministic predicate filters (seed + 100 for Q_cal, seed + 200 for Q_test)
    as exp00_baseline.py without modifying any exp00 code, config, or results.
  - Saves atomically after EVERY (dataset, seed) to per-seed shard files and updates
    top-level JSON/CSV outputs so an unexpected crash or reboot loses little.
  - Records SHA-256 hashes of config, runner, every file in experiments/src/,
    cached dataset pools, and deterministic split/filter indices.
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
    run_cs_exact_batch,
    run_subspace_fixed_L_batch,
)
from experiments.src.csrp import (  # noqa: E402
    CalibrationSelection,
    build_lambda_grid,
    calibrate_csrp_crc_verified,
    calibrate_pca_topl_both,
    candidate_dist_to_dict,
    run_batch_fn_stream,
    run_csrp_batch,
    summarize_candidate_distribution,
)
from experiments.src.datasets import DatasetSplit, PredicateFilter, load_split  # noqa: E402
from experiments.src.metrics import (  # noqa: E402
    GroundTruthMIPS,
    compute_exact_ground_truth,
    metrics_to_dict,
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
    fieldnames = list(rows[0].keys())
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _load_exp00_reference_lookup(exp00_path: Path) -> dict[tuple[str, int, float, str], dict[str, Any]]:
    """Load read-only exp00 GPU records (if present) solely to cross-verify CS-Exact and PCA-TopL-Emp parity."""
    if not exp00_path.exists():
        return {}
    payload = json.loads(exp00_path.read_text(encoding="utf-8"))
    lookup: dict[tuple[str, int, float, str], dict[str, Any]] = {}
    for row in payload.get("raw_records", []):
        if str(row.get("device")) != "cuda":
            continue
        key = (
            str(row["dataset"]),
            int(row["seed"]),
            round(float(row["selectivity"]), 4),
            str(row["method"]),
        )
        prev = lookup.get(key)
        if prev is None or int(row["batch_size"]) >= int(prev["batch_size"]):
            lookup[key] = row
    return lookup


def evaluate_split_selectivity(
    split: DatasetSplit,
    selectivity: float,
    cfg: dict[str, Any],
    lambda_grid: np.ndarray,
    x32_dev: torch.Tensor,
    pca_art: SubspaceArtifacts,
    gt_cal: GroundTruthMIPS,
    gt_test: GroundTruthMIPS,
    pfilter_cal: PredicateFilter | None,
    pfilter_test: PredicateFilter | None,
    split_indices_sha256: str,
    exp00_lookup: dict[tuple[str, int, float, str], dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Calibrate on Q_cal and evaluate once on Q_test for all alphas and methods."""
    dev = x32_dev.device
    dataset_name = split.name
    seed = split.seed
    n_db, dim = split.x_db.shape
    top_k = int(cfg["top_k"])
    rank_r = int(cfg["subspace_rank"])
    k0_seeds = int(cfg["seed_candidates_k0"])
    alphas = [float(a) for a in cfg["alphas"]]
    l_grid = [int(v) for v in cfg["candidate_L_grid"]]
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

    # 1. Strictly isolated calibration on Q_cal ONLY (Q_test is not passed into any calibration call)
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
    pca_emp_sels, pca_crc_sels, _, _ = calibrate_pca_topl_both(
        x32=x32_dev,
        x_db_np=split.x_db,
        sub_art=pca_art,
        q_cal_np=split.q_cal,
        gt_cal=gt_cal,
        l_grid=l_grid,
        alphas=alphas,
        batch_size=eval_bsz,
        top_k=top_k,
        db_keys_cal_dev=db_keys_cal_dev,
        q_starts_cal_dev=q_starts_cal_dev,
        selectivity=selectivity,
    )

    # 2. Single final evaluation on Q_test
    q_test_dev = torch.from_numpy(split.q_test).to(device=dev, dtype=torch.float32)
    q_res_norms_test = compute_query_residual_norms(split.q_test, pca_art.u_r)
    c32_cpu = pca_art.c16.to(torch.float32) if dev.type == "cpu" else None

    records: list[dict[str, Any]] = []
    parity_checks: list[dict[str, Any]] = []

    def _eval_test_once(
        method_family: str,
        method_label: str,
        alpha_val: float | None,
        cal_sel: CalibrationSelection | None,
        param_kind: str,
        param_val: float | int,
        batch_fn,
    ) -> dict[str, Any]:
        preds, cands = run_batch_fn_stream(
            batch_fn=batch_fn,
            queries_dev=q_test_dev,
            batch_size=eval_bsz,
            top_k=top_k,
            db_keys_dev=db_keys_test_dev,
            q_starts_dev=q_starts_test_dev,
            selectivity=selectivity,
        )
        ret_m = summarize_retrieval_metrics(
            pred_indices=preds,
            candidate_counts=cands,
            x_db=split.x_db,
            queries=split.q_test,
            gt=gt_test,
            query_residual_norms=q_res_norms_test,
        )
        cand_d = summarize_candidate_distribution(cands, gt_test.active_counts)
        ret_dict = metrics_to_dict(ret_m)
        cand_dict = candidate_dist_to_dict(cand_d)

        target_rec = round(1.0 - alpha_val, 6) if alpha_val is not None else 1.0
        below_target = bool(ret_m.mean_recall < target_rec) if alpha_val is not None else bool(ret_m.mean_recall < 1.0)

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
            "calibration_rule": cal_sel.rule if cal_sel is not None else "uncalibrated_exact_bound",
            "calibration_qualified": bool(cal_sel.qualified) if cal_sel is not None else True,
            "calibration_status": cal_sel.calibration_status if cal_sel is not None else "exact_uncalibrated",
            "param_kind": param_kind,
            "tuned_lambda": round(float(param_val), 6) if param_kind == "lambda" else None,
            "tuned_L": int(param_val) if param_kind == "L" else None,
            "cal_mean_loss": round(float(cal_sel.cal_mean_loss), 6) if cal_sel is not None else 0.0,
            "cal_mean_recall": round(float(cal_sel.cal_mean_recall), 6) if cal_sel is not None else 1.0,
            "cal_crc_risk": round(float(cal_sel.cal_crc_risk), 6) if cal_sel is not None else round(1.0 / (split.q_cal.shape[0] + 1.0), 6),
            "test_below_target": below_target,
            "mean_recall": ret_dict["mean_recall"],
            "complete_set_rate": ret_dict["complete_set_rate"],
            "hard_decile_mean_recall": ret_dict["hard_decile_mean_recall"],
            "hard_decile_p10_recall": ret_dict["hard_decile_p10_recall"],
            "p10_recall": ret_dict["p10_recall"],
            "p05_recall": ret_dict["p05_recall"],
            "min_recall": ret_dict["min_recall"],
            "mean_score_regret": ret_dict["mean_score_regret"],
            **cand_dict,
            "cal_max_per_query_loss_increase": (
                round(float(csrp_cal_diag["max_per_query_loss_increase"]), 8)
                if method_family == "CSRP"
                else 0.0
            ),
            "cal_num_per_query_loss_increases": (
                int(csrp_cal_diag["num_per_query_loss_increases"])
                if method_family == "CSRP"
                else 0
            ),
            "split_indices_sha256": split_indices_sha256,
            "pfilter_cal_sha256": pf_cal_sha,
            "pfilter_test_sha256": pf_test_sha,
        }
        return row

    # Evaluate CS-Exact (uncalibrated lambda = 1.0 anchor) and verify CSRP(lambda=1.0) bit-for-bit parity
    cs_exact_row = _eval_test_once(
        method_family="CS-Exact",
        method_label="CS-Exact",
        alpha_val=None,
        cal_sel=None,
        param_kind="lambda",
        param_val=1.0,
        batch_fn=lambda qb, vm: run_cs_exact_batch(
            x32_dev, pca_art, qb, vm, top_k=top_k, k0_seeds=k0_seeds, c32_cpu_cache=c32_cpu
        ),
    )
    csrp_lam1_preds, csrp_lam1_cands = run_batch_fn_stream(
        batch_fn=lambda qb, vm: run_csrp_batch(
            x32_dev, pca_art, qb, vm, lam=1.0, top_k=top_k, k0_seeds=k0_seeds, c32_cpu_cache=c32_cpu
        ),
        queries_dev=q_test_dev,
        batch_size=eval_bsz,
        top_k=top_k,
        db_keys_dev=db_keys_test_dev,
        q_starts_dev=q_starts_test_dev,
        selectivity=selectivity,
    )
    cs_exact_preds, cs_exact_cands = run_batch_fn_stream(
        batch_fn=lambda qb, vm: run_cs_exact_batch(
            x32_dev, pca_art, qb, vm, top_k=top_k, k0_seeds=k0_seeds, c32_cpu_cache=c32_cpu
        ),
        queries_dev=q_test_dev,
        batch_size=eval_bsz,
        top_k=top_k,
        db_keys_dev=db_keys_test_dev,
        q_starts_dev=q_starts_test_dev,
        selectivity=selectivity,
    )
    if not (np.array_equal(csrp_lam1_preds, cs_exact_preds) and np.array_equal(csrp_lam1_cands, cs_exact_cands)):
        raise RuntimeError(
            f"CSRP(lambda=1.0) failed exact parity with CS-Exact on {dataset_name} seed={seed} sel={selectivity}"
        )
    records.append(cs_exact_row)

    sel_key = round(float(selectivity), 4)
    if (dataset_name, seed, sel_key, "CS-Exact") in exp00_lookup:
        ref = exp00_lookup[(dataset_name, seed, sel_key, "CS-Exact")]
        parity_ok = (
            abs(float(cs_exact_row["mean_recall"]) - float(ref["mean_recall"])) <= 1e-6
            and abs(float(cs_exact_row["cand_mean"]) - float(ref["mean_candidates"])) <= 1e-3
        )
        if not parity_ok:
            raise RuntimeError(
                f"CS-Exact mismatch vs exp00_baseline.json on {dataset_name} seed={seed} sel={selectivity}: "
                f"got ({cs_exact_row['mean_recall']}, {cs_exact_row['cand_mean']}) vs "
                f"({ref['mean_recall']}, {ref['mean_candidates']})"
            )
        parity_checks.append(
            {
                "dataset": dataset_name,
                "seed": seed,
                "selectivity": float(selectivity),
                "method": "CS-Exact",
                "matched_exp00": True,
            }
        )

    # Evaluate CSRP, PCA-TopL-CRC (main baseline), and PCA-TopL-Emp (exp00 baseline) for each alpha
    for alpha in alphas:
        t_str = f"{1.0 - alpha:.2f}"
        a_str = f"{alpha:.2f}"

        sel_csrp = csrp_sels[alpha]
        lam_hat = float(sel_csrp.selected_param)
        records.append(
            _eval_test_once(
                method_family="CSRP",
                method_label=f"CSRP@a{a_str}",
                alpha_val=alpha,
                cal_sel=sel_csrp,
                param_kind="lambda",
                param_val=lam_hat,
                batch_fn=lambda qb, vm, lv=lam_hat: run_csrp_batch(
                    x32_dev, pca_art, qb, vm, lam=lv, top_k=top_k, k0_seeds=k0_seeds, c32_cpu_cache=c32_cpu
                ),
            )
        )

        sel_pca_crc = pca_crc_sels[alpha]
        l_crc = int(sel_pca_crc.selected_param)
        records.append(
            _eval_test_once(
                method_family="PCA-TopL-CRC",
                method_label=f"PCA-TopL-CRC@a{a_str}",
                alpha_val=alpha,
                cal_sel=sel_pca_crc,
                param_kind="L",
                param_val=l_crc,
                batch_fn=lambda qb, vm, lv=l_crc: run_subspace_fixed_L_batch(
                    x32_dev, pca_art, qb, vm, l_cand=lv, top_k=top_k, c32_cpu_cache=c32_cpu
                ),
            )
        )

        sel_pca_emp = pca_emp_sels[alpha]
        l_emp = int(sel_pca_emp.selected_param)
        emp_row = _eval_test_once(
            method_family="PCA-TopL-Emp",
            method_label=f"PCA-TopL-Emp@a{a_str}",
            alpha_val=alpha,
            cal_sel=sel_pca_emp,
            param_kind="L",
            param_val=l_emp,
            batch_fn=lambda qb, vm, lv=l_emp: run_subspace_fixed_L_batch(
                x32_dev, pca_art, qb, vm, l_cand=lv, top_k=top_k, c32_cpu_cache=c32_cpu
            ),
        )
        records.append(emp_row)

        exp00_pca_name = f"PCA-TopL@{t_str}"
        if (dataset_name, seed, sel_key, exp00_pca_name) in exp00_lookup:
            ref = exp00_lookup[(dataset_name, seed, sel_key, exp00_pca_name)]
            parity_ok = (
                int(emp_row["tuned_L"]) == int(ref["tuned_L"])
                and abs(float(emp_row["mean_recall"]) - float(ref["mean_recall"])) <= 1e-6
                and abs(float(emp_row["cand_mean"]) - float(ref["mean_candidates"])) <= 1e-3
            )
            if not parity_ok:
                raise RuntimeError(
                    f"PCA-TopL-Emp mismatch vs exp00 {exp00_pca_name} on {dataset_name} seed={seed} sel={selectivity}: "
                    f"got L={emp_row['tuned_L']}, rec={emp_row['mean_recall']} vs "
                    f"L={ref['tuned_L']}, rec={ref['mean_recall']}"
                )
            parity_checks.append(
                {
                    "dataset": dataset_name,
                    "seed": seed,
                    "selectivity": float(selectivity),
                    "method": f"PCA-TopL-Emp@a{a_str}=={exp00_pca_name}",
                    "matched_exp00": True,
                }
            )

    return records, parity_checks


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute exp01 Stage A: CSRP recall and candidate counts only")
    parser.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "experiments" / "configs" / "exp01_csrp.yaml"),
        help="Path to declarative YAML config",
    )
    parser.add_argument("--datasets", nargs="*", default=None, help="Optional subset of dataset names")
    parser.add_argument("--seeds", nargs="*", type=int, default=None, help="Optional subset of seeds")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Execution device (default: cuda)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from verified per-(dataset, seed) checkpoint shards if hashes match",
    )
    parser.add_argument(
        "--output-tag",
        type=str,
        default="exp01_csrp_stage_a",
        help="Output filename stem in results/raw/",
    )
    args = parser.parse_args()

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

    config_sha256 = _sha256_file(cfg_path)
    runner_sha256 = _sha256_file(Path(__file__))
    src_file_hashes, src_bundle_sha256 = collect_src_file_hashes()

    exp00_ref_path = ROOT / "results" / "raw" / "exp00_baseline.json"
    exp00_lookup = _load_exp00_reference_lookup(exp00_ref_path) if dev.type == "cuda" else {}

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
    all_parity_checks: list[dict[str, Any]] = []
    split_provenance: list[dict[str, Any]] = []
    dataset_metadata: dict[str, Any] = {}

    def _build_top_payload(completed_pairs: int, total_pairs: int) -> dict[str, Any]:
        return {
            "experiment_id": str(cfg["experiment_id"]),
            "stage": "stage_a_recall_and_candidates_only",
            "latency_measured": False,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "config_path": cfg_path.resolve().relative_to(ROOT.resolve()).as_posix(),
            "config_sha256": config_sha256,
            "runner_sha256": runner_sha256,
            "src_bundle_sha256": src_bundle_sha256,
            "src_file_sha256": src_file_hashes,
            "exp00_reference_sha256": _sha256_file(exp00_ref_path) if exp00_ref_path.exists() else None,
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
            "exp00_parity_checks": all_parity_checks,
            "raw_records": all_records,
        }

    total_pairs = len(selected_datasets) * len(seeds)
    completed_pairs = 0

    for ds_name, ds_cfg in selected_datasets.items():
        print(f"\n=== [Stage A] Dataset: {ds_name} (N={ds_cfg['n_db']}, d={ds_cfg['dim']}) ===", flush=True)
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
                    all_parity_checks.extend(cached_shard.get("exp00_parity_checks", []))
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

            seed_records: list[dict[str, Any]] = []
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
                gt_test = compute_exact_ground_truth(
                    split.x_db, split.q_test, top_k=top_k, pred_filter=pf_test, device=str(dev.type)
                )

                recs_sel, parity_sel = evaluate_split_selectivity(
                    split=split,
                    selectivity=sel,
                    cfg=cfg,
                    lambda_grid=lambda_grid,
                    x32_dev=x32_dev,
                    pca_art=pca_art,
                    gt_cal=gt_cal,
                    gt_test=gt_test,
                    pfilter_cal=pf_cal,
                    pfilter_test=pf_test,
                    split_indices_sha256=split_sha,
                    exp00_lookup=exp00_lookup,
                )
                seed_records.extend(recs_sel)
                seed_parity.extend(parity_sel)

                for r in recs_sel:
                    if r["alpha"] is not None:
                        p_str = (
                            f"lam={r['tuned_lambda']:.3f}"
                            if r["param_kind"] == "lambda"
                            else f"L={r['tuned_L']}"
                        )
                        print(
                            f"  seed={seed} sel={sel:.2f} a={r['alpha']:.2f} | {r['method']:<18} "
                            f"{p_str:<10} qual={str(r['calibration_qualified']):<5} "
                            f"rec={r['mean_recall']:.4f} hard={r['hard_decile_mean_recall']:.4f} "
                            f"cand_mean={r['cand_mean']:.1f} b8_max={r['batch8_max_mean']:.1f} "
                            f"b32_max={r['batch32_max_mean']:.1f}",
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
                "exp00_parity_checks": seed_parity,
                "records": seed_records,
            }
            _atomic_write_json(shard_path, shard_payload)

            all_records.extend(seed_records)
            all_parity_checks.extend(seed_parity)
            split_provenance.append(split_info)
            completed_pairs += 1

            # Save top-level JSON and CSV after EVERY (dataset, seed) so a crash loses little
            _atomic_write_json(out_json, _build_top_payload(completed_pairs, total_pairs))
            _atomic_write_csv(out_csv, all_records)
            print(
                f"  [Saved checkpoint {completed_pairs}/{total_pairs}] -> {shard_path.name} & {out_json.name}",
                flush=True,
            )

            del x32_dev, pca_art
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    print(f"\nCompleted exp01 Stage A: {len(all_records)} records written to {out_json} and {out_csv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
