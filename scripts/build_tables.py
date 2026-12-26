#!/usr/bin/env python3
"""Programmatic table & paired-statistics compiler reading ONLY /results/raw/* -> /results/tables/*.

Enforces GEMINI.md Step 2 & revised measurement rules:
  - Uses paired Student's t 95% confidence intervals for all across-seed conclusions.
  - Separates clean rankable comparisons (zero unstable runs) from comparisons that
    include >= 1 unstable run (reported separately alongside their clean-seed subset).
  - Excludes GPU batch-size 1 from method rankings, labeling it CPU-enqueue-overhead-limited
    and reporting both enqueue and total latency.
  - States locked GPU clock targets and observed clock ranges explicitly.
  - Audits PCA-TopL@0.99 vs PCA-TopL@0.95 candidate-monotonicity pairs (L_0.99 > L_0.95)
    and logs every retry and unstable attempt.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.stats_tests import holm_bonferroni, paired_comparison, to_dict  # noqa: E402

RAW_DIR = ROOT / "results" / "raw"
TABLES_DIR = ROOT / "results" / "tables"


def _classify_paired_t(comp_dict: dict[str, Any]) -> tuple[bool, str]:
    low = float(comp_dict["ci95_low"])
    high = float(comp_dict["ci95_high"])
    excludes_zero = (high < 0.0) or (low > 0.0)
    direction = (
        "faster_than_ref"
        if high < 0.0
        else ("slower_than_ref" if low > 0.0 else "indistinguishable_within_95t_ci")
    )
    return excludes_zero, direction


def _audit_pca_monotonicity(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_key = {
        (r["dataset"], int(r["seed"]), r["device"], float(r["selectivity"]), int(r["batch_size"]), r["method"]): r
        for r in records
    }
    pairs: list[dict[str, Any]] = []
    for k, r99 in sorted(by_key.items()):
        if k[5] != "PCA-TopL@0.99":
            continue
        r95 = by_key.get((*k[:5], "PCA-TopL@0.95"))
        if r95 is None:
            continue
        l95 = int(r95["tuned_L"])
        l99 = int(r99["tuned_L"])
        if l99 <= l95:
            continue
        lat95 = float(r95["latency_us_median"])
        lat99 = float(r99["latency_us_median"])
        iqr95 = float(r95.get("latency_us_iqr", 0.0))
        iqr99 = float(r99.get("latency_us_iqr", 0.0))
        combined_iqr_noise = math.hypot(iqr95, iqr99)
        # Fallback minimal floor of 2% of lat95 if single-pass/zero-IQR synthetic test
        noise_band = max(combined_iqr_noise, 0.02 * lat95)
        delta_99_minus_95 = lat99 - lat95
        raw_inverted = delta_99_minus_95 < 0.0
        inverted_beyond_noise = delta_99_minus_95 < -noise_band
        is_gpu_b1 = (k[2] == "cuda" and k[4] == 1)

        pairs.append(
            {
                "dataset": k[0],
                "seed": k[1],
                "device": k[2],
                "selectivity": k[3],
                "batch_size": k[4],
                "regime": "gpu_b1_cpu_overhead_limited" if is_gpu_b1 else f"{k[2]}_rankable",
                "L_095": l95,
                "L_099": l99,
                "latency_095_us": round(lat95, 3),
                "latency_099_us": round(lat99, 3),
                "iqr_095_us": round(iqr95, 3),
                "iqr_099_us": round(iqr99, 3),
                "enqueue_095_us": round(float(r95.get("enqueue_us_median", lat95)), 3),
                "enqueue_099_us": round(float(r99.get("enqueue_us_median", lat99)), 3),
                "delta_099_minus_095_us": round(delta_99_minus_95, 3),
                "combined_iqr_noise_us": round(noise_band, 3),
                "raw_faster_at_099": raw_inverted,
                "faster_at_099_beyond_noise": inverted_beyond_noise,
                "any_unstable": bool(r95["timing_unstable"] or r99["timing_unstable"]),
            }
        )

    gpu_b8_32 = [p for p in pairs if p["device"] == "cuda" and p["batch_size"] in (8, 32)]
    gpu_b1 = [p for p in pairs if p["device"] == "cuda" and p["batch_size"] == 1]
    cpu_all = [p for p in pairs if p["device"] == "cpu"]
    return {
        "total_pairs_L99_gt_L95": len(pairs),
        "raw_inversions_total": sum(1 for p in pairs if p["raw_faster_at_099"]),
        "beyond_noise_inversions_total": sum(1 for p in pairs if p["faster_at_099_beyond_noise"]),
        "gpu_b8_b32_total": len(gpu_b8_32),
        "gpu_b8_b32_raw_inversions": sum(1 for p in gpu_b8_32 if p["raw_faster_at_099"]),
        "gpu_b8_b32_beyond_noise_inversions": sum(1 for p in gpu_b8_32 if p["faster_at_099_beyond_noise"]),
        "gpu_b1_cpu_limited_total": len(gpu_b1),
        "gpu_b1_cpu_limited_raw_inversions": sum(1 for p in gpu_b1 if p["raw_faster_at_099"]),
        "cpu_total": len(cpu_all),
        "cpu_raw_inversions": sum(1 for p in cpu_all if p["raw_faster_at_099"]),
        "cpu_beyond_noise_inversions": sum(1 for p in cpu_all if p["faster_at_099_beyond_noise"]),
        "pairs": pairs,
    }


def build_exp00_artifacts(stem: str = "exp00_baseline") -> dict[str, Any]:
    raw_json = RAW_DIR / f"{stem}.json"
    forensics_json = RAW_DIR / f"{stem}_fp32_forensics.json"
    if not raw_json.exists():
        raise FileNotFoundError(f"Missing raw baseline log: {raw_json}")

    payload = json.loads(raw_json.read_text(encoding="utf-8"))
    forensics = (
        json.loads(forensics_json.read_text(encoding="utf-8"))
        if forensics_json.exists()
        else {"total_exact_method_discrepancy_events": 0, "events": []}
    )

    records: list[dict[str, Any]] = payload["raw_records"]
    agg_summary: list[dict[str, Any]] = payload["aggregated_summary"]
    all_attempts: list[dict[str, Any]] = payload.get("all_timing_attempts", [])
    clock_policy: dict[str, Any] = payload.get("gpu_clock_policy", {})
    recall_reuse_info: dict[str, Any] = payload.get("recall_reuse", {"enabled": False})

    # Group raw records by (dataset, device, selectivity, batch_size, method) sorted by seed
    by_cell_method: dict[tuple, list[dict[str, Any]]] = {}
    cells: set[tuple] = set()
    for r in records:
        cell = (r["dataset"], r["device"], float(r["selectivity"]), int(r["batch_size"]))
        cells.add(cell)
        by_cell_method.setdefault((*cell, r["method"]), []).append(r)

    for k in by_cell_method:
        by_cell_method[k].sort(key=lambda x: int(x["seed"]))

    clean_paired_comparisons: list[dict[str, Any]] = []
    unstable_paired_comparisons: list[dict[str, Any]] = []
    b1_unranked_summaries: list[dict[str, Any]] = []
    all_paired_comparisons: list[dict[str, Any]] = []

    for ds, dev, sel, bsz in sorted(cells):
        is_gpu_b1 = (dev == "cuda" and bsz == 1)
        ref_methods = ["Exact-FP32"] + (["Exact-FP16"] if dev == "cuda" else [])
        cell_methods = sorted({k[4] for k in by_cell_method if k[:4] == (ds, dev, sel, bsz)})

        for ref_m in ref_methods:
            ref_rows = by_cell_method.get((ds, dev, sel, bsz, ref_m), [])
            if len(ref_rows) < 2:
                continue
            ref_seeds = [int(x["seed"]) for x in ref_rows]
            ref_lat = [float(x["latency_us_median"]) for x in ref_rows]

            raw_ps: list[float] = []
            temp_entries: list[dict[str, Any]] = []
            for cand_m in cell_methods:
                if cand_m == ref_m:
                    continue
                cand_rows = by_cell_method.get((ds, dev, sel, bsz, cand_m), [])
                if [int(x["seed"]) for x in cand_rows] != ref_seeds:
                    continue
                cand_lat = [float(x["latency_us_median"]) for x in cand_rows]
                comp = paired_comparison(cand_lat, ref_lat, n_boot=10000, alpha=0.05, seed=20261224)
                comp_d = to_dict(comp)
                ratios = [r_val / max(c_val, 1e-9) for r_val, c_val in zip(ref_lat, cand_lat)]

                pair_unstable_flags = [
                    bool(cr["timing_unstable"] or rr["timing_unstable"])
                    for cr, rr in zip(cand_rows, ref_rows)
                ]
                n_unstable_pairs = sum(1 for u in pair_unstable_flags if u)
                includes_unstable = n_unstable_pairs > 0

                if is_gpu_b1:
                    ci_excludes_zero = False
                    direction = "not_ranked_cpu_overhead_limited_b1"
                else:
                    ci_excludes_zero, direction = _classify_paired_t(comp_d)

                # Compute clean-seeds-only paired-t comparison whenever unstable runs occurred
                clean_subset_stats: dict[str, Any] | None = None
                if includes_unstable and not is_gpu_b1:
                    clean_cand = [c for c, u in zip(cand_lat, pair_unstable_flags) if not u]
                    clean_ref = [r for r, u in zip(ref_lat, pair_unstable_flags) if not u]
                    if len(clean_cand) >= 2:
                        c_comp = to_dict(paired_comparison(clean_cand, clean_ref, n_boot=2000, alpha=0.05, seed=20261224))
                        _, c_dir = _classify_paired_t(c_comp)
                        clean_subset_stats = {
                            "n_clean_pairs": len(clean_cand),
                            "mean_delta": c_comp["mean_delta"],
                            "sd_delta": c_comp["sd_delta"],
                            "ci95_low": c_comp["ci95_low"],
                            "ci95_high": c_comp["ci95_high"],
                            "conclusion": c_dir,
                        }
                    else:
                        clean_subset_stats = {
                            "n_clean_pairs": len(clean_cand),
                            "mean_delta": None,
                            "sd_delta": None,
                            "ci95_low": None,
                            "ci95_high": None,
                            "conclusion": "insufficient_clean_pairs",
                        }

                entry: dict[str, Any] = {
                    "dataset": ds,
                    "device": dev,
                    "selectivity": sel,
                    "batch_size": bsz,
                    "candidate_method": cand_m,
                    "reference_method": ref_m,
                    "rankable_latency": not is_gpu_b1,
                    "includes_unstable_runs": includes_unstable,
                    "n_unstable_pairs": n_unstable_pairs,
                    "n_clean_pairs": len(ref_rows) - n_unstable_pairs,
                    "ci_method": "paired_student_t_95",
                    "speedup_ratio_mean": round(float(sum(ratios) / len(ratios)), 4),
                    "speedup_ratio_min": round(float(min(ratios)), 4),
                    "speedup_ratio_max": round(float(max(ratios)), 4),
                    "ci95_excludes_zero": ci_excludes_zero,
                    "conclusion": direction,
                    "clean_only_subset": clean_subset_stats,
                    **comp_d,
                }
                raw_ps.append(comp.ttest_p)
                temp_entries.append(entry)

            adj_ps = holm_bonferroni(raw_ps)
            for ent, ap in zip(temp_entries, adj_ps):
                ent["ttest_p_holm"] = round(float(ap), 6)
                all_paired_comparisons.append(ent)
                if not ent["rankable_latency"]:
                    b1_unranked_summaries.append(ent)
                elif ent["includes_unstable_runs"]:
                    unstable_paired_comparisons.append(ent)
                else:
                    clean_paired_comparisons.append(ent)

    # Telemetry, clock-floor & retry audit
    gpu_records = [r for r in records if r["device"] == "cuda"]
    accepted_gpu_records = [r for r in gpu_records if not r["timing_unstable"]]
    gpu_b8_32_records = [r for r in gpu_records if int(r["batch_size"]) in (8, 32)]
    gpu_b8_32_unstable = [r for r in gpu_b8_32_records if r["timing_unstable"]]

    min_ref_sm = int(clock_policy.get("min_ref_sm_clock_mhz", 1950))
    min_ref_mem = int(clock_policy.get("min_ref_mem_clock_mhz", 7900))
    low_clock_accepted = [
        r
        for r in accepted_gpu_records
        if (r.get("gpu_sm_clock_mhz_min") is not None and int(r["gpu_sm_clock_mhz_min"]) < min_ref_sm)
        or (r.get("gpu_mem_clock_mhz_min") is not None and int(r["gpu_mem_clock_mhz_min"]) < min_ref_mem)
    ]

    unstable_records = [
        {
            "dataset": r["dataset"],
            "seed": r["seed"],
            "device": r["device"],
            "selectivity": r["selectivity"],
            "batch_size": r["batch_size"],
            "method": r["method"],
            "attempt_count": r.get("attempt_count", 1),
            "selected_attempt_label": r.get("selected_attempt_label", "n/a"),
            "latency_us_median": r["latency_us_median"],
            "latency_us_iqr": r["latency_us_iqr"],
            "gpu_sm_clock_mhz_min": r.get("gpu_sm_clock_mhz_min"),
            "gpu_sm_clock_mhz_max": r.get("gpu_sm_clock_mhz_max"),
            "gpu_mem_clock_mhz_min": r.get("gpu_mem_clock_mhz_min"),
            "gpu_mem_clock_mhz_max": r.get("gpu_mem_clock_mhz_max"),
            "unstable_reasons": r["unstable_reasons"],
        }
        for r in records
        if r["timing_unstable"]
    ]
    retried_records = [
        {
            "dataset": r["dataset"],
            "seed": r["seed"],
            "device": r["device"],
            "selectivity": r["selectivity"],
            "batch_size": r["batch_size"],
            "method": r["method"],
            "attempt_count": r.get("attempt_count", 1),
            "selected_attempt_index": r.get("selected_attempt_index", 1),
            "selected_attempt_label": r.get("selected_attempt_label", ""),
            "final_timing_unstable": r["timing_unstable"],
        }
        for r in records
        if int(r.get("retries_used", 0)) > 0
    ]
    uncalibrated_records = [
        {
            "dataset": r["dataset"],
            "seed": r["seed"],
            "device": r["device"],
            "selectivity": r["selectivity"],
            "batch_size": r["batch_size"],
            "method": r["method"],
            "tuned_L": r["tuned_L"],
            "cal_recall": r["cal_recall"],
            "calibration_target": r["calibration_target"],
        }
        for r in records
        if not r["calibration_met_target"]
    ]

    pca_monotonicity = _audit_pca_monotonicity(records)

    telemetry_overview = {
        "total_records": len(records),
        "total_timing_attempts": len(all_attempts) if all_attempts else len(records),
        "records_with_retries": len(retried_records),
        "recovered_on_retry_count": sum(1 for r in retried_records if not r["final_timing_unstable"]),
        "gpu_records": len(gpu_records),
        "cpu_records": len(records) - len(gpu_records),
        "unstable_record_count": len(unstable_records),
        "gpu_b8_b32_record_count": len(gpu_b8_32_records),
        "gpu_b8_b32_unstable_count": len(gpu_b8_32_unstable),
        "gpu_b8_b32_unstable_fraction": round(len(gpu_b8_32_unstable) / max(1, len(gpu_b8_32_records)), 4),
        "accepted_gpu_low_clock_violations": len(low_clock_accepted),
        "uncalibrated_record_count": len(uncalibrated_records),
        "gpu_clock_lock_mode": clock_policy.get("lock_mode", "unspecified"),
        "gpu_sm_clock_lock_target_mhz": clock_policy.get("sm_clock_lock_target_mhz"),
        "gpu_mem_clock_lock_target_mhz": clock_policy.get("mem_clock_lock_target_mhz"),
        "gpu_min_ref_sm_clock_mhz": min_ref_sm,
        "gpu_min_ref_mem_clock_mhz": min_ref_mem,
        "gpu_temp_c_global_min": min((r["gpu_temp_c_min"] for r in gpu_records if r.get("gpu_temp_c_min") is not None), default=None),
        "gpu_temp_c_global_max": max((r["gpu_temp_c_max"] for r in gpu_records if r.get("gpu_temp_c_max") is not None), default=None),
        "gpu_sm_clock_mhz_global_min": min((r["gpu_sm_clock_mhz_min"] for r in gpu_records if r.get("gpu_sm_clock_mhz_min") is not None), default=None),
        "gpu_sm_clock_mhz_global_max": max((r["gpu_sm_clock_mhz_max"] for r in gpu_records if r.get("gpu_sm_clock_mhz_max") is not None), default=None),
        "gpu_mem_clock_mhz_global_min": min((r["gpu_mem_clock_mhz_min"] for r in gpu_records if r.get("gpu_mem_clock_mhz_min") is not None), default=None),
        "gpu_mem_clock_mhz_global_max": max((r["gpu_mem_clock_mhz_max"] for r in gpu_records if r.get("gpu_mem_clock_mhz_max") is not None), default=None),
        "accepted_gpu_sm_clock_mhz_min": min((r["gpu_sm_clock_mhz_min"] for r in accepted_gpu_records if r.get("gpu_sm_clock_mhz_min") is not None), default=None),
        "accepted_gpu_sm_clock_mhz_max": max((r["gpu_sm_clock_mhz_max"] for r in accepted_gpu_records if r.get("gpu_sm_clock_mhz_max") is not None), default=None),
        "accepted_gpu_mem_clock_mhz_min": min((r["gpu_mem_clock_mhz_min"] for r in accepted_gpu_records if r.get("gpu_mem_clock_mhz_min") is not None), default=None),
        "accepted_gpu_mem_clock_mhz_max": max((r["gpu_mem_clock_mhz_max"] for r in accepted_gpu_records if r.get("gpu_mem_clock_mhz_max") is not None), default=None),
        "gpu_power_w_global_max": max((r["gpu_power_w_max"] for r in gpu_records if r.get("gpu_power_w_max") is not None), default=None),
    }

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    summary_out = TABLES_DIR / f"{stem}_summary.json"
    md_out = TABLES_DIR / f"{stem}_tables.md"

    compiled = {
        "source_raw_json": str(raw_json.relative_to(ROOT)) if raw_json.is_relative_to(ROOT) else str(raw_json),
        "source_runner_sha256": payload.get("runner_sha256", payload.get("script_sha256")),
        "source_script_sha256": payload.get("script_sha256"),
        "src_bundle_sha256": payload.get("src_bundle_sha256"),
        "src_file_sha256": payload.get("src_file_sha256", {}),
        "gpu_clock_policy": clock_policy,
        "recall_reuse": recall_reuse_info,
        "environment": payload.get("environment", {}),
        "dataset_metadata": payload.get("dataset_metadata", {}),
        "telemetry_and_calibration_overview": telemetry_overview,
        "pca_monotonicity_audit": pca_monotonicity,
        "retried_records": retried_records,
        "unstable_records": unstable_records,
        "uncalibrated_records": uncalibrated_records,
        "forensic_ulp_events": forensics.get("events", []),
        "aggregated_summary": agg_summary,
        "paired_comparisons": all_paired_comparisons,
        "clean_paired_comparisons": clean_paired_comparisons,
        "unstable_paired_comparisons": unstable_paired_comparisons,
        "b1_unranked_summaries": b1_unranked_summaries,
    }
    summary_out.write_text(json.dumps(compiled, indent=2), encoding="utf-8")

    # Build Markdown tables directly from compiled numbers
    sm_lock = telemetry_overview["gpu_sm_clock_lock_target_mhz"]
    mem_lock = telemetry_overview["gpu_mem_clock_lock_target_mhz"]
    env_info = payload.get("environment", {})
    lines: list[str] = [
        f"# Programmatic Baseline Tables (`{stem}`)",
        "",
        f"- **Source Artifact:** `results/raw/{stem}.json` (`{len(records)}` primary records; `{telemetry_overview['total_timing_attempts']}` total labeled attempts)",
        f"- **Forensic Artifact:** `results/raw/{stem}_fp32_forensics.json` (`{len(forensics.get('events', []))}` exact-method ULP events)",
        f"- **Code Provenance:** runner SHA256 `{str(compiled['source_runner_sha256'])[:16]}...`, `experiments/src` bundle SHA256 `{str(compiled['src_bundle_sha256'])[:16]}...` (`{len(compiled['src_file_sha256'])}` hashed module files).",
        f"- **Recall Provenance:** `recall_reused = {recall_reuse_info.get('enabled', False)}`"
        + (f" (from `{recall_reuse_info.get('source_path')}`, SHA256 `{str(recall_reuse_info.get('source_sha256'))[:16]}...`)" if recall_reuse_info.get("enabled") else " (evaluated fresh on all 1,024 test queries)"),
        f"- **Locked GPU Clock Policy (NOT Default Boost):** Latency was measured under Administrator-locked GPU clocks (`{sm_lock} MHz` SM / `{mem_lock} MHz` memory; acceptance reference floor `SM >= {min_ref_sm} MHz`, `memory >= {min_ref_mem} MHz`), not default dynamic GPU boost. Host dispatch thread pinned: `{env_info.get('host_thread_pinned')}` (mask `{env_info.get('host_requested_affinity_mask_hex')}`, logical CPU `{env_info.get('host_confirmed_logical_cpu')}`).",
        f"- **Observed Telemetry & Retries:** Accepted GPU SM clocks `{telemetry_overview['accepted_gpu_sm_clock_mhz_min']}–{telemetry_overview['accepted_gpu_sm_clock_mhz_max']} MHz`, memory clocks `{telemetry_overview['accepted_gpu_mem_clock_mhz_min']}–{telemetry_overview['accepted_gpu_mem_clock_mhz_max']} MHz` (`{telemetry_overview['accepted_gpu_low_clock_violations']}` low-clock violations in accepted runs); global GPU SM clocks `{telemetry_overview['gpu_sm_clock_mhz_global_min']}–{telemetry_overview['gpu_sm_clock_mhz_global_max']} MHz`, temp `{telemetry_overview['gpu_temp_c_global_min']}–{telemetry_overview['gpu_temp_c_global_max']} °C`, peak power `{telemetry_overview['gpu_power_w_global_max']} W`. Retries triggered on `{telemetry_overview['records_with_retries']}` runs (`{telemetry_overview['recovered_on_retry_count']}` recovered cleanly); final unstable runs: `{telemetry_overview['unstable_record_count']}/{len(records)}` overall (`{telemetry_overview['gpu_b8_b32_unstable_count']}/{telemetry_overview['gpu_b8_b32_record_count']} = {telemetry_overview['gpu_b8_b32_unstable_fraction']*100:.1f}%` at GPU `B ∈ {{8, 32}}`).",
        "- **GPU `B = 1` Overhead Policy:** At `batch_size = 1` on GPU, total latency closely tracks Python/WDDM host kernel-enqueue latency (`Enqueue Med µs/q` vs `Total Med µs/q`); GPU `B = 1` rows are labeled `cpu_overhead_limited_do_not_rank` and excluded from GPU method rankings.",
        "",
        "## 1. Dataset Spectral Summary",
        "",
        "| Dataset | `N_db` | `d` | Uncentered Eff. Rank | Top-64 Energy | Mean-Vector Energy (`||mu||^2 / E[||x||^2]`) | Centered Eff. Rank | Centered Top-64 Energy |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for ds_name, meta in payload.get("dataset_metadata", {}).items():
        n_db_val = next((r["n_db"] for r in records if r["dataset"] == ds_name), meta.get("pool_rows"))
        lines.append(
            f"| `{ds_name}` | `{n_db_val}` | `{meta['dim']}` | `{meta['effective_rank']:.3f}` | "
            f"`{meta.get('top_64_energy_ratio', 0.0):.5f}` | `{meta.get('mean_vector_energy_ratio', 0.0):.5f}` | "
            f"`{meta.get('effective_rank_centered', 0.0):.3f}` | `{meta.get('top_64_energy_ratio_centered', 0.0):.5f}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Aggregated Baseline Metrics (Locked Clocks; Enqueue & Total Median / IQR & Mean / SD)",
            "",
            "| Device | `σ` | `B` | Dataset | Method | `Q/pass` | Enqueue Med `µs/q` | Total Seed-Med (`Seed-IQR` / `Pass-IQR`) `µs/q` | Total Mean (`±SD`) `µs/q` | Stage1 / Select / Gather / Rerank `µs/q` | `Recall@10` Mean (`±SD`) | Hard-10% Recall | Cands `L` (`L/N_act`) | Fit / Cal `ms` | Unstable / Retries / Cal-OK |",
            "| :--- | :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for a in agg_summary:
        b1_tag = " *(CPU-limited)*" if not a.get("rankable_latency", True) else ""
        q_per_pass = a.get("queries_per_pass", a["n_queries_timed"])
        enq_med = a.get("enqueue_us_median_median", 0.0)
        retries_tot = a.get("total_retries_used", 0)
        lines.append(
            f"| `{a['device']}` | `{a['selectivity']}` | `{a['batch_size']}` | `{a['dataset']}` | `{a['method']}`{b1_tag} | "
            f"`{q_per_pass}` | `{enq_med:.1f}` | `{a['latency_us_median_median']:.1f}` (`{a['latency_us_median_iqr']:.1f}` / `{a['latency_us_iqr_median']:.1f}`) | "
            f"`{a['latency_us_median_mean']:.1f} ± {a['latency_us_median_sd']:.1f}` | "
            f"`{a['stage1_scan_us_per_q_median']:.1f}` / `{a['candidate_select_us_per_q_median']:.1f}` / "
            f"`{a['gather_us_per_q_median']:.1f}` / `{a['rerank_us_per_q_median']:.1f}` | "
            f"`{a['mean_recall_mean']:.6f} ± {a['mean_recall_sd']:.6f}` | `{a['hard_decile_mean_recall_mean']:.4f}` | "
            f"`{a['mean_candidates_mean']:.1f}` (`{a['candidate_ratio_mean']:.4f}`) | "
            f"`{a['index_fit_ms_mean']:.1f}` / `{a['cal_tune_ms_mean']:.1f}` | "
            f"`{a['n_unstable_runs']}/{a['n_seeds']}` / `{retries_tot}` / `{a['n_calibrated_seeds']}/{a['n_seeds']}` |"
        )

    lines.extend(
        [
            "",
            "## 3A. Clean Paired Across-Seed Latency Comparisons (Zero Unstable Runs; 95% Paired-`t` CI)",
            "",
        ]
    )
    if clean_paired_comparisons:
        lines.extend(
            [
                "| Device | `σ` | `B` | Dataset | Candidate vs. Reference | `n` (`df`) | Mean `Δ` (`±SD`) `µs/q` | 95% Paired-`t` CI `µs/q` | Speedup Ratio (min–max) | Cohen's `d_z` | Holm `p_t` | Conclusion |",
                "| :--- | :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
            ]
        )
        for pc in clean_paired_comparisons:
            lines.append(
                f"| `{pc['device']}` | `{pc['selectivity']}` | `{pc['batch_size']}` | `{pc['dataset']}` | "
                f"`{pc['candidate_method']}` vs `{pc['reference_method']}` | `{pc['n_pairs']}` (`{pc['df']}`) | "
                f"`{pc['mean_delta']:+.1f} ± {pc['sd_delta']:.1f}` | "
                f"`[{pc['ci95_low']:+.1f}, {pc['ci95_high']:+.1f}]` | "
                f"`{pc['speedup_ratio_mean']:.2f}x` (`{pc['speedup_ratio_min']:.2f}–{pc['speedup_ratio_max']:.2f}x`) | "
                f"`{pc['cohens_dz']:+.2f}` | `{pc['ttest_p_holm']:.4f}` | `{pc['conclusion']}` |"
            )
    else:
        lines.append("_No multi-seed clean rankable paired comparisons available (e.g., single-seed pilot or all cells had unstable runs)._")

    lines.extend(
        [
            "",
            "## 3B. Paired Comparisons Including Unstable Runs (Reported Separately; 95% Paired-`t` CI)",
            "",
        ]
    )
    if unstable_paired_comparisons:
        lines.extend(
            [
                "| Device | `σ` | `B` | Dataset | Candidate vs. Reference | Unstable / Total | All-Seeds Mean `Δ` (`±SD`) | All-Seeds 95% Paired-`t` CI | All-Seeds Conclusion | Clean-Subset (`n_clean`) 95% Paired-`t` CI & Conclusion |",
                "| :--- | :---: | :---: | :--- | :--- | :---: | :---: | :---: | :--- | :--- |",
            ]
        )
        for pc in unstable_paired_comparisons:
            cs = pc.get("clean_only_subset") or {}
            if cs.get("ci95_low") is not None:
                cs_str = f"`n={cs['n_clean_pairs']}`: `[{cs['ci95_low']:+.1f}, {cs['ci95_high']:+.1f}]` (`{cs['conclusion']}`)"
            else:
                cs_str = f"`n={cs.get('n_clean_pairs', 0)}` (`insufficient_clean_pairs`)"
            lines.append(
                f"| `{pc['device']}` | `{pc['selectivity']}` | `{pc['batch_size']}` | `{pc['dataset']}` | "
                f"`{pc['candidate_method']}` vs `{pc['reference_method']}` | `{pc['n_unstable_pairs']}/{pc['n_pairs']}` | "
                f"`{pc['mean_delta']:+.1f} ± {pc['sd_delta']:.1f}` | "
                f"`[{pc['ci95_low']:+.1f}, {pc['ci95_high']:+.1f}]` | `{pc['conclusion']}` | {cs_str} |"
            )
    else:
        lines.append("_Zero rankable paired comparisons contained unstable runs._")

    lines.extend(
        [
            "",
            "## 3C. GPU `B = 1` Host-Enqueue-Limited Timing Summary (Not Ranked)",
            "",
        ]
    )
    if b1_unranked_summaries:
        lines.extend(
            [
                "| Dataset | Candidate vs. Reference | Mean `Δ` (`±SD`) `µs/q` | 95% Paired-`t` CI `µs/q` | Unstable Pairs | Status |",
                "| :--- | :--- | :---: | :---: | :---: | :--- |",
            ]
        )
        for pc in b1_unranked_summaries:
            lines.append(
                f"| `{pc['dataset']}` | `{pc['candidate_method']}` vs `{pc['reference_method']}` | "
                f"`{pc['mean_delta']:+.1f} ± {pc['sd_delta']:.1f}` | "
                f"`[{pc['ci95_low']:+.1f}, {pc['ci95_high']:+.1f}]` | "
                f"`{pc['n_unstable_pairs']}/{pc['n_pairs']}` | `{pc['conclusion']}` |"
            )
    else:
        lines.append("_No multi-seed GPU B=1 paired deltas (single-seed pilot; see Section 2 for B=1 enqueue vs. total times)._")

    lines.extend(
        [
            "",
            "## 4. `PCA-TopL@0.99` vs. `PCA-TopL@0.95` Candidate-Monotonicity Audit (`L_0.99 > L_0.95`)",
            "",
            f"- **GPU `B ∈ {{8, 32}}` (rankable):** `{pca_monotonicity['gpu_b8_b32_raw_inversions']}/{pca_monotonicity['gpu_b8_b32_total']}` raw inversions (`{pca_monotonicity['gpu_b8_b32_beyond_noise_inversions']}/{pca_monotonicity['gpu_b8_b32_total']}` beyond pass-IQR noise).",
            f"- **CPU `B ∈ {{1, 32}}` (rankable):** `{pca_monotonicity['cpu_raw_inversions']}/{pca_monotonicity['cpu_total']}` raw inversions (`{pca_monotonicity['cpu_beyond_noise_inversions']}/{pca_monotonicity['cpu_total']}` beyond pass-IQR noise).",
            f"- **GPU `B = 1` (CPU-overhead-limited, unranked):** `{pca_monotonicity['gpu_b1_cpu_limited_raw_inversions']}/{pca_monotonicity['gpu_b1_cpu_limited_total']}` raw inversions.",
            "",
        ]
    )
    inv_rows = [p for p in pca_monotonicity["pairs"] if p["raw_faster_at_099"]]
    if inv_rows:
        lines.extend(
            [
                "| Device | `σ` | `B` | Dataset | Seed | Regime | `L_0.95 -> L_0.99` | `Lat_0.95 -> Lat_0.99` `µs/q` | `Enq_0.95 -> Enq_0.99` `µs/q` | `Δ` (`0.99 - 0.95`) | Noise Band `µs/q` | Beyond Noise? |",
                "| :--- | :---: | :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for p in inv_rows:
            lines.append(
                f"| `{p['device']}` | `{p['selectivity']}` | `{p['batch_size']}` | `{p['dataset']}` | `{p['seed']}` | "
                f"`{p['regime']}` | `{p['L_095']} -> {p['L_099']}` | `{p['latency_095_us']:.1f} -> {p['latency_099_us']:.1f}` | "
                f"`{p['enqueue_095_us']:.1f} -> {p['enqueue_099_us']:.1f}` | `{p['delta_099_minus_095_us']:+.1f}` | "
                f"`±{p['combined_iqr_noise_us']:.1f}` | `{p['faster_at_099_beyond_noise']}` |"
            )
    else:
        lines.append("_Zero `PCA-TopL@0.99 < PCA-TopL@0.95` inversions occurred across any evaluated pair with `L_0.99 > L_0.95`._")

    md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"Compiled {summary_out} and {md_out} "
        f"(clean={len(clean_paired_comparisons)}, unstable={len(unstable_paired_comparisons)}, b1_unranked={len(b1_unranked_summaries)})."
    )
    return compiled


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile /results/raw/* logs into /results/tables/*")
    parser.add_argument("--stem", type=str, default="exp00_baseline", help="Raw artifact stem in /results/raw/")
    parser.add_argument("--check", action="store_true", help="Check mode when raw logs may not exist yet")
    args = parser.parse_args()

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    raw_json = RAW_DIR / f"{args.stem}.json"
    if args.check and not raw_json.exists():
        print(f"No raw log at {raw_json} yet.")
        return 0
    build_exp00_artifacts(stem=args.stem)
    return 0


if __name__ == "__main__":
    sys.exit(main())
