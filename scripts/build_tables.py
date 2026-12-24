#!/usr/bin/env python3
"""Programmatic table & paired-statistics compiler reading ONLY /results/raw/* -> /results/tables/*.

Enforces GEMINI.md Step 2 & Rules 10-12:
  - Reports median & IQR alongside mean & SD for latency and recall.
  - Computes paired across-seed comparisons (mean delta, SD, 95% bootstrap CI,
    Cohen's d_z, rank-biserial correlation, paired Wilcoxon & t-test p-values)
    against Exact-FP32 (all devices) and Exact-FP16 (GPU).
  - Summarizes 4-stage profiling breakdowns, NVML stability flags, calibration
    compliance, and float32-vs-float64 ULP forensic events.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.stats_tests import holm_bonferroni, paired_comparison, to_dict  # noqa: E402

RAW_DIR = ROOT / "results" / "raw"
TABLES_DIR = ROOT / "results" / "tables"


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

    # Group raw records by (dataset, device, selectivity, batch_size, method) sorted by seed
    by_cell_method: dict[tuple, list[dict[str, Any]]] = {}
    cells: set[tuple] = set()
    for r in records:
        cell = (r["dataset"], r["device"], float(r["selectivity"]), int(r["batch_size"]))
        cells.add(cell)
        by_cell_method.setdefault((*cell, r["method"]), []).append(r)

    for k in by_cell_method:
        by_cell_method[k].sort(key=lambda x: int(x["seed"]))

    paired_comparisons: list[dict[str, Any]] = []
    for ds, dev, sel, bsz in sorted(cells):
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
                # Delta = candidate - reference (negative delta => candidate is faster than reference)
                comp = paired_comparison(cand_lat, ref_lat, n_boot=10000, alpha=0.05, seed=20261224)
                ratios = [r_val / max(c_val, 1e-9) for r_val, c_val in zip(ref_lat, cand_lat)]
                ci_excludes_zero = (comp.ci95_high < 0.0) or (comp.ci95_low > 0.0)
                direction = (
                    "faster_than_ref"
                    if comp.ci95_high < 0.0
                    else ("slower_than_ref" if comp.ci95_low > 0.0 else "indistinguishable_within_95ci")
                )
                entry = {
                    "dataset": ds,
                    "device": dev,
                    "selectivity": sel,
                    "batch_size": bsz,
                    "candidate_method": cand_m,
                    "reference_method": ref_m,
                    "speedup_ratio_mean": round(float(sum(ratios) / len(ratios)), 4),
                    "speedup_ratio_min": round(float(min(ratios)), 4),
                    "speedup_ratio_max": round(float(max(ratios)), 4),
                    "ci95_excludes_zero": ci_excludes_zero,
                    "conclusion": direction,
                    **to_dict(comp),
                }
                raw_ps.append(comp.ttest_p)
                temp_entries.append(entry)

            adj_ps = holm_bonferroni(raw_ps)
            for ent, ap in zip(temp_entries, adj_ps):
                ent["ttest_p_holm"] = round(float(ap), 6)
                paired_comparisons.append(ent)

    # Telemetry & calibration audit summary
    gpu_records = [r for r in records if r["device"] == "cuda"]
    unstable_records = [
        {
            "dataset": r["dataset"],
            "seed": r["seed"],
            "device": r["device"],
            "selectivity": r["selectivity"],
            "batch_size": r["batch_size"],
            "method": r["method"],
            "latency_us_median": r["latency_us_median"],
            "latency_us_iqr": r["latency_us_iqr"],
            "unstable_reasons": r["unstable_reasons"],
        }
        for r in records
        if r["timing_unstable"]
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

    telemetry_overview = {
        "total_records": len(records),
        "gpu_records": len(gpu_records),
        "cpu_records": len(records) - len(gpu_records),
        "unstable_record_count": len(unstable_records),
        "uncalibrated_record_count": len(uncalibrated_records),
        "gpu_temp_c_global_min": min((r["gpu_temp_c_min"] for r in gpu_records if r["gpu_temp_c_min"] is not None), default=None),
        "gpu_temp_c_global_max": max((r["gpu_temp_c_max"] for r in gpu_records if r["gpu_temp_c_max"] is not None), default=None),
        "gpu_sm_clock_mhz_global_min": min((r["gpu_sm_clock_mhz_min"] for r in gpu_records if r["gpu_sm_clock_mhz_min"] is not None), default=None),
        "gpu_sm_clock_mhz_global_max": max((r["gpu_sm_clock_mhz_max"] for r in gpu_records if r["gpu_sm_clock_mhz_max"] is not None), default=None),
        "gpu_power_w_global_max": max((r["gpu_power_w_max"] for r in gpu_records if r["gpu_power_w_max"] is not None), default=None),
    }

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    summary_out = TABLES_DIR / f"{stem}_summary.json"
    md_out = TABLES_DIR / f"{stem}_tables.md"

    compiled = {
        "source_raw_json": str(raw_json.relative_to(ROOT)) if raw_json.is_relative_to(ROOT) else str(raw_json),
        "source_script_sha256": payload.get("script_sha256"),
        "dataset_metadata": payload.get("dataset_metadata", {}),
        "telemetry_and_calibration_overview": telemetry_overview,
        "unstable_records": unstable_records,
        "uncalibrated_records": uncalibrated_records,
        "forensic_ulp_events": forensics.get("events", []),
        "aggregated_summary": agg_summary,
        "paired_comparisons": paired_comparisons,
    }
    summary_out.write_text(json.dumps(compiled, indent=2), encoding="utf-8")

    # Build clean Markdown reference tables directly from compiled numbers
    lines: list[str] = [
        f"# Programmatic Baseline Tables (`{stem}`)",
        "",
        f"- **Source Artifact:** `results/raw/{stem}.json` (`{len(records)}` raw records)",
        f"- **Forensic Artifact:** `results/raw/{stem}_fp32_forensics.json` (`{len(forensics.get('events', []))}` exact-method ULP events)",
        f"- **Telemetry Audit:** `{telemetry_overview['unstable_record_count']}` flagged unstable runs (0 deleted); `{telemetry_overview['uncalibrated_record_count']}` uncalibrated runs; GPU temp range `{telemetry_overview['gpu_temp_c_global_min']}–{telemetry_overview['gpu_temp_c_global_max']} °C`; SM clock range `{telemetry_overview['gpu_sm_clock_mhz_global_min']}–{telemetry_overview['gpu_sm_clock_mhz_global_max']} MHz`; peak power `{telemetry_overview['gpu_power_w_global_max']} W`.",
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
            "## 2. Aggregated Baseline Metrics (Median / IQR & Mean / SD Across Seeds)",
            "",
            "| Device | `σ` | `B` | Dataset | Method | `N_q` Timed | Latency Seed-Med (`Seed-IQR` / `Pass-IQR`) `µs/q` | Latency Mean (`±SD`) `µs/q` | Stage1 / Select / Gather / Rerank `µs/q` | `Recall@10` Mean (`±SD`) | Hard-10% Recall | Cands `L` (`L/N_act`) | Fit / Cal `ms` | Unstable / Cal-OK |",
            "| :--- | :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for a in agg_summary:
        lines.append(
            f"| `{a['device']}` | `{a['selectivity']}` | `{a['batch_size']}` | `{a['dataset']}` | `{a['method']}` | "
            f"`{a['n_queries_timed']}` | `{a['latency_us_median_median']:.1f}` (`{a['latency_us_median_iqr']:.1f}` / `{a['latency_us_iqr_median']:.1f}`) | "
            f"`{a['latency_us_median_mean']:.1f} ± {a['latency_us_median_sd']:.1f}` | "
            f"`{a['stage1_scan_us_per_q_median']:.1f}` / `{a['candidate_select_us_per_q_median']:.1f}` / "
            f"`{a['gather_us_per_q_median']:.1f}` / `{a['rerank_us_per_q_median']:.1f}` | "
            f"`{a['mean_recall_mean']:.6f} ± {a['mean_recall_sd']:.6f}` | `{a['hard_decile_mean_recall_mean']:.4f}` | "
            f"`{a['mean_candidates_mean']:.1f}` (`{a['candidate_ratio_mean']:.4f}`) | "
            f"`{a['index_fit_ms_mean']:.1f}` / `{a['cal_tune_ms_mean']:.1f}` | "
            f"`{a['n_unstable_runs']}/{a['n_seeds']}` / `{a['n_calibrated_seeds']}/{a['n_seeds']}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Paired Across-Seed Latency Comparisons (`Candidate - Reference`, `µs/q`)",
            "",
            "| Device | `σ` | `B` | Dataset | Candidate vs. Reference | Mean `Δ` (`±SD`) `µs/q` | 95% Bootstrap CI `µs/q` | Speedup Ratio (min–max) | Cohen's `d_z` | Rank-Biserial | Conclusion |",
            "| :--- | :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
    )
    for pc in paired_comparisons:
        lines.append(
            f"| `{pc['device']}` | `{pc['selectivity']}` | `{pc['batch_size']}` | `{pc['dataset']}` | "
            f"`{pc['candidate_method']}` vs `{pc['reference_method']}` | "
            f"`{pc['mean_delta']:+.1f} ± {pc['sd_delta']:.1f}` | "
            f"`[{pc['ci95_low']:+.1f}, {pc['ci95_high']:+.1f}]` | "
            f"`{pc['speedup_ratio_mean']:.2f}x` (`{pc['speedup_ratio_min']:.2f}–{pc['speedup_ratio_max']:.2f}x`) | "
            f"`{pc['cohens_dz']:+.2f}` | `{pc['rank_biserial']:+.2f}` | `{pc['conclusion']}` |"
        )

    md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Compiled {summary_out} and {md_out} ({len(paired_comparisons)} paired comparisons).")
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
