#!/usr/bin/env python3
"""Programmatic Table, Decile, EtaBin & Paired-t Compiler for exp01b (build_exp01b_tables.py).

Reads machine-generated raw records from:
    results/raw/<stem>.json
and writes deterministic Markdown & JSON summaries to:
    results/tables/<stem>_tables.md
    results/tables/<stem>_summary.json

Reports:
  1. Main summary across seeds (mean recall, complete-set rate, gap-hard 10% recall
     WITHOUT eta_q, eta_q D10 recall, and candidate mean, median, p99, batch-8 max,
     batch-32 max).
  2. Full 10-decile eta_q recall profile (D1..D10) alongside non-eta_q gap-hard 10%.
  3. PCA-TopL-EtaBin bin sizes, X_db bin edges, calibrated budgets, and any bins that
     cannot be calibrated under CRC.
  4. 95% paired Student-t intervals across seeds for CSRP minus EACH baseline
     (PCA-TopL-CRC-AnyL, PCA-TopL-EtaBin, Constant-margin).
  5. Complete ledger of EVERY metric and regime where CSRP is worse than a baseline
     (including complete-set rate, low-eta deciles, gap-hard recall, and candidate metrics).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.stats_tests import holm_bonferroni, paired_comparison, to_dict  # noqa: E402

DECILE_KEYS = tuple(f"eta_decile_{i:02d}_recall" for i in range(1, 11))

HIGHER_IS_BETTER_METRICS = (
    "mean_recall",
    "complete_set_rate",
    "gap_hard_decile_recall",
    *DECILE_KEYS,
)

LOWER_IS_BETTER_METRICS = (
    "cand_mean",
    "cand_median",
    "cand_p99",
    "batch8_max_mean",
    "batch32_max_mean",
)

ALL_EVAL_METRICS = (*HIGHER_IS_BETTER_METRICS, *LOWER_IS_BETTER_METRICS)

BASELINES = (
    ("CSRP_vs_PCA-TopL-CRC-AnyL", "PCA-TopL-CRC-AnyL"),
    ("CSRP_vs_PCA-TopL-EtaBin", "PCA-TopL-EtaBin"),
    ("CSRP_vs_Constant-margin", "Constant-margin"),
)

METHOD_ORDER = ("CSRP", "PCA-TopL-CRC-AnyL", "PCA-TopL-EtaBin", "Constant-margin")


def aggregate_across_seeds(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, float, float, str], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        key = (
            str(row["dataset"]),
            round(float(row["selectivity"]), 4),
            round(float(row["alpha"]), 4),
            str(row["method_family"]),
        )
        grouped[key].append(row)

    out: list[dict[str, Any]] = []
    for (ds, sel, alpha, mfam), rows in sorted(
        grouped.items(),
        key=lambda kv: (
            kv[0][0],
            -kv[0][1],
            -kv[0][2],
            METHOD_ORDER.index(kv[0][3]) if kv[0][3] in METHOD_ORDER else 99,
        ),
    ):
        rows_s = sorted(rows, key=lambda r: int(r["seed"]))
        p_kind = str(rows_s[0]["param_kind"])
        below_seeds = [int(r["seed"]) for r in rows_s if bool(r["test_below_target"])]
        unqual_seeds = [int(r["seed"]) for r in rows_s if not bool(r["calibration_qualified"])]
        total_unqual_bins = sum(int(r.get("n_unqualified_bins", 0)) for r in rows_s)

        if p_kind == "lambda":
            p_vals = np.asarray([float(r["tuned_lambda"]) for r in rows_s], dtype=np.float64)
            p_desc = f"λ={np.mean(p_vals):.4f}±{np.std(p_vals, ddof=1) if p_vals.size > 1 else 0.0:.4f}"
        elif p_kind == "L_any_int":
            p_vals = np.asarray([float(r["tuned_L"]) for r in rows_s], dtype=np.float64)
            p_desc = f"L={np.mean(p_vals):.1f}±{np.std(p_vals, ddof=1) if p_vals.size > 1 else 0.0:.1f}"
        elif p_kind == "margin":
            p_vals = np.asarray([float(r["tuned_margin"]) for r in rows_s], dtype=np.float64)
            p_desc = f"m={np.mean(p_vals):.4f}±{np.std(p_vals, ddof=1) if p_vals.size > 1 else 0.0:.4f}"
        else:
            bin_mat = np.asarray([r["eta_bin_tuned_L"] for r in rows_s], dtype=np.float64)
            means = np.mean(bin_mat, axis=0)
            p_desc = "L_bins=[" + ",".join(f"{v:.0f}" for v in means.tolist()) + "]"

        agg: dict[str, Any] = {
            "dataset": ds,
            "n_db": int(rows_s[0]["n_db"]),
            "dim": int(rows_s[0]["dim"]),
            "selectivity": sel,
            "alpha": alpha,
            "target_recall": float(rows_s[0]["target_recall"]),
            "method_family": mfam,
            "method": str(rows_s[0]["method"]),
            "param_kind": p_kind,
            "param_summary_across_seeds": p_desc,
            "n_seeds": len(rows_s),
            "n_qualified_seeds": sum(1 for r in rows_s if bool(r["calibration_qualified"])),
            "unqualified_seeds": unqual_seeds,
            "total_unqualified_bins_across_seeds": total_unqual_bins,
            "n_seeds_test_below_target": len(below_seeds),
            "seeds_test_below_target": below_seeds,
            "eta_vs_gap_spearman_r_mean": round(
                float(np.mean([float(r["eta_vs_gap_spearman_r"]) for r in rows_s])), 4
            ),
            "eta_top10_and_gap_bottom10_overlap_frac_mean": round(
                float(np.mean([float(r["eta_top10_and_gap_bottom10_overlap_frac"]) for r in rows_s])), 4
            ),
        }

        for mk in ALL_EVAL_METRICS:
            vals = np.asarray([float(r[mk]) for r in rows_s], dtype=np.float64)
            q25, q75 = float(np.quantile(vals, 0.25)), float(np.quantile(vals, 0.75))
            agg[f"{mk}_mean"] = round(float(np.mean(vals)), 6)
            agg[f"{mk}_sd"] = round(float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0, 6)
            agg[f"{mk}_median"] = round(float(np.median(vals)), 6)
            agg[f"{mk}_iqr"] = round(q75 - q25, 6)
        out.append(agg)
    return out


def summarize_etabin_diagnostics(etabin_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, float, float], list[dict[str, Any]]] = defaultdict(list)
    for r in etabin_rows:
        key = (str(r["dataset"]), round(float(r["selectivity"]), 4), round(float(r["alpha"]), 4))
        grouped[key].append(r)

    out: list[dict[str, Any]] = []
    for (ds, sel, alpha), rows in sorted(grouped.items(), key=lambda kv: (kv[0][0], -kv[0][1], -kv[0][2])):
        rows_s = sorted(rows, key=lambda x: int(x["seed"]))
        edges_mat = np.asarray([x["interior_edges"] for x in rows_s], dtype=np.float64)
        cal_sz_mat = np.asarray([x["bin_cal_sizes"] for x in rows_s], dtype=np.float64)
        test_sz_mat = np.asarray([x["bin_test_sizes"] for x in rows_s], dtype=np.float64)
        l_mat = np.asarray([x["bin_tuned_L"] for x in rows_s], dtype=np.float64)
        qual_mat = np.asarray([x["bin_qualified"] for x in rows_s], dtype=bool)

        unqual_details = [
            {"seed": int(x["seed"]), "unqualified_bins": x["unqualified_bins"], "bin_cal_sizes": x["bin_cal_sizes"]}
            for x in rows_s
            if not bool(x["all_bins_qualified"])
        ]
        out.append(
            {
                "dataset": ds,
                "selectivity": sel,
                "alpha": alpha,
                "n_seeds": len(rows_s),
                "interior_edges_mean": [round(float(v), 5) for v in np.mean(edges_mat, axis=0).tolist()],
                "bin_cal_sizes_mean": [round(float(v), 1) for v in np.mean(cal_sz_mat, axis=0).tolist()],
                "bin_cal_sizes_min": [int(v) for v in np.min(cal_sz_mat, axis=0).tolist()],
                "bin_cal_sizes_max": [int(v) for v in np.max(cal_sz_mat, axis=0).tolist()],
                "bin_test_sizes_mean": [round(float(v), 1) for v in np.mean(test_sz_mat, axis=0).tolist()],
                "bin_tuned_L_mean": [round(float(v), 1) for v in np.mean(l_mat, axis=0).tolist()],
                "bin_tuned_L_sd": [
                    round(float(v), 1)
                    for v in (np.std(l_mat, axis=0, ddof=1) if len(rows_s) > 1 else np.zeros(l_mat.shape[1])).tolist()
                ],
                "bin_qualified_seed_counts": [int(v) for v in np.sum(qual_mat, axis=0).tolist()],
                "total_unqualified_bin_instances": int(np.sum(~qual_mat)),
                "unqualified_seed_details": unqual_details,
            }
        )
    return out


def compute_paired_comparisons(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute 95% paired-t CIs for CSRP minus each baseline and build complete CSRP-worse ledger."""
    by_cell: dict[tuple[str, float, float, str], dict[int, dict[str, Any]]] = defaultdict(dict)
    for row in records:
        key = (
            str(row["dataset"]),
            round(float(row["selectivity"]), 4),
            round(float(row["alpha"]), 4),
            str(row["method_family"]),
        )
        by_cell[key][int(row["seed"])] = row

    cells = sorted({(ds, sel, alpha) for (ds, sel, alpha, _) in by_cell.keys()}, key=lambda x: (x[0], -x[1], -x[2]))
    paired_rows: list[dict[str, Any]] = []
    worse_ledger: list[dict[str, Any]] = []

    for ds, sel, alpha in cells:
        map_csrp = by_cell.get((ds, sel, alpha, "CSRP"), {})
        for comp_name, base_fam in BASELINES:
            map_base = by_cell.get((ds, sel, alpha, base_fam), {})
            shared_seeds = sorted(set(map_csrp.keys()) & set(map_base.keys()))
            if len(shared_seeds) < 2:
                continue

            entry: dict[str, Any] = {
                "comparison": comp_name,
                "method_a": "CSRP",
                "method_b": base_fam,
                "dataset": ds,
                "selectivity": sel,
                "alpha": alpha,
                "target_recall": round(1.0 - alpha, 6),
                "n_pairs": len(shared_seeds),
                "seeds": shared_seeds,
                "n_qualified_a": sum(1 for s in shared_seeds if bool(map_csrp[s]["calibration_qualified"])),
                "n_qualified_b": sum(1 for s in shared_seeds if bool(map_base[s]["calibration_qualified"])),
                "metrics": {},
            }

            for mk in ALL_EVAL_METRICS:
                vals_a = [float(map_csrp[s][mk]) for s in shared_seeds]
                vals_b = [float(map_base[s][mk]) for s in shared_seeds]
                pc = paired_comparison(vals_a, vals_b)
                m_dict = to_dict(pc)
                if mk in LOWER_IS_BETTER_METRICS and pc.mean_b > 0:
                    m_dict["rel_pct_delta_of_mean_b"] = round(100.0 * (pc.mean_delta / pc.mean_b), 3)
                    m_dict["ratio_a_over_b"] = round(pc.mean_a / pc.mean_b, 4)

                # Determine whether CSRP is worse on this metric
                if mk in HIGHER_IS_BETTER_METRICS:
                    is_worse_mean = pc.mean_delta < -1e-9
                    ci_excludes_zero_worse = pc.ci95_high < 0.0
                else:
                    is_worse_mean = pc.mean_delta > 1e-9
                    ci_excludes_zero_worse = pc.ci95_low > 0.0

                m_dict["csrp_worse_in_mean"] = bool(is_worse_mean)
                m_dict["csrp_worse_ci95_excludes_zero"] = bool(ci_excludes_zero_worse)
                entry["metrics"][mk] = m_dict

                if is_worse_mean:
                    worse_ledger.append(
                        {
                            "baseline": base_fam,
                            "dataset": ds,
                            "selectivity": sel,
                            "alpha": alpha,
                            "metric": mk,
                            "direction": "higher_is_better" if mk in HIGHER_IS_BETTER_METRICS else "lower_is_better",
                            "csrp_mean": round(pc.mean_a, 6),
                            "baseline_mean": round(pc.mean_b, 6),
                            "mean_delta": round(pc.mean_delta, 6),
                            "ci95_low": round(pc.ci95_low, 6),
                            "ci95_high": round(pc.ci95_high, 6),
                            "ci95_excludes_zero": bool(ci_excludes_zero_worse),
                            "rel_pct_delta": m_dict.get("rel_pct_delta_of_mean_b"),
                        }
                    )

            paired_rows.append(entry)

    # Holm-Bonferroni per baseline comparison family across core metrics
    for comp_name, _ in BASELINES:
        fam_indices = [i for i, r in enumerate(paired_rows) if r["comparison"] == comp_name]
        for mk in (
            "mean_recall",
            "complete_set_rate",
            "gap_hard_decile_recall",
            "eta_decile_10_recall",
            "cand_mean",
            "batch8_max_mean",
            "batch32_max_mean",
        ):
            p_raw = [float(paired_rows[i]["metrics"][mk]["ttest_p"]) for i in fam_indices]
            p_adj = holm_bonferroni(p_raw)
            for idx, adj_val in zip(fam_indices, p_adj):
                paired_rows[idx]["metrics"][mk]["ttest_p_holm"] = round(float(adj_val), 6)

    return paired_rows, worse_ledger


def _fmt_pm(mean_v: float, sd_v: float, digits: int = 4) -> str:
    return f"{mean_v:.{digits}f} ± {sd_v:.{digits}f}"


def _fmt_ci(m: dict[str, Any], digits: int = 4) -> str:
    return f"{float(m['mean_delta']):+.{digits}f} [{float(m['ci95_low']):+.{digits}f}, {float(m['ci95_high']):+.{digits}f}]"


def render_markdown_tables(
    payload: dict[str, Any],
    agg_rows: list[dict[str, Any]],
    etabin_summary: list[dict[str, Any]],
    paired_rows: list[dict[str, Any]],
    worse_ledger: list[dict[str, Any]],
    source_rel_path: str,
) -> str:
    lines: list[str] = []
    lines.append(f"# exp01b Tables: Stronger CRC Baselines for CSRP (`{payload['experiment_id']}`)")
    lines.append("")
    lines.append(
        f"- **Source artifact:** `{source_rel_path}` "
        f"(`config_sha256={payload['config_sha256'][:12]}`, "
        f"`runner_sha256={payload['runner_sha256'][:12]}`, "
        f"`src_bundle_sha256={payload['src_bundle_sha256'][:12]}`)"
    )
    lines.append(
        f"- **Stage scope:** `latency_measured={payload['latency_measured']}` "
        f"(`n_cal=1024`, `n_test=1024`, `rank_r=64`, `k0_seeds=32`, "
        f"`lambda_grid={payload.get('lambda_grid_num_points')} pts`, "
        f"`margin_grid={payload.get('margin_grid_num_points')} pts`)."
    )
    lines.append(
        f"- **exp01 CSRP cross-parity checks verified:** `{len(payload.get('exp01_csrp_parity_checks', []))}` records."
    )
    lines.append("")

    # Section 1: Main Across-Seed Summary
    lines.append("## 1. Main Across-Seed Summary (`mean ± SD` across seeds)")
    lines.append("")
    lines.append(
        "| Dataset | Sel | α | Method | Calibrated Param(s) | Qual | `<1-α` | Mean Recall | Complete-Set | "
        "Gap-Hard 10% (no `η_q`) | `η_q` D10 (top 10%) | Cand Mean | Cand Med | Cand p99 | Batch-8 Max | Batch-32 Max |"
    )
    lines.append(
        "| :--- | :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    for r in agg_rows:
        qual_str = f"{r['n_qualified_seeds']}/{r['n_seeds']}"
        if r["total_unqualified_bins_across_seeds"] > 0:
            qual_str += f" ({r['total_unqualified_bins_across_seeds']} unqual bins)"
        below_str = (
            "0"
            if r["n_seeds_test_below_target"] == 0
            else f"{r['n_seeds_test_below_target']} ({','.join(map(str, r['seeds_test_below_target']))})"
        )
        lines.append(
            f"| `{r['dataset']}` | {r['selectivity']:.2f} | {r['alpha']:.2f} | `{r['method_family']}` | "
            f"`{r['param_summary_across_seeds']}` | {qual_str} | {below_str} | "
            f"{_fmt_pm(r['mean_recall_mean'], r['mean_recall_sd'], 4)} | "
            f"{_fmt_pm(r['complete_set_rate_mean'], r['complete_set_rate_sd'], 4)} | "
            f"{_fmt_pm(r['gap_hard_decile_recall_mean'], r['gap_hard_decile_recall_sd'], 4)} | "
            f"{_fmt_pm(r['eta_decile_10_recall_mean'], r['eta_decile_10_recall_sd'], 4)} | "
            f"{_fmt_pm(r['cand_mean_mean'], r['cand_mean_sd'], 1)} | "
            f"{r['cand_median_mean']:.1f} | {r['cand_p99_mean']:.1f} | "
            f"{_fmt_pm(r['batch8_max_mean_mean'], r['batch8_max_mean_sd'], 1)} | "
            f"{_fmt_pm(r['batch32_max_mean_mean'], r['batch32_max_mean_sd'], 1)} |"
        )
    lines.append("")

    # Section 2: All 10 Deciles of eta_q + Non-eta_q Gap-Hard 10%
    lines.append("## 2. Mean Recall by `η_q` Decile (`D1` lowest .. `D10` highest) and Non-`η_q` Score-Gap Hard 10%")
    lines.append("")
    lines.append(
        "| Dataset | Sel | α | Method | D1 | D2 | D3 | D4 | D5 | D6 | D7 | D8 | D9 | D10 | Gap-Hard 10% | `ρ(η_q, gap)` | `D10 ∩ Gap10` |"
    )
    lines.append(
        "| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    for r in agg_rows:
        d_cells = " | ".join(f"{r[f'eta_decile_{i:02d}_recall_mean']:.4f}" for i in range(1, 11))
        lines.append(
            f"| `{r['dataset']}` | {r['selectivity']:.2f} | {r['alpha']:.2f} | `{r['method_family']}` | "
            f"{d_cells} | {r['gap_hard_decile_recall_mean']:.4f} | "
            f"{r['eta_vs_gap_spearman_r_mean']:+.3f} | {100.0 * r['eta_top10_and_gap_bottom10_overlap_frac_mean']:.1f}% |"
        )
    lines.append("")

    # Section 3: PCA-TopL-EtaBin Bin Sizes, Edges, Budgets, and Calibration Status
    lines.append("## 3. `PCA-TopL-EtaBin` Bin Diagnostics (`X_db`-Fixed Quintile Edges, Bin Sizes & Uncalibrated Bins)")
    lines.append("")
    lines.append(
        "| Dataset | Sel | α | `X_db` Interior Edges (`q20..q80`) | Cal Bin Sizes `n_cal[0..4]` (mean / min..max) | "
        "Test Bin Sizes `n_test[0..4]` (mean) | Calibrated `L[0..4]` (mean) | Qualified Seeds per Bin | Uncalibrated Bin Instances |"
    )
    lines.append("| :--- | :---: | :---: | :--- | :--- | :--- | :--- | :---: | :---: |")
    for eb in etabin_summary:
        e_str = ", ".join(f"{v:.4f}" for v in eb["interior_edges_mean"])
        c_str = (
            "[" + ", ".join(f"{v:.1f}" for v in eb["bin_cal_sizes_mean"]) + "] "
            f"(min {min(eb['bin_cal_sizes_min'])}..max {max(eb['bin_cal_sizes_max'])})"
        )
        t_str = "[" + ", ".join(f"{v:.1f}" for v in eb["bin_test_sizes_mean"]) + "]"
        l_str = "[" + ", ".join(f"{v:.0f}" for v in eb["bin_tuned_L_mean"]) + "]"
        q_str = "/".join(f"{c}" for c in eb["bin_qualified_seed_counts"]) + f" (of {eb['n_seeds']})"
        u_str = (
            "0"
            if eb["total_unqualified_bin_instances"] == 0
            else f"{eb['total_unqualified_bin_instances']} -> {eb['unqualified_seed_details']}"
        )
        lines.append(
            f"| `{eb['dataset']}` | {eb['selectivity']:.2f} | {eb['alpha']:.2f} | `{e_str}` | "
            f"`{c_str}` | `{t_str}` | `{l_str}` | `{q_str}` | {u_str} |"
        )
    lines.append("")

    # Section 4: Paired Student-t 95% CIs for CSRP minus EACH baseline
    for comp_idx, (comp_key, base_name) in enumerate(BASELINES, start=1):
        sub_pairs = [p for p in paired_rows if p["comparison"] == comp_key]
        if not sub_pairs:
            continue
        lines.append(
            f"## 4.{comp_idx} Paired Student-`t` 95% CIs: `CSRP` minus `{base_name}` (`Δ = CSRP - {base_name}`)"
        )
        lines.append("")
        lines.append(
            "| Dataset | Sel | α | K | Δ Mean Recall | Δ Complete-Set | Δ Gap-Hard 10% (no `η_q`) | "
            "Δ `η_q` D1 (low `η_q`) | Δ `η_q` D10 (high `η_q`) | Δ Cand Mean (%) | Δ Cand Med (%) | "
            "Δ Cand p99 (%) | Δ Batch-8 Max (%) | Δ Batch-32 Max (%) |"
        )
        lines.append(
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
        )
        for p in sub_pairs:
            m = p["metrics"]

            def _cand_cell(mk: str) -> str:
                md = m[mk]
                pct = md.get("rel_pct_delta_of_mean_b", 0.0)
                return f"{_fmt_ci(md, 1)} ({pct:+.1f}%)"

            lines.append(
                f"| `{p['dataset']}` | {p['selectivity']:.2f} | {p['alpha']:.2f} | {p['n_pairs']} | "
                f"{_fmt_ci(m['mean_recall'], 4)} | {_fmt_ci(m['complete_set_rate'], 4)} | "
                f"{_fmt_ci(m['gap_hard_decile_recall'], 4)} | {_fmt_ci(m['eta_decile_01_recall'], 4)} | "
                f"{_fmt_ci(m['eta_decile_10_recall'], 4)} | {_cand_cell('cand_mean')} | "
                f"{_cand_cell('cand_median')} | {_cand_cell('cand_p99')} | "
                f"{_cand_cell('batch8_max_mean')} | {_cand_cell('batch32_max_mean')} |"
            )
        lines.append("")

    # Section 5: Complete Ledger of Metrics Where CSRP Is Worse (95% Paired-t CI Excludes Zero)
    sig_worse = [w for w in worse_ledger if w["ci95_excludes_zero"]]
    lines.append(
        f"## 5. Metrics Where `CSRP` Is Worse (`{len(sig_worse)}` with 95% paired-`t` CI excluding zero; "
        f"`{len(worse_ledger)}` total negative point-estimate cells recorded in summary JSON)"
    )
    lines.append("")
    if sig_worse:
        lines.append(
            "| Baseline | Dataset | Sel | α | Metric | CSRP Mean | Baseline Mean | Δ (`CSRP - Base`) [95% t-CI] |"
        )
        lines.append("| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: |")
        for w in sig_worse:
            digits = 4 if w["direction"] == "higher_is_better" else 1
            pct_tail = f" ({w['rel_pct_delta']:+.1f}%)" if w["rel_pct_delta"] is not None else ""
            lines.append(
                f"| `{w['baseline']}` | `{w['dataset']}` | {w['selectivity']:.2f} | {w['alpha']:.2f} | "
                f"`{w['metric']}` | {w['csrp_mean']:.{digits}f} | {w['baseline_mean']:.{digits}f} | "
                f"{w['mean_delta']:+.{digits}f} [{w['ci95_low']:+.{digits}f}, {w['ci95_high']:+.{digits}f}]{pct_tail} |"
            )
    else:
        lines.append("*(Requires `K >= 2` seeds to compute 95% paired-`t` confidence intervals.)*")
    lines.append("")
    return "\n".join(lines)


def build_exp01b_tables_for_stem(
    stem: str,
    raw_dir: Path | None = None,
    tables_dir: Path | None = None,
) -> tuple[Path, Path]:
    r_dir = raw_dir if raw_dir is not None else (ROOT / "results" / "raw")
    t_dir = tables_dir if tables_dir is not None else (ROOT / "results" / "tables")
    t_dir.mkdir(parents=True, exist_ok=True)

    in_json = r_dir / f"{stem}.json"
    if not in_json.exists():
        raise FileNotFoundError(f"Raw exp01b file not found: {in_json}")

    payload = json.loads(in_json.read_text(encoding="utf-8"))
    raw_records = payload.get("raw_records", [])
    if not raw_records:
        raise ValueError(f"No raw_records found in {in_json}")

    agg_rows = aggregate_across_seeds(raw_records)
    etabin_summary = summarize_etabin_diagnostics(payload.get("etabin_diagnostics", []))
    paired_rows, worse_ledger = compute_paired_comparisons(raw_records)

    rel_src = (
        in_json.resolve().relative_to(ROOT.resolve()).as_posix()
        if in_json.resolve().is_relative_to(ROOT.resolve())
        else in_json.name
    )
    md_text = render_markdown_tables(
        payload=payload,
        agg_rows=agg_rows,
        etabin_summary=etabin_summary,
        paired_rows=paired_rows,
        worse_ledger=worse_ledger,
        source_rel_path=rel_src,
    )

    out_md = t_dir / f"{stem}_tables.md"
    out_summary = t_dir / f"{stem}_summary.json"
    out_md.write_text(md_text, encoding="utf-8")
    out_summary.write_text(
        json.dumps(
            {
                "experiment_id": payload.get("experiment_id"),
                "source_raw_json": rel_src,
                "config_sha256": payload.get("config_sha256"),
                "runner_sha256": payload.get("runner_sha256"),
                "src_bundle_sha256": payload.get("src_bundle_sha256"),
                "n_raw_records": len(raw_records),
                "n_exp01_csrp_parity_checks": len(payload.get("exp01_csrp_parity_checks", [])),
                "across_seed_summaries": agg_rows,
                "etabin_summaries": etabin_summary,
                "paired_t_comparisons": paired_rows,
                "csrp_worse_ledger_all": worse_ledger,
                "csrp_worse_ledger_ci95_excludes_zero": [w for w in worse_ledger if w["ci95_excludes_zero"]],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return out_md, out_summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile exp01b tables and paired-t CIs from raw JSON logs")
    parser.add_argument("--stem", type=str, default="exp01b_baselines", help="Filename stem in results/raw/")
    args = parser.parse_args()

    out_md, out_summary = build_exp01b_tables_for_stem(args.stem)
    print(f"Wrote exp01b tables to {out_md} and {out_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
