#!/usr/bin/env python3
"""Programmatic Table & Paired-t Summary Compiler for exp01 Stage A (build_exp01_tables.py).

Reads machine-generated raw records from:
    results/raw/<stem>.json
and writes deterministic Markdown & JSON summaries to:
    results/tables/<stem>_tables.md
    results/tables/<stem>_summary.json

Zero hand-typed numbers (GEMINI.md Section 4 Step 2). Does not modify scripts/build_tables.py
or any exp00 table/raw artifact.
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

SUMMARY_METRICS = (
    "mean_recall",
    "complete_set_rate",
    "hard_decile_mean_recall",
    "cand_mean",
    "cand_median",
    "cand_p90",
    "cand_p99",
    "cand_max",
    "batch8_max_mean",
    "batch32_max_mean",
    "cand_ratio",
    "batch8_max_ratio",
    "batch32_max_ratio",
)

PAIRED_METRICS = (
    "mean_recall",
    "hard_decile_mean_recall",
    "complete_set_rate",
    "cand_mean",
    "batch8_max_mean",
    "batch32_max_mean",
)


def aggregate_across_seeds(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate metrics across seeds per (dataset, selectivity, alpha, method)."""
    grouped: dict[tuple[str, float, float | None, str], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        alpha_key = round(float(row["alpha"]), 4) if row["alpha"] is not None else None
        key = (
            str(row["dataset"]),
            round(float(row["selectivity"]), 4),
            alpha_key,
            str(row["method"]),
        )
        grouped[key].append(row)

    out: list[dict[str, Any]] = []
    for (ds, sel, alpha, method), rows in sorted(
        grouped.items(),
        key=lambda kv: (kv[0][0], -kv[0][1], 1.0 if kv[0][2] is None else -kv[0][2], kv[0][3]),
    ):
        rows_s = sorted(rows, key=lambda r: int(r["seed"]))
        param_kind = str(rows_s[0]["param_kind"])
        param_key = "tuned_lambda" if param_kind == "lambda" else "tuned_L"
        p_vals = np.asarray([float(r[param_key]) for r in rows_s], dtype=np.float64)

        below_seeds = [int(r["seed"]) for r in rows_s if bool(r["test_below_target"])]
        unqual_seeds = [int(r["seed"]) for r in rows_s if not bool(r["calibration_qualified"])]

        agg: dict[str, Any] = {
            "dataset": ds,
            "n_db": int(rows_s[0]["n_db"]),
            "dim": int(rows_s[0]["dim"]),
            "selectivity": sel,
            "alpha": alpha,
            "target_recall": float(rows_s[0]["target_recall"]),
            "method": method,
            "method_family": str(rows_s[0]["method_family"]),
            "calibration_rule": str(rows_s[0]["calibration_rule"]),
            "n_seeds": len(rows_s),
            "n_qualified_seeds": sum(1 for r in rows_s if bool(r["calibration_qualified"])),
            "unqualified_seeds": unqual_seeds,
            "n_seeds_test_below_target": len(below_seeds),
            "seeds_test_below_target": below_seeds,
            "param_kind": param_kind,
            "param_mean": round(float(np.mean(p_vals)), 6),
            "param_sd": round(float(np.std(p_vals, ddof=1)) if p_vals.size > 1 else 0.0, 6),
            "param_min": round(float(np.min(p_vals)), 6),
            "param_max": round(float(np.max(p_vals)), 6),
        }
        for mk in SUMMARY_METRICS:
            vals = np.asarray([float(r[mk]) for r in rows_s], dtype=np.float64)
            q25, q75 = float(np.quantile(vals, 0.25)), float(np.quantile(vals, 0.75))
            agg[f"{mk}_mean"] = round(float(np.mean(vals)), 6)
            agg[f"{mk}_sd"] = round(float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0, 6)
            agg[f"{mk}_median"] = round(float(np.median(vals)), 6)
            agg[f"{mk}_iqr"] = round(q75 - q25, 6)
        out.append(agg)
    return out


def compute_paired_comparisons(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute paired Student-t 95% CIs across matched seeds for recall & candidate counts together."""
    by_cell: dict[tuple[str, float, float, str], dict[int, dict[str, Any]]] = defaultdict(dict)
    cs_exact_by_cell: dict[tuple[str, float], dict[int, dict[str, Any]]] = defaultdict(dict)

    for row in records:
        ds = str(row["dataset"])
        sel = round(float(row["selectivity"]), 4)
        seed = int(row["seed"])
        mfam = str(row["method_family"])
        if row["alpha"] is None and mfam == "CS-Exact":
            cs_exact_by_cell[(ds, sel)][seed] = row
        elif row["alpha"] is not None:
            alpha = round(float(row["alpha"]), 4)
            by_cell[(ds, sel, alpha, mfam)][seed] = row

    cells = sorted({(ds, sel, alpha) for (ds, sel, alpha, _) in by_cell.keys()}, key=lambda x: (x[0], -x[1], -x[2]))
    comparisons_spec = [
        ("CSRP_vs_PCA-TopL-CRC_main", "CSRP", "PCA-TopL-CRC"),
        ("CSRP_vs_PCA-TopL-Emp", "CSRP", "PCA-TopL-Emp"),
        ("PCA-TopL-CRC_vs_PCA-TopL-Emp", "PCA-TopL-CRC", "PCA-TopL-Emp"),
        ("CSRP_vs_CS-Exact", "CSRP", "CS-Exact"),
    ]

    paired_rows: list[dict[str, Any]] = []
    for ds, sel, alpha in cells:
        for comp_name, fam_a, fam_b in comparisons_spec:
            map_a = by_cell.get((ds, sel, alpha, fam_a), {})
            map_b = (
                cs_exact_by_cell.get((ds, sel), {})
                if fam_b == "CS-Exact"
                else by_cell.get((ds, sel, alpha, fam_b), {})
            )
            shared_seeds = sorted(set(map_a.keys()) & set(map_b.keys()))
            if len(shared_seeds) < 2:
                continue

            entry: dict[str, Any] = {
                "comparison": comp_name,
                "method_a": fam_a,
                "method_b": fam_b,
                "dataset": ds,
                "selectivity": sel,
                "alpha": alpha,
                "target_recall": round(1.0 - alpha, 6),
                "n_pairs": len(shared_seeds),
                "seeds": shared_seeds,
                "n_qualified_a": sum(1 for s in shared_seeds if bool(map_a[s]["calibration_qualified"])),
                "n_qualified_b": sum(1 for s in shared_seeds if bool(map_b[s]["calibration_qualified"])),
                "metrics": {},
            }
            for mk in PAIRED_METRICS:
                vals_a = [float(map_a[s][mk]) for s in shared_seeds]
                vals_b = [float(map_b[s][mk]) for s in shared_seeds]
                pc = paired_comparison(vals_a, vals_b)
                m_entry = to_dict(pc)
                if mk in ("cand_mean", "batch8_max_mean", "batch32_max_mean") and pc.mean_b > 0:
                    m_entry["rel_pct_delta_of_mean_b"] = round(100.0 * (pc.mean_delta / pc.mean_b), 3)
                    m_entry["ratio_a_over_b"] = round(pc.mean_a / pc.mean_b, 4)
                entry["metrics"][mk] = m_entry
            paired_rows.append(entry)

    # Apply Holm-Bonferroni across the primary family (CSRP vs PCA-TopL-CRC) for cand_mean and batch32_max_mean
    main_indices = [i for i, r in enumerate(paired_rows) if r["comparison"] == "CSRP_vs_PCA-TopL-CRC_main"]
    for mk in ("mean_recall", "hard_decile_mean_recall", "cand_mean", "batch8_max_mean", "batch32_max_mean"):
        p_raw = [float(paired_rows[i]["metrics"][mk]["ttest_p"]) for i in main_indices]
        p_adj = holm_bonferroni(p_raw)
        for idx, adj_val in zip(main_indices, p_adj):
            paired_rows[idx]["metrics"][mk]["ttest_p_holm"] = round(float(adj_val), 6)

    return paired_rows


def _fmt_pm(mean_v: float, sd_v: float, digits: int = 4) -> str:
    return f"{mean_v:.{digits}f} ± {sd_v:.{digits}f}"


def _fmt_ci(m: dict[str, Any], digits: int = 1, signed: bool = True) -> str:
    d = float(m["mean_delta"])
    lo = float(m["ci95_low"])
    hi = float(m["ci95_high"])
    if signed:
        return f"{d:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"
    return f"{d:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def render_markdown_tables(
    payload: dict[str, Any],
    agg_rows: list[dict[str, Any]],
    paired_rows: list[dict[str, Any]],
    source_rel_path: str,
) -> str:
    raw_records: list[dict[str, Any]] = payload["raw_records"]
    lines: list[str] = []
    lines.append(f"# exp01 Stage A Tables: CSRP Recall & Candidate Counts (`{payload['experiment_id']}`)")
    lines.append("")
    lines.append(
        f"- **Source artifact:** `{source_rel_path}` "
        f"(`config_sha256={payload['config_sha256'][:12]}`, "
        f"`runner_sha256={payload['runner_sha256'][:12]}`, "
        f"`src_bundle_sha256={payload['src_bundle_sha256'][:12]}`)"
    )
    lines.append(
        f"- **Stage scope:** `latency_measured={payload['latency_measured']}` "
        f"(Stage A measures recall and candidate distributions only; `n_cal=1024`, `n_test=1024`, "
        f"`rank_r=64`, `k0_seeds=32`)."
    )
    lines.append(
        f"- **exp00 cross-parity checks verified:** `{len(payload.get('exp00_parity_checks', []))}` records "
        f"(`CS-Exact` and `PCA-TopL-Emp` matched `exp00_baseline.json` on identical splits and filters)."
    )
    lines.append("")

    # Table 1: Across-seed aggregated summary
    lines.append("## 1. Across-Seed Summary (`mean ± SD` across seeds; single-seed misses flagged explicitly)")
    lines.append("")
    lines.append(
        "| Dataset | Sel | α (Target) | Method | Param (`λ` or `L`) | Qual | Seeds `< 1-α` | "
        "Test Recall@10 | Complete-Set | Hard-Decile (`η_q` top 10%) | Cand Mean | Cand Med | Cand p90 | Cand p99 | Cand Max (mean) | Batch-8 Max Mean | Batch-32 Max Mean |"
    )
    lines.append(
        "| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    for r in agg_rows:
        alpha_str = "—" if r["alpha"] is None else f"{r['alpha']:.2f} ({r['target_recall']:.2f})"
        if r["param_kind"] == "lambda":
            p_str = f"λ={r['param_mean']:.4f}±{r['param_sd']:.4f}"
        else:
            p_str = f"L={r['param_mean']:.0f}±{r['param_sd']:.0f}"
        qual_str = f"{r['n_qualified_seeds']}/{r['n_seeds']}"
        below_str = (
            "0"
            if r["n_seeds_test_below_target"] == 0
            else f"{r['n_seeds_test_below_target']} ({','.join(map(str, r['seeds_test_below_target']))})"
        )
        lines.append(
            f"| `{r['dataset']}` | {r['selectivity']:.2f} | {alpha_str} | `{r['method']}` | {p_str} | "
            f"{qual_str} | {below_str} | "
            f"{_fmt_pm(r['mean_recall_mean'], r['mean_recall_sd'], 4)} | "
            f"{_fmt_pm(r['complete_set_rate_mean'], r['complete_set_rate_sd'], 4)} | "
            f"{_fmt_pm(r['hard_decile_mean_recall_mean'], r['hard_decile_mean_recall_sd'], 4)} | "
            f"{_fmt_pm(r['cand_mean_mean'], r['cand_mean_sd'], 1)} | "
            f"{r['cand_median_mean']:.1f} | "
            f"{r['cand_p90_mean']:.1f} | "
            f"{r['cand_p99_mean']:.1f} | "
            f"{r['cand_max_mean']:.0f} | "
            f"{_fmt_pm(r['batch8_max_mean_mean'], r['batch8_max_mean_sd'], 1)} | "
            f"{_fmt_pm(r['batch32_max_mean_mean'], r['batch32_max_mean_sd'], 1)} |"
        )
    lines.append("")

    # Table 2: Primary Paired Student-t 95% CIs (CSRP minus PCA-TopL-CRC main baseline)
    main_pairs = [p for p in paired_rows if p["comparison"] == "CSRP_vs_PCA-TopL-CRC_main"]
    if main_pairs:
        lines.append("## 2. Paired Student-`t` 95% CIs Across Seeds: `CSRP` minus `PCA-TopL-CRC` (Main Baseline)")
        lines.append("")
        lines.append(
            "Recall differences and candidate differences reported together (`Δ = CSRP - PCA-TopL-CRC`, "
            "`df = K - 1`; negative candidate `Δ` favors `CSRP`, positive candidate `Δ` favors `PCA-TopL-CRC`)."
        )
        lines.append("")
        lines.append(
            "| Dataset | Sel | α | K | Δ Mean Recall [95% t-CI] | Δ Hard-Decile Recall [95% t-CI] | "
            "Δ Cand Mean [95% t-CI] (% vs Base) | Δ Batch-8 Max [95% t-CI] (% vs Base) | Δ Batch-32 Max [95% t-CI] (% vs Base) |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for p in main_pairs:
            m_rec = p["metrics"]["mean_recall"]
            m_hard = p["metrics"]["hard_decile_mean_recall"]
            m_cm = p["metrics"]["cand_mean"]
            m_b8 = p["metrics"]["batch8_max_mean"]
            m_b32 = p["metrics"]["batch32_max_mean"]
            pct_cm = m_cm.get("rel_pct_delta_of_mean_b", 0.0)
            pct_b8 = m_b8.get("rel_pct_delta_of_mean_b", 0.0)
            pct_b32 = m_b32.get("rel_pct_delta_of_mean_b", 0.0)
            lines.append(
                f"| `{p['dataset']}` | {p['selectivity']:.2f} | {p['alpha']:.2f} | {p['n_pairs']} | "
                f"{_fmt_ci(m_rec, 4)} | {_fmt_ci(m_hard, 4)} | "
                f"{_fmt_ci(m_cm, 1)} ({pct_cm:+.1f}%) | "
                f"{_fmt_ci(m_b8, 1)} ({pct_b8:+.1f}%) | "
                f"{_fmt_ci(m_b32, 1)} ({pct_b32:+.1f}%) |"
            )
        lines.append("")

    # Table 3: Secondary Paired Student-t 95% CIs (CSRP minus PCA-TopL-Emp)
    emp_pairs = [p for p in paired_rows if p["comparison"] == "CSRP_vs_PCA-TopL-Emp"]
    if emp_pairs:
        lines.append("## 3. Paired Student-`t` 95% CIs Across Seeds: `CSRP` minus `PCA-TopL-Emp` (`exp00` Rule)")
        lines.append("")
        lines.append(
            "| Dataset | Sel | α | K | Δ Mean Recall [95% t-CI] | Δ Hard-Decile Recall [95% t-CI] | "
            "Δ Cand Mean [95% t-CI] (% vs Emp) | Δ Batch-8 Max [95% t-CI] (% vs Emp) | Δ Batch-32 Max [95% t-CI] (% vs Emp) |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for p in emp_pairs:
            m_rec = p["metrics"]["mean_recall"]
            m_hard = p["metrics"]["hard_decile_mean_recall"]
            m_cm = p["metrics"]["cand_mean"]
            m_b8 = p["metrics"]["batch8_max_mean"]
            m_b32 = p["metrics"]["batch32_max_mean"]
            lines.append(
                f"| `{p['dataset']}` | {p['selectivity']:.2f} | {p['alpha']:.2f} | {p['n_pairs']} | "
                f"{_fmt_ci(m_rec, 4)} | {_fmt_ci(m_hard, 4)} | "
                f"{_fmt_ci(m_cm, 1)} ({m_cm.get('rel_pct_delta_of_mean_b', 0.0):+.1f}%) | "
                f"{_fmt_ci(m_b8, 1)} ({m_b8.get('rel_pct_delta_of_mean_b', 0.0):+.1f}%) | "
                f"{_fmt_ci(m_b32, 1)} ({m_b32.get('rel_pct_delta_of_mean_b', 0.0):+.1f}%) |"
            )
        lines.append("")

    # Table 4: Complete Per-(Dataset, Seed, Selectivity, Alpha) Raw Breakdown
    lines.append("## 4. Per-(Dataset, Seed, Selectivity, Alpha) Breakdown")
    lines.append("")
    lines.append(
        "| Dataset | Seed | Sel | α | Method | Param | Qual | `<1-α` | Test Recall | Complete | Hard-Decile | "
        "Cand Mean | Med | p90 | p99 | Max | Batch-8 Max | Batch-32 Max |"
    )
    lines.append(
        "| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    sorted_raw = sorted(
        raw_records,
        key=lambda r: (
            str(r["dataset"]),
            -float(r["selectivity"]),
            1.0 if r["alpha"] is None else -float(r["alpha"]),
            int(r["seed"]),
            str(r["method"]),
        ),
    )
    for r in sorted_raw:
        a_str = "—" if r["alpha"] is None else f"{float(r['alpha']):.2f}"
        p_str = f"λ={float(r['tuned_lambda']):.3f}" if r["param_kind"] == "lambda" else f"L={int(r['tuned_L'])}"
        q_str = "yes" if r["calibration_qualified"] else "NO"
        b_str = "YES" if (r["alpha"] is not None and r["test_below_target"]) else "no"
        lines.append(
            f"| `{r['dataset']}` | {r['seed']} | {float(r['selectivity']):.2f} | {a_str} | `{r['method']}` | "
            f"{p_str} | {q_str} | {b_str} | "
            f"{float(r['mean_recall']):.4f} | {float(r['complete_set_rate']):.4f} | "
            f"{float(r['hard_decile_mean_recall']):.4f} | "
            f"{float(r['cand_mean']):.1f} | {float(r['cand_median']):.1f} | "
            f"{float(r['cand_p90']):.1f} | {float(r['cand_p99']):.1f} | {int(r['cand_max'])} | "
            f"{float(r['batch8_max_mean']):.1f} | {float(r['batch32_max_mean']):.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def build_tables_for_stem(stem: str, raw_dir: Path | None = None, tables_dir: Path | None = None) -> tuple[Path, Path]:
    r_dir = raw_dir if raw_dir is not None else (ROOT / "results" / "raw")
    t_dir = tables_dir if tables_dir is not None else (ROOT / "results" / "tables")
    t_dir.mkdir(parents=True, exist_ok=True)

    in_json = r_dir / f"{stem}.json"
    if not in_json.exists():
        raise FileNotFoundError(f"Raw Stage A result file not found: {in_json}")

    payload = json.loads(in_json.read_text(encoding="utf-8"))
    raw_records = payload.get("raw_records", [])
    if not raw_records:
        raise ValueError(f"No raw_records found in {in_json}")

    agg_rows = aggregate_across_seeds(raw_records)
    paired_rows = compute_paired_comparisons(raw_records)

    rel_src = (
        in_json.resolve().relative_to(ROOT.resolve()).as_posix()
        if in_json.resolve().is_relative_to(ROOT.resolve())
        else in_json.name
    )
    md_text = render_markdown_tables(payload, agg_rows, paired_rows, source_rel_path=rel_src)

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
                "n_exp00_parity_checks": len(payload.get("exp00_parity_checks", [])),
                "across_seed_summaries": agg_rows,
                "paired_t_comparisons": paired_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return out_md, out_summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile exp01 Stage A tables from raw JSON logs")
    parser.add_argument("--stem", type=str, default="exp01_csrp_stage_a", help="Filename stem in results/raw/")
    args = parser.parse_args()

    out_md, out_summary = build_tables_for_stem(args.stem)
    print(f"Wrote Stage A tables to {out_md} and {out_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
