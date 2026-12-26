#!/usr/bin/env python3
"""Deterministic publication figure builder reading ONLY from results/.

Generates PDF and PNG figures in results/figures/:
  - fig1_recall_by_eta_decile.{pdf,png}:
      Recall@10 by query residual-norm decile (D1..D10) for the four exp01b methods,
      unfiltered (selectivity 1.0), target 0.95 (alpha = 0.05), one panel per real
      dataset, 5-seed mean with 95% Student-t intervals.
  - fig2_relative_candidate_diff.{pdf,png}:
      Relative difference (%) in mean candidates, CSRP minus each of the three exp01b
      baselines across all 18 real-data settings, marking settings whose 95% paired
      Student-t interval includes zero.
  - fig3_candidates_vs_complete_set.{pdf,png}:
      Mean candidates per query (log10 scale) against complete-set rate for the four
      exp01b methods across all 18 real-data settings.
  - fig4_locked_clock_baseline_latency.{pdf,png}:
      Locked-clock GPU latency (us/query) of Exact-FP16, INT8-TC-Refine@0.99,
      PCA-TopL@0.95, and PCA-TopL@0.99, unfiltered, batch sizes 8 and 32
      (explicitly noting that CSRP latency was not measured).

Does not import torch or use the GPU. Reads strictly from results/raw/.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = ROOT / "results"

REAL_DATASETS: list[tuple[str, str]] = [
    ("dbpedia_openai_1536d", "DBpedia (OpenAI 1536d, N=100k)"),
    ("arxiv_instructorxl_768d", "arXiv (Instructor-XL 768d, N=190k)"),
    ("clip_vitl14_768d", "CLIP (ViT-L/14 768d, N=180k)"),
]

ALL_DATASETS_SHORT: list[tuple[str, str]] = [
    ("dbpedia_openai_1536d", "DBpedia\n(1536d)"),
    ("arxiv_instructorxl_768d", "arXiv\n(768d)"),
    ("clip_vitl14_768d", "CLIP\n(768d)"),
    ("synth_aniso_1024d", "Synthetic\n(1024d)"),
]

# Okabe-Ito color-blind-safe palette + distinct markers and line styles
EXP01B_STYLE: dict[str, dict[str, Any]] = {
    "CSRP": {
        "label": "CSRP",
        "color": "#0072B2",
        "marker": "o",
        "ls": "-",
    },
    "PCA-TopL-CRC-AnyL": {
        "label": "PCA-TopL-CRC-AnyL",
        "color": "#D55E00",
        "marker": "s",
        "ls": "--",
    },
    "PCA-TopL-EtaBin": {
        "label": "PCA-TopL-EtaBin",
        "color": "#009E73",
        "marker": "^",
        "ls": "-.",
    },
    "Constant-margin": {
        "label": "Constant-margin",
        "color": "#CC79A7",
        "marker": "D",
        "ls": ":",
    },
}

BASELINE_DIFF_STYLE: list[tuple[str, str, str, str]] = [
    ("PCA-TopL-CRC-AnyL", "vs. PCA-TopL-CRC-AnyL", "#D55E00", "s"),
    ("PCA-TopL-EtaBin", "vs. PCA-TopL-EtaBin", "#009E73", "^"),
    ("Constant-margin", "vs. Constant-margin", "#CC79A7", "D"),
]

LATENCY_METHODS_STYLE: list[tuple[str, str, str, str]] = [
    ("Exact-FP16", "Exact-FP16", "#222222", "o"),
    ("INT8-TC-Refine@0.99", "INT8-TC-Refine@0.99", "#E69F00", "D"),
    ("PCA-TopL@0.95", "PCA-TopL@0.95", "#009E73", "s"),
    ("PCA-TopL@0.99", "PCA-TopL@0.99", "#D55E00", "^"),
]


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.hashsalt": "csrp_technical_report_2026",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _mean_and_t_halfwidth(values: list[float] | np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot compute mean/CI of empty array.")
    mean_v = float(np.mean(arr))
    if arr.size < 2:
        return mean_v, 0.0
    sd_v = float(np.std(arr, ddof=1))
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=arr.size - 1))
    half = t_crit * sd_v / math.sqrt(float(arr.size))
    return mean_v, half


def _paired_t_ci(a: list[float], b: list[float], alpha: float = 0.05) -> tuple[float, float, float]:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape or arr_a.ndim != 1 or arr_a.size < 2:
        raise ValueError("Paired t-CI requires equal-length 1D arrays with size >= 2.")
    deltas = arr_a - arr_b
    mean_d, half = _mean_and_t_halfwidth(deltas, alpha=alpha)
    return mean_d, mean_d - half, mean_d + half


def _save_pdf_and_png(fig: plt.Figure, out_dir: Path, stem: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(
        pdf_path,
        format="pdf",
        bbox_inches="tight",
        metadata={"CreationDate": None, "Producer": "matplotlib", "Creator": "scripts/build_figures.py"},
    )
    fig.savefig(
        png_path,
        format="png",
        dpi=220,
        bbox_inches="tight",
        pil_kwargs={"pnginfo": None},
    )
    plt.close(fig)
    return pdf_path, png_path


def build_fig1_recall_by_eta_decile(exp01b_records: list[dict[str, Any]], out_dir: Path) -> tuple[Path, Path]:
    """Fig 1: Recall@10 by eta_q decile (D1..D10), unfiltered, target 0.95, 3 real datasets."""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), sharey=True)
    deciles = np.arange(1, 11, dtype=np.float64)
    offsets = {
        "CSRP": -0.18,
        "PCA-TopL-CRC-AnyL": -0.06,
        "PCA-TopL-EtaBin": 0.06,
        "Constant-margin": 0.18,
    }

    for ax, (ds_key, ds_title) in zip(axes, REAL_DATASETS):
        ax.axhline(0.95, color="#666666", linestyle="--", linewidth=1.0, zorder=1)
        for mfam, style in EXP01B_STYLE.items():
            rows = sorted(
                [
                    r
                    for r in exp01b_records
                    if r["dataset"] == ds_key
                    and abs(float(r["selectivity"]) - 1.0) < 1e-6
                    and abs(float(r["alpha"]) - 0.05) < 1e-6
                    and r["method_family"] == mfam
                ],
                key=lambda x: int(x["seed"]),
            )
            if len(rows) != 5:
                raise ValueError(f"Expected 5 seeds for {ds_key} {mfam}, got {len(rows)}")

            means: list[float] = []
            halfs: list[float] = []
            for d_idx in range(1, 11):
                vals = [float(r[f"eta_decile_{d_idx:02d}_recall"]) for r in rows]
                m_v, h_v = _mean_and_t_halfwidth(vals)
                means.append(m_v)
                halfs.append(h_v)

            x_pos = deciles + offsets[mfam]
            ax.errorbar(
                x_pos,
                means,
                yerr=halfs,
                label=style["label"],
                color=style["color"],
                marker=style["marker"],
                linestyle=style["ls"],
                linewidth=1.5,
                markersize=5.2,
                capsize=2.4,
                elinewidth=1.0,
                zorder=3,
            )

        ax.set_title(ds_title, pad=8)
        ax.set_xlabel("Query residual-norm decile (D1 = lowest $\\eta_q$)")
        ax.set_xticks(deciles)
        ax.set_xticklabels([f"D{i}" for i in range(1, 11)])
        ax.grid(True, axis="y", linestyle=":", alpha=0.55)
        ax.set_ylim(0.73, 1.015)

    axes[0].set_ylabel("Test Recall@10 (fraction of top-10 neighbors)")
    handles, labels = axes[0].get_legend_handles_labels()
    target_line = Line2D([0], [0], color="#666666", linestyle="--", linewidth=1.0, label="Target Recall@10 (0.95)")
    handles.append(target_line)
    labels.append("Target Recall@10 (0.95)")
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=5,
        frameon=True,
        bbox_to_anchor=(0.5, 1.06),
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    return _save_pdf_and_png(fig, out_dir, "fig1_recall_by_eta_decile")


def build_fig2_relative_candidate_diff(exp01b_records: list[dict[str, Any]], out_dir: Path) -> tuple[Path, Path]:
    """Fig 2: Relative difference (%) in mean candidates (CSRP minus each baseline) across 18 real settings."""
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.9), sharey=True)
    settings: list[tuple[float, float, str]] = [
        (1.00, 0.05, "Unfiltered ($\\sigma=1.0$), target 0.95"),
        (1.00, 0.01, "Unfiltered ($\\sigma=1.0$), target 0.99"),
        (0.10, 0.05, "Filtered ($\\sigma=0.10$), target 0.95"),
        (0.10, 0.01, "Filtered ($\\sigma=0.10$), target 0.99"),
        (0.02, 0.05, "Filtered ($\\sigma=0.02$), target 0.95"),
        (0.02, 0.01, "Filtered ($\\sigma=0.02$), target 0.99"),
    ]
    y_base = np.arange(len(settings), dtype=np.float64)[::-1]
    y_offsets = [-0.22, 0.0, 0.22]

    for ax, (ds_key, ds_title) in zip(axes, REAL_DATASETS):
        ax.axvline(0.0, color="#444444", linestyle="--", linewidth=1.1, zorder=1)
        for b_idx, (base_fam, base_label, color, marker) in enumerate(BASELINE_DIFF_STYLE):
            for s_idx, (sel, alpha, _) in enumerate(settings):
                csrp_rows = sorted(
                    [
                        r
                        for r in exp01b_records
                        if r["dataset"] == ds_key
                        and abs(float(r["selectivity"]) - sel) < 1e-6
                        and abs(float(r["alpha"]) - alpha) < 1e-6
                        and r["method_family"] == "CSRP"
                    ],
                    key=lambda x: int(x["seed"]),
                )
                base_rows = sorted(
                    [
                        r
                        for r in exp01b_records
                        if r["dataset"] == ds_key
                        and abs(float(r["selectivity"]) - sel) < 1e-6
                        and abs(float(r["alpha"]) - alpha) < 1e-6
                        and r["method_family"] == base_fam
                    ],
                    key=lambda x: int(x["seed"]),
                )
                if len(csrp_rows) != 5 or len(base_rows) != 5:
                    raise ValueError(f"Expected 5 paired seeds for {ds_key} sel={sel} alpha={alpha} {base_fam}")

                c_vals = [float(r["cand_mean"]) for r in csrp_rows]
                b_vals = [float(r["cand_mean"]) for r in base_rows]
                mean_b = float(np.mean(b_vals))
                mean_d, ci_lo, ci_hi = _paired_t_ci(c_vals, b_vals)
                includes_zero = (ci_lo <= 0.0 <= ci_hi)

                rel_mean = 100.0 * mean_d / mean_b
                rel_lo = 100.0 * ci_lo / mean_b
                rel_hi = 100.0 * ci_hi / mean_b
                y_pos = y_base[s_idx] + y_offsets[b_idx]

                ax.errorbar(
                    [rel_mean],
                    [y_pos],
                    xerr=[[rel_mean - rel_lo], [rel_hi - rel_mean]],
                    color=color,
                    marker=marker,
                    markersize=6.2,
                    markerfacecolor="white" if includes_zero else color,
                    markeredgecolor=color,
                    markeredgewidth=1.6,
                    elinewidth=1.25,
                    capsize=2.6,
                    linestyle="none",
                    zorder=3,
                )

        ax.set_title(ds_title, pad=8)
        ax.set_xlabel("Relative mean candidate difference (%)\n100 × (CSRP − Baseline) / Baseline")
        ax.grid(True, axis="x", linestyle=":", alpha=0.55)
        ax.set_yticks(y_base)
        ax.set_yticklabels([s[2] for s in settings])

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=color,
            marker=marker,
            linestyle="none",
            markersize=6.5,
            markerfacecolor=color,
            label=label,
        )
        for _, label, color, marker in BASELINE_DIFF_STYLE
    ]
    legend_handles.extend(
        [
            Line2D(
                [0],
                [0],
                color="#333333",
                marker="o",
                linestyle="none",
                markersize=6.5,
                markerfacecolor="#333333",
                label="Filled: 95% paired-t CI excludes 0",
            ),
            Line2D(
                [0],
                [0],
                color="#333333",
                marker="o",
                linestyle="none",
                markersize=6.5,
                markerfacecolor="white",
                markeredgewidth=1.6,
                label="Open: 95% paired-t CI includes 0 (inconclusive)",
            ),
        ]
    )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=3,
        frameon=True,
        bbox_to_anchor=(0.5, 1.11),
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    return _save_pdf_and_png(fig, out_dir, "fig2_relative_candidate_diff")


def build_fig3_candidates_vs_complete_set(exp01b_records: list[dict[str, Any]], out_dir: Path) -> tuple[Path, Path]:
    """Fig 3: Mean candidates (log10 scale) vs. complete-set rate across all 18 real-data settings."""
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.8), sharey="row")
    alphas_targets = [(0.05, "Target Recall@10 = 0.95 ($\\alpha=0.05$)"), (0.01, "Target Recall@10 = 0.99 ($\\alpha=0.01$)")]
    selectivities = [
        (1.00, "$\\sigma=1.0$"),
        (0.10, "$\\sigma=0.10$"),
        (0.02, "$\\sigma=0.02$"),
    ]
    method_order = ["CSRP", "PCA-TopL-CRC-AnyL", "PCA-TopL-EtaBin", "Constant-margin"]

    for r_idx, (alpha, row_label) in enumerate(alphas_targets):
        for c_idx, (ds_key, ds_title) in enumerate(REAL_DATASETS):
            ax = axes[r_idx, c_idx]
            for sel, sel_lbl in selectivities:
                pts_x: list[float] = []
                pts_y: list[float] = []
                for mfam in method_order:
                    rows = [
                        r
                        for r in exp01b_records
                        if r["dataset"] == ds_key
                        and abs(float(r["selectivity"]) - sel) < 1e-6
                        and abs(float(r["alpha"]) - alpha) < 1e-6
                        and r["method_family"] == mfam
                    ]
                    if len(rows) != 5:
                        raise ValueError(f"Expected 5 seeds for {ds_key} sel={sel} alpha={alpha} {mfam}")
                    x_comp = float(np.mean([float(r["complete_set_rate"]) for r in rows]))
                    y_cand = float(np.mean([float(r["cand_mean"]) for r in rows]))
                    pts_x.append(x_comp)
                    pts_y.append(y_cand)

                # Connect methods within the same (dataset, selectivity, alpha) setting in ascending complete-set order
                order = np.argsort(pts_x)
                ax.plot(
                    [pts_x[i] for i in order],
                    [pts_y[i] for i in order],
                    color="#BBBBBB",
                    linestyle="-",
                    linewidth=1.0,
                    zorder=1,
                )
                for mfam, x_comp, y_cand in zip(method_order, pts_x, pts_y):
                    st = EXP01B_STYLE[mfam]
                    ax.scatter(
                        [x_comp],
                        [y_cand],
                        color=st["color"],
                        marker=st["marker"],
                        s=46,
                        edgecolors="white",
                        linewidths=0.6,
                        zorder=3,
                    )

                # Annotate selectivity cluster in open space to the left of the minimum-x marker
                min_i = int(np.argmin(pts_x))
                ax.annotate(
                    sel_lbl,
                    xy=(pts_x[min_i], pts_y[min_i]),
                    xytext=(-7, 0),
                    textcoords="offset points",
                    ha="right",
                    va="center",
                    fontsize=7.8,
                    color="#333333",
                    bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
                )

            ax.set_yscale("log")
            ax.grid(True, which="major", linestyle=":", alpha=0.6)
            ax.grid(True, which="minor", axis="y", linestyle=":", alpha=0.25)
            if r_idx == 0:
                ax.set_title(ds_title, pad=8)
                ax.set_xlim(0.575, 0.845)
                ax.set_ylim(25.0, 5000.0)
            else:
                ax.set_xlabel("Complete-set rate (fraction with Recall@10 = 1.0)")
                ax.set_xlim(0.892, 0.978)
                ax.set_ylim(60.0, 22000.0)

        axes[r_idx, 0].set_ylabel(f"{row_label}\nMean candidates / query (count, log scale)")

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=st["color"],
            marker=st["marker"],
            linestyle="none",
            markersize=7.0,
            label=st["label"],
        )
        for st in EXP01B_STYLE.values()
    ]
    legend_handles.append(
        Line2D([0], [0], color="#BBBBBB", linestyle="-", linewidth=1.2, label="Same selectivity $\\sigma$ group")
    )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=5,
        frameon=True,
        bbox_to_anchor=(0.5, 1.04),
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    return _save_pdf_and_png(fig, out_dir, "fig3_candidates_vs_complete_set")


def build_fig4_locked_clock_latency(locked_records: list[dict[str, Any]], out_dir: Path) -> tuple[Path, Path]:
    """Fig 4: Unfiltered locked-clock GPU latency (B=8 and B=32); notes CSRP latency not measured."""
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4), sharey=True)
    batch_sizes = [(8, "Unfiltered GPU search, batch size B = 8"), (32, "Unfiltered GPU search, batch size B = 32")]
    x_base = np.arange(len(ALL_DATASETS_SHORT), dtype=np.float64)
    x_offsets = [-0.24, -0.08, 0.08, 0.24]

    for ax, (bsz, panel_title) in zip(axes, batch_sizes):
        for m_idx, (m_key, m_label, color, marker) in enumerate(LATENCY_METHODS_STYLE):
            means: list[float] = []
            halfs: list[float] = []
            for ds_key, _ in ALL_DATASETS_SHORT:
                rows = sorted(
                    [
                        r
                        for r in locked_records
                        if r["device"] == "cuda"
                        and abs(float(r["selectivity"]) - 1.0) < 1e-6
                        and int(r["batch_size"]) == bsz
                        and r["dataset"] == ds_key
                        and r["method"] == m_key
                    ],
                    key=lambda x: int(x["seed"]),
                )
                if len(rows) != 5:
                    raise ValueError(f"Expected 5 GPU seeds for {ds_key} B={bsz} {m_key}, got {len(rows)}")
                vals = [float(r["latency_us_median"]) for r in rows]
                m_v, h_v = _mean_and_t_halfwidth(vals)
                means.append(m_v)
                halfs.append(h_v)

            ax.errorbar(
                x_base + x_offsets[m_idx],
                means,
                yerr=halfs,
                label=m_label,
                color=color,
                marker=marker,
                linestyle="none",
                markersize=6.6,
                capsize=3.0,
                elinewidth=1.3,
                zorder=3,
            )

        ax.set_title(panel_title, pad=8)
        ax.set_xticks(x_base)
        ax.set_xticklabels([lbl for _, lbl in ALL_DATASETS_SHORT])
        ax.set_xlabel("Dataset (dimension)")
        ax.grid(True, axis="y", linestyle=":", alpha=0.6)
        ax.set_ylim(0.0, 355.0)

    axes[0].set_ylabel("Per-query GPU latency at locked clocks ($\\mu$s / query)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=4,
        frameon=True,
        bbox_to_anchor=(0.5, 1.06),
    )
    fig.text(
        0.5,
        -0.02,
        "RTX 4070 Laptop GPU locked at 1,980 MHz SM / 8,001 MHz memory (5 seeds, mean ± 95% t-CI). CSRP latency was not measured.",
        ha="center",
        va="top",
        fontsize=8.3,
        color="#333333",
    )
    fig.tight_layout(rect=(0.0, 0.02, 1.0, 0.96))
    return _save_pdf_and_png(fig, out_dir, "fig4_locked_clock_baseline_latency")


def generate_all_figures(results_dir: Path | None = None, out_dir: Path | None = None) -> list[Path]:
    """Generate all four figures (PDF + PNG) deterministically from results/."""
    _configure_matplotlib()
    res_dir = results_dir if results_dir is not None else DEFAULT_RESULTS_DIR
    raw_dir = res_dir / "raw"
    fig_dir = out_dir if out_dir is not None else (res_dir / "figures")

    exp01b_path = raw_dir / "exp01b_baselines.json"
    locked_path = raw_dir / "exp00_baseline_locked.json"
    if not exp01b_path.exists():
        raise FileNotFoundError(f"Missing required source file: {exp01b_path}")
    if not locked_path.exists():
        raise FileNotFoundError(f"Missing required source file: {locked_path}")

    exp01b_payload = json.loads(exp01b_path.read_text(encoding="utf-8"))
    locked_payload = json.loads(locked_path.read_text(encoding="utf-8"))
    exp01b_records = exp01b_payload["raw_records"]
    locked_records = locked_payload["raw_records"]

    written: list[Path] = []
    for pair in (
        build_fig1_recall_by_eta_decile(exp01b_records, fig_dir),
        build_fig2_relative_candidate_diff(exp01b_records, fig_dir),
        build_fig3_candidates_vs_complete_set(exp01b_records, fig_dir),
        build_fig4_locked_clock_latency(locked_records, fig_dir),
    ):
        written.extend(pair)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build deterministic PDF and PNG figures from results/")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Path to results/ directory (default: repo results/)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional override output directory (default: <results-dir>/figures)",
    )
    parser.add_argument("--check", action="store_true", help="Verify required raw logs exist without plotting")
    args = parser.parse_args(argv)

    raw_dir = args.results_dir / "raw"
    req = [raw_dir / "exp01b_baselines.json", raw_dir / "exp00_baseline_locked.json"]
    if args.check:
        missing = [str(p) for p in req if not p.exists()]
        if missing:
            print(f"Missing raw JSON files: {missing}", file=sys.stderr)
            return 1
        print("Verified required raw JSON inputs for build_figures.py.")
        return 0

    written = generate_all_figures(results_dir=args.results_dir, out_dir=args.out_dir)
    for p in written:
        print(f"Wrote {p.relative_to(ROOT) if p.is_relative_to(ROOT) else p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
