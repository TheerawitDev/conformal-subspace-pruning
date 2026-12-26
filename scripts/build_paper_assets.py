#!/usr/bin/env python3
"""Build the tables and figures used by manuscript/paper.tex from results/ only.

Writes
  manuscript/tables/*.tex    table bodies, \\input by paper.tex
  manuscript/figures/*.pdf   vector figures for the PDF
  manuscript/figures/*.png   raster copies for the Word version

No experiment is run and no file under results/ is modified.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
OUT = ROOT / "manuscript"

DATASETS = [
    ("dbpedia_openai_1536d", "DBpedia"),
    ("arxiv_instructorxl_768d", "arXiv"),
    ("clip_vitl14_768d", "CLIP"),
]
SYNTH = ("synth_aniso_1024d", "Synthetic")
SELECTIVITIES = [1.0, 0.10, 0.02]
ALPHAS = [0.05, 0.01]
SETTINGS = [(d, s, a) for d, _ in DATASETS for s in SELECTIVITIES for a in ALPHAS]

# Name in the result files -> name in the paper.
METHODS = [
    ("CSRP", "CSRP"),
    ("PCA-TopL-CRC-AnyL", "Global-$L$"),
    ("PCA-TopL-EtaBin", "Strat-$L$"),
    ("Constant-margin", "Const-margin"),
]
BASELINES = [m for m, _ in METHODS[1:]]
STYLE = {
    "CSRP": ("#0072B2", "o", "-"),
    "PCA-TopL-CRC-AnyL": ("#D55E00", "s", "--"),
    "PCA-TopL-EtaBin": ("#009E73", "^", "-."),
    "Constant-margin": ("#CC79A7", "D", ":"),
}
INK = "#222222"

Record = dict[str, Any]


def load(name: str) -> dict[str, Any]:
    return json.loads((RAW / name).read_text(encoding="utf-8"))


def values(records: list[Record], dataset: str, sel: float, alpha: float, method: str, key: str) -> np.ndarray:
    """Per-seed values in seed order; every setting has exactly five seeds."""
    rows = [
        r
        for r in records
        if r["dataset"] == dataset
        and math.isclose(r["selectivity"], sel)
        and r["alpha"] is not None
        and math.isclose(r["alpha"], alpha)
        and r["method_family"] == method
    ]
    rows.sort(key=lambda r: r["seed"])
    if len(rows) != 5:
        raise ValueError(f"expected 5 seeds for {dataset} {sel} {alpha} {method}, got {len(rows)}")
    return np.array([r[key] for r in rows], dtype=float)


def t_half(x: np.ndarray) -> float:
    return float(stats.t.ppf(0.975, x.size - 1) * x.std(ddof=1) / math.sqrt(x.size))


def paired(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float, float]:
    """Mean difference, 95% t interval, and two-sided p-value of a - b."""
    d = a - b
    half = t_half(d)
    if d.std(ddof=1) == 0.0:
        return float(d.mean()), float(d.mean()), float(d.mean()), 1.0 if d.mean() == 0 else 0.0
    return float(d.mean()), float(d.mean() - half), float(d.mean() + half), float(stats.ttest_rel(a, b).pvalue)


def outcomes(records: list[Record], baseline: str, key: str, higher_is_better: bool) -> tuple[int, int, int, int]:
    """Settings (of 18) in which CSRP is better/worse: by 95% interval, then after Holm correction."""
    res = []
    for d, s, a in SETTINGS:
        mean, lo, hi, p = paired(values(records, d, s, a, "CSRP", key), values(records, d, s, a, baseline, key))
        sign = 1 if higher_is_better else -1
        res.append((sign * mean, lo > 0 or hi < 0, p))
    better = sum(sig and m > 0 for m, sig, _ in res)
    worse = sum(sig and m < 0 for m, sig, _ in res)
    h_better = h_worse = 0
    for rank, (m, _, p) in enumerate(sorted(res, key=lambda r: r[2])):
        if p * (len(res) - rank) > 0.05:
            break
        h_better += m > 0
        h_worse += m < 0
    return better, worse, h_better, h_worse


# ---------------------------------------------------------------- tables


def num(x: float, digits: int = 0) -> str:
    return f"{x:,.{digits}f}"


def rate(x: float, digits: int = 3) -> str:
    s = f"{x:.{digits}f}"
    return s[1:] if s.startswith("0.") else s


def cand(x: float) -> str:
    return num(x, 1) if x < 100 else num(x)


def table_datasets(meta: dict[str, Any]) -> str:
    rows = []
    n_db = {"dbpedia_openai_1536d": 100_000, "arxiv_instructorxl_768d": 190_000, "clip_vitl14_768d": 180_000, "synth_aniso_1024d": 200_000}
    for key, label in [*DATASETS, SYNTH]:
        m = meta[key]
        rows.append(
            f"{label} & {m['dim']} & {num(n_db[key])} & {num(m['pool_rows'])} & "
            f"{100 * m['mean_vector_energy_ratio']:.1f} & {100 * m['top_64_energy_ratio']:.1f} & "
            f"{100 * m['top_64_energy_ratio_centered']:.1f} & {m['effective_rank_centered']:.1f} \\\\"
        )
    return "\n".join(rows)


def table_main(rec: list[Record]) -> str:
    rows: list[str] = []
    for di, (d, label) in enumerate(DATASETS):
        if di:
            rows.append("\\midrule")
        for s in SELECTIVITIES:
            for a in ALPHAS:
                lead = label if (s == 1.0 and a == 0.05) else ""
                cells = [lead, f"{s:.2f}" if a == 0.05 else "", f"{1 - a:.2f}"]
                for m, _ in METHODS:
                    cells += [
                        rate(values(rec, d, s, a, m, "mean_recall").mean()),
                        rate(values(rec, d, s, a, m, "eta_decile_10_recall").mean()),
                        cand(values(rec, d, s, a, m, "cand_mean").mean()),
                    ]
                rows.append(" & ".join(cells) + " \\\\")
    return "\n".join(rows)


OUTCOME_ROWS: list[tuple[str, str, bool] | None] = [
    ("Mean recall", "mean_recall", True),
    ("Recall, D10 (largest $\\eta_q$)", "eta_decile_10_recall", True),
    ("Recall, D9", "eta_decile_09_recall", True),
    ("Recall, D1 (smallest $\\eta_q$)", "eta_decile_01_recall", True),
    ("Recall, smallest-gap decile", "gap_hard_decile_recall", True),
    ("Complete-set rate", "complete_set_rate", True),
    None,
    ("Candidates, mean", "cand_mean", False),
    ("Candidates, median", "cand_median", False),
    ("Candidates, 99th percentile", "cand_p99", False),
    ("Largest of 8 queries", "batch8_max_mean", False),
    ("Largest of 32 queries", "batch32_max_mean", False),
]


def table_outcomes(rec: list[Record]) -> str:
    rows = []
    for spec in OUTCOME_ROWS:
        if spec is None:
            rows.append("\\midrule")
            continue
        label, key, higher = spec
        cells = [label]
        for b in BASELINES:
            w, l, hw, hl = outcomes(rec, b, key, higher)
            cells += [f"{w}--{l}", f"{hw}--{hl}"]
        rows.append(" & ".join(cells) + " \\\\")
    return "\n".join(rows)


def latency(rec: list[Record], dataset: str, batch: int, method: str, sel: float = 1.0) -> np.ndarray:
    rows = [
        r
        for r in rec
        if r["dataset"] == dataset
        and r["device"] == "cuda"
        and math.isclose(r["selectivity"], sel)
        and r["batch_size"] == batch
        and r["method"] == method
    ]
    rows.sort(key=lambda r: r["seed"])
    if len(rows) != 5:
        raise ValueError(f"expected 5 seeds for {dataset} B={batch} {method}, got {len(rows)}")
    return np.array([r["latency_us_median"] for r in rows], dtype=float)


LATENCY_COLS = ["Exact-FP32", "Exact-FP16", "INT8-TC-Refine@0.99", "PCA-TopL@0.95", "PCA-TopL@0.99", "CS-Exact"]


def table_latency(rec: list[Record]) -> str:
    rows = []
    for bi, batch in enumerate((8, 32)):
        if bi:
            rows.append("\\midrule")
        for di, (d, label) in enumerate([*DATASETS, SYNTH]):
            cells = [str(batch) if di == 0 else "", label]
            for m in LATENCY_COLS:
                x = latency(rec, d, batch, m).mean()
                cells.append(num(x) if x >= 1000 else num(x, 1))
            rows.append(" & ".join(cells) + " \\\\")
    return "\n".join(rows)


def table_parameters(rec: list[Record], diag: list[dict[str, Any]]) -> str:
    rows: list[str] = []
    for di, (d, label) in enumerate(DATASETS):
        if di:
            rows.append("\\midrule")
        for s in SELECTIVITIES:
            for a in ALPHAS:
                bins = np.array(
                    [x["bin_tuned_L"] for x in diag if x["dataset"] == d and math.isclose(x["selectivity"], s) and math.isclose(x["alpha"], a)],
                    dtype=float,
                )
                if bins.shape != (5, 5):
                    raise ValueError(f"unexpected stratum table for {d} {s} {a}: {bins.shape}")
                cells = [
                    label if (s == 1.0 and a == 0.05) else "",
                    f"{s:.2f}" if a == 0.05 else "",
                    f"{1 - a:.2f}",
                    f"{values(rec, d, s, a, 'CSRP', 'tuned_lambda').mean():.3f}",
                    f"{values(rec, d, s, a, 'Constant-margin', 'tuned_margin').mean():.3f}",
                    num(values(rec, d, s, a, "PCA-TopL-CRC-AnyL", "tuned_L").mean()),
                    *[num(x) for x in bins.mean(axis=0)],
                ]
                rows.append(" & ".join(cells) + " \\\\")
    return "\n".join(rows)


def table_tails(rec: list[Record]) -> str:
    rows: list[str] = []
    for di, (d, label) in enumerate(DATASETS):
        if di:
            rows.append("\\midrule")
        for s in SELECTIVITIES:
            for a in ALPHAS:
                cells = [label if (s == 1.0 and a == 0.05) else "", f"{s:.2f}" if a == 0.05 else "", f"{1 - a:.2f}"]
                for m, _ in METHODS:
                    cells.append(rate(values(rec, d, s, a, m, "complete_set_rate").mean()))
                for m in ("CSRP", "PCA-TopL-EtaBin", "Constant-margin"):
                    cells += [cand(values(rec, d, s, a, m, k).mean()) for k in ("cand_median", "cand_p99", "batch32_max_mean")]
                rows.append(" & ".join(cells) + " \\\\")
    return "\n".join(rows)


def table_synthetic(rec: list[Record]) -> str:
    rows = []
    d = SYNTH[0]
    for s in SELECTIVITIES:
        for a in ALPHAS:
            cells = [f"{s:.2f}" if a == 0.05 else "", f"{1 - a:.2f}"]
            for m, _ in METHODS:
                cells += [rate(values(rec, d, s, a, m, "mean_recall").mean()), num(values(rec, d, s, a, m, "cand_mean").mean(), 1)]
            rows.append(" & ".join(cells) + " \\\\")
    return "\n".join(rows)


# ---------------------------------------------------------------- figures


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
            "mathtext.fontset": "stixsans",
            "font.size": 7.5,
            "axes.titlesize": 8,
            "axes.labelsize": 7.5,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.6,
            "axes.edgecolor": "#555555",
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )


def save(fig: plt.Figure, out: Path, stem: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None})
    fig.savefig(out / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def handle(method: str, label: str, line: bool = True) -> Line2D:
    c, mk, ls = STYLE[method]
    return Line2D([], [], color=c, marker=mk, ls=ls if line else "none", lw=1.2, ms=4, label=label)


def fig_deciles(rec: list[Record], out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.05), sharey=True)
    x = np.arange(1, 11)
    for ax, (d, label) in zip(axes, DATASETS):
        ax.axhline(0.95, color="#777777", lw=0.7, zorder=1)
        for j, (m, _) in enumerate(METHODS):
            c, mk, ls = STYLE[m]
            v = np.array([values(rec, d, 1.0, 0.05, m, f"eta_decile_{i:02d}_recall") for i in x])
            ax.errorbar(
                x + 0.13 * (j - 1.5), v.mean(axis=1), yerr=[t_half(r) for r in v],
                color=c, marker=mk, ls=ls, lw=1.1, ms=3.4, elinewidth=0.6, capsize=1.4, capthick=0.6, zorder=3,
            )
        ax.set_title(label)
        ax.set_xticks(x)
        ax.set_xlabel("Decile of query residual norm $\\eta_q$")
        ax.set_ylim(0.75, 1.01)
        ax.yaxis.grid(True, color="#e6e6e6", lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Recall@10")
    hs = [handle(m, lab) for m, lab in METHODS] + [Line2D([], [], color="#777777", lw=0.7, label="Target")]
    fig.legend(handles=hs, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.13), columnspacing=1.8)
    fig.tight_layout(pad=0.3, w_pad=0.9)
    save(fig, out, "deciles")


def fig_relative(rec: list[Record], out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.35), sharex=True, sharey=True)
    cfg = [(s, a) for s in SELECTIVITIES for a in ALPHAS]
    for ax, (d, label) in zip(axes, DATASETS):
        ax.axvline(0, color="#777777", lw=0.7, zorder=1)
        for i, (s, a) in enumerate(cfg):
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color="#f5f5f5", zorder=0, lw=0)
            for j, b in enumerate(BASELINES):
                c, mk, _ = STYLE[b]
                x, y = values(rec, d, s, a, "CSRP", "cand_mean"), values(rec, d, s, a, b, "cand_mean")
                mean, lo, hi, _p = paired(x, y)
                k = 100 / y.mean()
                sig = lo > 0 or hi < 0
                ax.errorbar(
                    mean * k, i + 0.25 * (j - 1), xerr=[[(mean - lo) * k], [(hi - mean) * k]], color=c, marker=mk,
                    ms=3.8, mfc=c if sig else "white", mew=0.9, elinewidth=0.8, capsize=1.5, capthick=0.7, zorder=3,
                )
        ax.set_title(label)
        ax.set_ylim(len(cfg) - 0.5, -0.5)
        ax.xaxis.grid(True, color="#e6e6e6", lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(cfg)))
    axes[0].set_yticklabels([f"$\\sigma$ = {s:.2f}, target {1 - a:.2f}" for s, a in cfg])
    for ax in axes:
        ax.tick_params(axis="y", length=0)
    axes[1].set_xlabel("Difference in mean candidates, CSRP relative to baseline (%)")
    names = dict(METHODS)
    fig.legend(handles=[handle(b, "vs. " + names[b], line=False) for b in BASELINES], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.55, 1.12))
    fig.tight_layout(pad=0.3, w_pad=0.9)
    save(fig, out, "relative_candidates")


def fig_tails(rec: list[Record], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.35, 2.5))
    y, ticks, labels = 0.0, [], []
    for d, label in DATASETS:
        ax.text(1.02, y + 1.5, label, transform=ax.get_yaxis_transform(), rotation=270, va="center", ha="left", fontsize=7.5)
        for m, lab in METHODS:
            c, _, _ = STYLE[m]
            med, mean, p99 = (values(rec, d, 1.0, 0.05, m, k).mean() for k in ("cand_median", "cand_mean", "cand_p99"))
            ax.plot([med, p99], [y, y], color=c, lw=1.4, zorder=2, solid_capstyle="butt")
            ax.plot(med, y, marker="o", ms=4.2, mfc="white", mec=c, mew=1.0, zorder=3)
            ax.plot(p99, y, marker="|", ms=7, mec=c, mew=1.5, zorder=3)
            ax.plot(mean, y, marker="D", ms=3.6, color=c, mec="white", mew=0.4, zorder=4)
            ticks.append(y)
            labels.append(lab)
            y += 1
        y += 0.8
    ax.set_xscale("log")
    ax.set_xlim(45, 45000)
    ax.set_ylim(y - 1.2, -0.6)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color="#e6e6e6", lw=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel("Candidates per query (log scale)")
    hs = [
        Line2D([], [], color=INK, marker="o", mfc="white", ls="none", ms=4.2, label="Median"),
        Line2D([], [], color=INK, marker="D", ls="none", ms=3.6, label="Mean"),
        Line2D([], [], color=INK, marker="|", ls="none", ms=7, mew=1.5, label="99th percentile"),
    ]
    fig.legend(handles=hs, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.55, 1.09), handletextpad=0.3, columnspacing=1.4)
    fig.tight_layout(pad=0.3)
    save(fig, out, "tails")


def build(out: Path = OUT) -> list[Path]:
    b = load("exp01b_baselines.json")
    rec, diag = b["raw_records"], b["etabin_diagnostics"]
    base = load("exp00_baseline.json")
    locked = load("exp00_baseline_locked.json")["raw_records"]
    tables: dict[str, Callable[[], str]] = {
        "datasets": lambda: table_datasets(base["dataset_metadata"]),
        "main": lambda: table_main(rec),
        "outcomes": lambda: table_outcomes(rec),
        "latency": lambda: table_latency(locked),
        "parameters": lambda: table_parameters(rec, diag),
        "tails": lambda: table_tails(rec),
        "synthetic": lambda: table_synthetic(rec),
    }
    tdir = out / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, fn in tables.items():
        p = tdir / f"{name}.tex"
        p.write_text("% Generated by scripts/build_paper_assets.py. Do not edit.\n" + fn() + "\n", encoding="utf-8", newline="\n")
        written.append(p)
    style()
    for draw in (fig_deciles, fig_relative, fig_tails):
        draw(rec, out / "figures")
    return written


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT, help="output directory (default: manuscript/)")
    for path in build(ap.parse_args().out):
        print("wrote", path)
