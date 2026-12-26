#!/usr/bin/env python3
"""Recompute result numbers in manuscript/report.md from results/ and verify exact text agreement.

The tables and the main claims are covered; some numbers in the prose are not.

Each entry in build_check_entries() records:
  - quoted_sentence: exact sentence or Markdown table row that must appear in manuscript/report.md
  - source_file: relative path under results/ used to recompute the value
  - calculation: human-readable description of the formula applied to source_file
  - expected_value: expected numerical/string result
  - text_token: exact formatted substring inside quoted_sentence
  - compute_fn: deterministic callable recomputing the value from loaded results/ payloads
  - formatter: formatting callable mapping recomputed value -> formatted string (must equal text_token)
  - abs_tol: numerical tolerance comparing recomputed float against expected_value

Exits with status 0 when all quoted sentences exist in manuscript/report.md and all recomputed
values match both expected_value and text_token; exits with status 1 on any missing quote or mismatch.
Does not import torch or use the GPU.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Callable

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT_PATH = ROOT / "manuscript" / "report.md"
DEFAULT_RESULTS_DIR = ROOT / "results"

REAL_DATASETS = (
    "dbpedia_openai_1536d",
    "arxiv_instructorxl_768d",
    "clip_vitl14_768d",
)


@dataclass(frozen=True)
class NumberCheckEntry:
    quoted_sentence: str
    source_file: str
    calculation: str
    expected_value: float | int | str
    text_token: str
    compute_fn: Callable[[dict[str, Any]], float | int | str]
    formatter: Callable[[Any], str]
    abs_tol: float = 1e-6


def _paired_t_ci95(vals_a: list[float], vals_b: list[float]) -> tuple[float, float, float]:
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size < 2:
        raise ValueError(f"Invalid paired arrays: {a.shape} vs {b.shape}")
    d = a - b
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1))
    t_crit = float(stats.t.ppf(0.975, df=a.size - 1))
    half = t_crit * sd_d / math.sqrt(float(a.size))
    return mean_d, mean_d - half, mean_d + half


def load_results_bundle(results_dir: Path) -> dict[str, Any]:
    rel_paths = [
        "raw/exp00_baseline.json",
        "raw/exp00_baseline_locked.json",
        "raw/exp00_baseline_locked_fp32_forensics.json",
        "tables/exp00_baseline_locked_summary.json",
        "raw/exp01_csrp_stage_a.json",
        "tables/exp01_csrp_stage_a_summary.json",
        "raw/exp01_l_grid_check.json",
        "raw/exp01b_baselines.json",
        "tables/exp01b_baselines_summary.json",
    ]
    bundle: dict[str, Any] = {}
    for rp in rel_paths:
        full = results_dir / rp
        if not full.exists():
            raise FileNotFoundError(f"Missing required results file: {full}")
        bundle[rp] = json.loads(full.read_text(encoding="utf-8"))

    # Pre-index exp01b raw records by (dataset, round(sel, 2), round(alpha, 2), method_family) sorted by seed
    idx_1b: dict[tuple[str, float, float, str], list[dict[str, Any]]] = {}
    for r in bundle["raw/exp01b_baselines.json"]["raw_records"]:
        key = (r["dataset"], round(float(r["selectivity"]), 2), round(float(r["alpha"]), 2), r["method_family"])
        idx_1b.setdefault(key, []).append(r)
    for k_idx in idx_1b:
        idx_1b[k_idx].sort(key=lambda x: int(x["seed"]))
    bundle["_idx_exp01b"] = idx_1b
    return bundle


def _exp01b_real18_tally(
    bundle: dict[str, Any],
    baseline: str,
    metric: str,
    alpha_filter: float | None = None,
    sel_filter: tuple[float, ...] = (1.0, 0.10, 0.02),
) -> tuple[int, int, int, list[float], list[float], list[float], list[float]]:
    """Return (pos_count, neg_count, inc_count, pos_deltas, neg_deltas, pos_rel_pct, neg_rel_pct)."""
    idx_1b = bundle["_idx_exp01b"]
    pos_d: list[float] = []
    neg_d: list[float] = []
    pos_rel: list[float] = []
    neg_rel: list[float] = []
    alphas = (alpha_filter,) if alpha_filter is not None else (0.05, 0.01)
    total = 0
    for ds in REAL_DATASETS:
        for sel in sel_filter:
            for alpha in alphas:
                total += 1
                ra = idx_1b[(ds, round(sel, 2), round(alpha, 2), "CSRP")]
                rb = idx_1b[(ds, round(sel, 2), round(alpha, 2), baseline)]
                va = [float(r[metric]) for r in ra]
                vb = [float(r[metric]) for r in rb]
                mean_b = float(np.mean(vb))
                md, lo, hi = _paired_t_ci95(va, vb)
                rel = 100.0 * md / mean_b if mean_b != 0.0 else 0.0
                if lo > 0.0:
                    pos_d.append(md)
                    pos_rel.append(rel)
                elif hi < 0.0:
                    neg_d.append(md)
                    neg_rel.append(rel)
    inc = total - len(pos_d) - len(neg_d)
    return len(pos_d), len(neg_d), inc, pos_d, neg_d, pos_rel, neg_rel


def build_check_entries() -> list[NumberCheckEntry]:
    entries: list[NumberCheckEntry] = []

    def add(
        quoted_sentence: str,
        source_file: str,
        calculation: str,
        expected_value: float | int | str,
        text_token: str,
        compute_fn: Callable[[dict[str, Any]], float | int | str],
        formatter: Callable[[Any], str],
        abs_tol: float = 1e-3,
    ) -> None:
        entries.append(
            NumberCheckEntry(
                quoted_sentence=quoted_sentence,
                source_file=source_file,
                calculation=calculation,
                expected_value=expected_value,
                text_token=text_token,
                compute_fn=compute_fn,
                formatter=formatter,
                abs_tol=abs_tol,
            )
        )

    # --- Abstract & Introduction claims ---
    q_abs_cm = (
        "Across 18 real-embedding settings on DBpedia, arXiv, and CLIP over five seeds, "
        "scaling by $\\eta_q \\rho_i$ lowers mean candidates in 11 of 18 settings (`13.1%` to `42.5%`) "
        "relative to a calibrated constant margin and raises recall on the largest-residual decile in all 18."
    )
    add(
        q_abs_cm,
        "raw/exp01b_baselines.json",
        "Count of 18 real settings where CSRP minus Constant-margin cand_mean 95% t-CI < 0",
        11,
        "11 of 18",
        lambda b: _exp01b_real18_tally(b, "Constant-margin", "cand_mean")[1],
        lambda v: f"{int(v)} of 18",
        0.0,
    )
    add(
        q_abs_cm,
        "raw/exp01b_baselines.json",
        "Minimum relative cand_mean reduction (%) of CSRP vs Constant-margin among 11 CI-significant wins",
        13.13,
        "13.1%",
        lambda b: min(-x for x in _exp01b_real18_tally(b, "Constant-margin", "cand_mean")[6]),
        lambda v: f"{float(v):.1f}%",
        0.05,
    )
    add(
        q_abs_cm,
        "raw/exp01b_baselines.json",
        "Maximum relative cand_mean reduction (%) of CSRP vs Constant-margin among 11 CI-significant wins",
        42.45,
        "42.5%",
        lambda b: max(-x for x in _exp01b_real18_tally(b, "Constant-margin", "cand_mean")[6]),
        lambda v: f"{float(v):.1f}%",
        0.05,
    )
    add(
        q_abs_cm,
        "raw/exp01b_baselines.json",
        "Count of 18 real settings where CSRP minus Constant-margin D10 recall 95% t-CI > 0",
        18,
        "all 18.",
        lambda b: _exp01b_real18_tally(b, "Constant-margin", "eta_decile_10_recall")[0],
        lambda v: f"all {int(v)}.",
        0.0,
    )

    q_abs_eta = (
        "Stratifying standard PCA into five database-fixed $\\eta_q$ budgets (`PCA-TopL-EtaBin`) "
        "recovers most of that gain over a single PCA budget while reaching higher mean recall in 9 of 18 settings."
    )
    add(
        q_abs_eta,
        "raw/exp01b_baselines.json",
        "Count of 18 real settings where CSRP minus PCA-TopL-EtaBin mean_recall 95% t-CI < 0",
        9,
        "9 of 18 settings",
        lambda b: _exp01b_real18_tally(b, "PCA-TopL-EtaBin", "mean_recall")[1],
        lambda v: f"{int(v)} of 18 settings",
        0.0,
    )

    q_intro_cs = (
        "Bounding $\\cos\\theta_\\perp(q, x_i) \\le 1$ deterministically via Cauchy-Schwarz (`CS-Exact`) "
        "avoids neighbor loss completely, yet spherical concentration in $d - r \\ge 704$ dimensions makes "
        "the worst-case envelope $\\eta_q \\rho_i$ so loose that `CS-Exact` retains `19.9%` to `97.8%` of "
        "real embedding corpora in unfiltered search (`results/raw/exp00_baseline.json`)."
    )
    add(
        q_intro_cs,
        "raw/exp00_baseline.json",
        "Minimum 5-seed mean unfiltered candidate ratio (%) of CS-Exact across 3 real datasets",
        19.91,
        "19.9%",
        lambda b: min(
            100.0
            * float(
                np.mean(
                    [
                        r["candidate_ratio"]
                        for r in b["raw/exp00_baseline.json"]["raw_records"]
                        if r["device"] == "cuda"
                        and r["dataset"] == ds
                        and r["selectivity"] == 1.0
                        and r["batch_size"] == 32
                        and r["method"] == "CS-Exact"
                    ]
                )
            )
            for ds in REAL_DATASETS
        ),
        lambda v: f"{float(v):.1f}%",
        0.05,
    )
    add(
        q_intro_cs,
        "raw/exp00_baseline.json",
        "Maximum 5-seed mean unfiltered candidate ratio (%) of CS-Exact across 3 real datasets",
        97.815,
        "97.8%",
        lambda b: max(
            100.0
            * float(
                np.mean(
                    [
                        r["candidate_ratio"]
                        for r in b["raw/exp00_baseline.json"]["raw_records"]
                        if r["device"] == "cuda"
                        and r["dataset"] == ds
                        and r["selectivity"] == 1.0
                        and r["batch_size"] == 32
                        and r["method"] == "CS-Exact"
                    ]
                )
            )
            for ds in REAL_DATASETS
        ),
        lambda v: f"{float(v):.1f}%",
        0.05,
    )

    # --- Table 1 & Experimental setup dataset metadata (raw/exp00_baseline.json) ---
    t1_rows = [
        (
            "dbpedia_openai_1536d",
            "| `dbpedia_openai_1536d` | DBpedia (`text-embedding-3-large`, Qdrant) | 1536 | 115,386 | 100,000 | $1.000 \\pm 0.000$ | 86.589 | 0.46623 | 0.08584 | 225.801 | 0.41863 |",
            1536,
            115386,
            100000,
            86.589,
            0.46623,
            0.08584,
            225.801,
            0.41863,
        ),
        (
            "arxiv_instructorxl_768d",
            "| `arxiv_instructorxl_768d` | arXiv titles (`Instructor-XL`, Qdrant) | 768 | 199,982 | 190,000 | $1.000 \\pm 0.000$ | 3.170 | 0.80120 | 0.55883 | 110.483 | 0.55236 |",
            768,
            199982,
            190000,
            3.170,
            0.80120,
            0.55883,
            110.483,
            0.55236,
        ),
        (
            "clip_vitl14_768d",
            "| `clip_vitl14_768d` | Midjourney prompts (`CLIP ViT-L/14`, mitermix) | 768 | 192,317 | 180,000 | $1.000 \\pm 0.000$ | 4.609 | 0.76190 | 0.45457 | 95.919 | 0.56493 |",
            768,
            192317,
            180000,
            4.609,
            0.76190,
            0.45457,
            95.919,
            0.56493,
        ),
        (
            "synth_aniso_1024d",
            "| `synth_aniso_1024d` | Variable-norm anisotropic ($\\beta=0.85, \\sigma=0.35$) | 1024 | 208,192 | 200,000 | $1.065 \\pm 0.385$ | 6.140 | 0.96665 | 0.00544 | 6.119 | 0.96665 |",
            1024,
            208192,
            200000,
            6.140,
            0.96665,
            0.00544,
            6.119,
            0.96665,
        ),
    ]
    for ds, row_q, dim, pool, ndb, er, t64, mve, erc, t64c in t1_rows:
        add(
            row_q,
            "raw/exp00_baseline.json",
            f"Dataset {ds} dimension d",
            dim,
            f"| {dim} |",
            lambda b, d=ds: int(b["raw/exp00_baseline.json"]["dataset_metadata"][d]["dim"]),
            lambda v: f"| {int(v)} |",
            0.0,
        )
        add(
            row_q,
            "raw/exp00_baseline.json",
            f"Dataset {ds} deduplicated pool_rows",
            pool,
            f"{pool:,d}",
            lambda b, d=ds: int(b["raw/exp00_baseline.json"]["dataset_metadata"][d]["pool_rows"]),
            lambda v: f"{int(v):,d}",
            0.0,
        )
        add(
            row_q,
            "raw/exp00_baseline.json",
            f"Dataset {ds} database size n_db",
            ndb,
            f"{ndb:,d}",
            lambda b, d=ds: int(b["raw/exp00_baseline.json"]["config"]["datasets"][d]["n_db"]),
            lambda v: f"{int(v):,d}",
            0.0,
        )
        add(
            row_q,
            "raw/exp00_baseline.json",
            f"Dataset {ds} uncentered effective_rank",
            er,
            f"{er:.3f}",
            lambda b, d=ds: float(b["raw/exp00_baseline.json"]["dataset_metadata"][d]["effective_rank"]),
            lambda v: f"{float(v):.3f}",
            1e-4,
        )
        add(
            row_q,
            "raw/exp00_baseline.json",
            f"Dataset {ds} uncentered top_64_energy_ratio",
            t64,
            f"{t64:.5f}",
            lambda b, d=ds: float(b["raw/exp00_baseline.json"]["dataset_metadata"][d]["top_64_energy_ratio"]),
            lambda v: f"{float(v):.5f}",
            1e-5,
        )
        add(
            row_q,
            "raw/exp00_baseline.json",
            f"Dataset {ds} mean_vector_energy_ratio",
            mve,
            f"{mve:.5f}",
            lambda b, d=ds: float(b["raw/exp00_baseline.json"]["dataset_metadata"][d]["mean_vector_energy_ratio"]),
            lambda v: f"{float(v):.5f}",
            1e-5,
        )
        add(
            row_q,
            "raw/exp00_baseline.json",
            f"Dataset {ds} effective_rank_centered",
            erc,
            f"{erc:.3f}",
            lambda b, d=ds: float(b["raw/exp00_baseline.json"]["dataset_metadata"][d]["effective_rank_centered"]),
            lambda v: f"{float(v):.3f}",
            1e-4,
        )
        add(
            row_q,
            "raw/exp00_baseline.json",
            f"Dataset {ds} top_64_energy_ratio_centered",
            t64c,
            f"{t64c:.5f}",
            lambda b, d=ds: float(b["raw/exp00_baseline.json"]["dataset_metadata"][d]["top_64_energy_ratio_centered"]),
            lambda v: f"{float(v):.5f}",
            1e-5,
        )

    q_spec_prose = (
        "Uncentered effective ranks on arXiv (`3.170`) and CLIP (`4.609`) look small because a shared "
        "mean vector holds `55.88%` (`0.55883`) of total energy on arXiv and `45.46%` (`0.45457`) on CLIP; "
        "centering raises their effective ranks to `110.483` and `95.919` and lowers top-64 energy from "
        "`80.12%` and `76.19%` to `55.24%` and `56.49%`."
    )
    add(
        q_spec_prose,
        "raw/exp00_baseline.json",
        "arXiv mean_vector_energy_ratio as percentage",
        55.883,
        "55.88%",
        lambda b: 100.0 * float(b["raw/exp00_baseline.json"]["dataset_metadata"]["arxiv_instructorxl_768d"]["mean_vector_energy_ratio"]),
        lambda v: f"{float(v):.2f}%",
        0.01,
    )
    add(
        q_spec_prose,
        "raw/exp00_baseline.json",
        "CLIP mean_vector_energy_ratio as percentage",
        45.457,
        "45.46%",
        lambda b: 100.0 * float(b["raw/exp00_baseline.json"]["dataset_metadata"]["clip_vitl14_768d"]["mean_vector_energy_ratio"]),
        lambda v: f"{float(v):.2f}%",
        0.01,
    )

    # --- exp00 locked telemetry, forensics, Table 2, and latency claims ---
    q_exp00_tel = (
        "Across `944` locked-clock baseline records (`971` attempts), accepted GPU runs held "
        "`1,980 / 8,001 MHz` with `0` low-clock events (`49–73 °C`, max `90.48 W`); `22` of `24` "
        "high-IQR runs recovered on retry, leaving `2` of `944` unstable (`dbpedia_openai_1536d` "
        "seed `42`, $\\sigma = 0.10, B = 8$ on `Exact-FP16` at `0.212` relative IQR and `RP-TopL@0.95` "
        "at `0.217`; `results/tables/exp00_baseline_locked_summary.json`)."
    )
    add(
        q_exp00_tel,
        "raw/exp00_baseline_locked.json",
        "Total primary records in exp00_baseline_locked.json",
        944,
        "`944`",
        lambda b: len(b["raw/exp00_baseline_locked.json"]["raw_records"]),
        lambda v: f"`{int(v)}`",
        0.0,
    )
    add(
        q_exp00_tel,
        "raw/exp00_baseline_locked.json",
        "Total timing attempts in exp00_baseline_locked.json",
        971,
        "`971`",
        lambda b: len(b["raw/exp00_baseline_locked.json"]["all_timing_attempts"]),
        lambda v: f"`{int(v)}`",
        0.0,
    )
    add(
        q_exp00_tel,
        "tables/exp00_baseline_locked_summary.json",
        "Peak GPU power in watts across exp00_baseline_locked",
        90.477,
        "90.48 W",
        lambda b: float(b["tables/exp00_baseline_locked_summary.json"]["telemetry_and_calibration_overview"]["gpu_power_w_global_max"]),
        lambda v: f"{float(v):.2f} W",
        0.01,
    )
    add(
        q_exp00_tel,
        "tables/exp00_baseline_locked_summary.json",
        "Unstable record count after retries in exp00_baseline_locked",
        2,
        "`2` of `944`",
        lambda b: int(b["tables/exp00_baseline_locked_summary.json"]["telemetry_and_calibration_overview"]["unstable_record_count"]),
        lambda v: f"`{int(v)}` of `944`",
        0.0,
    )

    q_exp00_for = (
        "Against `float64` ground truth, `results/raw/exp00_baseline_locked_fp32_forensics.json` "
        "logged `5` single-neighbor `float32` boundary swaps: `1` on `CS-Exact` (`dbpedia_openai_1536d` "
        "seed `44`, $\\sigma = 0.10$, query `757`, where Stage 1 kept the neighbor at `0.8157 > 0.2380` "
        "and Stage-2 `float32` rounding swapped a `0.18`-ULP tie) and `4` on `Exact-FP32` "
        "(`arxiv_instructorxl_768d` seed `45` query `570` at `2.01` ULPs; `synth_aniso_1024d` seeds "
        "`42, 45` at `4.57` and `6.54` ULPs), confirming zero Stage-1 pruning errors in `CS-Exact`."
    )
    add(
        q_exp00_for,
        "raw/exp00_baseline_locked_fp32_forensics.json",
        "Total exact-method float32 vs float64 ULP discrepancy events",
        5,
        "`5` single-neighbor",
        lambda b: int(b["raw/exp00_baseline_locked_fp32_forensics.json"]["total_exact_method_discrepancy_events"]),
        lambda v: f"`{int(v)}` single-neighbor",
        0.0,
    )
    add(
        q_exp00_for,
        "raw/exp00_baseline_locked_fp32_forensics.json",
        "Gap in float32 ULPs for CS-Exact DBpedia seed 44 query 757 event",
        0.1751,
        "0.18",
        lambda b: float(b["raw/exp00_baseline_locked_fp32_forensics.json"]["events"][0]["gap_in_fp32_ulps"]),
        lambda v: f"{float(v):.2f}",
        0.01,
    )
    add(
        q_exp00_for,
        "raw/exp00_baseline_locked_fp32_forensics.json",
        "Gap in float32 ULPs for Exact-FP32 arXiv seed 45 query 570 event",
        2.013,
        "2.01",
        lambda b: float(b["raw/exp00_baseline_locked_fp32_forensics.json"]["events"][1]["gap_in_fp32_ulps"]),
        lambda v: f"{float(v):.2f}",
        0.01,
    )

    # Table 2: all 8 rows x 8 columns recomputed from raw/exp00_baseline_locked.json and raw/exp00_baseline.json
    t2_rows = [
        (8, "dbpedia_openai_1536d", "| 8 | `dbpedia_openai_1536d` | 369.9 | 186.0 | 167.0 | 95.7 | 236.7 | 8571.0 | 0.8951 | 0.9691 |", [369.9, 186.0, 167.0, 95.7, 236.7, 8571.0], [0.8951, 0.9691]),
        (8, "arxiv_instructorxl_768d", "| 8 | `arxiv_instructorxl_768d` | 350.8 | 184.5 | 165.4 | 96.6 | 297.0 | 7222.6 | 0.8117 | 0.9472 |", [350.8, 184.5, 165.4, 96.6, 297.0, 7222.6], [0.8117, 0.9472]),
        (8, "clip_vitl14_768d", "| 8 | `clip_vitl14_768d` | 327.5 | 174.4 | 161.3 | 105.0 | 294.2 | 5365.0 | 0.7852 | 0.9330 |", [327.5, 174.4, 161.3, 105.0, 294.2, 5365.0], [0.7852, 0.9330]),
        (8, "synth_aniso_1024d", "| 8 | `synth_aniso_1024d` | 472.9 | 240.3 | 187.1 | 109.6 | 110.3 | 297.7 | 0.9476 | 0.9988 |", [472.9, 240.3, 187.1, 109.6, 110.3, 297.7], [0.9476, 0.9988]),
        (32, "dbpedia_openai_1536d", "| 32 | `dbpedia_openai_1536d` | 101.9 | 51.7 | 44.1 | 74.9 | 209.5 | 8037.8 | 0.8951 | 0.9691 |", [101.9, 51.7, 44.1, 74.9, 209.5, 8037.8], [0.8951, 0.9691]),
        (32, "arxiv_instructorxl_768d", "| 32 | `arxiv_instructorxl_768d` | 99.1 | 53.1 | 57.2 | 56.3 | 254.8 | 7569.3 | 0.8117 | 0.9472 |", [99.1, 53.1, 57.2, 56.3, 254.8, 7569.3], [0.8117, 0.9472]),
        (32, "clip_vitl14_768d", "| 32 | `clip_vitl14_768d` | 92.7 | 51.0 | 52.3 | 45.5 | 256.3 | 6482.6 | 0.7852 | 0.9330 |", [92.7, 51.0, 52.3, 45.5, 256.3, 6482.6], [0.7852, 0.9330]),
        (32, "synth_aniso_1024d", "| 32 | `synth_aniso_1024d` | 126.7 | 67.3 | 68.0 | 27.7 | 25.9 | 122.3 | 0.9476 | 0.9988 |", [126.7, 67.3, 68.0, 27.7, 25.9, 122.3], [0.9476, 0.9988]),
    ]
    t2_methods = ["Exact-FP32", "Exact-FP16", "INT8-TC-Refine@0.99", "PCA-TopL@0.95", "PCA-TopL@0.99", "CS-Exact"]
    for bsz, ds, row_q, exp_lats, exp_d10s in t2_rows:
        for m_name, exp_lat in zip(t2_methods, exp_lats):
            add(
                row_q,
                "raw/exp00_baseline_locked.json",
                f"5-seed mean latency_us_median for {ds} cuda sel=1.0 B={bsz} {m_name}",
                exp_lat,
                f"{exp_lat:.1f}",
                lambda b, d=ds, bs=bsz, mn=m_name: float(
                    np.mean(
                        [
                            float(r["latency_us_median"])
                            for r in b["raw/exp00_baseline_locked.json"]["raw_records"]
                            if r["device"] == "cuda"
                            and r["dataset"] == d
                            and abs(float(r["selectivity"]) - 1.0) < 1e-6
                            and int(r["batch_size"]) == bs
                            and r["method"] == mn
                        ]
                    )
                ),
                lambda v: f"{float(v):.1f}",
                0.06,
            )
        for m_name, exp_d10 in zip(["PCA-TopL@0.95", "PCA-TopL@0.99"], exp_d10s):
            add(
                row_q,
                "raw/exp00_baseline.json",
                f"5-seed mean hard_decile_mean_recall for {ds} cuda sel=1.0 B={bsz} {m_name}",
                exp_d10,
                f"{exp_d10:.4f}",
                lambda b, d=ds, bs=bsz, mn=m_name: float(
                    np.mean(
                        [
                            float(r["hard_decile_mean_recall"])
                            for r in b["raw/exp00_baseline.json"]["raw_records"]
                            if r["device"] == "cuda"
                            and r["dataset"] == d
                            and abs(float(r["selectivity"]) - 1.0) < 1e-6
                            and int(r["batch_size"]) == bs
                            and r["method"] == mn
                        ]
                    )
                ),
                lambda v: f"{float(v):.4f}",
                1e-4,
            )

    q_cs_slow = (
        "`CS-Exact` keeps `97.8%` of DBpedia (`97,815.0` vectors), `48.1%` of arXiv (`91,359.0`), "
        "and `19.9%` of CLIP (`35,835.2`), running `30.8x` to `155.4x` slower than `Exact-FP16` "
        "(`174.4–186.0` µs/q at $B = 8$; `51.0–53.1` µs/q at $B = 32$, with `0.9924–0.9980` "
        "mean recall)."
    )
    add(
        q_cs_slow,
        "raw/exp00_baseline_locked.json",
        "Minimum ratio of 5-seed mean latency_us_median (CS-Exact / Exact-FP16) across unfiltered real B in {8,32}",
        30.77,
        "30.8x",
        lambda b: min(
            float(
                np.mean(
                    [
                        float(r["latency_us_median"])
                        for r in b["raw/exp00_baseline_locked.json"]["raw_records"]
                        if r["device"] == "cuda" and r["dataset"] == ds and r["selectivity"] == 1.0 and r["batch_size"] == bs and r["method"] == "CS-Exact"
                    ]
                )
            )
            / float(
                np.mean(
                    [
                        float(r["latency_us_median"])
                        for r in b["raw/exp00_baseline_locked.json"]["raw_records"]
                        if r["device"] == "cuda" and r["dataset"] == ds and r["selectivity"] == 1.0 and r["batch_size"] == bs and r["method"] == "Exact-FP16"
                    ]
                )
            )
            for ds in REAL_DATASETS
            for bs in (8, 32)
        ),
        lambda v: f"{float(v):.1f}x",
        0.05,
    )
    add(
        q_cs_slow,
        "raw/exp00_baseline_locked.json",
        "Maximum ratio of 5-seed mean latency_us_median (CS-Exact / Exact-FP16) across unfiltered real B in {8,32}",
        155.42,
        "155.4x",
        lambda b: max(
            float(
                np.mean(
                    [
                        float(r["latency_us_median"])
                        for r in b["raw/exp00_baseline_locked.json"]["raw_records"]
                        if r["device"] == "cuda" and r["dataset"] == ds and r["selectivity"] == 1.0 and r["batch_size"] == bs and r["method"] == "CS-Exact"
                    ]
                )
            )
            / float(
                np.mean(
                    [
                        float(r["latency_us_median"])
                        for r in b["raw/exp00_baseline_locked.json"]["raw_records"]
                        if r["device"] == "cuda" and r["dataset"] == ds and r["selectivity"] == 1.0 and r["batch_size"] == bs and r["method"] == "Exact-FP16"
                    ]
                )
            )
            for ds in REAL_DATASETS
            for bs in (8, 32)
        ),
        lambda v: f"{float(v):.1f}x",
        0.05,
    )

    q_filt_speedup = (
        "Under predicate filters ($\\sigma \\in \\{0.10, 0.02\\}$ at GPU $B = 8$), active sets shrink and "
        "`PCA-TopL@0.99` is faster than `Exact-FP16` in every setting by `1.19x` (`1.1857x`, arXiv "
        "$\\sigma = 0.02$) to `1.66x` (`1.6569x`, synthetic $\\sigma = 0.02$; `1.19x` to `1.28x` on real "
        "data, remaining faster on the 4 clean DBpedia $\\sigma = 0.10$ seeds `[-60.4, -19.3]` µs/q)."
    )
    add(
        q_filt_speedup,
        "tables/exp00_baseline_locked_summary.json",
        "Minimum speedup_ratio_mean of filtered GPU B=8 PCA-TopL@0.99 over Exact-FP16",
        1.1857,
        "1.1857x",
        lambda b: min(
            float(r["speedup_ratio_mean"])
            for r in b["tables/exp00_baseline_locked_summary.json"]["paired_comparisons"]
            if r["device"] == "cuda"
            and int(r["batch_size"]) == 8
            and float(r["selectivity"]) < 1.0
            and r["candidate_method"] == "PCA-TopL@0.99"
            and r["reference_method"] == "Exact-FP16"
        ),
        lambda v: f"{float(v):.4f}x",
        1e-4,
    )
    add(
        q_filt_speedup,
        "tables/exp00_baseline_locked_summary.json",
        "Maximum speedup_ratio_mean of filtered GPU B=8 PCA-TopL@0.99 over Exact-FP16",
        1.6569,
        "1.6569x",
        lambda b: max(
            float(r["speedup_ratio_mean"])
            for r in b["tables/exp00_baseline_locked_summary.json"]["paired_comparisons"]
            if r["device"] == "cuda"
            and int(r["batch_size"]) == 8
            and float(r["selectivity"]) < 1.0
            and r["candidate_method"] == "PCA-TopL@0.99"
            and r["reference_method"] == "Exact-FP16"
        ),
        lambda v: f"{float(v):.4f}x",
        1e-4,
    )

    # --- Stage A (raw/exp01_csrp_stage_a.json & raw/exp01_l_grid_check.json) ---
    q_s1_cal = (
        "Five-seed mean test `Recall@10` reached at least `0.9508` ($\\alpha = 0.05$) and `0.9909` "
        "($\\alpha = 0.01$) in every setting; consistent with CRC's marginal expectation over calibration "
        "and test draws, single seeds landed below target in `11` of `60` runs at `0.95` (lowest `0.9433`) "
        "and `8` of `60` at `0.99` (lowest `0.9892`)."
    )
    add(
        q_s1_cal,
        "raw/exp01_csrp_stage_a.json",
        "Count of 60 Stage-A CSRP seed runs at alpha=0.05 with test mean_recall < 0.95",
        11,
        "`11` of `60`",
        lambda b: sum(
            1
            for r in b["raw/exp01_csrp_stage_a.json"]["raw_records"]
            if r["method"].startswith("CSRP@") and abs(float(r["alpha"]) - 0.05) < 1e-6 and float(r["mean_recall"]) < 0.95
        ),
        lambda v: f"`{int(v)}` of `60`",
        0.0,
    )
    add(
        q_s1_cal,
        "raw/exp01_csrp_stage_a.json",
        "Minimum single-seed test mean_recall among 60 Stage-A CSRP runs at alpha=0.05",
        0.9433,
        "0.9433",
        lambda b: min(
            float(r["mean_recall"])
            for r in b["raw/exp01_csrp_stage_a.json"]["raw_records"]
            if r["method"].startswith("CSRP@") and abs(float(r["alpha"]) - 0.05) < 1e-6
        ),
        lambda v: f"{float(v):.4f}",
        1e-4,
    )
    add(
        q_s1_cal,
        "raw/exp01_csrp_stage_a.json",
        "Count of 60 Stage-A CSRP seed runs at alpha=0.01 with test mean_recall < 0.99",
        8,
        "`8` of `60`",
        lambda b: sum(
            1
            for r in b["raw/exp01_csrp_stage_a.json"]["raw_records"]
            if r["method"].startswith("CSRP@") and abs(float(r["alpha"]) - 0.01) < 1e-6 and float(r["mean_recall"]) < 0.99
        ),
        lambda v: f"`{int(v)}` of `60`",
        0.0,
    )
    add(
        q_s1_cal,
        "raw/exp01_csrp_stage_a.json",
        "Minimum single-seed test mean_recall among 60 Stage-A CSRP runs at alpha=0.01",
        0.9892,
        "0.9892",
        lambda b: min(
            float(r["mean_recall"])
            for r in b["raw/exp01_csrp_stage_a.json"]["raw_records"]
            if r["method"].startswith("CSRP@") and abs(float(r["alpha"]) - 0.01) < 1e-6
        ),
        lambda v: f"{float(v):.4f}",
        1e-4,
    )

    q_s1_tallies = (
        "Against Stage A's 33-budget `PCA-TopL-CRC`, `CSRP` raised `D10` recall in `18/18` real settings "
        "(`+0.0179` to `+0.1763`), lowered `complete_set_rate` in `12/18` (by up to `-0.1080`, higher in "
        "`0`), and used fewer mean candidates in `11/18`."
    )
    add(
        q_s1_tallies,
        "tables/exp01_csrp_stage_a_summary.json",
        "Stage A real-18 count where CSRP minus 33-budget PCA-TopL-CRC cand_mean 95% t-CI < 0",
        11,
        "11/18",
        lambda b: sum(
            1
            for p in b["tables/exp01_csrp_stage_a_summary.json"]["paired_t_comparisons"]
            if p["comparison"] == "CSRP_vs_PCA-TopL-CRC_main"
            and p["dataset"] in REAL_DATASETS
            and float(p["metrics"]["cand_mean"]["ci95_high"]) < 0.0
        ),
        lambda v: f"{int(v)}/18",
        0.0,
    )
    add(
        q_s1_tallies,
        "tables/exp01_csrp_stage_a_summary.json",
        "Stage A real-18 worst complete_set_rate delta (CSRP minus PCA-TopL-CRC)",
        -0.1080,
        "-0.1080",
        lambda b: min(
            float(p["metrics"]["complete_set_rate"]["mean_delta"])
            for p in b["tables/exp01_csrp_stage_a_summary.json"]["paired_t_comparisons"]
            if p["comparison"] == "CSRP_vs_PCA-TopL-CRC_main" and p["dataset"] in REAL_DATASETS
        ),
        lambda v: f"{float(v):.4f}",
        1e-4,
    )

    q_s1_grid = (
        "A post-hoc Stage-1 rank check (`results/raw/exp01_l_grid_check.json`, accurate within "
        "`0.00049` mean recall) showed that `3` of those `11` candidate wins came from coarse "
        "33-grid jumps, motivating `exp01b`."
    )
    add(
        q_s1_grid,
        "raw/exp01_l_grid_check.json",
        "Max abs difference between Stage-1 rank-estimated and recorded mean recall in exp01_l_grid_check.json",
        0.00049,
        "0.00049",
        lambda b: max(abs(float(r["coarse_est"][0]) - float(r["coarse_rec"][0])) for r in b["raw/exp01_l_grid_check.json"]),
        lambda v: f"{float(v):.5f}",
        1e-5,
    )

    # --- Table 3: all 11 rows x 3 baselines recomputed directly from raw/exp01b_baselines.json ---
    t3_specs = [
        ("| Mean `Recall@10`: higher / lower / inconclusive | 3 / 0 / 15 | 0 / 9 / 9 | 1 / 0 / 17 |", "mean_recall", False, [(3, 0, 15), (0, 9, 9), (1, 0, 17)]),
        ("| Largest-residual decile (`D10`) recall: higher / lower / inconclusive | 18 / 0 / 0 | 5 / 0 / 13 | 18 / 0 / 0 |", "eta_decile_10_recall", False, [(18, 0, 0), (5, 0, 13), (18, 0, 0)]),
        ("| Smallest-gap decile (no $\\eta_q$) recall: higher / lower / inconclusive | 2 / 1 / 15 | 0 / 3 / 15 | 0 / 3 / 15 |", "gap_hard_decile_recall", False, [(2, 1, 15), (0, 3, 15), (0, 3, 15)]),
        ("| Complete-set rate (`Recall@10 = 1`): higher / lower / inconclusive | 0 / 7 / 11 | 0 / 13 / 5 | 0 / 6 / 12 |", "complete_set_rate", False, [(0, 7, 11), (0, 13, 5), (0, 6, 12)]),
        ("| Low-residual decile (`D1`) recall: higher / lower / inconclusive | 0 / 18 / 0 | 3 / 5 / 10 | 0 / 18 / 0 |", "eta_decile_01_recall", False, [(0, 18, 0), (3, 5, 10), (0, 18, 0)]),
        ("| Next-highest residual decile (`D9`) recall: higher / lower / inconclusive | 16 / 0 / 2 | 0 / 13 / 5 | 18 / 0 / 0 |", "eta_decile_09_recall", False, [(16, 0, 2), (0, 13, 5), (18, 0, 0)]),
        ("| Mean candidates (`cand_mean`): fewer / more / inconclusive | 8 / 6 / 4 | 12 / 5 / 1 | 11 / 0 / 7 |", "cand_mean", True, [(8, 6, 4), (12, 5, 1), (11, 0, 7)]),
        ("| Median candidates (`cand_median`): fewer / more / inconclusive | 16 / 1 / 1 | 16 / 1 / 1 | 18 / 0 / 0 |", "cand_median", True, [(16, 1, 1), (16, 1, 1), (18, 0, 0)]),
        ("| 99th-percentile candidates (`cand_p99`): fewer / more / inconclusive | 0 / 18 / 0 | 0 / 14 / 4 | 0 / 17 / 1 |", "cand_p99", True, [(0, 18, 0), (0, 14, 4), (0, 17, 1)]),
        ("| Mean of batch-8 maximum (`batch8_max_mean`): fewer / more / inconclusive | 0 / 18 / 0 | 5 / 9 / 4 | 3 / 10 / 5 |", "batch8_max_mean", True, [(0, 18, 0), (5, 9, 4), (3, 10, 5)]),
        ("| Mean of batch-32 maximum (`batch32_max_mean`): fewer / more / inconclusive | 0 / 18 / 0 | 0 / 14 / 4 | 0 / 16 / 2 |", "batch32_max_mean", True, [(0, 18, 0), (0, 14, 4), (0, 16, 2)]),
    ]
    baselines_3 = ["PCA-TopL-CRC-AnyL", "PCA-TopL-EtaBin", "Constant-margin"]
    for row_q, m_key, is_cand, exp_triples in t3_specs:
        for base_name, (e1_cnt, e2_cnt, e3_cnt) in zip(baselines_3, exp_triples):
            tok = f"{e1_cnt} / {e2_cnt} / {e3_cnt}"

            def _calc_triple(b: dict[str, Any], bn: str = base_name, mk: str = m_key, ic: bool = is_cand) -> str:
                pos, neg, inc, _, _, _, _ = _exp01b_real18_tally(b, bn, mk)
                return f"{neg} / {pos} / {inc}" if ic else f"{pos} / {neg} / {inc}"

            add(
                row_q,
                "raw/exp01b_baselines.json",
                f"18-setting 95% paired-t tally for {m_key} against {base_name}",
                tok,
                tok,
                _calc_triple,
                str,
                0.0,
            )

    # --- Table 4: all 10 rows x 4 methods x 3 metrics recomputed from raw/exp01b_baselines.json ---
    t4_specs = [
        ("dbpedia_openai_1536d", 1.00, 0.05, "| `dbpedia_openai_1536d` | 1.00 | 0.05 | 0.9528 / 0.9652 / 1862.5 | 0.9508 / 0.8676 / 592.4 | 0.9546 / 0.9458 / 665.2 | 0.9505 / 0.9250 / 1760.2 |", [("CSRP", 0.9528, 0.9652, 1862.5), ("PCA-TopL-CRC-AnyL", 0.9508, 0.8676, 592.4), ("PCA-TopL-EtaBin", 0.9546, 0.9458, 665.2), ("Constant-margin", 0.9505, 0.9250, 1760.2)]),
        ("dbpedia_openai_1536d", 1.00, 0.01, "| `dbpedia_openai_1536d` | 1.00 | 0.01 | 0.9914 / 0.9922 / 6562.3 | 0.9904 / 0.9654 / 2151.0 | 0.9941 / 0.9915 / 2784.8 | 0.9913 / 0.9784 / 7007.8 |", [("CSRP", 0.9914, 0.9922, 6562.3), ("PCA-TopL-CRC-AnyL", 0.9904, 0.9654, 2151.0), ("PCA-TopL-EtaBin", 0.9941, 0.9915, 2784.8), ("Constant-margin", 0.9913, 0.9784, 7007.8)]),
        ("dbpedia_openai_1536d", 0.02, 0.01, "| `dbpedia_openai_1536d` | 0.02 | 0.01 | 0.9914 / 0.9924 / 176.1 | 0.9897 / 0.9654 / 195.4 | 0.9936 / 0.9909 / 228.7 | 0.9911 / 0.9839 / 179.0 |", [("CSRP", 0.9914, 0.9924, 176.1), ("PCA-TopL-CRC-AnyL", 0.9897, 0.9654, 195.4), ("PCA-TopL-EtaBin", 0.9936, 0.9909, 228.7), ("Constant-margin", 0.9911, 0.9839, 179.0)]),
        ("arxiv_instructorxl_768d", 1.00, 0.05, "| `arxiv_instructorxl_768d` | 1.00 | 0.05 | 0.9516 / 0.9468 / 1705.5 | 0.9491 / 0.7953 / 876.4 | 0.9551 / 0.9216 / 1240.8 | 0.9506 / 0.8177 / 2056.2 |", [("CSRP", 0.9516, 0.9468, 1705.5), ("PCA-TopL-CRC-AnyL", 0.9491, 0.7953, 876.4), ("PCA-TopL-EtaBin", 0.9551, 0.9216, 1240.8), ("Constant-margin", 0.9506, 0.8177, 2056.2)]),
        ("arxiv_instructorxl_768d", 1.00, 0.01, "| `arxiv_instructorxl_768d` | 1.00 | 0.01 | 0.9921 / 0.9950 / 4961.4 | 0.9905 / 0.9406 / 5357.8 | 0.9952 / 0.9930 / 7916.1 | 0.9909 / 0.9445 / 8583.2 |", [("CSRP", 0.9921, 0.9950, 4961.4), ("PCA-TopL-CRC-AnyL", 0.9905, 0.9406, 5357.8), ("PCA-TopL-EtaBin", 0.9952, 0.9930, 7916.1), ("Constant-margin", 0.9909, 0.9445, 8583.2)]),
        ("arxiv_instructorxl_768d", 0.02, 0.01, "| `arxiv_instructorxl_768d` | 0.02 | 0.01 | 0.9916 / 0.9897 / 182.0 | 0.9900 / 0.9501 / 274.2 | 0.9951 / 0.9917 / 350.7 | 0.9914 / 0.9660 / 251.2 |", [("CSRP", 0.9916, 0.9897, 182.0), ("PCA-TopL-CRC-AnyL", 0.9900, 0.9501, 274.2), ("PCA-TopL-EtaBin", 0.9951, 0.9917, 350.7), ("Constant-margin", 0.9914, 0.9660, 251.2)]),
        ("clip_vitl14_768d", 1.00, 0.05, "| `clip_vitl14_768d` | 1.00 | 0.05 | 0.9529 / 0.9724 / 1576.3 | 0.9544 / 0.7827 / 744.8 | 0.9593 / 0.9208 / 1290.8 | 0.9521 / 0.8623 / 1901.6 |", [("CSRP", 0.9529, 0.9724, 1576.3), ("PCA-TopL-CRC-AnyL", 0.9544, 0.7827, 744.8), ("PCA-TopL-EtaBin", 0.9593, 0.9208, 1290.8), ("Constant-margin", 0.9521, 0.8623, 1901.6)]),
        ("clip_vitl14_768d", 1.00, 0.01, "| `clip_vitl14_768d` | 1.00 | 0.01 | 0.9921 / 0.9915 / 8217.6 | 0.9900 / 0.9293 / 5974.2 | 0.9951 / 0.9866 / 8776.9 | 0.9923 / 0.9678 / 12087.5 |", [("CSRP", 0.9921, 0.9915, 8217.6), ("PCA-TopL-CRC-AnyL", 0.9900, 0.9293, 5974.2), ("PCA-TopL-EtaBin", 0.9951, 0.9866, 8776.9), ("Constant-margin", 0.9923, 0.9678, 12087.5)]),
        ("clip_vitl14_768d", 0.10, 0.01, "| `clip_vitl14_768d` | 0.10 | 0.01 | 0.9909 / 0.9942 / 367.5 | 0.9908 / 0.9472 / 864.0 | 0.9943 / 0.9880 / 1192.0 | 0.9909 / 0.9608 / 638.7 |", [("CSRP", 0.9909, 0.9942, 367.5), ("PCA-TopL-CRC-AnyL", 0.9908, 0.9472, 864.0), ("PCA-TopL-EtaBin", 0.9943, 0.9880, 1192.0), ("Constant-margin", 0.9909, 0.9608, 638.7)]),
        ("synth_aniso_1024d", 1.00, 0.01, "| `synth_aniso_1024d` | 1.00 | 0.01 | 1.0000 / 1.0000 / 32.0 | 0.9929 / 0.9876 / 12.0 | 0.9962 / 0.9948 / 12.8 | 1.0000 / 1.0000 / 32.0 |", [("CSRP", 1.0000, 1.0000, 32.0), ("PCA-TopL-CRC-AnyL", 0.9929, 0.9876, 12.0), ("PCA-TopL-EtaBin", 0.9962, 0.9948, 12.8), ("Constant-margin", 1.0000, 1.0000, 32.0)]),
    ]
    for ds, sel, alpha, row_q, m_cells in t4_specs:
        for mfam, exp_rec, exp_d10, exp_cand in m_cells:
            cell_tok = f"{exp_rec:.4f} / {exp_d10:.4f} / {exp_cand:.1f}"

            def _calc_cell(
                b: dict[str, Any], d: str = ds, s: float = sel, a: float = alpha, mf: str = mfam
            ) -> str:
                rows = b["_idx_exp01b"][(d, round(s, 2), round(a, 2), mf)]
                mr = float(np.mean([float(r["mean_recall"]) for r in rows]))
                d10 = float(np.mean([float(r["eta_decile_10_recall"]) for r in rows]))
                cm = float(np.mean([float(r["cand_mean"]) for r in rows]))
                return f"{mr:.4f} / {d10:.4f} / {cm:.1f}"

            add(
                row_q,
                "raw/exp01b_baselines.json",
                f"5-seed mean (mean_recall / D10 / cand_mean) for {ds} sel={sel} a={alpha} {mfam}",
                cell_tok,
                cell_tok,
                _calc_cell,
                str,
                0.0,
            )

    # --- exp01b prose numbers, worse ledger, Discussion, and Limitations ---
    q_etabin_bins = (
        "In `exp01b` (`results/raw/exp01b_baselines.json`, Table 3 and Table 4), all `600` bin "
        "calibrations of `PCA-TopL-EtaBin` (`166` to `230` calibration queries per bin) qualified "
        "with `0` uncalibrated bins."
    )
    add(
        q_etabin_bins,
        "raw/exp01b_baselines.json",
        "Total qualified EtaBin bin calibrations across 120 EtaBin records (5 bins each)",
        600,
        "`600`",
        lambda b: sum(
            sum(1 for q in r["eta_bin_qualified"] if q)
            for r in b["raw/exp01b_baselines.json"]["raw_records"]
            if r["method_family"] == "PCA-TopL-EtaBin"
        ),
        lambda v: f"`{int(v)}`",
        0.0,
    )
    add(
        q_etabin_bins,
        "raw/exp01b_baselines.json",
        "Minimum calibration bin sample size across all 600 EtaBin bins",
        166,
        "`166`",
        lambda b: min(
            min(int(c) for c in r["eta_bin_cal_sizes"])
            for r in b["raw/exp01b_baselines.json"]["raw_records"]
            if r["method_family"] == "PCA-TopL-EtaBin"
        ),
        lambda v: f"`{int(v)}`",
        0.0,
    )
    add(
        q_etabin_bins,
        "raw/exp01b_baselines.json",
        "Maximum calibration bin sample size across all 600 EtaBin bins",
        230,
        "`230`",
        lambda b: max(
            max(int(c) for c in r["eta_bin_cal_sizes"])
            for r in b["raw/exp01b_baselines.json"]["raw_records"]
            if r["method_family"] == "PCA-TopL-EtaBin"
        ),
        lambda v: f"`{int(v)}`",
        0.0,
    )

    q_cm_prose = (
        "Against `Constant-margin`, `CSRP`'s $\\eta_q \\rho_i^{\\text{hi}}$ scaling lowers `cand_mean` "
        "in `11` of `18` real settings by `13.1%` to `42.5%` (more in `0`, `7` inconclusive), lowers "
        "`cand_median` in `18/18` (`8.5%` to `90.3%`), and lifts `D10` recall in `18/18` (`+0.0085` to "
        "`+0.1291`; Figure 1 and Figure 2)."
    )
    add(
        q_cm_prose,
        "raw/exp01b_baselines.json",
        "Minimum D10 recall gain of CSRP over Constant-margin across 18 real settings",
        0.0085,
        "+0.0085",
        lambda b: min(_exp01b_real18_tally(b, "Constant-margin", "eta_decile_10_recall")[3]),
        lambda v: f"{float(v):+.4f}",
        1e-4,
    )
    add(
        q_cm_prose,
        "raw/exp01b_baselines.json",
        "Maximum D10 recall gain of CSRP over Constant-margin across 18 real settings",
        0.1291,
        "+0.1291",
        lambda b: max(_exp01b_real18_tally(b, "Constant-margin", "eta_decile_10_recall")[3]),
        lambda v: f"{float(v):+.4f}",
        1e-4,
    )

    q_anyl_prose = (
        "Against integer-budget `PCA-TopL-CRC-AnyL`, `CSRP` remains higher on `D10` in `18/18` "
        "settings (`+0.0268` to `+0.1897`), yet its `8` `cand_mean` wins (`-9.9%` to `-57.5%`) are "
        "all filtered ($\\sigma \\in \\{0.10, 0.02\\}$); in unfiltered search, `CSRP` uses `+37.6%` "
        "to `+214.4%` more mean candidates in `5` of `6` settings (`1` inconclusive, plus `+20.0%` "
        "on DBpedia $\\sigma = 0.10, \\alpha = 0.05$)."
    )
    add(
        q_anyl_prose,
        "raw/exp01b_baselines.json",
        "Minimum D10 recall gain of CSRP over PCA-TopL-CRC-AnyL across 18 real settings",
        0.0268,
        "+0.0268",
        lambda b: min(_exp01b_real18_tally(b, "PCA-TopL-CRC-AnyL", "eta_decile_10_recall")[3]),
        lambda v: f"{float(v):+.4f}",
        1e-4,
    )
    add(
        q_anyl_prose,
        "raw/exp01b_baselines.json",
        "Maximum D10 recall gain of CSRP over PCA-TopL-CRC-AnyL across 18 real settings",
        0.1897,
        "+0.1897",
        lambda b: max(_exp01b_real18_tally(b, "PCA-TopL-CRC-AnyL", "eta_decile_10_recall")[3]),
        lambda v: f"{float(v):+.4f}",
        1e-4,
    )
    add(
        q_anyl_prose,
        "raw/exp01b_baselines.json",
        "Minimum unfiltered cand_mean relative increase (%) of CSRP over PCA-TopL-CRC-AnyL",
        37.55,
        "+37.6%",
        lambda b: min(_exp01b_real18_tally(b, "PCA-TopL-CRC-AnyL", "cand_mean", sel_filter=(1.0,))[5]),
        lambda v: f"{float(v):+.1f}%",
        0.06,
    )
    add(
        q_anyl_prose,
        "raw/exp01b_baselines.json",
        "Maximum unfiltered cand_mean relative increase (%) of CSRP over PCA-TopL-CRC-AnyL",
        214.4,
        "+214.4%",
        lambda b: max(_exp01b_real18_tally(b, "PCA-TopL-CRC-AnyL", "cand_mean", sel_filter=(1.0,))[5]),
        lambda v: f"{float(v):+.1f}%",
        0.06,
    )

    q_etabin_prose = (
        "Giving standard PCA five $\\eta_q$-range budgets (`PCA-TopL-EtaBin`) closes most of the `D10` "
        "gap: at target `0.99`, all `9` real-data `D10` comparisons with `CSRP` are inconclusive "
        "(`0.9866–0.9934` vs. `0.9876–0.9953`), and at target `0.95`, `CSRP` stays higher in `5` of `9` "
        "settings (`+0.0132` to `+0.0517`, `4` inconclusive)."
    )
    add(
        q_etabin_prose,
        "raw/exp01b_baselines.json",
        "Count of 9 real settings at alpha=0.01 where CSRP vs PCA-TopL-EtaBin D10 95% t-CI includes 0",
        9,
        "all `9`",
        lambda b: _exp01b_real18_tally(b, "PCA-TopL-EtaBin", "eta_decile_10_recall", alpha_filter=0.01)[2],
        lambda v: f"all `{int(v)}`",
        0.0,
    )
    add(
        q_etabin_prose,
        "raw/exp01b_baselines.json",
        "Count of 9 real settings at alpha=0.05 where CSRP minus PCA-TopL-EtaBin D10 95% t-CI > 0",
        5,
        "`5` of `9`",
        lambda b: _exp01b_real18_tally(b, "PCA-TopL-EtaBin", "eta_decile_10_recall", alpha_filter=0.05)[0],
        lambda v: f"`{int(v)}` of `9`",
        0.0,
    )

    q_worse_hdr = (
        "Across all `24` settings and `18` metrics per baseline, "
        "`results/tables/exp01b_baselines_summary.json` records `489` cells where `CSRP` is worse "
        "with 95% confidence intervals excluding zero (`690` negative point-estimate cells)."
    )
    add(
        q_worse_hdr,
        "tables/exp01b_baselines_summary.json",
        "Count of cells in csrp_worse_ledger_ci95_excludes_zero",
        489,
        "`489`",
        lambda b: len(b["tables/exp01b_baselines_summary.json"]["csrp_worse_ledger_ci95_excludes_zero"]),
        lambda v: f"`{int(v)}`",
        0.0,
    )
    add(
        q_worse_hdr,
        "tables/exp01b_baselines_summary.json",
        "Count of cells in csrp_worse_ledger_all",
        690,
        "`690`",
        lambda b: len(b["tables/exp01b_baselines_summary.json"]["csrp_worse_ledger_all"]),
        lambda v: f"`{int(v)}`",
        0.0,
    )

    q_gap_corr = (
        "On hard queries defined without $\\eta_q$ (`gap_hard_decile_recall`, smallest $s_{(10)}^\\star - s_{(11)}^\\star$), "
        "Spearman correlation between $\\eta_q$ and score gap is `-0.049` to `+0.150` (`7.2%` to `12.0%` "
        "overlap with `D10`), and `CSRP` shows no consistent gain: `2` higher / `1` lower vs. `AnyL`, "
        "`0` higher / `3` lower vs. `EtaBin`, and `0` higher / `3` lower vs. `Constant-margin` "
        "(remaining `15` inconclusive)."
    )
    add(
        q_gap_corr,
        "tables/exp01b_baselines_summary.json",
        "Minimum 5-seed mean Spearman correlation between eta_q and boundary score gap across real settings",
        -0.049,
        "-0.049",
        lambda b: min(
            float(s["eta_vs_gap_spearman_r_mean"])
            for s in b["tables/exp01b_baselines_summary.json"]["across_seed_summaries"]
            if s["dataset"] in REAL_DATASETS
        ),
        lambda v: f"{float(v):.3f}",
        1e-3,
    )
    add(
        q_gap_corr,
        "tables/exp01b_baselines_summary.json",
        "Maximum 5-seed mean Spearman correlation between eta_q and boundary score gap across real settings",
        0.150,
        "+0.150",
        lambda b: max(
            float(s["eta_vs_gap_spearman_r_mean"])
            for s in b["tables/exp01b_baselines_summary.json"]["across_seed_summaries"]
            if s["dataset"] in REAL_DATASETS
        ),
        lambda v: f"{float(v):+.3f}",
        1e-3,
    )

    q_p99_tail = (
        "Most severely for batched execution, heavy right tails (`cand_p99` up to `117,984.1` on CLIP) "
        "make `CSRP` worse on `cand_p99` (`18/18` vs. `AnyL`, `14/18` vs. `EtaBin`, `17/18` vs. "
        "`Constant-margin`), `batch8_max_mean` (`18/18` vs. `AnyL`, `9/18` vs. `EtaBin`, `10/18` vs. "
        "`Constant-margin`), and `batch32_max_mean` (`18/18` vs. `AnyL`, `14/18` vs. `EtaBin`, "
        "`16/18` vs. `Constant-margin`)."
    )
    add(
        q_p99_tail,
        "raw/exp01b_baselines.json",
        "Maximum 5-seed mean cand_p99 of CSRP on CLIP across settings",
        117984.1,
        "117,984.1",
        lambda b: max(
            float(np.mean([float(r["cand_p99"]) for r in b["_idx_exp01b"][("clip_vitl14_768d", sel, a, "CSRP")]]))
            for sel in (1.0, 0.10, 0.02)
            for a in (0.05, 0.01)
        ),
        lambda v: f"{float(v):,.1f}",
        0.1,
    )

    q_disc_bins = (
        "Assigning five ascending budgets $L_1 < \\dots < L_5$ (`[72, 191, 411, 893, 5029]` on "
        "unfiltered CLIP at $\\alpha = 0.05$) gives the largest-residual bin about `6.8` "
        "times the single `AnyL` budget (`744.8`) without per-item bounds or seed thresholds."
    )
    add(
        q_disc_bins,
        "raw/exp01b_baselines.json",
        "Rounded 5-seed mean per-bin L budgets for PCA-TopL-EtaBin on unfiltered CLIP at alpha=0.05",
        "[72, 191, 411, 893, 5029]",
        "[72, 191, 411, 893, 5029]",
        lambda b: "["
        + ", ".join(
            str(int(round(float(x))))
            for x in np.mean(
                [r["eta_bin_tuned_L"] for r in b["_idx_exp01b"][("clip_vitl14_768d", 1.0, 0.05, "PCA-TopL-EtaBin")]],
                axis=0,
            )
        )
        + "]",
        str,
        0.0,
    )

    q_lim_enq = (
        "Two logged measurements caution against expecting speedups in standard PyTorch batching: "
        "`CSRP`'s `batch8_max_mean` and `batch32_max_mean` exceed `PCA-TopL-CRC-AnyL` in all `18` "
        "real settings, meaning padded tensor gathers would read more vectors per batch unless "
        "replaced by custom ragged kernels; and in `exp00_baseline_locked.json`, host kernel-enqueue "
        "time consumes at least `88.24%` of GPU $B = 1$ runtime (excluded from rankings) and at "
        "least `99.85%` of filtered GPU $B = 8$ `PCA-TopL` runtime."
    )
    add(
        q_lim_enq,
        "raw/exp00_baseline_locked.json",
        "Minimum enqueue_fraction_of_total (%) across GPU B=1 records",
        88.24,
        "88.24%",
        lambda b: 100.0
        * min(
            float(r["enqueue_fraction_of_total"])
            for r in b["raw/exp00_baseline_locked.json"]["raw_records"]
            if r["device"] == "cuda" and int(r["batch_size"]) == 1
        ),
        lambda v: f"{float(v):.2f}%",
        0.02,
    )
    add(
        q_lim_enq,
        "raw/exp00_baseline_locked.json",
        "Minimum enqueue_fraction_of_total (%) across filtered GPU B=8 PCA-TopL records",
        99.85,
        "99.85%",
        lambda b: 100.0
        * min(
            float(r["enqueue_fraction_of_total"])
            for r in b["raw/exp00_baseline_locked.json"]["raw_records"]
            if r["device"] == "cuda"
            and int(r["batch_size"]) == 8
            and float(r["selectivity"]) < 1.0
            and r["method"].startswith("PCA-TopL")
        ),
        lambda v: f"{float(v):.2f}%",
        0.02,
    )

    q_lim_inv = (
        "Even at locked `1,980 / 8,001 MHz` clocks, `2` of `944` baseline records stayed above `20%` "
        "relative IQR after retries, and `4` of `80` rankable GPU `PCA-TopL` pairs ($B \\in \\{8, 32\\}$) "
        "ran faster at `0.99` than `0.95` beyond combined pass IQR despite larger $L$."
    )
    add(
        q_lim_inv,
        "tables/exp00_baseline_locked_summary.json",
        "Count of rankable GPU B in {8,32} PCA-TopL pairs faster at 0.99 than 0.95 beyond combined pass IQR",
        4,
        "`4` of `80`",
        lambda b: int(b["tables/exp00_baseline_locked_summary.json"]["pca_monotonicity_audit"]["gpu_b8_b32_beyond_noise_inversions"]),
        lambda v: f"`{int(v)}` of `80`",
        0.0,
    )

    # --- Claims corrected in review ---
    q_eta_more = (
        "and `4/6` vs. `EtaBin` (`+22.1%` to `+180.0%`)"
    )
    unfiltered = (1.0,)
    for label, expected, token, fn, fmt, tol in (
        ("count", 4, "`4/6`", lambda v: len(v), lambda v: f"`{int(v)}/6`", 0.0),
        ("minimum increase (%)", 22.1, "+22.1%", min, lambda v: f"{float(v):+.1f}%", 0.05),
        ("maximum increase (%)", 180.0, "+180.0%", max, lambda v: f"{float(v):+.1f}%", 0.05),
    ):
        add(
            q_eta_more,
            "raw/exp01b_baselines.json",
            f"Unfiltered real settings where CSRP uses more mean candidates than EtaBin: {label}",
            expected,
            token,
            lambda b, f=fn: f(_exp01b_real18_tally(b, "PCA-TopL-EtaBin", "cand_mean", sel_filter=unfiltered)[5]),
            fmt,
            tol,
        )
    add(
        q_disc_bins,
        "raw/exp01b_baselines.json",
        "Mean top-bin EtaBin budget over mean AnyL budget, unfiltered CLIP at alpha=0.05",
        6.75,
        "`6.8`",
        lambda b: float(
            np.mean([r["eta_bin_tuned_L"][-1] for r in b["_idx_exp01b"][("clip_vitl14_768d", 1.0, 0.05, "PCA-TopL-EtaBin")]])
            / np.mean([r["cand_mean"] for r in b["_idx_exp01b"][("clip_vitl14_768d", 1.0, 0.05, "PCA-TopL-CRC-AnyL")]])
        ),
        lambda v: f"`{float(v):.1f}`",
        0.05,
    )

    return entries


def load_report_text(report_path: Path) -> str:
    """Read the report with GitHub inline math ($`x`$) rewritten as $x$, the form used in the quotes."""
    return re.sub(r"\$`([^`\n]+)`\$", r"$\1$", report_path.read_text(encoding="utf-8"))


def verify_report_numbers(
    report_path: Path = DEFAULT_REPORT_PATH,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    entries: list[NumberCheckEntry] | None = None,
) -> tuple[bool, list[str], int]:
    """Run all check entries against report_path and results_dir.

    Returns (all_ok, failure_messages, checked_count).
    """
    if not report_path.exists():
        return False, [f"Missing report file: {report_path}"], 0

    report_text = load_report_text(report_path)
    bundle = load_results_bundle(results_dir)
    check_list = entries if entries is not None else build_check_entries()

    failures: list[str] = []
    for idx, entry in enumerate(check_list, start=1):
        if entry.quoted_sentence not in report_text:
            failures.append(
                f"[Entry {idx}] Quoted sentence missing from report:\n"
                f"  quote: {entry.quoted_sentence}"
            )
            continue

        if entry.text_token not in entry.quoted_sentence:
            failures.append(
                f"[Entry {idx}] Expected text_token '{entry.text_token}' not found in quoted_sentence:\n"
                f"  quote: {entry.quoted_sentence}"
            )
            continue

        if entry.source_file not in bundle:
            failures.append(f"[Entry {idx}] Unknown source_file '{entry.source_file}'")
            continue

        recomputed = entry.compute_fn(bundle)
        formatted_recomputed = entry.formatter(recomputed)

        if isinstance(entry.expected_value, (int, float)) and isinstance(recomputed, (int, float)):
            if abs(float(recomputed) - float(entry.expected_value)) > entry.abs_tol:
                failures.append(
                    f"[Entry {idx}] Numerical mismatch for '{entry.calculation}' ({entry.source_file}): "
                    f"recomputed={recomputed!r}, expected={entry.expected_value!r}, tol={entry.abs_tol}"
                )
                continue
        else:
            if str(recomputed) != str(entry.expected_value):
                failures.append(
                    f"[Entry {idx}] Value mismatch for '{entry.calculation}' ({entry.source_file}): "
                    f"recomputed={recomputed!r}, expected={entry.expected_value!r}"
                )
                continue

        if formatted_recomputed != entry.text_token:
            failures.append(
                f"[Entry {idx}] Formatted token mismatch for '{entry.calculation}' ({entry.source_file}): "
                f"formatted={formatted_recomputed!r} != text_token={entry.text_token!r}"
            )

    return len(failures) == 0, failures, len(check_list)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify the registered result numbers in manuscript/report.md against results/")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH, help="Path to manuscript/report.md")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="Path to results/ directory")
    args = parser.parse_args(argv)

    ok, failures, count = verify_report_numbers(report_path=args.report, results_dir=args.results_dir)
    if not ok:
        print(f"[FAIL] {len(failures)} error(s) across {count} checked report number entries:", file=sys.stderr)
        for msg in failures:
            print(f"  {msg}", file=sys.stderr)
        return 1

    print(f"[PASS] Verified all {count} report number entries across {args.report} from {args.results_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
