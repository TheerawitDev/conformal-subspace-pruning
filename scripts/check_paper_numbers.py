#!/usr/bin/env python3
"""Recompute the numbers quoted in the prose of manuscript/paper.tex.

Each check derives its values from results/raw/, formats the sentence fragment
that should appear in the paper, and looks for that fragment in the source.
Tables are covered by rebuilding them and comparing with manuscript/tables/.
"""

from __future__ import annotations

import math
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_paper_assets as pa  # noqa: E402

PAPER = pa.OUT / "paper.tex"
GL, SL, CM = pa.BASELINES
DB, AX, CL = (d for d, _ in pa.DATASETS)
WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def expected() -> list[tuple[str, str]]:
    b = pa.load("exp01b_baselines.json")
    rec, diag = b["raw_records"], b["etabin_diagnostics"]
    stage_a = pa.load("exp01_csrp_stage_a.json")["raw_records"]
    locked_doc = pa.load("exp00_baseline_locked.json")
    locked = locked_doc["raw_records"]
    meta = pa.load("exp00_baseline.json")["dataset_metadata"]
    out: list[tuple[str, str]] = []

    def add(name: str, fragment: str) -> None:
        out.append((name, squash(fragment)))

    def val(d: str, s: float, a: float, m: str, k: str) -> np.ndarray:
        return pa.values(rec, d, s, a, m, k)

    def mean(d: str, s: float, a: float, m: str, k: str) -> float:
        return float(val(d, s, a, m, k).mean())

    def diffs(base: str, key: str, settings=pa.SETTINGS):
        """(setting, mean difference, relative %, significant) for CSRP minus base."""
        res = []
        for st in settings:
            x, y = val(*st, "CSRP", key), val(*st, base, key)
            m, lo, hi, _ = pa.paired(x, y)
            res.append((st, m, 100 * m / y.mean(), lo > 0 or hi < 0))
        return res

    # --- introduction and recall by decile
    d10 = [mean(d, 1.0, 0.05, GL, "eta_decile_10_recall") for d in (DB, AX, CL)]
    add("Global-L D10", "reaches only {:.3f}, {:.3f} and {:.3f} (Figure".format(*d10))
    add("Global-L D10 range", f"to between {min(d10):.3f} and {max(d10):.3f} in the last")
    d1 = [mean(d, 1.0, 0.05, GL, "eta_decile_01_recall") for d in (DB, AX, CL)]
    assert min(d1) > 0.99

    def cs(d: str) -> float:
        rows = [r for r in locked if r["dataset"] == d and r["device"] == "cuda" and r["selectivity"] == 1.0 and r["batch_size"] == 8 and r["method"] == "CS-Exact"]
        assert len(rows) == 5
        return 100 * float(np.mean([r["mean_candidates"] / r["n_db"] for r in rows]))

    kept = [cs(d) for d in (DB, AX, CL)]
    add("bound retention range", f"it retains between {min(kept):.1f}\\% and {max(kept):.1f}\\% of our collections")
    add("bound retention", "It retains {:.1f}\\% of DBpedia, {:.1f}\\% of arXiv and {:.1f}\\% of CLIP".format(*kept))

    # --- calibration theory
    def admissible(n: float, a: float) -> float:
        return ((n + 1) * a - 1) / n

    add("tail share", f"more than {100 * admissible(1024, 0.05):.1f}\\% of the true neighbors of the calibration queries at $\\alpha = 0.05$, and more than {100 * admissible(1024, 0.01):.1f}\\% at $\\alpha = 0.01$")
    sizes = [n for x in diag if x["dataset"] in (DB, AX, CL) for n in x["bin_cal_sizes"]]
    assert all(all(x["bin_qualified"]) for x in diag)
    assert all(r["calibration_qualified"] for r in rec)
    add("strata", f"including the {len(sizes)} separate stratum calibrations of \\SL{{}} on real data, whose sample sizes range from {min(sizes)} to {max(sizes)}")
    nb = round(float(np.mean(sizes)))
    add("finite-sample term", f"With about {nb} calibration queries in a stratum, the admissible calibration loss at $\\alpha = 0.01$ is {admissible(nb, 0.01):.4f}, compared with {admissible(1024, 0.01):.4f} for a sample of 1,024")

    # --- setup
    share = {d: 100 * n / meta[d]["pool_rows"] for d, n in ((DB, 100_000), (AX, 190_000), (CL, 180_000))}
    add("overlap", f"(about {share[DB]:.0f}\\% for DBpedia and {share[AX]:.0f}\\% for arXiv)")
    assert share[DB] <= share[CL] <= share[AX]
    assert max(float(r["tuned_margin"]) for r in rec if r["method_family"] == CM) <= 0.3
    for d in (DB, AX, CL):
        assert abs(meta[d]["norm_mean"] - 1) < 1e-3 and meta[d]["norm_sd"] < 1e-3
    timed = {r["timed_iters"] for r in locked if r["device"] == "cuda" and r["batch_size"] in (8, 32)}
    assert timed == {9}, timed

    # --- latency
    lat = lambda d, bs, m, s=1.0: pa.latency(locked, d, bs, m, s)  # noqa: E731
    slow = [lat(d, bs, "CS-Exact").mean() / lat(d, bs, "Exact-FP16").mean() for d in (DB, AX, CL) for bs in (8, 32)]
    add("bound slowdown", f"it is {min(slow):.0f} to {max(slow):.0f} times slower than an exhaustive half-precision scan")
    fp16 = [np.mean([r["mean_recall"] for r in locked if r["dataset"] == d and r["device"] == "cuda" and r["selectivity"] == 1.0 and r["method"] == "Exact-FP16"]) for d in (DB, AX, CL)]
    add("half-precision recall", f"has a recall between {min(fp16):.3f} and {max(fp16):.3f} on the real collections")
    exact = {(r["dataset"], r["selectivity"], r["seed"]): r["n_queries_eval_recall"] for r in locked if r["method"] == "CS-Exact"}
    add("exactness test", f"Over {sum(exact.values()):,} test queries (four collections, three selectivities, five seeds)")
    assert len(locked_doc["config"]["candidate_L_grid"]) == 33
    sp = [lat(d, 8, "Exact-FP16").mean() / lat(d, 8, "PCA-TopL@0.95").mean() for d in (DB, AX, CL)]
    add("speed at 0.95", f"it is {min(sp):.1f} to {max(sp):.1f} times faster than the half-precision scan on the three real collections")
    lens = [np.mean([r["tuned_L"] for r in locked if r["dataset"] == d and r["device"] == "cuda" and r["selectivity"] == 1.0 and r["batch_size"] == 8 and r["method"] == "PCA-TopL@0.99"]) for d in (DB, AX, CL)]
    add("list length at 0.99", f"the list grows to between {min(lens):,.0f} and {max(lens):,.0f} items")

    def lat_ci(d: str, bs: int, m: str, s: float = 1.0):
        _, lo, hi, _ = pa.paired(lat(d, bs, m, s), lat(d, bs, "Exact-FP16", s))
        return lo, hi

    assert all(lat_ci(d, 8, "PCA-TopL@0.95")[1] < 0 for d in (DB, AX, CL))
    assert all(lat_ci(d, 8, "PCA-TopL@0.99")[0] > 0 for d in (AX, CL))
    lo, hi = lat_ci(DB, 8, "PCA-TopL@0.99")
    assert lo < 0 < hi
    assert all(lat_ci(d, 32, "PCA-TopL@0.99")[0] > 0 for d in (DB, AX, CL))
    assert lat_ci(DB, 32, "PCA-TopL@0.95")[0] > 0
    for d in (AX, CL):
        lo, hi = lat_ci(d, 32, "PCA-TopL@0.95")
        assert lo < 0 < hi
    filt = [(d, s) for d in (DB, AX, CL) for s in (0.10, 0.02)]
    assert all(lat_ci(d, 8, "PCA-TopL@0.99", s)[1] < 0 for d, s in filt)
    fs = [lat(d, 8, "Exact-FP16", s).mean() / lat(d, 8, "PCA-TopL@0.99", s).mean() for d, s in filt]
    add("filtered speed", f"the two-stage scan is {min(fs):.1f} to {max(fs):.1f} times faster than the half-precision scan in all six filtered settings")

    # --- calibration outcomes
    recs = {a: [val(d, s, aa, "CSRP", "mean_recall") for d, s, aa in pa.SETTINGS if aa == a] for a in pa.ALPHAS}
    mu = {a: [x.mean() for x in recs[a]] for a in pa.ALPHAS}
    assert min(mu[0.05]) >= 0.95 and min(mu[0.01]) >= 0.99
    add("CSRP mean recall", f"between {min(mu[0.05]):.3f} and {max(mu[0.05]):.3f} for $\\alpha = 0.05$ and between {min(mu[0.01]):.3f} and {max(mu[0.01]):.3f} for $\\alpha = 0.01$")
    runs = {a: np.concatenate(recs[a]) for a in pa.ALPHAS}
    add("runs below target", f"this happened in {(runs[0.05] < 0.95).sum()} of {runs[0.05].size} runs at 0.95 (lowest value {runs[0.05].min():.3f}) and in {(runs[0.01] < 0.99).sum()} of {runs[0.01].size} at 0.99 (lowest value {runs[0.01].min():.3f})")
    short = [1 - a - mean(d, s, a, GL, "mean_recall") for d, s, a in pa.SETTINGS]
    n_short = sum(x > 0 for x in short)
    for d, s, a in pa.SETTINGS:
        x = val(d, s, a, GL, "mean_recall")
        assert pa.paired(x, np.full(x.size, 1 - a))[2] > 0
    add("Global-L shortfall", f"below the target by at most {max(short):.4f} in {WORDS[n_short]} settings")
    sl99 = [mean(d, s, a, SL, "mean_recall") for d, s, a in pa.SETTINGS if a == 0.01]
    add("Strat-L recall at 0.99", f"its mean recall lies between {min(sl99):.3f} and {max(sl99):.3f}")

    # --- recall comparisons
    fd = [mean(d, s, a, "CSRP", "eta_decile_10_recall") for d, s, a in pa.SETTINGS if s < 1 and a == 0.05]
    add("CSRP D10 with filters", f"at a target of 0.95 the D10 recall of CSRP ranges from {min(fd):.3f} to {max(fd):.3f}")
    cm = diffs(CM, "eta_decile_10_recall")
    assert all(s and m > 0 for _, m, _, s in cm)
    add("D10 gain over Const-margin", f"the gain is between {min(m for _, m, _, _ in cm):.3f} and {max(m for _, m, _, _ in cm):.3f}")
    assert pa.outcomes(rec, CM, "eta_decile_10_recall", True)[2] == 18
    assert pa.outcomes(rec, GL, "eta_decile_10_recall", True)[2] == 18

    def closed(m: str) -> list[float]:
        k = "eta_decile_10_recall"
        return [100 * (mean(*st, m, k) - mean(*st, GL, k)) / (mean(*st, "CSRP", k) - mean(*st, GL, k)) for st in pa.SETTINGS]

    cs_, cc = closed(SL), closed(CM)
    add("gap closed", f"\\SL{{}} closes between {min(cs_):.0f}\\% and {max(cs_):.0f}\\% of it, depending on the setting, whereas \\CM{{}} closes between {min(cc):.0f}\\% and {max(cc):.0f}\\%")
    add("gap closed, introduction", f"close between {min(cs_):.0f}\\% and all of the recall gap")
    sl = diffs(SL, "eta_decile_10_recall")
    assert not any(s for (_, _, a), _, _, s in sl if a == 0.01)
    win = [m for (_, _, a), m, _, s in sl if a == 0.05 and s]
    assert min(win) > 0
    add("D10 gain over Strat-L", f"At 0.95 CSRP is higher in {WORDS[len(win)]} of nine, by {min(win):.3f} to {max(win):.3f}")
    assert pa.outcomes(rec, SL, "eta_decile_10_recall", True)[2:] == (1, 0)
    assert max(sl, key=lambda r: r[1])[0] == (CL, 1.0, 0.05)
    add("last stratum", "\\SL{{}} reaches {:.3f} in D9 and {:.3f} in D10".format(*(mean(CL, 1.0, 0.05, SL, f"eta_decile_{i:02d}_recall") for i in (9, 10))))
    for base in pa.BASELINES:
        assert pa.outcomes(rec, base, "gap_hard_decile_recall", True)[2:] == (0, 0)
    rho = [mean(d, s, 0.05, "CSRP", "eta_vs_gap_spearman_r") for d, _ in pa.DATASETS for s in pa.SELECTIVITIES]
    add("gap correlation", f"lies between ${min(rho):.2f}$ and ${max(rho):.2f}$")

    # --- candidate counts
    r = diffs(CM, "cand_mean")
    sig = [x for x in r if x[3]]
    assert all(m < 0 for _, m, _, _ in sig)
    add("candidates vs Const-margin", f"CSRP uses {-max(p for *_, p, _ in sig):.0f}\\% to {-min(p for *_, p, _ in sig):.0f}\\% fewer candidates than \\CM{{}} in {len(sig)} settings")
    assert not any(s for (d, _, _), _, _, s in r if d == DB)
    assert all(s for (d, _, _), _, _, s in r if d == AX)
    edges = {d: np.array([x["db_eta_interior_edges"] for x in b["split_provenance"] if x["dataset"] == d]) for d in (DB, AX, CL)}
    q = [float((edges[d][:, 3] / edges[d][:, 0]).mean()) for d in (DB, AX, CL)]
    add("residual spread", "is {:.2f} on DBpedia, {:.2f} on arXiv and {:.2f} on CLIP".format(*q))

    def split(base: str, filtered: bool, sign: int) -> list[float]:
        return [sign * p for (_, s, _), m, p, sg in diffs(base, "cand_mean") if (s < 1) == filtered and sg and sign * m > 0]

    g_up, s_up = split(GL, False, 1), split(SL, False, 1)
    add("unfiltered candidates", f"CSRP uses {min(g_up):.0f}\\% to {max(g_up):.0f}\\% more candidates than \\GL{{}} in {WORDS[len(g_up)]} of six settings and {min(s_up):.0f}\\% to {max(s_up):.0f}\\% more than \\SL{{}} in {WORDS[len(s_up)]} of six")
    g_dn, s_dn = split(GL, True, -1), split(SL, True, -1)
    add("filtered candidates", f"fewer candidates than \\GL{{}} in {WORDS[len(g_dn)]} of twelve settings, by {min(g_dn):.0f}\\% to {max(g_dn):.0f}\\%, and fewer than \\SL{{}} in {WORDS[len(s_dn)]} of twelve, by {min(s_dn):.0f}\\% to {max(s_dn):.0f}\\%")
    mr = [-m for _, m, _, s in diffs(SL, "mean_recall") if s]
    assert min(mr) > 0
    add("Strat-L recall surplus", f"is higher by {min(mr):.4f} to {max(mr):.4f} in the {WORDS[len(mr)]} settings where the two differ significantly")

    # --- tails and complete sets
    add("CLIP tail", f"CSRP retains {mean(CL, 1.0, 0.05, 'CSRP', 'cand_median'):.0f} candidates for the median query but {mean(CL, 1.0, 0.05, 'CSRP', 'cand_p99'):,.0f} at the 99th percentile")
    med, p99 = pa.outcomes(rec, SL, "cand_median", False), pa.outcomes(rec, SL, "cand_p99", False)
    add("median and P99 vs Strat-L", f"lower than that of \\SL{{}} in {med[0]} of 18 settings, and its 99th percentile is higher in {p99[1]}")
    b32 = [mean(*st, "CSRP", "batch32_max_mean") / mean(*st, GL, "batch32_max_mean") for st in pa.SETTINGS]
    assert pa.outcomes(rec, GL, "batch32_max_mean", False)[1] == 18
    add("batch-32 maximum", f"in all 18 settings, by factors of {min(b32):.1f} to {max(b32):.0f}, and higher than for \\SL{{}} in {pa.outcomes(rec, SL, 'batch32_max_mean', False)[1]}")
    c = [pa.outcomes(rec, m, "complete_set_rate", True) for m in pa.BASELINES]
    assert all(x[0] == 0 for x in c)
    drop = max(-m for m_ in pa.BASELINES for _, m, _, s in diffs(m_, "complete_set_rate") if s)
    add("complete sets", f"in {c[0][1]}, {c[1][1]} and {c[2][1]} settings, by up to {drop:.3f}")

    # --- calibrated multiplier
    lam = [mean(d, 1.0, 0.05, "CSRP", "tuned_lambda") for d in (DB, AX, CL)]
    add("lambda", "is {:.3f} on DBpedia, {:.3f} on arXiv and {:.3f} on CLIP at a target of 0.95".format(*lam))
    dims = [meta[d]["dim"] - 64 for d in (DB, AX, CL)]
    assert dims[1] == dims[2]
    add("random cosine", f"which is {1 / math.sqrt(dims[0]):.3f} for the residual space of DBpedia and {1 / math.sqrt(dims[1]):.3f} for those of arXiv and CLIP")
    ratio = [x * math.sqrt(m) for x, m in zip(lam, dims)]
    add("ratio to random", f"The selected values are {min(ratio):.0f} to {max(ratio):.0f} times as large")
    low = [mean(d, 0.02, 0.05, "CSRP", "tuned_lambda") for d in (DB, AX, CL)]
    add("lambda at 0.02", f"to between {min(low):.3f} and {max(low):.3f} at $\\sigma = 0.02$ and the same target")

    # --- grid resolution
    coarse = 0
    for d, s, a in pa.SETTINGS:
        _, _, hi, _ = pa.paired(pa.values(stage_a, d, s, a, "CSRP", "cand_mean"), pa.values(stage_a, d, s, a, "PCA-TopL-CRC", "cand_mean"))
        coarse += hi < 0
    fine = pa.outcomes(rec, GL, "cand_mean", False)[0]
    add("grid resolution", f"in {coarse} of 18 settings. With all integers available, the number fell to {fine}. {WORDS[coarse - fine].capitalize()} of the apparent wins")

    # --- abstract and appendix
    add("abstract", f"in all 18 settings and lowers the mean number of candidates in {len(sig)}")
    syn = pa.SYNTH[0]
    add("synthetic energy", f"carry {100 * meta[syn]['top_64_energy_ratio']:.1f}\\% of the squared norm")
    ll = [mean(syn, s, a, m, "cand_mean") for m in (GL, SL) for s in pa.SELECTIVITIES for a in pa.ALPHAS]
    add("synthetic lists", f"the list-length rules need {min(ll):.0f} to {max(ll):.0f} candidates")
    for m, k in (("CSRP", "tuned_lambda"), (CM, "tuned_margin")):
        assert all(mean(syn, s, a, m, k) == 0 for s in pa.SELECTIVITIES for a in pa.ALPHAS)
    assert max(r["cal_num_per_query_loss_increases"] or 0 for r in rec if r["method_family"] == "CSRP") == 0
    return out


def stale_tables() -> list[str]:
    with tempfile.TemporaryDirectory() as tmp:
        fresh = pa.build(Path(tmp))
        return [p.name for p in fresh if p.read_text(encoding="utf-8") != (pa.OUT / "tables" / p.name).read_text(encoding="utf-8")]


def main() -> int:
    text = squash(PAPER.read_text(encoding="utf-8"))
    checks = expected()
    missing = [(n, f) for n, f in checks if f not in text]
    for name, fragment in missing:
        print(f"[FAIL] {name}: expected text not found\n       {fragment}")
    stale = stale_tables()
    for name in stale:
        print(f"[FAIL] tables/{name} differs from a fresh build")
    if missing or stale:
        return 1
    print(f"[PASS] {len(checks)} statements and all tables in paper.tex match results/raw/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
