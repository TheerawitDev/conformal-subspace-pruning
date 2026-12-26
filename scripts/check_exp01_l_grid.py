#!/usr/bin/env python3
"""Check how much of the exp01 candidate reduction comes from the coarse PCA-TopL grid.

CSRP selects lambda from 201 values, while PCA-TopL selects L from 33 values that
grow by about 1.3 to 2 times per step. This check applies the same Conformal Risk
Control rule to PCA-TopL over every integer L, using the stage-1 rank of each true
top-10 item. Tied float16 scores take their average rank, so recall is a close
estimate; the summary reports its error against the recorded runs.

It is a post hoc diagnostic on the exp01 test queries. It does not change exp01.

    python scripts/check_exp01_l_grid.py run --datasets clip_vitl14_768d --seeds 42 --out part.json
    python scripts/check_exp01_l_grid.py summary
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy import stats
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.src.baselines import (  # noqa: E402
    _device_filter_mask,
    _subspace_stage1_scores,
    build_subspace_artifacts,
    compute_query_residual_norms,
)
from experiments.src.datasets import PredicateFilter, load_split  # noqa: E402
from experiments.src.metrics import compute_exact_ground_truth  # noqa: E402

CONFIG = ROOT / "experiments" / "configs" / "exp01_csrp.yaml"
STAGE_A = ROOT / "results" / "raw" / "exp01_csrp_stage_a.json"
CHECK = ROOT / "results" / "raw" / "exp01_l_grid_check.json"
REAL = ["dbpedia_openai_1536d", "arxiv_instructorxl_768d", "clip_vitl14_768d"]
TOP_K = 10


def true_item_ranks(art, queries, gt, pred_filter, selectivity, chunk=64) -> np.ndarray:
    """Return the stage-1 rank of every true top-k item, averaging tied scores."""
    q_dev = torch.from_numpy(queries).cuda()
    gt_dev = torch.from_numpy(gt.indices).cuda().long()
    keys = torch.from_numpy(pred_filter.db_keys).cuda() if pred_filter else None
    starts = torch.from_numpy(pred_filter.q_starts).cuda() if pred_filter else None
    ranks = np.empty(gt_dev.shape)
    for a in range(0, len(queries), chunk):
        b = min(len(queries), a + chunk)
        scores = _subspace_stage1_scores(art, q_dev[a:b], valid_mask=None, c32_cpu_cache=None).float()
        valid = _device_filter_mask(keys, starts, selectivity, a, b)
        if valid is not None:
            scores.masked_fill_(~valid, -1e30)
        true_scores = torch.gather(scores, 1, gt_dev[a:b])
        for j in range(true_scores.shape[1]):
            s = true_scores[:, j : j + 1]
            above, tied = (scores > s).sum(1), (scores == s).sum(1)
            ranks[a:b, j] = (above + (tied + 1) / 2.0).cpu().numpy()
    return ranks


def smallest_crc_budget(cal_ranks: np.ndarray, alpha: float) -> int:
    """Smallest integer L with (n/(n+1)) * mean_loss + 1/(n+1) <= alpha."""
    n = cal_ranks.shape[0]
    max_loss = (alpha * (n + 1) - 1) / n
    need = int(np.ceil((1 - max_loss) * cal_ranks.size - 1e-9))
    return int(np.ceil(np.sort(cal_ranks.ravel())[need - 1]))


def run(datasets: list[str], seeds: list[int], out: Path) -> None:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    n_cal, n_test, rank = cfg["n_cal_queries"], cfg["n_test_queries"], cfg["subspace_rank"]
    recorded = {
        (r["dataset"], r["seed"], r["selectivity"], r["method"]): r
        for r in json.loads(STAGE_A.read_text(encoding="utf-8"))["raw_records"]
    }
    rows = []
    with torch.inference_mode():
        for ds in datasets:
            for seed in seeds:
                sp = load_split(ds, cfg["datasets"][ds], seed=seed, n_cal=n_cal, n_test=n_test, rank_r=rank)
                x = torch.from_numpy(sp.x_db).to("cuda", torch.float32)
                art = build_subspace_artifacts(
                    x, rank_r=rank, seed=seed, max_fit_samples=cfg["pca_fit_max_samples"], use_random_projection=False
                )
                eta = compute_query_residual_norms(sp.q_test, art.u_r)
                hard = eta >= np.quantile(eta, 0.9)
                for sel in cfg["filter_selectivities"]:
                    n_db = len(sp.x_db)
                    f_cal = PredicateFilter.create(n_db, n_cal, sel, seed=seed + 100)
                    f_test = PredicateFilter.create(n_db, n_test, sel, seed=seed + 200)
                    gt_cal = compute_exact_ground_truth(sp.x_db, sp.q_cal, top_k=TOP_K, pred_filter=f_cal, device="cuda")
                    gt_test = compute_exact_ground_truth(sp.x_db, sp.q_test, top_k=TOP_K, pred_filter=f_test, device="cuda")
                    r_cal = true_item_ranks(art, sp.q_cal, gt_cal, f_cal, sel)
                    r_test = true_item_ranks(art, sp.q_test, gt_test, f_test, sel)

                    def recall(budget: float) -> list[float]:
                        hit = r_test <= budget
                        return [float(hit.mean()), float(hit[hard].mean())]

                    for alpha in cfg["alphas"]:
                        csrp = recorded[(ds, seed, sel, f"CSRP@a{alpha:.2f}")]
                        pca = recorded[(ds, seed, sel, f"PCA-TopL-CRC@a{alpha:.2f}")]
                        l_fine = smallest_crc_budget(r_cal, alpha)
                        rows.append(
                            {
                                "ds": ds,
                                "seed": seed,
                                "sel": sel,
                                "alpha": alpha,
                                "L_fine": l_fine,
                                "fine": recall(l_fine),
                                "L_coarse": pca["tuned_L"],
                                "coarse_est": recall(pca["tuned_L"]),
                                "coarse_rec": [pca["mean_recall"], pca["hard_decile_mean_recall"]],
                                "csrp_cand": csrp["cand_mean"],
                                "csrp": [csrp["mean_recall"], csrp["hard_decile_mean_recall"]],
                                "pca_at_csrp_cand": recall(csrp["cand_mean"]),
                            }
                        )
                del x, art
                torch.cuda.empty_cache()
                print(ds, seed, flush=True)
                out.write_text(json.dumps(rows, indent=1), encoding="utf-8")


def _ci(delta: np.ndarray) -> tuple[float, float, float]:
    half = stats.t.ppf(0.975, delta.size - 1) * delta.std(ddof=1) / delta.size**0.5
    return delta.mean(), delta.mean() - half, delta.mean() + half


def summary(path: Path) -> None:
    rows = json.loads(path.read_text(encoding="utf-8"))
    err = np.array([np.abs(np.subtract(r["coarse_est"], r["coarse_rec"])) for r in rows]).max(0)
    print(f"{len(rows)} rows; max recall error against recorded runs: mean {err[0]:.4f}, hard decile {err[1]:.4f}\n")
    print("Recall pairs are mean / hard decile. Differences are CSRP minus PCA-TopL with 95% paired t intervals.\n")
    print("| Dataset | Sel | alpha | CSRP cand | L grid | L any | cand diff vs any L | hard diff vs any L | hard diff at equal cand |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |")
    for key in dict.fromkeys((r["ds"], r["sel"], r["alpha"]) for r in rows):
        q = [r for r in rows if (r["ds"], r["sel"], r["alpha"]) == key]
        col = lambda f: np.array([f(r) for r in q], dtype=float)  # noqa: E731
        cand, fine, coarse = col(lambda r: r["csrp_cand"]), col(lambda r: r["L_fine"]), col(lambda r: r["L_coarse"])
        d_c = _ci(cand - fine)
        d_h = _ci(col(lambda r: r["csrp"][1] - r["fine"][1]))
        d_e = _ci(col(lambda r: r["csrp"][1] - r["pca_at_csrp_cand"][1]))
        print(
            f"| {key[0]} | {key[1]:.2f} | {key[2]:.2f} | {cand.mean():.0f} | {coarse.mean():.0f} | {fine.mean():.0f} | "
            f"{d_c[0]:+.0f} [{d_c[1]:+.0f}, {d_c[2]:+.0f}] | {d_h[0]:+.3f} [{d_h[1]:+.3f}, {d_h[2]:+.3f}] | "
            f"{d_e[0]:+.3f} [{d_e[1]:+.3f}, {d_e[2]:+.3f}] |"
        )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["run", "summary"])
    p.add_argument("--datasets", nargs="+", default=REAL)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    p.add_argument("--out", type=Path, help="Output file (required for run)")
    p.add_argument("--input", type=Path, default=CHECK, help="File to summarize")
    a = p.parse_args()
    if a.mode == "summary":
        summary(a.input)
        return 0
    if a.out is None:
        p.error("run needs --out")
    run(a.datasets, a.seeds, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
