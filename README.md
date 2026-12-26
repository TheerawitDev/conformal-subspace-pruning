# Conformal Subspace-Residual Pruning for Top-k Maximum Inner Product Search

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](requirements.txt)
[![Paper](https://img.shields.io/badge/paper-PDF-b31b1b.svg)](manuscript/paper.pdf)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25662683-blue.svg)](https://doi.org/10.5281/zenodo.25662683)
[![Technical report](https://img.shields.io/badge/technical%20report-read-informational.svg)](manuscript/report.md)

Code, results and [paper](manuscript/paper.pdf) for a study of calibrated candidate pruning
in exact-scan and predicate-filtered maximum inner product search (MIPS) on a single GPU.
The longer [technical report](manuscript/report.md) lists the source file of every number.

Two-stage vector search scores every item in a small subspace and re-ranks only the best
candidates. With one candidate budget for all queries, average recall can hide a group of
queries that miss far more often. This study tests a method that adapts to each query (CSRP),
and then tests how much of its benefit simpler methods can reach.

## Main findings

- **A single budget is uneven.** Without a filter and at a 0.95 recall target, PCA with one
  budget reaches a recall of 0.78 to 0.87 on the 10% of queries that lose most in the
  subspace. CSRP reaches 0.95 to 0.97 on the same queries.
- **A simpler method recovers most of the gain.** Giving PCA a separate budget for each of
  five query groups leaves CSRP ahead on those queries in 5 of 18 settings, and in none at
  the 0.99 target.
- **CSRP has costs.** In no setting does it return the complete top 10 conclusively more
  often than a calibrated baseline, and without a filter it uses more candidates than single-budget PCA in 5 of 6
  settings.

![Recall by query group for CSRP and three calibrated baselines](results/figures/fig2_recall_by_eta_decile.png)

*Recall@10 by decile of the query residual norm (D10 loses most in the subspace), unfiltered
search, target 0.95, mean of five seeds with 95% t intervals.*

> **Scope.** CSRP was evaluated for recall and candidate counts. Its latency was not
> measured, so no speed claim is made. The paper is a preprint and has not been peer reviewed.

**Contents:** [Method](#proposed-approach) · [Protocol](#experimental-protocol) ·
[Reproducing](#reproducing-the-baselines) · [Baseline results](#baseline-results) ·
[CSRP results](#csrp-stage-a-results) · [Stronger baselines](#stronger-baselines) ·
[Related work](#related-work) · [Citation](#citation-and-license)

## Problem

A flat top-k scan reads every database vector for each query batch, so at small
batch sizes its latency is governed largely by memory bandwidth. A two-stage
search reduces this traffic: score all vectors in a rank-r subspace, then
compute exact inner products for the surviving candidates only.

For a database vector $x_i$, a query $q$ and an orthonormal basis
$U_r \in \mathbb{R}^{d \times r}$, the inner product decomposes as

$$
\langle q, x_i \rangle
  = \langle q_c, c_i \rangle + \eta_q \rho_i \cos\theta_\perp(q, x_i),
$$

where $q_c = U_r^\top q$ and $c_i = U_r^\top x_i$ are subspace coordinates, and
$\eta_q$ and $\rho_i$ are the norms of the components of $q$ and $x_i$ orthogonal
to the subspace.

Existing pruning rules treat the unknown residual term in one of two ways:

- **Ignore it.** Ranking by $\langle q_c, c_i \rangle$ with a fixed candidate
  budget is cheap, but every query receives the same budget regardless of how
  much of its energy lies outside the subspace.
- **Bound it.** Cauchy–Schwarz gives $\cos\theta_\perp \le 1$, which preserves
  exactness but can be loose in high dimensions and may prune few candidates.

## Proposed approach

CSRP scales the residual bound by a calibrated multiplier $\lambda \in [0, 1]$:

$$
U_i^{(\lambda)}(q) = \langle q_c, c_i \rangle + \lambda \eta_q \rho_i .
$$

A candidate is retained when $U_i^{(\lambda)}(q)$ reaches a lower bound on the
k-th best score, obtained by scoring a small seed set exactly. The candidate
count therefore varies by query. In exact arithmetic, the loss
$1 - \mathrm{Recall@}k$ is non-increasing in $\lambda$ and equals zero at
$\lambda = 1$, so $\lambda$ can be selected by Conformal Risk Control [1] to
target $\mathbb{E}[\mathrm{Recall@}k] \ge 1 - \alpha$.

**Scope of the guarantee.** It is marginal over queries and requires calibration
and test queries to be exchangeable. It does not bound recall for an individual
query, and it need not hold after a shift in the query distribution, the filter
distribution or the database.

### Research questions

1. At equal target recall, does a per-query candidate set reduce latency relative
   to a fixed budget tuned on the same calibration queries?
2. How do the two approaches differ on queries with large residual norm $\eta_q$?
3. At which batch sizes, filter selectivities and spectral profiles does
   two-stage pruning stop being faster than a half-precision or INT8 scan?

## Baselines

| Method | First stage | Second stage | Candidate budget |
| --- | --- | --- | --- |
| `Exact-FP32` | Full FP32 scan | None | All vectors |
| `Exact-FP16` | Full FP16 scan | None | All vectors |
| `INT8-TC-Refine` | Full INT8 scan | FP32 re-ranking | Tuned on calibration queries |
| `CS-Exact` | Rank-r scan with Cauchy–Schwarz bound | FP32 re-ranking | Per query |
| `PCA-TopL` | Rank-r PCA scan | FP32 re-ranking | Tuned on calibration queries |
| `RP-TopL` | Rank-r random projection scan | FP32 re-ranking | Tuned on calibration queries |

`PCA-TopL` and `RP-TopL` are tuned separately for mean Recall@10 targets of 0.95
and 0.99. `INT8-TC-Refine` is tuned for 0.99. `Exact-FP16` and `INT8-TC-Refine`
are evaluated on the GPU only.

## Experimental protocol

| Dataset | Source | Dimension | Database size |
| --- | --- | ---: | ---: |
| DBpedia, OpenAI text-embedding-3-large | [Qdrant][dbpedia] | 1536 | 100,000 |
| arXiv titles, Instructor-XL | [Qdrant][arxiv] | 768 | 190,000 |
| CLIP ViT-L/14 embeddings | [mitermix][clip] | 768 | 180,000 |
| Synthetic anisotropic, variable norm | Generated locally | 1024 | 200,000 |

- **Splits.** Each of five seeds (42–46) draws a disjoint database, 1,024
  calibration queries and 1,024 test queries from a pool with exact duplicates
  removed. Queries are held-out corpus vectors, not separately collected user
  queries.
- **Index.** The PCA basis has rank 64 and is fitted on database vectors only.
- **Workloads.** Unfiltered GPU search uses batch sizes 1, 8 and 32. Filtered
  search uses random range predicates with selectivities 0.10 and 0.02 at batch
  size 8. A smaller CPU comparison uses three seeds and fits its index and
  candidate budgets on the CPU.
- **Metrics.** Recall@10, complete-set rate, recall on the decile of queries with
  the largest residual norm, candidate count, latency and peak GPU memory.
- **Timing.** Every method in a comparison is timed on the same queries. On the
  GPU, each pass covers 512, 1,024 and 2,048 queries at batch sizes 1, 8 and 32
  (the last repeats 1,024 queries twice). On the CPU, it covers 64 and 256
  queries at batch sizes 1 and 32. Method order is randomized with a logged seed,
  and every pass time is saved. Stage times come from separate profiling runs.
- **Clocks.** The GPU is locked at 1,980 MHz (core) and 8,001 MHz (memory), and the
  Python thread is pinned to one CPU core for every method. Clocks, temperature,
  power and performance state are sampled between timed passes, not during them.
- **Unstable runs.** A run is flagged if its clocks fall below the reference or if
  the interquartile range of its pass times exceeds 20% of the median. Flagged
  runs are repeated up to twice, and every attempt is kept.
- **Statistics.** Methods are compared with 95% paired t intervals across seeds
  (five on the GPU, three on the CPU).

All settings are in
[`experiments/configs/exp00_baseline.yaml`](experiments/configs/exp00_baseline.yaml).

## Reproducing the baselines

**Requirements.** An NVIDIA GPU with CUDA support. Development uses Windows 11,
Python 3.13, PyTorch 2.6.0 (CUDA 12.4) and an RTX 4070 Laptop GPU with 8 GB of
memory. The dataset downloader calls `curl.exe`, so downloading currently
requires Windows.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Run the tests from the repository root:

```powershell
python -m pytest experiments/tests -q
```

Lock the GPU clocks from an Administrator shell. The values below are for the
RTX 4070 Laptop GPU and do not survive a restart:

```powershell
nvidia-smi -lgc 1980,1980
nvidia-smi -lmc 8001,8001
```

Run the full baseline suite under a new output name, so that the published
records are not overwritten, and build its tables:

```powershell
python experiments/exp00_baseline.py --output-tag my_baseline
python scripts/build_tables.py --stem my_baseline
```

The first run downloads the embedding shards and caches processed arrays in
`experiments/.data_cache/`; the cache occupies about 2.6 GB. Results are saved
only when the command finishes. For long runs, use `--datasets` to run one
dataset at a time. Add `--skip-cpu` to omit the CPU comparison.

Restore the default clocks afterwards:

```powershell
nvidia-smi -rgc
nvidia-smi -rmc
```

## Baseline results

- [Summary tables and paired comparisons](results/tables/exp00_baseline_locked_tables.md)
- [Raw records](results/raw/exp00_baseline_locked.json) and
  [all timing attempts](results/raw/exp00_baseline_locked_attempts.csv)
- [Float32 rounding cases](results/raw/exp00_baseline_locked_fp32_forensics.json)

Unfiltered GPU latency in microseconds per query, averaged over five seeds:

| Batch | Dataset | Exact-FP32 | Exact-FP16 | INT8-TC-Refine@0.99 | PCA-TopL@0.95 | PCA-TopL@0.99 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 8 | DBpedia | 369.9 | 186.0 | 167.0 | 95.7 | 236.7 |
| 8 | arXiv | 350.8 | 184.5 | 165.4 | 96.6 | 297.0 |
| 8 | CLIP | 327.5 | 174.4 | 161.3 | 105.0 | 294.2 |
| 8 | Synthetic | 472.9 | 240.3 | 187.1 | 109.6 | 110.3 |
| 32 | DBpedia | 101.9 | 51.7 | 44.1 | 74.9 | 209.5 |
| 32 | arXiv | 99.1 | 53.1 | 57.2 | 56.3 | 254.8 |
| 32 | CLIP | 92.7 | 51.0 | 52.3 | 45.5 | 256.3 |
| 32 | Synthetic | 126.7 | 67.3 | 68.0 | 27.7 | 25.9 |

- **Recall target 0.95, batch size 8.** `PCA-TopL` is faster than `Exact-FP16` on
  all four datasets. On the three real datasets, however, its recall on the decile
  of queries with the largest residual norm is only 0.79 to 0.90.
- **Recall target 0.99, real datasets.** Without a filter, `PCA-TopL` is not faster
  than `Exact-FP16`. At batch size 8 it is slower on arXiv and CLIP and
  inconclusive on DBpedia. At batch size 32 it is slower on all three.
- **Recall target 0.99, filtered search.** At batch size 8, `PCA-TopL` is 1.19 to
  1.66 times as fast as `Exact-FP16`, averaged over seeds for each dataset and
  selectivity.

### Limits of these measurements

- **Dispatch overhead.** At least 88% of the measured time at batch size 1 passes
  before the last GPU command has been submitted, so batch size 1 is not used to
  rank methods. The share is above 99% for `PCA-TopL` in filtered search at batch
  size 8. Those latencies describe this PyTorch and Windows setup, not the GPU work
  alone.
- **Remaining noise.** Two of 944 records were still unstable after the repeats, and
  comparisons that use them are listed separately. In 4 of 80 GPU pairs at batch
  sizes 8 and 32, `PCA-TopL` was faster at the 0.99 target than at 0.95 by more than
  the pass-to-pass noise, despite scoring more candidates.
- **Multiple comparisons.** The conclusions in the tables use unadjusted 95%
  intervals. Holm-adjusted p-values are listed beside them.
- **Recall source.** Recall and candidate budgets come from an
  [earlier run](results/raw/exp00_baseline.json) on the same splits. They were
  checked again during timing for GPU batch sizes 8 and 32. The latencies in that
  earlier run, and in [its tables](results/tables/exp00_baseline_tables.md), were
  measured with varying clocks and are superseded.
- **One machine.** Results come from one laptop GPU with locked clocks and may
  differ at default clocks or on other hardware.

The timing was run one dataset at a time and merged with
`scripts/merge_exp00_locked.py`. The four input files and the pilot run are on the
[`results/exp00-locked-shards`](https://github.com/TheerawitDev/conformal-subspace-pruning/tree/results/exp00-locked-shards)
branch.

## CSRP stage A results

Stage A measures recall and candidate counts only. CSRP is compared with `PCA-TopL`
calibrated by the same Conformal Risk Control rule on the same calibration queries,
for mean Recall@10 targets of 0.95 and 0.99.

- [Summary tables and paired comparisons](results/tables/exp01_csrp_stage_a_tables.md)
- [Raw records](results/raw/exp01_csrp_stage_a.json)
- [Candidate grid check](results/raw/exp01_l_grid_check.json)

The three real datasets, three selectivities and two targets give 18 settings.
"Higher" and "lower" below mean that the 95% paired t interval over five seeds
excludes zero, without adjustment for multiple comparisons.

- **Hard queries.** Recall on the decile of queries with the largest residual norm is
  higher with CSRP in all 18 settings, by 0.02 to 0.18.
- **Complete results.** The share of queries with all ten true neighbours is lower
  with CSRP in 12 settings, by up to 0.11, and higher in none. At similar mean recall,
  CSRP moves errors away from large-residual queries and onto others.
- **Mean candidate count.** CSRP uses fewer candidates in 11 settings. Part of this
  comes from the baseline's coarse grid of 33 budgets. When `PCA-TopL` may use any
  integer budget, CSRP uses fewer in 8 settings, all of them filtered, and more in 6,
  including five of the six unfiltered settings.
- **Padded batches.** CSRP candidate counts vary widely between queries. The mean of
  the largest count in each batch of 8 or 32 is higher than the `PCA-TopL` budget in
  every setting, so an implementation that pads each batch may lose any saving.
- **Synthetic data.** Calibration selects $\lambda = 0$ in every run, and CSRP keeps
  only its 32 seed candidates, where `PCA-TopL` needs 10 or 16.

### Limits of stage A

- **No latency.** Fewer candidates do not imply a faster search.
- **Hard-query definition.** Hard queries are defined by $\eta_q$, which CSRP also uses
  to set its candidate set. [Stronger baselines](#stronger-baselines) tests a budget per
  range of $\eta_q$ and a hard-query definition that does not use it.
- **Single runs below target.** The guarantee concerns the average over calibration and
  test draws. Including the synthetic data, CSRP fell below its target in 11 of 60 runs
  at 0.95 (lowest 0.943) and 8 of 60 at 0.99 (lowest 0.989).
- **Grid check.** It was added after the test results were known and estimates recall from
  stage-1 ranks, within 0.0005 of the recorded mean recall.

To repeat stage A under a new output name and build its tables:

```powershell
python experiments/exp01_main.py --output-tag my_stage_a
python scripts/build_exp01_tables.py --stem my_stage_a
```

To print the grid check:

```powershell
python scripts/check_exp01_l_grid.py summary
```

The per-seed files and the pilot run are on the
[`results/exp01-stage-a-shards`](https://github.com/TheerawitDev/conformal-subspace-pruning/tree/results/exp01-stage-a-shards)
branch.

## Stronger baselines

This follow-up (exp01b) tests whether the stage A gains remain against three baselines
calibrated by the same rule on the same queries. It also measures recall and candidate
counts only.

| Baseline | What it tests |
| --- | --- |
| `PCA-TopL-CRC-AnyL` | One budget, chosen from every integer instead of 33 values |
| `PCA-TopL-EtaBin` | One budget for each of five ranges of $\eta_q$, with range edges set from database vectors |
| `Constant-margin` | CSRP with $\lambda \eta_q \rho_i$ replaced by one calibrated constant |

- [Summary tables and paired comparisons](results/tables/exp01b_baselines_tables.md),
  including every metric on which CSRP is worse
- [Raw records](results/raw/exp01b_baselines.json)

Counts are out of the same 18 real-data settings and use the same unadjusted 95%
intervals. The remaining settings are inconclusive.

| CSRP compared with | `PCA-TopL-CRC-AnyL` | `PCA-TopL-EtaBin` | `Constant-margin` |
| --- | ---: | ---: | ---: |
| Recall, largest-residual decile: higher / lower | 18 / 0 | 5 / 0 | 18 / 0 |
| Recall, smallest-gap decile: higher / lower | 2 / 1 | 0 / 3 | 0 / 3 |
| Complete-set rate: higher / lower | 0 / 7 | 0 / 13 | 0 / 6 |
| Mean candidates: fewer / more | 8 / 6 | 12 / 5 | 11 / 0 |
| Mean of batch-8 maximum: fewer / more | 0 / 18 | 5 / 9 | 3 / 10 |

- **Large-residual queries.** Separate budgets for five ranges of $\eta_q$ recover most of
  the gain. CSRP keeps an advantage over them in 5 settings, all at the 0.95 target, and
  in none at 0.99.
- **Other hard queries.** The smallest-gap decile holds the 10% of queries whose 10th and
  11th exact scores are closest. This definition does not use $\eta_q$, and CSRP shows no
  consistent gain on it.
- **Residual term.** Compared with a constant margin, the term $\eta_q \rho_i$ lowers the
  mean candidate count in 11 settings, by 13% to 42%, and raises it in none. It also
  lowers the complete-set rate in 6.
- **Where candidates are saved.** Against `PCA-TopL-CRC-AnyL`, all 8 settings with fewer
  candidates are filtered. Without a filter, CSRP uses more in 5 of 6 settings, by 38% to
  214%.

### Limits of this comparison

- **Unequal recall.** `PCA-TopL-EtaBin` calibrates each range on 166 to 230 queries, which
  makes it more conservative. Its mean recall is higher than that of CSRP in 9 settings, so
  part of its larger candidate count buys recall. In return, it targets the recall level
  within each range, which CSRP does not.
- **Reused test queries.** The splits are those of stage A, whose results motivated these
  baselines. The settings of the new baselines were fixed in the configuration file before
  the full run.
- **No latency.** The batch maxima suggest that padding would remove much of the saving, but
  this has not been timed.

To repeat it under a new output name and build its tables:

```powershell
python experiments/exp01b_baselines.py --output-tag my_baselines
python scripts/build_exp01b_tables.py --stem my_baselines
```

The per-seed files and the pilot run are on the
[`results/exp01b-shards`](https://github.com/TheerawitDev/conformal-subspace-pruning/tree/results/exp01b-shards)
branch.

## Repository structure

```text
experiments/
  configs/            Experiment settings
  src/                Dataset loading, baselines and metrics
  tests/              Split, exactness and statistics tests
  exp00_baseline.py   Baseline benchmark
  exp01_main.py       CSRP recall and candidate counts (stage A)
  exp01b_baselines.py Stronger calibrated baselines for stage A
manuscript/           Paper, technical report and bibliography
papers_ref/notes/     Reading notes on related work
results/              Generated logs, tables and figures
scripts/              Statistics, tables, figures and number checks
```

To rebuild the report figures and check its tables and main numbers against `results/`:

```powershell
python scripts/build_figures.py
python scripts/check_report_numbers.py
```

To do the same for the paper, and to compile it with [Tectonic](https://tectonic-typesetting.github.io):

```powershell
python scripts/build_paper_assets.py
python scripts/check_paper_numbers.py
tectonic manuscript/paper.tex
```

The paper uses shorter method names than the code: Global-L is `PCA-TopL-CRC-AnyL`, Strat-L is
`PCA-TopL-EtaBin` and Const-margin is `Constant-margin`.

## Not covered

- CSRP latency
- A comparison with ConANN or other calibrated search systems
- Component ablations
- Behaviour under a shift in queries, filters or data

## Related work

CSRP combines existing ideas, and the study is positioned accordingly. Conformal
Risk Control [1] supplies the calibration procedure. Loki [2] uses PCA scores to
select a fixed number of keys for attention. RaBitQ [3] provides probabilistic
error bounds for quantized distance estimates. Anisotropic vector quantization
[4] adapts quantization to MIPS. Loh and Lee [5] study per-query recall guarantees
in dynamic vector databases.

The closest prior work is ConANN [6], which already uses Conformal Risk Control to adapt
vector search per query, in inverted-file indexes. Li et al. [7] certify the recall of
graph-based search. CSRP has not been compared with either.

1. A. N. Angelopoulos, S. Bates, A. Fisch, L. Lei, and T. Schuster.
   [Conformal Risk Control](https://arxiv.org/abs/2208.02814). ICLR, 2024.
2. P. Singhania, S. Singh, S. He, S. Feizi, and A. Bhatele.
   [Loki: Low-rank Keys for Efficient Sparse Attention](https://arxiv.org/abs/2406.02542).
   NeurIPS, 2024.
3. J. Gao and C. Long.
   [RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search](https://arxiv.org/abs/2405.12497).
   SIGMOD, 2024.
4. R. Guo, P. Sun, E. Lindgren, Q. Geng, D. Simcha, F. Chern, and S. Kumar.
   [Accelerating Large-Scale Inference with Anisotropic Vector Quantization](https://arxiv.org/abs/1908.10396).
   ICML, 2020.
5. W.-K. Loh and S. Lee.
   [Per-Query Recall Guarantees for Approximate Nearest Neighbor Search in Dynamic Vector Databases](https://arxiv.org/abs/2611.07579).
   arXiv:2611.07579, 2026.
6. S. Horchidan, F. Zeiher, H. Boström, and P. Carbone.
   [ConANN: Conformal Approximate Nearest Neighbor Search](https://doi.org/10.14778/3772181.3772184).
   PVLDB 19(1), 2025.
7. M. Li, R. Mittal, S. Rana, S. Shetiya, G. Das, and N. Koudas.
   [Graph-Based Nearest-Neighbor Search with Recall Guarantees Using Graph Spanners](https://arxiv.org/abs/2607.02338).
   arXiv:2607.02338, 2026.

## AI assistance

AI assistants wrote most of the code, ran the experiments, and drafted and reviewed the
documentation under the direction of the author. The
[technical report](manuscript/report.md#ai-assistance) gives details.

## Citation and license

Author: Theerawit Waithayawan ([ORCID 0009-0005-5180-3465](https://orcid.org/0009-0005-5180-3465)).

The paper is a preprint and has not been peer reviewed. To cite it:

```bibtex
@misc{waithayawan2026csrp,
  author    = {Waithayawan, Theerawit},
  title     = {Conformal Subspace-Residual Pruning for Maximum Inner Product
               Search: A Comparison with Stratified List Lengths},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25662683},
  note      = {Preprint}
}
```

This DOI identifies version 1. The DOI
[10.5281/zenodo.25662682](https://doi.org/10.5281/zenodo.25662682) always resolves to
the latest version. The same metadata is in [`CITATION.cff`](CITATION.cff).

The code is released under the [MIT License](LICENSE), and the paper under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The datasets are not
redistributed here and remain subject to the terms of their original sources.

[dbpedia]: https://huggingface.co/datasets/Qdrant/dbpedia-entities-openai3-text-embedding-3-large-1536-1M
[arxiv]: https://huggingface.co/datasets/Qdrant/arxiv-titles-instructorxl-embeddings
[clip]: https://huggingface.co/datasets/mitermix/mj5-clip-l-14-oai-embeddings
