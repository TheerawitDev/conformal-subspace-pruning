# Conformal Subspace-Residual Pruning for Top-k Maximum Inner Product Search: Recall, Candidate Volume, and Stratified PCA Baselines

Theerawit Waithayawan, December 2026

## Abstract

Flat and predicate-filtered top-k maximum inner product search (MIPS) reads every active vector per query batch, making small-batch search memory-bandwidth bound. Low-rank subspace scans reduce first-stage traffic, yet Cauchy-Schwarz residual bounds prune poorly in high dimensions and fixed candidate budgets under-serve queries with large orthogonal residual norm $`\eta_q`$. We evaluate Conformal Subspace-Residual Pruning (`CSRP`), a combination of existing ideas that scores rank-64 coordinates in half precision, keeps items whose subspace score plus $`\lambda \eta_q \rho_i`$ reaches a 32-seed exact threshold, and calibrates $`\lambda \in [0, 1]`$ by Conformal Risk Control [1]. Across 18 real-embedding settings on DBpedia, arXiv, and CLIP over five seeds, scaling by $`\eta_q \rho_i`$ lowers mean candidates in 11 of 18 settings (`13.1%` to `42.5%`) relative to a calibrated constant margin and raises recall on the largest-residual decile in all 18. Stratifying standard PCA into five database-fixed $`\eta_q`$ budgets (`PCA-TopL-EtaBin`) recovers most of that gain over a single PCA budget while reaching higher mean recall in 9 of 18 settings. `CSRP` is worse on complete-set rate, low-residual recall, unfiltered candidate volume, and padded batch maxima; `CSRP` latency was not measured.

## Introduction

Exact flat scans remain a standard execution path in vector retrieval whenever dynamic updates, arbitrary attribute predicates, or strict recall requirements rule out static graph traversal. At small query batch sizes ($`B \in \{8, 32\}`$), flat top-k maximum inner product search (MIPS) over $`N \in [10^5, 2 \times 10^5]`$ vectors in dimension $`d \in [768, 1536]`$ is governed largely by memory bandwidth. Two-stage filter-and-refine search reduces this traffic. Scoring every database vector $`x_i \in \mathbb{R}^d`$ against a query $`q \in \mathbb{R}^d`$ inside an orthonormal subspace $`U_r \in \mathbb{R}^{d \times r}`$ of rank $`r \ll d`$ restricts full `float32` vector reads to surviving candidates.

Decomposing each inner product across $`U_r`$ and its orthogonal complement exposes a sharp trade-off. Let $`c_i = U_r^\top x_i \in \mathbb{R}^r`$ and $`q_c = U_r^\top q \in \mathbb{R}^r`$ denote subspace coordinates, and let $`\rho_i = \|x_i - U_r c_i\|_2`$ and $`\eta_q = \|q - U_r q_c\|_2`$ denote orthogonal residual norms, so that $`\langle q, x_i \rangle = \langle q_c, c_i \rangle + \eta_q \rho_i \cos\theta_\perp(q, x_i)`$ with residual angle $`\theta_\perp(q, x_i)`$. Dropping the residual term yields principal-component top-L pruning (`PCA-TopL`), the mechanism used for sparse attention keys in Loki [2]. One fixed budget $`L`$ under-serves queries with large $`\eta_q`$. Bounding $`\cos\theta_\perp(q, x_i) \le 1`$ deterministically via Cauchy-Schwarz (`CS-Exact`) avoids neighbor loss completely, yet spherical concentration in $`d - r \ge 704`$ dimensions makes the worst-case envelope $`\eta_q \rho_i`$ so loose that `CS-Exact` retains `19.9%` to `97.8%` of real embedding corpora in unfiltered search (`results/raw/exp00_baseline.json`).

Conformal Subspace-Residual Pruning (`CSRP`) scales that worst-case envelope by a calibrated multiplier $`\lambda \in [0, 1]`$. Each active vector $`x_i`$ survives Stage 1 when its upper score $`U_i^{(\lambda)}(q) = \langle q_c, c_i \rangle + \lambda \eta_q \rho_i`$ (plus an explicit `float16` rounding allowance) reaches the k-th largest exact score among $`k_0 = 32`$ subspace seeds, while always retaining those seeds. Because the seed set never depends on $`\lambda`$, the recall loss $`\ell_q(\lambda) = 1 - \mathrm{Recall@}k(q; \lambda)`$ is non-increasing in $`\lambda`$ and equals zero at $`\lambda = 1`$, allowing Conformal Risk Control (CRC) [1] to select the smallest grid value targeting marginal expected `Recall@10` $`\ge 1 - \alpha`$ over exchangeable queries. `CSRP` combines existing ideas: PCA subspace scoring [2], Cauchy-Schwarz pruning, and Conformal Risk Control [1], which ConANN already applied to vector search [6]. We make no claim of priority, theoretical novelty, or superior search speed.

Testing `CSRP` only against a coarse 33-point PCA budget grid (`exp01`, `results/raw/exp01_csrp_stage_a.json`) overstates what per-pair scaling contributes. Follow-up controls in `exp01b` (`results/raw/exp01b_baselines.json`) isolate three factors under identical CRC calibration: exact integer budgets (`PCA-TopL-CRC-AnyL`), per-pair scaling $`\eta_q \rho_i`$ versus an additive constant (`Constant-margin`), and query-norm stratification (`PCA-TopL-EtaBin`, assigning standard PCA one CRC-calibrated integer budget per database quintile of $`\eta_q`$). Across 18 real-data settings, scaling by $`\eta_q \rho_i`$ beats `Constant-margin` on mean candidates in 11 settings and on largest-residual-decile (`D10`) recall in all 18, yet `PCA-TopL-EtaBin` recovers most of the `D10` gain over a single PCA budget (`0/9` differences at `0.99`; `5/9` at `0.95`, operating at higher mean recall in `9/18` settings). `CSRP` gives no consistent gain on small-gap hard queries defined without $`\eta_q`$, lowers complete-set rates and low-residual recall, uses more unfiltered candidates than `PCA-TopL-CRC-AnyL`, and inflates padded batch maxima; locked-clock GPU timing covers only the `exp00` baselines (`results/raw/exp00_baseline_locked.json`), as `CSRP` latency was not measured.

## Related work

Low-rank and quantized estimators reduce first-stage memory traffic through different approximations. Singhania et al. [2] proposed Loki for transformer attention, projecting queries and keys onto a pre-calibrated PCA basis and ranking keys solely by reduced dot products to select a fixed candidate count without tracking residual norms or certifying recall. In vector retrieval, Guo et al. [4] showed that quantization error parallel to high-inner-product directions harms MIPS recall more than orthogonal error, motivating anisotropic product quantization codebooks tuned empirically on average recall. Neither method adapts candidate counts to per-query orthogonal residual norms.

Formal recall guarantees differ fundamentally in their underlying probability space. Gao and Long [3] introduced RaBitQ, applying a random orthogonal matrix to normalized vectors before 1-bit quantization to obtain an unbiased estimator with $`O(1/\sqrt{D})`$ concentration error over the random rotation. Building on RaBitQ, Loh and Lee [5] classified guarantees from empirical tuning without guarantees up to per-query bounds over internal index randomness, reporting that standard indexes tuned to `0.99` average recall left `5.0%` to `19.2%` of in-distribution queries (and `51.4%` to `99.6%` of out-of-distribution queries without a query log) below `0.99` recall at $`k = 100`$. Their `PQR-Search` operator prunes 1-bit codes of randomly rotated inverted-file residuals via exact Beta quantiles so $`\Pr[\mathrm{Recall}(q) < \tau] \le \delta`$ holds per fixed query over the random rotation alone, even across updates [5].

Our study operates at the marginal query-distribution tier [1]. Conformal Risk Control generalizes split conformal prediction from binary coverage indicators to any bounded loss $`L_i(\lambda) \in (-\infty, B]`$ that is monotonically non-increasing in a threshold parameter $`\lambda`$ and satisfies $`\inf_\lambda L_i(\lambda) \le 0`$ [1]. When $`n`$ calibration losses and a test query loss are exchangeable, choosing $`\hat{\lambda} = \inf\{\lambda : \frac{n}{n+1}\hat{R}_n(\lambda) + \frac{B}{n+1} \le \alpha\}`$ guarantees $`\mathbb{E}[L_{n+1}(\hat{\lambda})] \le \alpha`$, with a matching lower bound of $`\alpha - 2B/(n+1)`$ when the losses are also i.i.d., non-negative and almost surely continuous at any fixed $`\lambda`$ [1]. Recall@10 losses on a finite grid need not satisfy that last condition, so we use only the upper bound. Because deterministic PCA projection contains no internal random rotation, `CSRP` certifies no individual query and loses validity under query, filter, or database shift.

The closest prior work also applies distribution-level guarantees to search recall. Horchidan et al. [6] introduced ConANN, which uses Conformal Risk Control to choose the number of inverted-file clusters probed for each query at a target false negative rate. Li et al. [7] certify the results of graph-based search and recover the queries that fail, giving a population-level recall guarantee. Calibrating search recall with Conformal Risk Control, and adapting the work per query, are therefore not contributions of this study. `CSRP` differs in what it calibrates: a multiplier on a subspace residual bound in a flat or filtered scan. We did not compare against either system.

## Method

### Problem definition and subspace decomposition

Let $`X = [x_1, \dots, x_N]^\top \in \mathbb{R}^{N \times d}`$ be a `float32` database of $`N`$ vectors. Given a query $`q \in \mathbb{R}^d`$, target count $`k \in \{1, \dots, N\}`$, and binary predicate mask $`v(q) \in \{0, 1\}^N`$ defining active set $`\mathcal{A}(q) = \{i : v_i(q) = 1\}`$ of expected selectivity $`\sigma = N^{-1}\mathbb{E}[|\mathcal{A}(q)|] \in (0, 1]`$, filtered top-k MIPS seeks $`k`$ active vectors maximizing $`s_i^\star(q) = \langle q, x_i \rangle`$. Ground-truth top-k sets $`\mathcal{N}_k^\star(q) \subset \mathcal{A}(q)`$ and ordered boundary scores $`s_{(1)}^\star(q) \ge \dots \ge s_{(k)}^\star(q) \ge s_{(k+1)}^\star(q)`$ are computed in IEEE-754 `float64`, counting exact `float64` ties at $`s_{(k)}^\star(q)`$ as valid matches. For returned indices $`\widehat{\mathcal{N}}_k(q) \subset \mathcal{A}(q)`$ of size $`\min(k, |\mathcal{A}(q)|)`$, recall is $`\mathrm{Recall@}k(q) = |\widehat{\mathcal{N}}_k(q) \cap \mathcal{N}_k^\star(q)| / \min(k, |\mathcal{A}(q)|)`$, with loss $`\ell(q) = 1 - \mathrm{Recall@}k(q) \in [0, 1]`$.

An orthonormal basis $`U_r \in \mathbb{R}^{d \times r}`$ ($`U_r^\top U_r = I_r`$, $`r < d`$) is fitted from the top-r eigenvectors of the uncentered `float64` Gram matrix $`X_{\text{fit}}^\top X_{\text{fit}}`$ over $`\min(32768, N)`$ randomly sampled rows of $`X`$ (`experiments/src/baselines.py`), never touching calibration or test queries. Every inner product decomposes orthogonally as

$$
\langle q, x_i \rangle = \langle q_c, c_i \rangle + \eta_q \rho_i \cos\theta_\perp(q, x_i),
$$

where $`c_i = U_r^\top x_i \in \mathbb{R}^r`$, $`q_c = U_r^\top q \in \mathbb{R}^r`$, $`\rho_i = \|x_i - U_r c_i\|_2`$, $`\eta_q = \|q - U_r q_c\|_2`$, and $`\cos\theta_\perp(q, x_i) \in [-1, 1]`$ is the cosine between the orthogonal residuals ($`0`$ if $`\eta_q \rho_i = 0`$).

### Finite-precision storage and CSRP retention rule

Storing rounded coordinates $`\tilde{c}_i = \mathrm{fl}_{16}(U_r^\top x_i)`$ in `float16` (`128` bytes/vector at $`r = 64`$) enables Tensor-Core matrix multiplication $`\tilde{s}_i(q) = \mathrm{fl}_{16}(\langle \tilde{q}_c, \tilde{c}_i \rangle)`$ with $`\tilde{q}_c = \mathrm{fl}_{16}(U_r^\top q)`$, but introduces coordinate truncation and dot-product rounding. Both are bounded explicitly in `experiments/src/baselines.py` and `experiments/src/csrp.py` so $`\lambda = 1`$ matches `CS-Exact` bit-for-bit. At index build, residuals are measured against the stored `float16` coordinates in `float32` as $`\tilde{\rho}_i = \|x_i - U_r \tilde{c}_i\|_2`$, storing $`\|\tilde{c}_i\|_2`$ and a conservative upper norm

$$
\rho_i^{\text{hi}} = (1 + 10^{-4}) \max\bigl(\tilde{\rho}_i, \mathrm{fl}_{32}(\mathrm{fl}_{16}(\tilde{\rho}_i))\bigr) + 10^{-6}.
$$

At query time, `CSRP` computes $`\eta_q = \|q - U_r \tilde{q}_c\|_2`$ in `float32` and adds the bilinear `float16` dot-product slack $`\delta_{16}(q, i) = 2.5 \times 10^{-3} \|\tilde{q}_c\|_2 \|\tilde{c}_i\|_2`$. Ranking active items by the $`\lambda`$-independent score $`\tilde{s}_i(q)`$ yields $`k_0 = \min(\max(32, k), N)`$ seed indices $`\mathcal{S}_0(q)`$, which are scored in `float32` to set the k-th best active seed threshold $`\tau_k(q) \le s_{(k)}^\star(q)`$. For $`\lambda \in [0, 1]`$, `CSRP` retains

$$
\mathcal{C}_\lambda(q) = \mathcal{A}(q) \cap \Bigl(\mathcal{S}_0(q) \cup \bigl\lbrace i : \tilde{s}_i(q) + \lambda \eta_q \rho_i^{\text{hi}} + \delta_{16}(q, i) \ge \tau_k(q) - 10^{-6}\bigr\rbrace\Bigr),
$$

gathers $`x_i`$ for $`i \in \mathcal{C}_\lambda(q)`$, and returns the top-k exact `float32` inner products.

### Monotonicity, CRC calibration, and baselines

Because $`\eta_q \ge 0`$ and $`\rho_i^{\text{hi}} > 0`$ while $`\mathcal{S}_0(q)`$ and $`\tau_k(q)`$ do not depend on $`\lambda`$, $`\lambda_1 \le \lambda_2`$ implies $`\mathcal{C}_{\lambda_1}(q) \subseteq \mathcal{C}_{\lambda_2}(q)`$. Exact Stage-2 ranking over a larger superset cannot drop any already-recovered true top-k vector, making $`\ell_q(\lambda) = 1 - \mathrm{Recall@}k(q; \lambda)`$ monotonically non-increasing in $`\lambda`$ with $`\ell_q(1) = 0`$ up to `float32` tie rounding. Over $`n = 1,024`$ calibration queries $`Q_{\text{cal}}`$ with mean loss $`\hat{R}_n(\lambda) = \frac{1}{n}\sum_{j=1}^n \ell_{q_j}(\lambda)`$ on a fixed grid $`\Lambda \subset [0, 1]`$ ($`1 \in \Lambda`$), Conformal Risk Control [1] with bound $`B = 1`$ selects

$$
\hat{\lambda}_\alpha = \min\left\lbrace \lambda \in \Lambda : \frac{n}{n + 1}\hat{R}_n(\lambda) + \frac{1}{n + 1} \le \alpha\right\rbrace
$$

for $`\alpha \in \{0.05, 0.01\}`$. If no grid point qualifies, the run is flagged uncalibrated without relaxing $`\alpha`$. Under exchangeability of calibration and test queries conditional on $`(X, U_r)`$, $`\mathbb{E}[\ell_{q_{n+1}}(\hat{\lambda}_\alpha)] \le \alpha`$ marginally over calibration and test draws [1].

Eleven baselines anchor the evaluation. In `exp00`, `Exact-FP32` scans $`q X^\top`$ in `float32` (`allow_tf32_matmul = False`); `Exact-FP16` (GPU only) runs one `float16` Tensor-Core GEMM without refinement; `INT8-TC-Refine@0.99` (GPU only) runs symmetric per-vector `int8` Tensor-Core GEMM (`torch._int_mm`) followed by `float32` refinement of top-L candidates tuned empirically on $`Q_{\text{cal}}`$; `CS-Exact` runs the $`\lambda = 1`$ bound without calibration; `PCA-TopL` ranks by $`\tilde{s}_i(q)`$ and refines a fixed budget $`L`$ from a 33-point grid up to $`200,000`$; and `RP-TopL` replaces $`U_r`$ with a rank-64 Haar-random orthonormal matrix. In `exp01`, `PCA-TopL-Emp` ($`\hat{R}_n(L) \le \alpha`$) and `PCA-TopL-CRC` (CRC on $`L`$) share that 33-point grid. In `exp01b`, three stronger CRC controls are calibrated on $`Q_{\text{cal}}`$: `PCA-TopL-CRC-AnyL` chooses $`L`$ from every integer in $`\{k, \dots, N\}`$ and executes the full search kernel; `PCA-TopL-EtaBin` splits queries into five bins using the `20%, 40%, 60%, 80%` quantiles of database residual norms $`\{\tilde{\rho}_i\}_{i=1}^N`$ (fixed from $`X`$ only) and calibrates one integer $`L_b`$ per bin via $`\frac{n_b}{n_b+1}\hat{R}_{n_b}(L) + \frac{1}{n_b+1} \le \alpha`$; and `Constant-margin` replaces $`\lambda \eta_q \rho_i^{\text{hi}}`$ with a constant $`m \in [0, 4.0]`$ on a locked 501-point grid (`0.001` step on `[0, 0.3]`, `0.005` on `(0.3, 1.0]`, `0.05` on `(1.0, 4.0]`), keeping identical 32 seeds and `float16` slack.

## Experimental setup

Four datasets are evaluated across five seeds (`42–46`): three public embedding corpora and one local variable-norm synthetic benchmark (Table 1; `results/raw/exp00_baseline.json`). After SHA-256 verification and exact deduplication, each seed draws disjoint sets $`X`$ of size $`N`$, $`Q_{\text{cal}}`$ of size $`1,024`$, and $`Q_{\text{test}}`$ of size $`1,024`$. All queries are held-out corpus vectors rather than real user queries.

| Dataset ID | Embedding corpus & source | $`d`$ | Pool rows | $`N`$ (DB) | Norm mean $`\pm`$ SD | Uncentered eff. rank | Top-64 energy | Mean-vector energy $`\lVert \mu \rVert_2^2 / \mathbb{E}[\lVert x \rVert_2^2]`$ | Centered eff. rank | Centered top-64 energy |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `dbpedia_openai_1536d` | DBpedia (`text-embedding-3-large`, Qdrant) | 1536 | 115,386 | 100,000 | $`1.000 \pm 0.000`$ | 86.589 | 0.46623 | 0.08584 | 225.801 | 0.41863 |
| `arxiv_instructorxl_768d` | arXiv titles (`Instructor-XL`, Qdrant) | 768 | 199,982 | 190,000 | $`1.000 \pm 0.000`$ | 3.170 | 0.80120 | 0.55883 | 110.483 | 0.55236 |
| `clip_vitl14_768d` | Midjourney prompts (`CLIP ViT-L/14`, mitermix) | 768 | 192,317 | 180,000 | $`1.000 \pm 0.000`$ | 4.609 | 0.76190 | 0.45457 | 95.919 | 0.56493 |
| `synth_aniso_1024d` | Variable-norm anisotropic ($`\beta=0.85, \sigma=0.35`$) | 1024 | 208,192 | 200,000 | $`1.065 \pm 0.385`$ | 6.140 | 0.96665 | 0.00544 | 6.119 | 0.96665 |

Uncentered effective ranks on arXiv (`3.170`) and CLIP (`4.609`) look small because a shared mean vector holds `55.88%` (`0.55883`) of total energy on arXiv and `45.46%` (`0.45457`) on CLIP; centering raises their effective ranks to `110.483` and `95.919` and lowers top-64 energy from `80.12%` and `76.19%` to `55.24%` and `56.49%`. DBpedia carries only `8.58%` (`0.08584`) mean-vector energy (`225.801` centered effective rank; `46.62%` uncentered top-64 energy). By contrast, `synth_aniso_1024d` concentrates `96.67%` of energy in $`U_{64}`$ with `0.54%` mean-vector energy.

All runs fix $`k = 10`$, $`r = 64`$, $`k_0 = 32`$, selectivities $`\sigma \in \{1.00, 0.10, 0.02\}`$ (cyclic range filters over uniform keys), risk targets $`\alpha \in \{0.05, 0.01\}`$, and `CSRP`'s 201-point uniform grid in $`[0, 1]`$, forming `18` real-data settings and `6` synthetic settings. Test metrics on $`Q_{\text{test}}`$ cover mean `Recall@10`, `complete_set_rate` (fraction of queries with `Recall@10` $`= 1.0`$), recall across $`\eta_q`$ deciles `D1`–`D10`, `gap_hard_decile_recall` on the `10%` of queries (`103` per seed) with smallest `float64` gap $`s_{(10)}^\star - s_{(11)}^\star`$ (defined without $`\eta_q`$), and candidate counts (`cand_mean`, `cand_median`, `cand_p90`, `cand_p99`, `cand_max`, plus sequential padded-batch maximum means `batch8_max_mean` and `batch32_max_mean`).

Baseline latency (`results/raw/exp00_baseline_locked.json`) was timed on one Windows 11 laptop (`Python 3.13.17`, `PyTorch 2.6.0+cu124`, 22-logical-core Intel CPU, `RTX 4070 Laptop GPU` with `8 GB` VRAM). GPU clocks were locked via Administrator `nvidia-smi` to `1,980 MHz` core (SM) and `8,001 MHz` memory (not default boost), and the host thread was pinned to logical CPU `0`. Shared query sets (`512, 1024, 2048` GPU queries at $`B \in \{1, 8, 32\}`$ across `7, 9, 9` timed passes; `64, 256` CPU queries at $`B \in \{1, 32\}`$ across seeds `42–44` with CPU-fitted indexes), randomized method order, separate 4-stage profiling runs, and up to two retries when clocks fell below `1,950 / 7,900 MHz` or pass IQR exceeded `20%` of the median were enforced throughout. All comparisons use unadjusted two-sided `95%` paired Student t intervals across seeds ($`K = 5`$, $`df = 4`$; CPU $`K = 3`$, $`df = 2`$): differences whose `95%` interval excludes zero are called higher, lower, faster, slower, fewer, or more, and intervals containing zero are called inconclusive.

## Results

### Baseline exactness and locked-clock latency (`exp00`)

Across `944` locked-clock baseline records (`971` attempts), accepted GPU runs held `1,980 / 8,001 MHz` with `0` low-clock events (`49–73 °C`, max `90.48 W`); `22` of `24` high-IQR runs recovered on retry, leaving `2` of `944` unstable (`dbpedia_openai_1536d` seed `42`, $`\sigma = 0.10, B = 8`$ on `Exact-FP16` at `0.212` relative IQR and `RP-TopL@0.95` at `0.217`; `results/tables/exp00_baseline_locked_summary.json`). Against `float64` ground truth, `results/raw/exp00_baseline_locked_fp32_forensics.json` logged `5` single-neighbor `float32` boundary swaps: `1` on `CS-Exact` (`dbpedia_openai_1536d` seed `44`, $`\sigma = 0.10`$, query `757`, where Stage 1 kept the neighbor at `0.8157 > 0.2380` and Stage-2 `float32` rounding swapped a `0.18`-ULP tie) and `4` on `Exact-FP32` (`arxiv_instructorxl_768d` seed `45` query `570` at `2.01` ULPs; `synth_aniso_1024d` seeds `42, 45` at `4.57` and `6.54` ULPs), confirming zero Stage-1 pruning errors in `CS-Exact`.

| Batch $`B`$ | Dataset | `Exact-FP32` (µs/q) | `Exact-FP16` (µs/q) | `INT8-TC-Refine@0.99` (µs/q) | `PCA-TopL@0.95` (µs/q) | `PCA-TopL@0.99` (µs/q) | `CS-Exact` (µs/q) | `PCA-TopL@0.95` D10 recall | `PCA-TopL@0.99` D10 recall |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | `dbpedia_openai_1536d` | 369.9 | 186.0 | 167.0 | 95.7 | 236.7 | 8571.0 | 0.8951 | 0.9691 |
| 8 | `arxiv_instructorxl_768d` | 350.8 | 184.5 | 165.4 | 96.6 | 297.0 | 7222.6 | 0.8117 | 0.9472 |
| 8 | `clip_vitl14_768d` | 327.5 | 174.4 | 161.3 | 105.0 | 294.2 | 5365.0 | 0.7852 | 0.9330 |
| 8 | `synth_aniso_1024d` | 472.9 | 240.3 | 187.1 | 109.6 | 110.3 | 297.7 | 0.9476 | 0.9988 |
| 32 | `dbpedia_openai_1536d` | 101.9 | 51.7 | 44.1 | 74.9 | 209.5 | 8037.8 | 0.8951 | 0.9691 |
| 32 | `arxiv_instructorxl_768d` | 99.1 | 53.1 | 57.2 | 56.3 | 254.8 | 7569.3 | 0.8117 | 0.9472 |
| 32 | `clip_vitl14_768d` | 92.7 | 51.0 | 52.3 | 45.5 | 256.3 | 6482.6 | 0.7852 | 0.9330 |
| 32 | `synth_aniso_1024d` | 126.7 | 67.3 | 68.0 | 27.7 | 25.9 | 122.3 | 0.9476 | 0.9988 |

Unfiltered GPU latencies (`5`-seed means of median µs/query in Table 2 and Figure 4) explain why deterministic bounds and high-target fixed budgets struggle without predicates. `CS-Exact` keeps `97.8%` of DBpedia (`97,815.0` vectors), `48.1%` of arXiv (`91,359.0`), and `19.9%` of CLIP (`35,835.2`), running `30.8x` to `155.4x` slower than `Exact-FP16` (`174.4–186.0` µs/q at $`B = 8`$; `51.0–53.1` µs/q at $`B = 32`$, with `0.9924–0.9980` mean recall). At $`B = 8`$, `PCA-TopL@0.95` is faster than `Exact-FP16` on all four datasets (`1.68x` to `2.19x`), yet its real-data `D10` recall drops to `0.7852–0.8951`. At the `0.99` target, unfiltered `PCA-TopL@0.99` ($`L = 2,457.6`$ on DBpedia; $`6,144.0`$ on arXiv and CLIP) is never faster than `Exact-FP16` on real data: at $`B = 8`$ it is slower on arXiv and CLIP and inconclusive on DBpedia (`[-0.6, +101.8]` µs/q), and at $`B = 32`$ it is slower on all three (on the CPU at $`B = 32`$ it is slower than `Exact-FP32` on arXiv and CLIP and inconclusive on DBpedia). Under predicate filters ($`\sigma \in \{0.10, 0.02\}`$ at GPU $`B = 8`$), active sets shrink and `PCA-TopL@0.99` is faster than `Exact-FP16` in every setting by `1.19x` (`1.1857x`, arXiv $`\sigma = 0.02`$) to `1.66x` (`1.6569x`, synthetic $`\sigma = 0.02`$; `1.19x` to `1.28x` on real data, remaining faster on the 4 clean DBpedia $`\sigma = 0.10`$ seeds `[-60.4, -19.3]` µs/q). `CSRP` latency was not measured.

![Figure 4: Unfiltered locked-clock GPU per-query latency at batch sizes 8 and 32 across all four datasets (5-seed mean and 95% Student-t intervals from results/raw/exp00_baseline_locked.json). CSRP latency was not measured.](../results/figures/fig4_locked_clock_baseline_latency.png)

### Stage A calibration and stronger baselines (`exp01` and `exp01b`)

In Stage A (`results/raw/exp01_csrp_stage_a.json`), `CSRP` qualified under CRC in all `120` runs with zero monotonicity violations (`num_per_query_loss_increases = 0`). Five-seed mean test `Recall@10` reached at least `0.9508` ($`\alpha = 0.05`$) and `0.9909` ($`\alpha = 0.01`$) in every setting; consistent with CRC's marginal expectation over calibration and test draws, single seeds landed below target in `11` of `60` runs at `0.95` (lowest `0.9433`) and `8` of `60` at `0.99` (lowest `0.9892`). Against Stage A's 33-budget `PCA-TopL-CRC`, `CSRP` raised `D10` recall in `18/18` real settings (`+0.0179` to `+0.1763`), lowered `complete_set_rate` in `12/18` (by up to `-0.1080`, higher in `0`), and used fewer mean candidates in `11/18`. A post-hoc Stage-1 rank check (`results/raw/exp01_l_grid_check.json`, accurate within `0.00049` mean recall) showed that `3` of those `11` candidate wins came from coarse 33-grid jumps, motivating `exp01b`.

| Metric (`CSRP` minus baseline, 18 real-data settings) | vs. `PCA-TopL-CRC-AnyL` | vs. `PCA-TopL-EtaBin` | vs. `Constant-margin` |
| :--- | :---: | :---: | :---: |
| Mean `Recall@10`: higher / lower / inconclusive | 3 / 0 / 15 | 0 / 9 / 9 | 1 / 0 / 17 |
| Largest-residual decile (`D10`) recall: higher / lower / inconclusive | 18 / 0 / 0 | 5 / 0 / 13 | 18 / 0 / 0 |
| Smallest-gap decile (no $`\eta_q`$) recall: higher / lower / inconclusive | 2 / 1 / 15 | 0 / 3 / 15 | 0 / 3 / 15 |
| Complete-set rate (`Recall@10 = 1`): higher / lower / inconclusive | 0 / 7 / 11 | 0 / 13 / 5 | 0 / 6 / 12 |
| Low-residual decile (`D1`) recall: higher / lower / inconclusive | 0 / 18 / 0 | 3 / 5 / 10 | 0 / 18 / 0 |
| Next-highest residual decile (`D9`) recall: higher / lower / inconclusive | 16 / 0 / 2 | 0 / 13 / 5 | 18 / 0 / 0 |
| Mean candidates (`cand_mean`): fewer / more / inconclusive | 8 / 6 / 4 | 12 / 5 / 1 | 11 / 0 / 7 |
| Median candidates (`cand_median`): fewer / more / inconclusive | 16 / 1 / 1 | 16 / 1 / 1 | 18 / 0 / 0 |
| 99th-percentile candidates (`cand_p99`): fewer / more / inconclusive | 0 / 18 / 0 | 0 / 14 / 4 | 0 / 17 / 1 |
| Mean of batch-8 maximum (`batch8_max_mean`): fewer / more / inconclusive | 0 / 18 / 0 | 5 / 9 / 4 | 3 / 10 / 5 |
| Mean of batch-32 maximum (`batch32_max_mean`): fewer / more / inconclusive | 0 / 18 / 0 | 0 / 14 / 4 | 0 / 16 / 2 |

In `exp01b` (`results/raw/exp01b_baselines.json`, Table 3 and Table 4), all `600` bin calibrations of `PCA-TopL-EtaBin` (`166` to `230` calibration queries per bin) qualified with `0` uncalibrated bins. Against `Constant-margin`, `CSRP`'s $`\eta_q \rho_i^{\text{hi}}`$ scaling lowers `cand_mean` in `11` of `18` real settings by `13.1%` to `42.5%` (more in `0`, `7` inconclusive), lowers `cand_median` in `18/18` (`8.5%` to `90.3%`), and lifts `D10` recall in `18/18` (`+0.0085` to `+0.1291`; Figure 1 and Figure 2). Against integer-budget `PCA-TopL-CRC-AnyL`, `CSRP` remains higher on `D10` in `18/18` settings (`+0.0268` to `+0.1897`), yet its `8` `cand_mean` wins (`-9.9%` to `-57.5%`) are all filtered ($`\sigma \in \{0.10, 0.02\}`$); in unfiltered search, `CSRP` uses `+37.6%` to `+214.4%` more mean candidates in `5` of `6` settings (`1` inconclusive, plus `+20.0%` on DBpedia $`\sigma = 0.10, \alpha = 0.05`$).

![Figure 1: Test Recall@10 across deciles D1 (lowest) to D10 (highest) of query residual norm eta_q for the four exp01b methods on unfiltered search at target 0.95 (5-seed mean and 95% Student-t intervals from results/raw/exp01b_baselines.json).](../results/figures/fig1_recall_by_eta_decile.png)

Giving standard PCA five $`\eta_q`$-range budgets (`PCA-TopL-EtaBin`) closes most of the `D10` gap: at target `0.99`, all `9` real-data `D10` comparisons with `CSRP` are inconclusive (`0.9866–0.9934` vs. `0.9876–0.9953`), and at target `0.95`, `CSRP` stays higher in `5` of `9` settings (`+0.0132` to `+0.0517`, `4` inconclusive). Because per-bin sample sizes ($`n_b \in [166, 230]`$) incur a roughly fivefold larger CRC finite-sample term $`1/(n_b + 1)`$, `PCA-TopL-EtaBin` reaches higher `mean_recall` than `CSRP` in `9` of `18` real settings (by `+0.0022` to `+0.0035`), so `CSRP`'s lower `cand_mean` in `12/18` settings against `PCA-TopL-EtaBin` (`-7.1%` to `-69.2%`, vs. `+12.3%` to `+180.0%` more in `5` settings, four unfiltered and one filtered) is not at equal achieved recall.

![Figure 2: Relative difference (%) in mean candidates per query, 100 * (CSRP - Baseline) / Baseline, across all 18 real-data settings (5-seed paired means and 95% paired Student-t intervals from results/raw/exp01b_baselines.json; open markers indicate inconclusive intervals containing zero).](../results/figures/fig2_relative_candidate_diff.png)

| Dataset | $`\sigma`$ | $`\alpha`$ | `CSRP` recall / `D10` / cands | `AnyL` recall / `D10` / cands | `EtaBin` recall / `D10` / cands | `Const-m` recall / `D10` / cands |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dbpedia_openai_1536d` | 1.00 | 0.05 | 0.9528 / 0.9652 / 1862.5 | 0.9508 / 0.8676 / 592.4 | 0.9546 / 0.9458 / 665.2 | 0.9505 / 0.9250 / 1760.2 |
| `dbpedia_openai_1536d` | 1.00 | 0.01 | 0.9914 / 0.9922 / 6562.3 | 0.9904 / 0.9654 / 2151.0 | 0.9941 / 0.9915 / 2784.8 | 0.9913 / 0.9784 / 7007.8 |
| `dbpedia_openai_1536d` | 0.02 | 0.01 | 0.9914 / 0.9924 / 176.1 | 0.9897 / 0.9654 / 195.4 | 0.9936 / 0.9909 / 228.7 | 0.9911 / 0.9839 / 179.0 |
| `arxiv_instructorxl_768d` | 1.00 | 0.05 | 0.9516 / 0.9468 / 1705.5 | 0.9491 / 0.7953 / 876.4 | 0.9551 / 0.9216 / 1240.8 | 0.9506 / 0.8177 / 2056.2 |
| `arxiv_instructorxl_768d` | 1.00 | 0.01 | 0.9921 / 0.9950 / 4961.4 | 0.9905 / 0.9406 / 5357.8 | 0.9952 / 0.9930 / 7916.1 | 0.9909 / 0.9445 / 8583.2 |
| `arxiv_instructorxl_768d` | 0.02 | 0.01 | 0.9916 / 0.9897 / 182.0 | 0.9900 / 0.9501 / 274.2 | 0.9951 / 0.9917 / 350.7 | 0.9914 / 0.9660 / 251.2 |
| `clip_vitl14_768d` | 1.00 | 0.05 | 0.9529 / 0.9724 / 1576.3 | 0.9544 / 0.7827 / 744.8 | 0.9593 / 0.9208 / 1290.8 | 0.9521 / 0.8623 / 1901.6 |
| `clip_vitl14_768d` | 1.00 | 0.01 | 0.9921 / 0.9915 / 8217.6 | 0.9900 / 0.9293 / 5974.2 | 0.9951 / 0.9866 / 8776.9 | 0.9923 / 0.9678 / 12087.5 |
| `clip_vitl14_768d` | 0.10 | 0.01 | 0.9909 / 0.9942 / 367.5 | 0.9908 / 0.9472 / 864.0 | 0.9943 / 0.9880 / 1192.0 | 0.9909 / 0.9608 / 638.7 |
| `synth_aniso_1024d` | 1.00 | 0.01 | 1.0000 / 1.0000 / 32.0 | 0.9929 / 0.9876 / 12.0 | 0.9962 / 0.9948 / 12.8 | 1.0000 / 1.0000 / 32.0 |

### Every metric where CSRP is worse

Across all `24` settings and `18` metrics per baseline, `results/tables/exp01b_baselines_summary.json` records `489` cells where `CSRP` is worse with 95% confidence intervals excluding zero (`690` negative point-estimate cells). On hard queries defined without $`\eta_q`$ (`gap_hard_decile_recall`, smallest $`s_{(10)}^\star - s_{(11)}^\star`$), Spearman correlation between $`\eta_q`$ and score gap is `-0.049` to `+0.150` (`7.2%` to `12.0%` overlap with `D10`), and `CSRP` shows no consistent gain: `2` higher / `1` lower vs. `AnyL`, `0` higher / `3` lower vs. `EtaBin`, and `0` higher / `3` lower vs. `Constant-margin` (remaining `15` inconclusive). On `complete_set_rate` (Figure 3), `CSRP` is higher in `0/18` settings and lower in `7/18` vs. `AnyL` (`-0.0434` to `-0.0801`), `13/18` vs. `EtaBin` (`-0.0229` to `-0.0555`), and `6/18` vs. `Constant-margin` (`-0.0205` to `-0.0479`).

![Figure 3: Mean candidates per query (log10 scale) versus complete-set rate (fraction of queries recovering all 10 true neighbors) across all 18 real-data settings for the four exp01b methods (5-seed means from results/raw/exp01b_baselines.json). On DBpedia at selectivity 0.10 and target 0.95, the Constant-margin marker covers the CSRP marker.](../results/figures/fig3_candidates_vs_complete_set.png)

On low- and mid-residual queries, `CSRP` is lower on `D1` and `D2` in `18/18` real settings vs. both `AnyL` and `Constant-margin` (and `11–17` settings across `D3–D6`), and lower than `EtaBin` on `D9` in `13/18` settings and `D7` in `9/18`. In candidate volume, `CSRP` uses more unfiltered `cand_mean` in `5/6` real settings vs. `AnyL` (`+37.6%` to `+214.4%`) and `4/6` vs. `EtaBin` (`+22.1%` to `+180.0%`), and on `synth_aniso_1024d` its 32-seed floor ($`\hat{\lambda} = 0`$) uses `32.0` candidates where `AnyL` and `EtaBin` need `10.0` to `12.8`. Most severely for batched execution, heavy right tails (`cand_p99` up to `117,984.1` on CLIP) make `CSRP` worse on `cand_p99` (`18/18` vs. `AnyL`, `14/18` vs. `EtaBin`, `17/18` vs. `Constant-margin`), `batch8_max_mean` (`18/18` vs. `AnyL`, `9/18` vs. `EtaBin`, `10/18` vs. `Constant-margin`), and `batch32_max_mean` (`18/18` vs. `AnyL`, `14/18` vs. `EtaBin`, `16/18` vs. `Constant-margin`).

## Discussion

We offer three interpretations of these trade-offs, none tested by a separate ablation. First, if residual directions behaved like random ones, orthogonal inner-product dispersion would scale with $`\eta_q \rho_i / \sqrt{d - r}`$. Because both $`\eta_q`$ and $`\rho_i`$ vary across unit-norm embeddings (items align unequally with the corpus mean and top-64 eigenvectors), `Constant-margin` must choose a large global $`m`$ to protect large-residual queries, retaining excess items on well-projected queries while still under-covering `D10`. Scaling by $`\eta_q \rho_i^{\text{hi}}`$ flattens recall near $`1 - \alpha`$ across all ten $`\eta_q`$ deciles (Figure 1). That equalization directly lowers `complete_set_rate`: giving `D1–D5` near-`1.0` recall and `D10` `0.80` yields more `10/10` queries than holding every decile near `0.95` with frequent single-neighbor misses (Figure 3).

Second, `PCA-TopL-EtaBin` shows that query-level $`\eta_q`$ variation drives most of single-budget PCA's `D10` shortfall. Assigning five ascending budgets $`L_1 < \dots < L_5`$ (`[72, 191, 411, 893, 5029]` on unfiltered CLIP at $`\alpha = 0.05`$) gives the largest-residual bin about `6.8` times the single `AnyL` budget (`744.8`) without per-item bounds or seed thresholds. Unlike `EtaBin`, threshold-based `CSRP` also reacts to shallow subspace score decay and depressed seed thresholds $`\tau_k(q)`$: in unfiltered search, occasional hard queries trigger tens of thousands of candidates, inflating `cand_mean`, `cand_p99`, and padded batch maxima, whereas selective filters ($`\sigma \le 0.10`$) cap $`|\mathcal{A}(q)|`$ and let `CSRP`'s low medians reduce `cand_mean`. Third, near-zero correlation between $`\eta_q`$ and $`s_{(10)}^\star - s_{(11)}^\star`$ suggests that boundary crowding is largely unrelated to subspace residual energy, so a margin scaled by $`\eta_q`$ is not aimed at near-tied top neighbors.

## Limitations

No `CSRP` wall-clock latency was measured (`Stage B` was omitted), so filtered candidate savings do not establish speedups. Two logged measurements caution against expecting speedups in standard PyTorch batching: `CSRP`'s `batch8_max_mean` and `batch32_max_mean` exceed `PCA-TopL-CRC-AnyL` in all `18` real settings, meaning padded tensor gathers would read more vectors per batch unless replaced by custom ragged kernels; and in `exp00_baseline_locked.json`, host kernel-enqueue time consumes at least `88.24%` of GPU $`B = 1`$ runtime (excluded from rankings) and at least `99.85%` of filtered GPU $`B = 8`$ `PCA-TopL` runtime. Even at locked `1,980 / 8,001 MHz` clocks, `2` of `944` baseline records stayed above `20%` relative IQR after retries, and `4` of `80` rankable GPU `PCA-TopL` pairs ($`B \in \{8, 32\}`$) ran faster at `0.99` than `0.95` beyond combined pass IQR despite larger $`L`$.

Statistically and theoretically, the CRC guarantee is purely marginal over exchangeable draws [1]: it gives no per-query certificate [5], permits single test splits below $`1 - \alpha`$ (`11/60` at `0.95`; `8/60` at `0.99`), and fails under query, filter, or corpus shift. No conformal search system such as ConANN was compared. Queries are held-out corpus vectors rather than real user query logs, all hardware data come from one laptop GPU at locked clocks, `PCA-TopL-EtaBin` operates at higher mean recall in `9/18` real settings due to smaller per-bin calibration counts ($`n_b \in [166, 230]`$), `exp01b` reuses the Stage A test splits that motivated its baselines (with grids locked before execution), and all `95%` paired t intervals over $`K = 5`$ seeds are unadjusted for multiplicity.

## Conclusion

Calibrating a subspace-residual multiplier $`\lambda \in [0, 1]`$ with Conformal Risk Control [1] shows that per-query, per-vector scaling $`\eta_q \rho_i^{\text{hi}}`$ reduces mean candidates in `11` of `18` real-embedding settings and improves `D10` recall in all `18` relative to an identically calibrated constant margin. Much of `CSRP`'s high-residual benefit over a single PCA budget, however, is obtained simply by giving standard PCA five separate CRC-calibrated budgets over database ranges of $`\eta_q`$ (`PCA-TopL-EtaBin`), without suffering `CSRP`'s heavy `p99` and padded-batch tails, unfiltered candidate overhead, or lower complete-set rate. Future systems work would require ragged C++/CUDA gather kernels and real out-of-distribution user query benchmarks before variable per-query candidate pruning could claim practical latency advantages.

## Reproducibility

All numbers, tables, and figures in this report come strictly from committed artifacts in `results/` without new GPU execution: `results/raw/exp00_baseline.json` (baseline recall, budgets, and spectra), `results/raw/exp00_baseline_locked.json` (locked-clock latencies and telemetry, with `results/raw/exp00_baseline_locked_fp32_forensics.json` and `results/tables/exp00_baseline_locked_summary.json`), `results/raw/exp01_csrp_stage_a.json` and `results/raw/exp01_l_grid_check.json` (Stage A and grid check), and `results/raw/exp01b_baselines.json` with `results/tables/exp01b_baselines_summary.json` (`exp01b` controls). Each raw file records SHA-256 hashes of its config, runner, `experiments/src/` bundle, and dataset shards.

```powershell
python scripts/build_figures.py
python scripts/check_report_numbers.py
python -m pytest experiments/tests -q
```

## AI assistance

AI assistants had a substantial role in this work. An assistant in the Antigravity IDE wrote most of the experiment code, ran the experiments, built the tables and figures, and drafted this report. Claude, used through Claude Code, reviewed the code and results, recomputed reported numbers, checked the references, and corrected the text. The author chose the topic, directed the work, and is responsible for its content.

## References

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

BibTeX entries are in [`references.bib`](references.bib).
