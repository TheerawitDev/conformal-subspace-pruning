# Extraction Note: `gao2024rabitq` & `loh2026pqr`

## `gao2024rabitq`
- **Title:** RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search
- **Authors:** Jianyang Gao, Cheng Long
- **Venue / ID:** SIGMOD 2024 (`arXiv:2405.12497v1`) — Local PDF: `papers_ref/exemplars/2405.12497.pdf`
- **Core Mechanism:** Normalizes vectors onto $\mathbb{S}^{D-1}$, applies a dense random orthogonal matrix $\mathbf{P} \in O(D)$, and quantizes rotated coordinates into 1-bit codes (`D`-bit strings), yielding an unbiased estimator with concentration error $O(1/\sqrt{D})$ evaluated via bitwise `POPCNT` / SIMD LUTs.
- **Limitation Relevant to Our Work:** Full-space random orthogonal rotation mixes high-variance principal components evenly across all $D$ bits (destroying low-effective-rank spectral concentration) and relies on non-Tensor-Core bitwise `POPCNT` arithmetic rather than dense `FP16` Tensor-Core GEMMs.

## `loh2026pqr`
- **Title:** Per-Query Recall Guarantees for Approximate Nearest Neighbor Search in Dynamic Vector Databases
- **Authors:** Woong-Kee Loh, Suan Lee
- **Venue / ID:** `arXiv:2611.07579v2` (Nov 2026)
- **Verified Empirical Finding:** Demonstrates that ANN indexes tuned to `0.99` average recall fail to meet target recall on `5–19%` of in-distribution queries and up to `99.6%` of out-of-distribution queries; uses 1-bit rotated IVF residual quantiles on CPU.
