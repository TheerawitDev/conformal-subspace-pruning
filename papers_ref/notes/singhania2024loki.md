# Extraction Note: `singhania2024loki`

- **Title:** Loki: Low-rank Keys for Efficient Sparse Attention
- **Authors:** Prajwal Singhania, Siddharth Singh, Shwai He, Soheil Feizi, Abhinav Bhatele
- **Venue / ID:** NeurIPS 2024 (`arXiv:2406.02542v2`) — Local PDF: `papers_ref/exemplars/2406.02542.pdf`
- **Core Mechanism:** Applies offline PCA calibration to find principal directions of high-dimensional key vectors; scores query-key dot products in the top-$r$ principal subspace (`float16` Tensor-Core matmul) and selects a fixed top-$L$ token budget for exact full-dimensional dot-product computation.
- **Limitation Relevant to Our Work:** Uses a fixed candidate budget $L$ ranked strictly by principal-subspace inner product $\langle \mathbf{q}_c, \mathbf{c}_i \rangle$. Tracks neither per-item residual norm $\rho_i$ nor per-query orthogonal energy $\eta_q$, providing zero finite-sample recall certificate and degrading on high-residual or out-of-subspace queries.
