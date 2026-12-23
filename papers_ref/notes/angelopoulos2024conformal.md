# Extraction Note: `guo2020accelerating` & `angelopoulos2024conformal`

## `guo2020accelerating`
- **Title:** Accelerating Large-Scale Inference with Anisotropic Vector Quantization
- **Authors:** Ruiqi Guo, Philip Sun, Erik Lindgren, Quan Geng, David Simcha, Felix Chern, Sanjiv Kumar
- **Venue / ID:** ICML 2020 (`arXiv:1908.10396v5`) — Local PDF: `papers_ref/exemplars/1908.10396.pdf`
- **Core Mechanism:** Proves that for Maximum Inner Product Search (MIPS), quantization error parallel to high-inner-product directions harms top-$k$ recall far more than orthogonal reconstruction error; trains score-aware anisotropic PQ codebooks (ScaNN).
- **Limitation Relevant to Our Work:** Requires offline codebook clustering ($K$-means with anisotropic loss), incurs LUT gather overhead on GPU Tensor Cores, and provides no finite-sample distribution-free recall certificate.

## `angelopoulos2024conformal`
- **Title:** Conformal Risk Control
- **Authors:** Anastasios N. Angelopoulos, Stephen Bates, Adam Fisch, Lihua Lei, Tal Schuster
- **Venue / ID:** ICLR 2024 (`arXiv:2208.02814v4`) — Local PDF: `papers_ref/exemplars/2208.02814.pdf`
- **Core Theorem Used in Our Method:** For any bounded, monotonically non-increasing loss function $L_t \in (-\infty, B]$ parameterized by threshold/multiplier $\lambda \in \Lambda$ with $\inf_{\lambda} L_t(\lambda) \le 0$ (in our formulation, $L(\mathbf{q}; \lambda) = 1 - \mathrm{Recall}@k(\mathbf{q}; \lambda) \in [0, 1]$ satisfies $L(\mathbf{q}; 1) \equiv 0$ deterministically by Cauchy-Schwarz), choosing $\hat{\lambda} = \inf\{\lambda \in [0, 1] : \frac{n}{n+1}\hat{R}_n(\lambda) + \frac{B}{n+1} \le \alpha\}$ guarantees $\mathbb{E}[L_{n+1}(\hat{\lambda})] \le \alpha$ under exchangeability, tight up to $O(1/n)$.
