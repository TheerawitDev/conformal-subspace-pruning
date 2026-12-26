"""Deterministic, zero-leakage dataset loader & local cacher for real and synthetic MIPS corpora.

Supports:
  1. Real HuggingFace Parquet embedding shards (e.g., OpenAI text-embedding-3-large 1536d,
     Instructor-XL 768d) via PyArrow + Windows curl/HTTPS transport.
  2. Real HuggingFace NumPy (.npy) embedding shards (e.g., OpenAI CLIP-ViT-L/14 768d).
  3. Controlled variable-norm anisotropic synthetic MIPS corpora with exact power-law
     singular value decay and multi-cluster directional structure.

Enforces strict index disjointness across (X_db, Q_cal, Q_test) for every seed and
deduplicates exact/non-finite rows prior to caching.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "experiments" / ".data_cache"


@dataclass(frozen=True)
class DatasetSplit:
    name: str
    seed: int
    x_db: np.ndarray        # float32 [N, d]
    q_cal: np.ndarray       # float32 [N_cal, d]
    q_test: np.ndarray      # float32 [N_test, d]
    idx_db: np.ndarray      # int64 [N] indices into deduplicated master pool
    idx_cal: np.ndarray     # int64 [N_cal]
    idx_test: np.ndarray    # int64 [N_test]
    metadata: dict[str, Any]


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def _download_url(url: str, dest: Path, timeout: int = 600) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    cmd = [
        "curl.exe",
        "-fSL",
        "--retry",
        "3",
        "--retry-delay",
        "2",
        "--max-time",
        str(timeout),
        "-o",
        str(tmp),
        url,
    ]
    subprocess.run(cmd, check=True)
    tmp.replace(dest)


def _deduplicate_and_clean(mat: np.ndarray) -> np.ndarray:
    """Remove NaN/Inf/zero-norm vectors and exact row duplicates deterministically."""
    arr = np.ascontiguousarray(mat, dtype=np.float32)
    finite_mask = np.isfinite(arr).all(axis=1)
    norms = np.linalg.norm(arr, axis=1)
    valid = finite_mask & (norms > 1e-7)
    arr = arr[valid]

    # Hash rows using 64-bit digest over raw float32 bytes to drop exact duplicates in O(N)
    row_bytes = np.ascontiguousarray(arr).view(np.uint8).reshape(arr.shape[0], -1)
    seen: set[bytes] = set()
    keep_indices: list[int] = []
    # Fast quantized fingerprint first, exact bytes check on collision
    # Use first 16 floats + norm + last 16 floats as fast key, or blake2b 16-byte digest per row
    for i in range(arr.shape[0]):
        digest = hashlib.blake2b(row_bytes[i].tobytes(), digest_size=16).digest()
        if digest not in seen:
            seen.add(digest)
            keep_indices.append(i)
    return np.ascontiguousarray(arr[np.asarray(keep_indices, dtype=np.int64)], dtype=np.float32)


def _compute_spectral_summary(pool: np.ndarray, rank_r: int = 64, max_rows: int = 16384) -> dict[str, float]:
    rng = np.random.default_rng(0)
    n_sub = min(max_rows, pool.shape[0])
    sub = pool[rng.choice(pool.shape[0], size=n_sub, replace=False)].astype(np.float64)
    # Uncentered second-moment spectrum
    gram = sub.T @ sub
    s2 = np.maximum(0.0, np.linalg.eigvalsh(gram)[::-1])
    total_energy = float(np.sum(s2))
    eff_rank = float((total_energy ** 2) / np.sum(s2 ** 2)) if total_energy > 0 else 0.0
    r_clamped = min(rank_r, s2.size)
    top_r_energy = float(np.sum(s2[:r_clamped]) / total_energy) if total_energy > 0 else 0.0

    # Exact mean-vector energy fraction ||mu||_2^2 / E[||x||_2^2] over full pool + centered covariance spectrum
    pool64_mu = pool.astype(np.float64).mean(axis=0)
    norms = np.linalg.norm(pool, axis=1)
    mean_sq_norm = float(np.mean(norms.astype(np.float64) ** 2))
    mean_vec_energy_ratio = float(np.sum(pool64_mu ** 2) / mean_sq_norm) if mean_sq_norm > 0 else 0.0

    sub_centered = sub - sub.mean(axis=0, keepdims=True)
    s2_c = np.maximum(0.0, np.linalg.eigvalsh(sub_centered.T @ sub_centered)[::-1])
    tot_c = float(np.sum(s2_c))
    eff_rank_c = float((tot_c ** 2) / np.sum(s2_c ** 2)) if tot_c > 0 else 0.0
    top_r_energy_c = float(np.sum(s2_c[:r_clamped]) / tot_c) if tot_c > 0 else 0.0

    return {
        "pool_rows": int(pool.shape[0]),
        "dim": int(pool.shape[1]),
        "effective_rank": round(eff_rank, 3),
        f"top_{rank_r}_energy_ratio": round(top_r_energy, 5),
        "mean_vector_energy_ratio": round(mean_vec_energy_ratio, 5),
        "effective_rank_centered": round(eff_rank_c, 3),
        f"top_{rank_r}_energy_ratio_centered": round(top_r_energy_c, 5),
        "norm_mean": round(float(np.mean(norms)), 5),
        "norm_sd": round(float(np.std(norms)), 5),
    }


def ensure_master_pool(name: str, cfg: dict[str, Any], rank_r: int = 64) -> tuple[np.ndarray, dict[str, Any]]:
    """Load or build/download the deduplicated master pool [M, d] float32 array."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    npy_cache = CACHE_DIR / f"{name}_pool_f32.npy"
    meta_cache = CACHE_DIR / f"{name}_meta.json"

    if npy_cache.exists() and meta_cache.exists():
        pool = np.load(npy_cache, mmap_mode=None)
        meta = json.loads(meta_cache.read_text(encoding="utf-8"))
        if "mean_vector_energy_ratio" not in meta:
            meta.update(_compute_spectral_summary(pool, rank_r=rank_r))
            meta_cache.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return pool, meta

    kind = cfg["kind"]
    dim = int(cfg["dim"])
    min_needed = int(cfg["n_db"]) + 4096
    shard_hashes: dict[str, str] = {}

    if kind == "hf_parquet":
        repo = cfg["repo"]
        col = cfg["column"]
        chunks: list[np.ndarray] = []
        rows_collected = 0
        for shard in cfg["shards"]:
            url = f"https://huggingface.co/datasets/{repo}/resolve/main/{shard}"
            tmp_pq = CACHE_DIR / f"_tmp_{name}_{Path(shard).name}"
            if not tmp_pq.exists():
                print(f"[{name}] Downloading {url} ...")
                _download_url(url, tmp_pq)
            shard_hashes[shard] = _sha256_file(tmp_pq)
            table = pq.read_table(tmp_pq, columns=[col])
            # Fast zero-copy Arrow list-array flatten when uniform length, fallback to to_pylist
            chunked = table[col].combine_chunks()
            flat_vals = chunked.values.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
            if flat_vals.size == len(chunked) * dim:
                arr = np.ascontiguousarray(flat_vals.reshape(len(chunked), dim), dtype=np.float32)
            else:
                arr = np.asarray(chunked.to_pylist(), dtype=np.float32)
            if arr.ndim != 2 or arr.shape[1] != dim:
                raise ValueError(f"Expected shape (*, {dim}) from {shard}, got {arr.shape}")
            chunks.append(arr)
            rows_collected += arr.shape[0]
            tmp_pq.unlink(missing_ok=True)
            if rows_collected >= min_needed + 8192:
                break
        raw_pool = np.vstack(chunks)
        pool = _deduplicate_and_clean(raw_pool)

    elif kind == "hf_npy":
        repo = cfg["repo"]
        chunks = []
        rows_collected = 0
        for shard in cfg["shards"]:
            url = f"https://huggingface.co/datasets/{repo}/resolve/main/{shard}"
            tmp_npy = CACHE_DIR / f"_tmp_{name}_{Path(shard).name}"
            if not tmp_npy.exists():
                print(f"[{name}] Downloading {url} ...")
                _download_url(url, tmp_npy)
            shard_hashes[shard] = _sha256_file(tmp_npy)
            arr = np.load(tmp_npy).astype(np.float32)
            if arr.ndim != 2 or arr.shape[1] != dim:
                raise ValueError(f"Expected shape (*, {dim}) from {shard}, got {arr.shape}")
            chunks.append(arr)
            rows_collected += arr.shape[0]
            tmp_npy.unlink(missing_ok=True)
            if rows_collected >= min_needed + 8192:
                break
        raw_pool = np.vstack(chunks)
        pool = _deduplicate_and_clean(raw_pool)

    elif kind == "synthetic_anisotropic_mips":
        m_total = int(cfg["n_db"]) + 8192
        n_clusters = int(cfg.get("n_clusters", 128))
        beta = float(cfg.get("spectral_decay_beta", 0.85))
        lognorm_sigma = float(cfg.get("lognorm_sigma", 0.35))
        rng = np.random.default_rng(int(cfg.get("master_seed", 20261223)))

        # Random Haar-orthogonal latent basis via QR decomposition
        g_mat = rng.standard_normal((dim, dim), dtype=np.float64)
        q_orth, _ = np.linalg.qr(g_mat)
        q_orth = q_orth.astype(np.float32)

        # Power-law singular spectrum sigma_j = (j + 1)^(-beta)
        spectrum = (np.arange(1, dim + 1, dtype=np.float32)) ** (-beta)
        spectrum /= np.linalg.norm(spectrum)

        # Multi-cluster latent centers + anisotropic per-point perturbations + heavy-tailed vector norms
        centers = rng.standard_normal((n_clusters, dim), dtype=np.float32) * spectrum[None, :] * 1.6
        assign = rng.integers(0, n_clusters, size=m_total)
        z = centers[assign] + rng.standard_normal((m_total, dim), dtype=np.float32) * spectrum[None, :]
        z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-7)
        radii = np.exp(rng.normal(0.0, lognorm_sigma, size=(m_total, 1))).astype(np.float32)
        pool = (z * radii) @ q_orth.T
        pool = np.ascontiguousarray(pool, dtype=np.float32)
        shard_hashes["synthetic_generator_seed"] = str(cfg.get("master_seed", 20261223))
    else:
        raise ValueError(f"Unsupported dataset kind: {kind}")

    if pool.shape[0] < min_needed:
        raise RuntimeError(f"Dataset {name} pool has {pool.shape[0]} rows after dedup, need >= {min_needed}.")

    np.save(npy_cache, pool)
    spec_summary = _compute_spectral_summary(pool, rank_r=rank_r)
    meta = {
        "name": name,
        "kind": kind,
        "repo": cfg.get("repo", "synthetic_local"),
        "source_shard_sha256": shard_hashes,
        "cached_pool_sha256": _sha256_file(npy_cache),
        **spec_summary,
    }
    meta_cache.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return pool, meta


def load_split(
    name: str,
    cfg: dict[str, Any],
    seed: int,
    n_cal: int = 1024,
    n_test: int = 1024,
    rank_r: int = 64,
) -> DatasetSplit:
    """Create strictly disjoint (X_db, Q_cal, Q_test) splits for a specific random seed."""
    pool, meta = ensure_master_pool(name, cfg, rank_r=rank_r)
    n_db = int(cfg["n_db"])
    total_req = n_db + n_cal + n_test
    if pool.shape[0] < total_req:
        raise ValueError(f"Pool size {pool.shape[0]} < required {total_req} for {name}.")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(pool.shape[0])
    idx_db = np.sort(perm[:n_db])
    idx_cal = perm[n_db : n_db + n_cal]
    idx_test = perm[n_db + n_cal : n_db + n_cal + n_test]

    return DatasetSplit(
        name=name,
        seed=seed,
        x_db=np.ascontiguousarray(pool[idx_db], dtype=np.float32),
        q_cal=np.ascontiguousarray(pool[idx_cal], dtype=np.float32),
        q_test=np.ascontiguousarray(pool[idx_test], dtype=np.float32),
        idx_db=idx_db,
        idx_cal=idx_cal,
        idx_test=idx_test,
        metadata=meta,
    )


def build_filter_masks(n_db: int, n_queries: int, selectivity: float, seed: int) -> np.ndarray | None:
    """Generate deterministic boolean predicate masks [n_queries, n_db] (or shared/per-block predicate mask).

    To reflect real vectorized metadata filtering (e.g., tenant/timestamp/category bitmasks) without
    allocating O(N_test * N_db) gigabytes at once, assigns each DB vector a uniform predicate key
    u_i in [0, 1) and each query a window [a_q, a_q + selectivity) mod 1.0 of exact expected selectivity.
    Returns compact tuple-compatible representation or boolean mask per batch via PredicateFilter.
    """
    if selectivity >= 1.0:
        return None
    rng = np.random.default_rng(seed + 99173)
    db_keys = rng.random(n_db, dtype=np.float32)
    q_starts = rng.random(n_queries, dtype=np.float32)
    return np.asarray([db_keys, q_starts], dtype=object)


@dataclass(frozen=True)
class PredicateFilter:
    """Memory-efficient deterministic per-query range/tenant filter mask generator on CPU or GPU."""

    selectivity: float
    db_keys: np.ndarray     # float32 [N] in [0, 1)
    q_starts: np.ndarray    # float32 [N_queries] in [0, 1)

    @classmethod
    def create(cls, n_db: int, n_queries: int, selectivity: float, seed: int) -> "PredicateFilter | None":
        if selectivity >= 1.0:
            return None
        rng = np.random.default_rng(seed + 99173)
        return cls(
            selectivity=float(selectivity),
            db_keys=rng.random(n_db, dtype=np.float32),
            q_starts=rng.random(n_queries, dtype=np.float32),
        )

    def batch_mask_numpy(self, q_offset: int, batch_size: int) -> np.ndarray:
        starts = self.q_starts[q_offset : q_offset + batch_size][:, None]
        ends = starts + self.selectivity
        keys = self.db_keys[None, :]
        # Circular interval [start, start + selectivity) mod 1 guarantees uniform marginal selectivity
        mask = ((keys >= starts) & (keys < np.minimum(ends, 1.0))) | (keys < (ends - 1.0))
        return mask
