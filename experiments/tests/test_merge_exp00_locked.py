"""Unit tests verifying strict hash, completeness, duplicate, and source-protection checks in merge_exp00_locked.py."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from scripts.merge_exp00_locked import _expected_keys_from_config, merge_locked_shards


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_mini_fixture(tmp_path: Path) -> tuple[Path, Path, Path, dict]:
    cfg = {
        "seeds": [42, 43],
        "cpu_seeds": [42],
        "batch_sizes": [1, 8],
        "cpu_batch_sizes": [1],
        "filter_selectivities": [1.0, 0.1],
        "target_recalls": [0.95, 0.99],
        "datasets": {
            "ds_alpha": {"dim": 32, "n_db": 100},
            "ds_beta": {"dim": 32, "n_db": 100},
        },
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_bytes = yaml.safe_dump(cfg).encode("utf-8")
    cfg_path.write_bytes(cfg_bytes)
    cfg_sha = _sha256_bytes(cfg_bytes)

    expected_keys = sorted(_expected_keys_from_config(cfg))

    def _make_record(ds: str, seed: int, dev: str, sel: float, bsz: int, meth: str) -> dict:
        return {
            "dataset": ds,
            "seed": seed,
            "device": dev,
            "selectivity": sel,
            "batch_size": bsz,
            "method": meth,
            "n_queries_eval_recall": 64,
            "n_queries_timed": 32,
            "pass_repeats": 1,
            "queries_per_pass": 32,
            "calibration_met_target": True,
            "timing_unstable": False,
            "retries_used": 0,
            "attempt_count": 1,
            "enqueue_us_median": 10.0,
            "enqueue_fraction_of_total": 0.5,
            "latency_us_median": 20.0,
            "latency_us_iqr": 1.0,
            "latency_us_mean": 20.0,
            "qps_median": 50000.0,
            "stage1_scan_us_per_q": 10.0,
            "candidate_select_us_per_q": 5.0,
            "gather_us_per_q": 2.0,
            "rerank_us_per_q": 3.0,
            "mean_recall": 0.99,
            "complete_set_rate": 0.95,
            "p10_recall": 0.90,
            "hard_decile_mean_recall": 0.90,
            "mean_candidates": 16.0,
            "candidate_ratio": 0.16,
            "effective_mb_per_query": 0.05,
            "index_fit_ms": 1.0,
            "cal_tune_ms": 1.0,
        }

    ref_records = [_make_record(*k) for k in expected_keys]
    ref_json = tmp_path / "exp00_baseline.json"
    ref_bytes = json.dumps({"raw_records": ref_records}, indent=2).encode("utf-8")
    ref_json.write_bytes(ref_bytes)
    ref_sha = _sha256_bytes(ref_bytes)

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    base_shard_meta = {
        "config_path": "cfg.yaml",
        "config_sha256": cfg_sha,
        "runner_sha256": "r_sha_123",
        "script_sha256": "r_sha_123",
        "src_bundle_sha256": "bundle_sha_456",
        "src_file_sha256": {
            "experiments/src/baselines.py": "b_sha",
            "experiments/src/telemetry.py": "t_sha",
        },
        "gpu_clock_policy": {"sm_clock_lock_target_mhz": 1980, "mem_clock_lock_target_mhz": 8001},
        "recall_reuse": {"enabled": True, "source_path": "results/raw/exp00_baseline.json", "source_sha256": ref_sha},
        "environment": {"gpu_name": "RTX 4070"},
        "elapsed_seconds": 12.5,
    }

    for ds_name in ("ds_alpha", "ds_beta"):
        ds_recs = [copy.deepcopy(r) for r in ref_records if r["dataset"] == ds_name]
        ds_atts = [
            {
                "dataset": r["dataset"],
                "seed": r["seed"],
                "device": r["device"],
                "selectivity": r["selectivity"],
                "batch_size": r["batch_size"],
                "method": r["method"],
                "attempt_index": 1,
                "is_selected_attempt": True,
                "attempt_label": "selected_clean_initial",
                "latency_us_median": 20.0,
            }
            for r in ds_recs
        ]
        shard_payload = {
            **copy.deepcopy(base_shard_meta),
            "experiment_id": f"exp00_baseline_locked_{ds_name}",
            "dataset_metadata": {ds_name: {"dim": 32, "pool_rows": 100}},
            "raw_records": ds_recs,
            "all_timing_attempts": ds_atts,
        }
        (raw_dir / f"exp00_baseline_locked_{ds_name}.json").write_text(
            json.dumps(shard_payload, indent=2), encoding="utf-8"
        )
        (raw_dir / f"exp00_baseline_locked_{ds_name}_fp32_forensics.json").write_text(
            json.dumps({"events": [{"dataset": ds_name, "seed": 42}]}), encoding="utf-8"
        )

    return raw_dir, cfg_path, ref_json, cfg


def test_merge_locked_shards_succeeds_on_valid_inputs(tmp_path: Path) -> None:
    raw_dir, cfg_path, ref_json, cfg = _make_mini_fixture(tmp_path)
    expected_n = len(_expected_keys_from_config(cfg))

    merged = merge_locked_shards(
        raw_dir=raw_dir,
        cfg_path=cfg_path,
        output_stem="exp00_baseline_locked",
        reference_recall_json=ref_json,
    )
    assert merged["total_primary_records"] == expected_n
    assert merged["total_timing_attempts"] == expected_n
    assert merged["forensic_ulp_discrepancy_count"] == 2
    assert (raw_dir / "exp00_baseline_locked.json").exists()
    assert (raw_dir / "exp00_baseline_locked.csv").exists()
    assert (raw_dir / "exp00_baseline_locked_attempts.csv").exists()
    assert (raw_dir / "exp00_baseline_locked_fp32_forensics.json").exists()


def test_merge_protects_reviewed_exp00_baseline_stem(tmp_path: Path) -> None:
    raw_dir, cfg_path, ref_json, _ = _make_mini_fixture(tmp_path)
    with pytest.raises(ValueError, match="protected reviewed source"):
        merge_locked_shards(raw_dir=raw_dir, cfg_path=cfg_path, output_stem="exp00_baseline", reference_recall_json=ref_json)


@pytest.mark.parametrize(
    "tamper_field,tamper_value,err_match",
    [
        ("config_sha256", "wrong_cfg_sha", "config_sha256"),
        ("runner_sha256", "wrong_runner_sha", "runner_sha256"),
        ("src_bundle_sha256", "wrong_bundle_sha", "src_bundle_sha256"),
        ("src_file_sha256", {"experiments/src/baselines.py": "tampered"}, "src_file_sha256"),
        ("recall_source", "wrong_recall_sha", "recall_source_sha256"),
    ],
)
def test_merge_fails_on_any_provenance_hash_mismatch(
    tmp_path: Path, tamper_field: str, tamper_value: object, err_match: str
) -> None:
    raw_dir, cfg_path, ref_json, _ = _make_mini_fixture(tmp_path)
    beta_path = raw_dir / "exp00_baseline_locked_ds_beta.json"
    beta = json.loads(beta_path.read_text(encoding="utf-8"))
    if tamper_field == "recall_source":
        beta["recall_reuse"]["source_sha256"] = tamper_value
    else:
        beta[tamper_field] = tamper_value
    beta_path.write_text(json.dumps(beta), encoding="utf-8")

    with pytest.raises(ValueError, match=err_match):
        merge_locked_shards(
            raw_dir=raw_dir,
            cfg_path=cfg_path,
            output_stem="exp00_baseline_locked",
            reference_recall_json=ref_json,
        )


def test_merge_fails_on_missing_record(tmp_path: Path) -> None:
    raw_dir, cfg_path, ref_json, _ = _make_mini_fixture(tmp_path)
    beta_path = raw_dir / "exp00_baseline_locked_ds_beta.json"
    beta = json.loads(beta_path.read_text(encoding="utf-8"))
    removed = beta["raw_records"].pop()
    beta["all_timing_attempts"] = [
        a
        for a in beta["all_timing_attempts"]
        if not (
            a["seed"] == removed["seed"]
            and a["device"] == removed["device"]
            and a["selectivity"] == removed["selectivity"]
            and a["batch_size"] == removed["batch_size"]
            and a["method"] == removed["method"]
        )
    ]
    beta_path.write_text(json.dumps(beta), encoding="utf-8")

    with pytest.raises(ValueError, match="missing 1 expected record"):
        merge_locked_shards(
            raw_dir=raw_dir,
            cfg_path=cfg_path,
            output_stem="exp00_baseline_locked",
            reference_recall_json=ref_json,
        )


def test_merge_fails_on_duplicate_record(tmp_path: Path) -> None:
    raw_dir, cfg_path, ref_json, _ = _make_mini_fixture(tmp_path)
    beta_path = raw_dir / "exp00_baseline_locked_ds_beta.json"
    beta = json.loads(beta_path.read_text(encoding="utf-8"))
    beta["raw_records"].append(copy.deepcopy(beta["raw_records"][0]))
    beta_path.write_text(json.dumps(beta), encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate record key"):
        merge_locked_shards(
            raw_dir=raw_dir,
            cfg_path=cfg_path,
            output_stem="exp00_baseline_locked",
            reference_recall_json=ref_json,
        )
