#!/usr/bin/env python3
"""Strict, fail-closed merger for per-dataset locked exp00 timing runs -> exp00_baseline_locked.

Fails with ValueError if:
  - output_stem is 'exp00_baseline' (protects the reviewed recall source).
  - config_sha256, runner_sha256, src_bundle_sha256, src_file_sha256, or
    recall_reuse.source_sha256 differ across any per-dataset shard (or against
    the config / recall-source files on disk).
  - any expected (dataset, seed, device, selectivity, batch_size, method) record
    is missing or duplicated relative to config and/or the reviewed recall source.
  - any timing attempt is duplicated or inconsistent with attempt_count.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.exp00_baseline import aggregate_records  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record_key(r: dict[str, Any]) -> tuple[str, int, str, float, int, str]:
    return (
        str(r["dataset"]),
        int(r["seed"]),
        str(r["device"]),
        round(float(r["selectivity"]), 4),
        int(r["batch_size"]),
        str(r["method"]),
    )


def _expected_keys_from_config(cfg: dict[str, Any]) -> set[tuple[str, int, str, float, int, str]]:
    gpu_methods = ["Exact-FP32", "Exact-FP16", "INT8-TC-Refine@0.99", "CS-Exact"]
    cpu_methods = ["Exact-FP32", "CS-Exact"]
    for t in cfg["target_recalls"]:
        ts = f"{float(t):.2f}"
        gpu_methods.extend([f"PCA-TopL@{ts}", f"RP-TopL@{ts}"])
        cpu_methods.extend([f"PCA-TopL@{ts}", f"RP-TopL@{ts}"])

    seeds = [int(s) for s in cfg["seeds"]]
    cpu_seeds = [int(s) for s in cfg.get("cpu_seeds", seeds[:3])]
    gpu_bsz = [int(b) for b in cfg["batch_sizes"]]
    cpu_bsz = [int(b) for b in cfg.get("cpu_batch_sizes", [1, 32])]
    sels = [round(float(s), 4) for s in cfg["filter_selectivities"]]

    expected: set[tuple[str, int, str, float, int, str]] = set()
    for ds_name in cfg["datasets"]:
        for seed in seeds:
            for bsz in gpu_bsz:
                for m in gpu_methods:
                    expected.add((str(ds_name), seed, "cuda", 1.0, bsz, m))
            for sel in sels:
                if sel >= 1.0:
                    continue
                for m in gpu_methods:
                    expected.add((str(ds_name), seed, "cuda", sel, 8, m))
        for seed in cpu_seeds:
            for bsz in cpu_bsz:
                for m in cpu_methods:
                    expected.add((str(ds_name), seed, "cpu", 1.0, bsz, m))
    return expected


def _write_flat_csv(rows: list[dict[str, Any]], out_path: Path, exclude_keys: set[str] | None = None) -> None:
    if not rows:
        return
    skip = exclude_keys or set()
    csv_rows = []
    for r in rows:
        flat = {}
        for k, v in r.items():
            if k in skip:
                continue
            flat[k] = json.dumps(v) if isinstance(v, (list, dict)) else v
        csv_rows.append(flat)
    fieldnames = list(csv_rows[0].keys())
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)


def merge_locked_shards(
    raw_dir: Path,
    cfg_path: Path,
    shard_prefix: str = "exp00_baseline_locked_",
    output_stem: str = "exp00_baseline_locked",
    reference_recall_json: Path | None = None,
) -> dict[str, Any]:
    """Validate provenance & completeness across per-dataset shards and write merged artifacts."""
    if output_stem == "exp00_baseline" or output_stem.startswith("exp00_baseline."):
        raise ValueError("Refusing to write to protected reviewed source stem 'exp00_baseline'.")

    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config file: {cfg_path}")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    disk_cfg_sha = _sha256(cfg_path)
    dataset_names = [str(k) for k in cfg["datasets"].keys()]
    if not dataset_names:
        raise ValueError("Config contains zero datasets.")

    expected_keys = _expected_keys_from_config(cfg)
    disk_recall_sha: str | None = None
    if reference_recall_json is not None:
        if not reference_recall_json.exists():
            raise FileNotFoundError(f"Missing reference recall JSON: {reference_recall_json}")
        disk_recall_sha = _sha256(reference_recall_json)
        ref_payload = json.loads(reference_recall_json.read_text(encoding="utf-8"))
        ref_keys = {_record_key(r) for r in ref_payload.get("raw_records", [])}
        if ref_keys != expected_keys:
            raise ValueError(
                f"Reference recall key set ({len(ref_keys)}) does not match config expected keys ({len(expected_keys)})."
            )

    ref_hashes: dict[str, Any] | None = None
    merged_records: list[dict[str, Any]] = []
    merged_attempts: list[dict[str, Any]] = []
    merged_forensics: list[dict[str, Any]] = []
    merged_dataset_meta: dict[str, Any] = {}
    per_dataset_elapsed: dict[str, float] = {}
    shard_manifest: dict[str, dict[str, Any]] = {}

    seen_record_keys: set[tuple[str, int, str, float, int, str]] = set()
    seen_attempt_keys: set[tuple[str, int, str, float, int, str, int]] = set()
    first_payload: dict[str, Any] | None = None

    for ds_name in dataset_names:
        shard_json = raw_dir / f"{shard_prefix}{ds_name}.json"
        if not shard_json.exists():
            raise FileNotFoundError(f"Missing dataset shard JSON: {shard_json}")

        payload = json.loads(shard_json.read_text(encoding="utf-8"))
        if first_payload is None:
            first_payload = payload

        cur_cfg_sha = payload.get("config_sha256")
        cur_runner_sha = payload.get("runner_sha256") or payload.get("script_sha256")
        cur_src_bundle = payload.get("src_bundle_sha256")
        cur_src_files = payload.get("src_file_sha256")
        recall_info = payload.get("recall_reuse") or {}
        cur_recall_sha = recall_info.get("source_sha256")
        cur_clock_policy = payload.get("gpu_clock_policy")

        if not cur_cfg_sha or not cur_runner_sha or not cur_src_bundle or not cur_src_files or not cur_recall_sha:
            raise ValueError(
                f"Shard {shard_json.name} is missing required provenance hashes "
                f"(config/runner/src_bundle/src_files/recall_source)."
            )
        if cur_cfg_sha != disk_cfg_sha:
            raise ValueError(
                f"Shard {shard_json.name} config_sha256 ({cur_cfg_sha}) != current config file ({disk_cfg_sha})."
            )
        if disk_recall_sha is not None and cur_recall_sha != disk_recall_sha:
            raise ValueError(
                f"Shard {shard_json.name} recall_source_sha256 ({cur_recall_sha}) != reference recall file ({disk_recall_sha})."
            )

        cur_sig = {
            "config_sha256": cur_cfg_sha,
            "runner_sha256": cur_runner_sha,
            "src_bundle_sha256": cur_src_bundle,
            "src_file_sha256": cur_src_files,
            "recall_source_sha256": cur_recall_sha,
            "gpu_clock_policy": cur_clock_policy,
        }
        if ref_hashes is None:
            ref_hashes = cur_sig
        else:
            for hk, hv in ref_hashes.items():
                if cur_sig[hk] != hv:
                    raise ValueError(
                        f"Provenance mismatch on {hk!r} in {shard_json.name}: {cur_sig[hk]!r} != {hv!r}"
                    )

        ds_records = payload.get("raw_records", [])
        if not ds_records:
            raise ValueError(f"Shard {shard_json.name} contains zero raw_records.")

        for r in ds_records:
            if str(r["dataset"]) != ds_name:
                raise ValueError(
                    f"Shard {shard_json.name} contains foreign dataset record {r['dataset']!r} != {ds_name!r}."
                )
            rk = _record_key(r)
            if rk in seen_record_keys:
                raise ValueError(f"Duplicate record key detected: {rk}")
            seen_record_keys.add(rk)
            merged_records.append(r)

        ds_attempts = payload.get("all_timing_attempts", [])
        for att in ds_attempts:
            ak = (*_record_key(att), int(att["attempt_index"]))
            if ak in seen_attempt_keys:
                raise ValueError(f"Duplicate timing attempt key detected: {ak}")
            seen_attempt_keys.add(ak)
            merged_attempts.append(att)

        # Verify every record in this shard has matching 1..attempt_count attempts and exactly 1 selected attempt
        for r in ds_records:
            rk = _record_key(r)
            att_count = int(r.get("attempt_count", 1))
            matching = [a for a in ds_attempts if _record_key(a) == rk]
            if len(matching) != att_count:
                raise ValueError(
                    f"Attempt count mismatch for {rk}: record says {att_count}, found {len(matching)} in all_timing_attempts."
                )
            if sum(1 for a in matching if a.get("is_selected_attempt")) != 1:
                raise ValueError(f"Expected exactly 1 selected attempt for {rk}.")

        for k_meta, v_meta in payload.get("dataset_metadata", {}).items():
            merged_dataset_meta[k_meta] = v_meta

        elapsed = float(payload.get("elapsed_seconds", 0.0))
        per_dataset_elapsed[ds_name] = elapsed
        shard_manifest[ds_name] = {
            "json_file": shard_json.name,
            "json_sha256": _sha256(shard_json),
            "records": len(ds_records),
            "attempts": len(ds_attempts),
            "elapsed_seconds": elapsed,
        }

        shard_forensics = raw_dir / f"{shard_prefix}{ds_name}_fp32_forensics.json"
        if shard_forensics.exists():
            f_data = json.loads(shard_forensics.read_text(encoding="utf-8"))
            merged_forensics.extend(f_data.get("events", []))

    missing = sorted(expected_keys - seen_record_keys)
    extra = sorted(seen_record_keys - expected_keys)
    if missing:
        raise ValueError(f"Merged dataset is missing {len(missing)} expected record(s); first 5: {missing[:5]}")
    if extra:
        raise ValueError(f"Merged dataset has {len(extra)} unexpected extra record(s); first 5: {extra[:5]}")

    assert first_payload is not None and ref_hashes is not None
    summaries = aggregate_records(merged_records)
    total_elapsed = round(sum(per_dataset_elapsed.values()), 2)

    json_out = raw_dir / f"{output_stem}.json"
    csv_out = raw_dir / f"{output_stem}.csv"
    attempts_csv_out = raw_dir / f"{output_stem}_attempts.csv"
    forensics_out = raw_dir / f"{output_stem}_fp32_forensics.json"

    merged_payload = {
        "experiment_id": output_stem,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": total_elapsed,
        "per_dataset_elapsed_seconds": per_dataset_elapsed,
        "merged_from_shards": shard_manifest,
        "config_path": first_payload.get("config_path"),
        "config_sha256": ref_hashes["config_sha256"],
        "runner_sha256": ref_hashes["runner_sha256"],
        "script_sha256": ref_hashes["runner_sha256"],
        "src_bundle_sha256": ref_hashes["src_bundle_sha256"],
        "src_file_sha256": ref_hashes["src_file_sha256"],
        "gpu_clock_policy": ref_hashes["gpu_clock_policy"],
        "recall_reuse": first_payload.get("recall_reuse"),
        "environment": first_payload.get("environment"),
        "config": cfg,
        "dataset_metadata": merged_dataset_meta,
        "forensic_ulp_discrepancy_count": len(merged_forensics),
        "total_primary_records": len(merged_records),
        "total_timing_attempts": len(merged_attempts),
        "aggregated_summary": summaries,
        "raw_records": merged_records,
        "all_timing_attempts": merged_attempts,
    }
    json_out.write_text(json.dumps(merged_payload, indent=2), encoding="utf-8")

    forensics_payload = {
        "experiment_id": output_stem,
        "timestamp_utc": merged_payload["timestamp_utc"],
        "ground_truth_precision": "IEEE-754 float64 (tie_tol = 0.0)",
        "recall_reused": True,
        "total_exact_method_discrepancy_events": len(merged_forensics),
        "events": merged_forensics,
    }
    forensics_out.write_text(json.dumps(forensics_payload, indent=2), encoding="utf-8")

    _write_flat_csv(merged_records, csv_out, exclude_keys={"timing_attempts"})
    _write_flat_csv(merged_attempts, attempts_csv_out)

    print(
        f"Merged {len(dataset_names)} shards -> {json_out} "
        f"({len(merged_records)} records, {len(merged_attempts)} attempts, {len(merged_forensics)} forensic events)."
    )
    return merged_payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge per-dataset locked exp00 shards with strict provenance checks")
    parser.add_argument("--raw-dir", type=str, default=str(ROOT / "results" / "raw"))
    parser.add_argument("--config", type=str, default=str(ROOT / "experiments" / "configs" / "exp00_baseline.yaml"))
    parser.add_argument("--shard-prefix", type=str, default="exp00_baseline_locked_")
    parser.add_argument("--output-stem", type=str, default="exp00_baseline_locked")
    parser.add_argument(
        "--reference-recall-json",
        type=str,
        default=str(ROOT / "results" / "raw" / "exp00_baseline.json"),
    )
    args = parser.parse_args()

    merge_locked_shards(
        raw_dir=Path(args.raw_dir),
        cfg_path=Path(args.config),
        shard_prefix=args.shard_prefix,
        output_stem=args.output_stem,
        reference_recall_json=Path(args.reference_recall_json) if args.reference_recall_json else None,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
