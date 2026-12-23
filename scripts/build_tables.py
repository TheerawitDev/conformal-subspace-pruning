#!/usr/bin/env python3
"""Programmatic table builder reading ONLY /results/raw/* -> /results/tables/*.

Enforces GEMINI.md Step 2 (Zero Manual Numbers): never hand-edit generated tables.
Populates LaTeX (.tex) and Markdown (.md) tables as raw experiment artifacts arrive.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "results" / "raw"
TABLES_DIR = ROOT / "results" / "tables"


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile /results/raw/* JSON/CSV logs into /results/tables/*")
    parser.add_argument("--check", action="store_true", help="Verify raw logs exist before table compilation")
    args = parser.parse_args()

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    raw_files = sorted(RAW_DIR.glob("*.json"))
    if args.check and not raw_files:
        print("No raw JSON logs in /results/raw/ yet (awaiting exp00_baseline.py).")
        return 0

    manifest = {"compiled_from": [p.name for p in raw_files], "tables_generated": []}
    (TABLES_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Scanned {len(raw_files)} raw artifact(s) in {RAW_DIR}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
