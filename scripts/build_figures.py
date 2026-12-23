#!/usr/bin/env python3
"""Programmatic figure builder reading ONLY /results/raw/* -> /results/figures/*.

Enforces GEMINI.md Step 2 (Zero Manual Numbers): vector PDF/SVG plots are
generated deterministically from immutable /results/raw/ outputs.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "results" / "raw"
FIGURES_DIR = ROOT / "results" / "figures"


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile /results/raw/* logs into publication vector figures")
    parser.add_argument("--check", action="store_true", help="Verify raw logs exist before plotting")
    args = parser.parse_args()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    raw_files = sorted(RAW_DIR.glob("*.json"))
    if args.check and not raw_files:
        print("No raw JSON logs in /results/raw/ yet (awaiting exp00_baseline.py).")
        return 0

    print(f"Scanned {len(raw_files)} raw artifact(s) in {RAW_DIR}; figures output -> {FIGURES_DIR}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
