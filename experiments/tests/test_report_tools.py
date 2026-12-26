"""CPU-only unit tests for scripts/build_figures.py and scripts/check_report_numbers.py.

Verifies:
  1. build_figures.py --check CLI flag succeeds on results/ and exits non-zero when a
     required raw JSON file is absent.
  2. generate_all_figures produces all 4 PDF and 4 PNG files with valid magic headers
     and byte-for-byte deterministic hashes across repeated executions.
  3. check_report_numbers.py passes across all entries on manuscript/report.md and results/.
  4. check_report_numbers.py exits non-zero when a quoted sentence is missing from the report
     or when a number in the report / entry disagrees with the recomputed value from results/.

Does not import torch or access the GPU.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_figures import generate_all_figures, main as build_figures_main  # noqa: E402
from scripts.check_report_numbers import (  # noqa: E402
    DEFAULT_REPORT_PATH,
    DEFAULT_RESULTS_DIR,
    NumberCheckEntry,
    build_check_entries,
    load_report_text,
    main as check_numbers_main,
    verify_report_numbers,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_build_figures_check_cli_and_missing_input(tmp_path: Path) -> None:
    assert build_figures_main(["--results-dir", str(DEFAULT_RESULTS_DIR), "--check"]) == 0

    empty_results = tmp_path / "empty_results"
    (empty_results / "raw").mkdir(parents=True)
    assert build_figures_main(["--results-dir", str(empty_results), "--check"]) == 1


def test_generate_all_figures_determinism_and_file_headers(tmp_path: Path) -> None:
    out1 = tmp_path / "figs_run1"
    out2 = tmp_path / "figs_run2"

    written1 = generate_all_figures(results_dir=DEFAULT_RESULTS_DIR, out_dir=out1)
    written2 = generate_all_figures(results_dir=DEFAULT_RESULTS_DIR, out_dir=out2)

    expected_names = {
        "fig1_recall_by_eta_decile.pdf",
        "fig1_recall_by_eta_decile.png",
        "fig2_relative_candidate_diff.pdf",
        "fig2_relative_candidate_diff.png",
        "fig3_candidates_vs_complete_set.pdf",
        "fig3_candidates_vs_complete_set.png",
        "fig4_locked_clock_baseline_latency.pdf",
        "fig4_locked_clock_baseline_latency.png",
    }
    assert {p.name for p in written1} == expected_names
    assert {p.name for p in written2} == expected_names

    for p1, p2 in zip(sorted(written1, key=lambda p: p.name), sorted(written2, key=lambda p: p.name)):
        b1 = p1.read_bytes()
        assert len(b1) > 1024
        if p1.suffix == ".pdf":
            assert b1.startswith(b"%PDF-")
        elif p1.suffix == ".png":
            assert b1.startswith(b"\x89PNG\r\n\x1a\n")
        assert _sha256_file(p1) == _sha256_file(p2)


def test_check_report_numbers_passes_on_real_report() -> None:
    ok, failures, count = verify_report_numbers(
        report_path=DEFAULT_REPORT_PATH,
        results_dir=DEFAULT_RESULTS_DIR,
    )
    assert ok, f"Unexpected number check failures: {failures}"
    assert failures == []
    assert count >= 190
    assert check_numbers_main(["--report", str(DEFAULT_REPORT_PATH), "--results-dir", str(DEFAULT_RESULTS_DIR)]) == 0


def test_check_report_numbers_detects_missing_quoted_sentence(tmp_path: Path) -> None:
    entries = build_check_entries()
    target_quote = entries[0].quoted_sentence
    original_text = load_report_text(DEFAULT_REPORT_PATH)
    assert target_quote in original_text

    damaged_report = tmp_path / "report_missing_quote.md"
    damaged_report.write_text(original_text.replace(target_quote, "Sentence removed for unit test."), encoding="utf-8")

    ok, failures, _ = verify_report_numbers(report_path=damaged_report, results_dir=DEFAULT_RESULTS_DIR)
    assert not ok
    assert any("Quoted sentence missing from report" in msg for msg in failures)
    assert check_numbers_main(["--report", str(damaged_report), "--results-dir", str(DEFAULT_RESULTS_DIR)]) == 1


def test_check_report_numbers_detects_mutated_number_and_calculation_mismatch(tmp_path: Path) -> None:
    # 1. Mutate a number directly inside the report text -> quoted sentence no longer matches report
    original_text = load_report_text(DEFAULT_REPORT_PATH)
    mutated_report = tmp_path / "report_mutated_num.md"
    assert "`42.5%`" in original_text
    mutated_text = original_text.replace("`42.5%`", "`49.5%`", 1)
    mutated_report.write_text(mutated_text, encoding="utf-8")
    assert check_numbers_main(["--report", str(mutated_report), "--results-dir", str(DEFAULT_RESULTS_DIR)]) == 1

    # 2. Even if quoted_sentence matches the mutated report text, recomputation from results/ must reject 49.5%
    bad_quote = (
        "Across 18 real-embedding settings on DBpedia, arXiv, and CLIP over five seeds, "
        "scaling by $\\eta_q \\rho_i$ lowers mean candidates in 11 of 18 settings (`13.1%` to `49.5%`) "
        "relative to a calibrated constant margin and raises recall on the largest-residual decile in all 18."
    )
    assert bad_quote in mutated_text
    real_max_entry = next(e for e in build_check_entries() if e.text_token == "42.5%")
    forged_entry = NumberCheckEntry(
        quoted_sentence=bad_quote,
        source_file=real_max_entry.source_file,
        calculation=real_max_entry.calculation,
        expected_value=49.5,
        text_token="49.5%",
        compute_fn=real_max_entry.compute_fn,
        formatter=real_max_entry.formatter,
        abs_tol=0.05,
    )
    ok, failures, _ = verify_report_numbers(
        report_path=mutated_report,
        results_dir=DEFAULT_RESULTS_DIR,
        entries=[forged_entry],
    )
    assert not ok
    assert any("mismatch" in msg.lower() for msg in failures)
