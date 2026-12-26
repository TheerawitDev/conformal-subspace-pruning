"""CPU-only tests for scripts/check_paper_numbers.py."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import check_paper_numbers as check  # noqa: E402


def test_paper_matches_results(capsys: pytest.CaptureFixture[str]) -> None:
    assert check.main() == 0
    assert "[PASS]" in capsys.readouterr().out


def test_changed_number_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    text = check.PAPER.read_text(encoding="utf-8")
    assert "0.868, 0.795 and 0.783" in text
    changed = tmp_path / "paper.tex"
    changed.write_text(text.replace("0.868, 0.795 and 0.783", "0.868, 0.795 and 0.793"), encoding="utf-8")
    monkeypatch.setattr(check, "PAPER", changed)
    assert check.main() == 1
    assert "Global-L D10" in capsys.readouterr().out
