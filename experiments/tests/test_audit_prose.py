"""Unit tests verifying /scripts/audit_prose.py catches AI-slop and passes PhD prose."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_prose  # noqa: E402


def test_rejects_ai_slop_contrast(tmp_path: Path) -> None:
    slop = (
        "# Sample Section\n\n"
        "Moreover, while existing baseline approaches exhibit reasonable performance on standard "
        "benchmarks, they struggle to maintain stability under distribution shift. "
        "Not only does our proposed regularizer mitigate gradient variance across diverse regimes, "
        "but it also seamlessly reduces computational overhead, underscoring its crucial role in "
        "scalable optimization.\n"
    )
    p = tmp_path / "slop.md"
    p.write_text(slop, encoding="utf-8")
    violations, _ = audit_prose.audit_file(p)
    rules = " | ".join(v.rule for v in violations)
    assert "moreover" in rules.lower()
    assert "Not only" in rules
    assert "seamless" in rules.lower()
    assert "underscore" in rules.lower()
    assert "crucial" in rules.lower()


def test_accepts_calibrated_phd_prose(tmp_path: Path) -> None:
    phd = (
        "# Sample Section\n\n"
        "Standard baselines hold up on i.i.d. splits (`0.841 ± 0.006` F1) but collapse once "
        "covariate shift exceeds `KL > 0.35`, dropping to `0.612` (`results/raw/exp03_shift.csv`). "
        "Clamping the Jacobian spectral norm via Eq. (6) arrests that drop (`0.794 ± 0.008` F1) "
        "while cutting backward-pass memory by `18.4%`. "
        "Stability out of support costs `0.4%` F1 in-distribution. "
        "When residual variance exceeds `0.48` across all `d = 1024` channels during out-of-domain "
        "evaluation on held-out shards, the two-stage filter reverts cleanly to full half-precision "
        "matrix multiplication without violating the target `1 - alpha` recall bound.\n"
    )
    p = tmp_path / "phd.md"
    p.write_text(phd, encoding="utf-8")
    violations, summary = audit_prose.audit_file(p)
    assert violations == [], f"Unexpected violations: {violations}"
    assert summary["paragraph_stats"][0]["sd"] >= 7.0


def test_blocks_unresolved_verify_tokens(tmp_path: Path) -> None:
    draft = (
        "# Draft\n\n"
        "Prior quantization methods bound inner-product distortion [VERIFY_CITATION: RaBitQ 2024].\n"
    )
    p = tmp_path / "draft.md"
    p.write_text(draft, encoding="utf-8")
    violations, _ = audit_prose.audit_file(p)
    assert any("blocking" in v.rule.lower() for v in violations)
