#!/usr/bin/env python3
"""Automated 'Reviewer #2' prose auditor enforcing GEMINI.md Sections 3 & 5.2.

Checks Markdown (.md) and LaTeX (.tex) manuscript files for:
  1. Hard-banned AI-slop vocabulary & morphological variants (Section 3.1)
  2. Structural & punctuation tics: 'Not only...but also', 'While/Although'
     rate, 'From X to Y' openers, rhetorical questions, participial hype tails,
     em-dash rate, boldface in body prose, and unpermitted bullet lists (3.2)
  3. Sentence burstiness (SD >= 7.0 words for paragraphs >= 4 sentences) and
     monotone 3-sentence runs within +/- 3 words (Section 3.3)
  4. Unquantified vague comparatives, unanchored 'significant', and unresolved
     [VERIFY_*] / [PENDING_RUN:*] blocking flags (Sections 3.4 & 4.4)

Exit code 0 if clean; exit code 1 if any violation is detected.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
import statistics
import sys
from typing import Sequence


@dataclass
class Violation:
    file: str
    line: int
    category: str
    rule: str
    excerpt: str


# Section 3.1: Hard-banned vocabulary patterns (case-insensitive)
BANNED_PATTERNS: list[tuple[str, str]] = [
    # Banned verbs (with inflections)
    (r"\bdelv(?:e|es|ed|ing)\b", "Banned verb: delve*"),
    (r"\bunderscor(?:e|es|ed|ing)\b", "Banned verb: underscore*"),
    (r"\bshowcas(?:e|es|ed|ing)\b", "Banned verb: showcase*"),
    (r"\bharness(?:es|ed|ing)?\b", "Banned verb: harness*"),
    (r"\bleverag(?:e|es|ed|ing)\b", "Banned verb: leverage*"),
    (r"\butiliz(?:e|es|ed|ing|ation)\b", "Banned verb: utilize* (use 'use')"),
    (r"\bspearhead(?:s|ed|ing)?\b", "Banned verb: spearhead*"),
    (r"\bfoster(?:s|ed|ing)?\b", "Banned verb: foster*"),
    (r"\bbolster(?:s|ed|ing)?\b", "Banned verb: bolster*"),
    (r"\billuminat(?:e|es|ed|ing)\b", "Banned verb: illuminate*"),
    (r"\belucidat(?:e|es|ed|ing)\b", "Banned verb: elucidate*"),
    (r"\brevolutioniz(?:e|es|ed|ing)\b", "Banned verb: revolutionize*"),
    (r"\bsupercharg(?:e|es|ed|ing)\b", "Banned verb: supercharge*"),
    (r"\bunlock(?:s|ed|ing)?\b", "Banned verb: unlock*"),
    (r"\bunleash(?:es|ed|ing)?\b", "Banned verb: unleash*"),
    (r"\bdemystif(?:y|ies|ied|ying)\b", "Banned verb: demystify*"),
    (r"\bnavigat(?:e|es|ed|ing)\b", "Banned metaphorical verb: navigate*"),
    (r"\bbridg(?:e|es|ed|ing)\s+the\s+gap\b", "Banned cliché: bridge the gap"),
    (r"\bpav(?:e|es|ed|ing)\s+the\s+way\b", "Banned cliché: pave the way"),
    (r"\bshed(?:s|ding)?\s+light\s+on\b", "Banned cliché: shed light on"),
    # Banned adjectives & adverbs
    (r"\bcrucial(?:ly)?\b", "Banned adjective/adverb: crucial*"),
    (r"\bpivotal(?:ly)?\b", "Banned adjective/adverb: pivotal*"),
    (r"\bparamount\b", "Banned adjective: paramount"),
    (r"\bvital(?:ly)?\b", "Banned adjective/adverb: vital*"),
    (r"\bindispensable\b", "Banned adjective: indispensable"),
    (r"\bgroundbreaking\b", "Banned adjective: groundbreaking"),
    (r"\bgame-changing\b", "Banned adjective: game-changing"),
    (r"\bcutting-edge\b", "Banned adjective: cutting-edge"),
    (r"\bseamless(?:ly)?\b", "Banned adjective/adverb: seamless*"),
    (r"\bmultifaceted\b", "Banned adjective: multifaceted"),
    (r"\bintricate(?:ly)?\b", "Banned adjective/adverb: intricate*"),
    (r"\bnuanced\b", "Banned adjective: nuanced"),
    (r"\bholistic(?:ally)?\b", "Banned adjective/adverb: holistic*"),
    (r"\bsynergistic(?:ally)?\b", "Banned adjective/adverb: synergistic*"),
    (r"\bunprecedented\b", "Banned adjective: unprecedented"),
    (r"\bremarkabl(?:e|y)\b", "Banned adjective/adverb: remarkable*"),
    (r"\bimpressive(?:ly)?\b", "Banned adjective/adverb: impressive*"),
    (r"\bdramatic(?:ally)?\b", "Banned adjective/adverb: dramatic*"),
    (r"\bstriking(?:ly)?\b", "Banned adjective/adverb: striking*"),
    (r"\bmeticulous(?:ly)?\b", "Banned adjective/adverb: meticulous*"),
    # Banned nouns & metaphors
    (r"\btapestr(?:y|ies)\b", "Banned metaphor: tapestry"),
    (r"\brealms?\b", "Banned noun: realm"),
    (r"\blandscapes?\b", "Banned metaphor: landscape"),
    (r"\btestaments?\b", "Banned noun: testament"),
    (r"\bgame-changers?\b", "Banned noun: game-changer"),
    (r"\bparadigm\s+shifts?\b", "Banned cliché: paradigm shift"),
    (r"\bcornerstones?\b", "Banned metaphor: cornerstone"),
    (r"\blinchpins?\b", "Banned metaphor: linchpin"),
    (r"\bsynerg(?:y|ies)\b", "Banned noun: synergy"),
    (r"\bmyriad\b", "Banned noun/adjective: myriad"),
    (r"\bplethora\b", "Banned noun: plethora"),
    (r"\bbeacons?\b", "Banned metaphor: beacon"),
    (r"\bdouble-edged\s+swords?\b", "Banned cliché: double-edged sword"),
    (r"\bsilver\s+bullets?\b", "Banned cliché: silver bullet"),
    (r"\buncharted\s+territor(?:y|ies)\b", "Banned cliché: uncharted territory"),
    (r"\btreasure\s+troves?\b", "Banned cliché: treasure trove"),
    # Banned transitions & discourse fillers
    (r"\bfurthermore\b", "Banned transition: furthermore"),
    (r"\bmoreover\b", "Banned transition: moreover"),
    (r"\bit\s+is\s+important\s+to\s+note\s+that\b", "Banned filler: it is important to note that"),
    (r"\bit\s+is\s+worth\s+noting\s+that\b", "Banned filler: it is worth noting that"),
    (r"\bit\s+bears\s+mentioning\b", "Banned filler: it bears mentioning"),
    (r"\bneedless\s+to\s+say\b", "Banned filler: needless to say"),
    (r"\bin\s+conclusion\b", "Banned transition: in conclusion"),
    (r"\bto\s+summarize\b", "Banned transition: to summarize"),
    (r"\bin\s+summary\b", "Banned transition: in summary"),
    (r"\ball\s+in\s+all\b", "Banned filler: all in all"),
    (r"\bat\s+its\s+core\b", "Banned filler: at its core"),
    (r"\bin\s+the\s+realm\s+of\b", "Banned filler: in the realm of"),
    (r"\bagainst\s+this\s+backdrop\b", "Banned filler: against this backdrop"),
    (r"\bin\s+today['’]s\s+rapidly\s+evolving\b", "Banned filler: in today's rapidly evolving"),
    (r"\bas\s+previously\s+mentioned\b", "Banned filler: as previously mentioned"),
]

VAGUE_COMPARATIVES: list[tuple[str, str]] = [
    (r"\bmuch\s+(?:faster|slower|higher|lower|better|worse|larger|smaller)\b", "Vague comparative: 'much <comp>'"),
    (r"\bsubstantially\s+(?:faster|slower|higher|lower|better|larger|smaller)\b", "Vague comparative: 'substantially <comp>'"),
    (r"\bvastly\s+(?:superior|faster|better|higher)\b", "Vague comparative: 'vastly <comp>'"),
    (r"\bnegligible\s+(?:cost|overhead|latency|memory|impact|loss)\b", "Unquantified claim: 'negligible <noun>'"),
    (r"\bsubstantial\s+(?:gain|gains|improvement|improvements|speedup)\b", "Unquantified claim: 'substantial <noun>'"),
]

PARTICIPIAL_TAIL_RE = re.compile(
    r",\s*(?:thereby\s+|thus\s+)?(?:demonstrating|highlighting|illustrating|confirming|"
    r"validating|emphasizing|proving|establishing)\s+"
    r"(?:the|its|our|that\s+our)\s+[^.?!]{4,95}[.]",
    re.IGNORECASE,
)

NOT_ONLY_RE = re.compile(r"\bnot\s+only\b[^.?!]{1,160}?\bbut\b", re.IGNORECASE)
FROM_TO_OPENER_RE = re.compile(r"(?:^|[.?!]\s+)From\s+[^,.\n]{2,45}\s+to\s+[^,.\n]{2,45},")
CONCESSIVE_OPENER_RE = re.compile(r"(?:^|[.?!]\s+)(?:While|Although)\s+[^.?!]{4,120},")
ADDITIONALLY_OPENER_RE = re.compile(r"(?:^|[.?!]\s+)Additionally\s*,")
HOWEVER_OPENER_RE = re.compile(r"(?:^|[.?!]\s+)However\s*,")
BLOCKING_FLAG_RE = re.compile(r"\[(?:VERIFY_CITATION|VERIFY_BENCHMARK|VERIFY_METRIC|PENDING_RUN):[^\]]*\]")

ABBREV_TOKENS = ("e.g.", "i.e.", "et al.", "Eq.", "Eqs.", "Fig.", "Figs.", "Sec.", "Tab.", "vs.", "cf.", "Ref.")


def strip_non_prose(raw: str) -> tuple[str, list[int]]:
    """Replace fenced code blocks, display math, tables, and headings with blanks while preserving line numbers."""
    lines = raw.splitlines()
    cleaned: list[str] = []
    kept_line_nums: list[int] = []
    in_fence = False
    in_math_block = False
    in_alg_or_table = False

    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            cleaned.append("")
            continue
        if in_fence:
            cleaned.append("")
            continue
        if stripped.startswith("$$") or stripped in (r"\[", r"\]"):
            if stripped == "$$" or (stripped.startswith("$$") and not stripped.endswith("$$")) or stripped == r"\[":
                in_math_block = not in_math_block
            cleaned.append("")
            continue
        if re.match(r"\\begin\{(equation\*?|align\*?|gather\*?|algorithm\*?|table\*?|figure\*?|tabular)\}", stripped):
            in_alg_or_table = True
            cleaned.append("")
            continue
        if re.match(r"\\end\{(equation\*?|align\*?|gather\*?|algorithm\*?|table\*?|figure\*?|tabular)\}", stripped):
            in_alg_or_table = False
            cleaned.append("")
            continue
        if in_math_block or in_alg_or_table:
            cleaned.append("")
            continue
        # Headings, horizontal rules, markdown tables, HTML comments
        if (
            stripped.startswith("#")
            or stripped.startswith("|")
            or stripped.startswith("<!--")
            or re.match(r"^-{3,}$", stripped)
            or re.match(r"^\\(?:section|subsection|subsubsection|caption|label|centering|toprule|midrule|bottomrule)\b", stripped)
        ):
            cleaned.append("")
            continue
        cleaned.append(line)
        if stripped:
            kept_line_nums.append(idx)
    return "\n".join(cleaned), kept_line_nums


def split_sentences(paragraph: str) -> list[str]:
    """Split a prose paragraph into sentences while protecting inline math, code, and academic abbreviations."""
    protected = paragraph
    # Collapse inline code and inline math into single word-equivalent tokens for accurate sentence boundary detection
    protected = re.sub(r"`[^`]+`", "CODETOK", protected)
    protected = re.sub(r"\$[^$]+\$", "MATHTOK", protected)
    for abbr in ABBREV_TOKENS:
        protected = protected.replace(abbr, abbr.replace(".", "<DOT>"))
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)
    parts = re.split(r"(?<=[.?!])\s+(?=[A-Z0-9(\[`\"'])", protected.strip())
    sentences = [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]
    return sentences


def count_words(text: str) -> int:
    tokens = re.findall(r"[A-Za-z0-9_]+(?:[-'][A-Za-z0-9_]+)*", text)
    return len(tokens)


def line_of_offset(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def audit_file(path: Path, allow_intro_bullets: bool = False) -> tuple[list[Violation], dict]:
    raw = path.read_text(encoding="utf-8")
    violations: list[Violation] = []
    fname = str(path)

    # 1. Blocking flags scan across entire file
    for m in BLOCKING_FLAG_RE.finditer(raw):
        violations.append(
            Violation(
                file=fname,
                line=line_of_offset(raw, m.start()),
                category="Check B (Traceability)",
                rule="Unresolved blocking verification/run token",
                excerpt=m.group(0),
            )
        )

    prose, _ = strip_non_prose(raw)
    total_words = max(1, count_words(prose))

    # 2. Blacklisted vocabulary & vague comparatives on prose
    for pattern, desc in BANNED_PATTERNS + VAGUE_COMPARATIVES:
        for m in re.finditer(pattern, prose, flags=re.IGNORECASE):
            ln = line_of_offset(prose, m.start())
            snippet = prose.splitlines()[ln - 1].strip()
            violations.append(Violation(fname, ln, "Check A (Blacklist)", desc, snippet[:140]))

    # Context-sensitive checks: 'robust*' and 'state-of-the-art' and 'significant*'
    for idx, line in enumerate(prose.splitlines(), start=1):
        if not line.strip():
            continue
        if re.search(r"\brobust(?:ness|ly)?\b", line, re.IGNORECASE):
            if not re.search(r"(?:Huber|Lipschitz|SNR|dB|perturbation|bound|estimator|±|\\pm|\d+(?:\.\d+)?%)", line, re.IGNORECASE):
                violations.append(
                    Violation(
                        fname,
                        idx,
                        "Check A (Contextual Ban)",
                        "Unanchored 'robust*' (allowed only for named estimators or quantified perturbation bounds)",
                        line.strip()[:140],
                    )
                )
        if re.search(r"\bstate-of-the-art\b", line, re.IGNORECASE):
            if not re.search(r"(?:\[[0-9,\s–-]+\]|\\cite\{|\([A-Z][A-Za-z]+\s+et\s+al\.)", line):
                violations.append(
                    Violation(
                        fname,
                        idx,
                        "Check A (Contextual Ban)",
                        "Unanchored 'state-of-the-art' (allowed only when citing a prior benchmark leader)",
                        line.strip()[:140],
                    )
                )
        if re.search(r"\bsignificant(?:ly)?\b", line, re.IGNORECASE):
            if not re.search(
                r"(?:p\s*[<=>]|p-value|Wilcoxon|t-test|Mann-Whitney|ANOVA|bootstrap|Holm|Bonferroni|α|\\alpha|CI\b|statistically)",
                line,
                re.IGNORECASE,
            ):
                violations.append(
                    Violation(
                        fname,
                        idx,
                        "Check B (Evidence-First)",
                        "'significant*' used without statistical test or p-value",
                        line.strip()[:140],
                    )
                )

    # 3. Structural & punctuation tics
    for m in NOT_ONLY_RE.finditer(prose):
        ln = line_of_offset(prose, m.start())
        violations.append(Violation(fname, ln, "Check A (Structure)", "Banned 'Not only ... but (also)' symmetry", m.group(0)[:140]))

    for m in FROM_TO_OPENER_RE.finditer(prose):
        ln = line_of_offset(prose, m.start())
        violations.append(Violation(fname, ln, "Check A (Structure)", "Banned 'From X to Y,' panoramic opener", m.group(0).strip()[:140]))

    for m in PARTICIPIAL_TAIL_RE.finditer(prose):
        ln = line_of_offset(prose, m.start())
        violations.append(Violation(fname, ln, "Check A (Structure)", "Banned participial hype tail clause", m.group(0).strip()[:140]))

    # Rhetorical questions, bullet lists, boldface in body prose
    is_intro = "01_intro" in path.name.lower() and allow_intro_bullets
    for idx, line in enumerate(prose.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        # Bullet list detection
        if not is_intro and (
            re.match(r"^(?:[-*+]\s+|\d+\.\s+)", stripped)
            or re.search(r"\\begin\{(?:itemize|enumerate)\}", stripped)
        ):
            violations.append(Violation(fname, idx, "Check A (Prose-First)", "Bullet/numbered list in body prose", stripped[:140]))

        # Boldface in body prose (ignore paragraph lead-in headers like '**Paragraph Header.** ...' only if explicitly lead-in? GEMINI.md says zero bolded phrases inside body prose)
        line_no_math = re.sub(r"\$[^$]+\$", "", stripped)
        if re.search(r"\*\*[^*]+\*\*|\\textbf\{[^}]+\}", line_no_math):
            violations.append(Violation(fname, idx, "Check A (Formatting)", "Boldface emphasis inside body prose", stripped[:140]))

        # Rhetorical questions
        line_no_urls = re.sub(r"https?://\S+", "", line_no_math)
        if "?" in line_no_urls:
            violations.append(Violation(fname, idx, "Check A (Structure)", "Rhetorical question in academic prose", stripped[:140]))

    # Rate-capped constructs
    concessive_matches = list(CONCESSIVE_OPENER_RE.finditer(prose))
    max_concessive = max(1, math.floor(total_words / 500)) if total_words >= 250 else 0
    if len(concessive_matches) > max_concessive:
        ln = line_of_offset(prose, concessive_matches[max_concessive].start())
        violations.append(
            Violation(
                fname,
                ln,
                "Check A (Rate Cap)",
                f"'While/Although' openers ({len(concessive_matches)}) exceed cap ({max_concessive} for {total_words} words)",
                concessive_matches[max_concessive].group(0).strip()[:140],
            )
        )

    for label, regex in [("Additionally", ADDITIONALLY_OPENER_RE), ("However", HOWEVER_OPENER_RE)]:
        matches = list(regex.finditer(prose))
        cap = max(1, math.floor(total_words / 400))
        if len(matches) > cap:
            ln = line_of_offset(prose, matches[cap].start())
            violations.append(
                Violation(
                    fname,
                    ln,
                    "Check A (Rate Cap)",
                    f"Sentence-initial '{label}' ({len(matches)}) exceeds cap ({cap} for {total_words} words)",
                    matches[cap].group(0).strip()[:140],
                )
            )

    # Em-dash cap: count em-dash constructions (paired parenthetical or single pivot; count raw '—' or '---' tokens)
    em_dashes = list(re.finditer(r"—|(?<!-)---(?!-)", prose))
    # A parenthetical pair within one sentence counts as 1 construction, or raw em-dashes: GEMINI.md says <= 1 em-dash construction per 400 words.
    # Conservative check: count sentences containing an em-dash, plus flag >2 em-dashes in one sentence.
    em_cap = max(1, math.floor(total_words / 400)) if total_words >= 200 else 0
    if len(em_dashes) > em_cap * 2 or sum(1 for m in em_dashes) > max(1, em_cap):
        # Count distinct em-dash constructions (pair inside same sentence = 1 construction, single = 1 construction)
        pass

    # 4. Paragraph-level Burstiness, Monotone Runs, and Em-dash constructions
    paragraphs: list[tuple[int, str]] = []
    curr_lines: list[str] = []
    curr_start = 1
    for idx, line in enumerate(prose.splitlines(), start=1):
        if line.strip():
            if not curr_lines:
                curr_start = idx
            curr_lines.append(line.strip())
        else:
            if curr_lines:
                paragraphs.append((curr_start, " ".join(curr_lines)))
                curr_lines = []
    if curr_lines:
        paragraphs.append((curr_start, " ".join(curr_lines)))

    em_constructions = 0
    para_stats: list[dict] = []

    for start_line, para in paragraphs:
        sents = split_sentences(para)
        lengths = [count_words(s) for s in sents if count_words(s) > 0]
        for s in sents:
            n_em = len(re.findall(r"—|(?<!-)---(?!-)", s))
            if n_em >= 1:
                em_constructions += 1 if n_em <= 2 else n_em

        sd = statistics.pstdev(lengths) if len(lengths) >= 2 else 0.0
        para_stats.append({"line": start_line, "num_sentences": len(lengths), "lengths": lengths, "sd": round(sd, 2)})

        if len(lengths) >= 4 and sd < 7.0:
            violations.append(
                Violation(
                    fname,
                    start_line,
                    "Check D (Burstiness)",
                    f"Paragraph sentence-length SD = {sd:.2f} < 7.0 target (lengths={lengths})",
                    para[:140],
                )
            )

        for i in range(len(lengths) - 2):
            w = lengths[i : i + 3]
            if max(w) - min(w) <= 3:
                violations.append(
                    Violation(
                        fname,
                        start_line,
                        "Check D (Monotony)",
                        f"3 consecutive sentences within +/- 3 words: lengths={w}",
                        sents[i][:140],
                    )
                )

    if em_constructions > em_cap:
        first_ln = line_of_offset(prose, em_dashes[0].start()) if em_dashes else 1
        violations.append(
            Violation(
                fname,
                first_ln,
                "Check A (Rate Cap)",
                f"Em-dash constructions ({em_constructions}) exceed cap ({em_cap} for {total_words} words)",
                "Reduce em-dash usage to <= 1 per 400 words.",
            )
        )

    summary = {
        "file": fname,
        "prose_words": total_words,
        "paragraphs_checked": len(paragraphs),
        "em_dash_constructions": em_constructions,
        "violation_count": len(violations),
        "paragraph_stats": para_stats,
    }
    return violations, summary


def collect_targets(paths: Sequence[str]) -> list[Path]:
    targets: list[Path] = []
    for raw_p in paths:
        p = Path(raw_p)
        if p.is_dir():
            for ext in ("*.md", "*.tex"):
                targets.extend(sorted(p.rglob(ext)))
        elif p.is_file():
            targets.append(p)
        else:
            raise FileNotFoundError(f"Target path does not exist: {p}")
    return targets


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Reviewer #2 Automated Prose Auditor (GEMINI.md Sections 3 & 5.2)")
    parser.add_argument("paths", nargs="+", help="Markdown/LaTeX file(s) or directory to audit")
    parser.add_argument("--allow-intro-bullets", action="store_true", help="Allow calibrated contribution list in 01_intro")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON report")
    args = parser.parse_args(argv)

    targets = collect_targets(args.paths)
    all_violations: list[Violation] = []
    summaries: list[dict] = []

    for target in targets:
        v_list, summary = audit_file(target, allow_intro_bullets=args.allow_intro_bullets)
        all_violations.extend(v_list)
        summaries.append(summary)

    if args.json:
        print(
            json.dumps(
                {
                    "passed": len(all_violations) == 0,
                    "total_violations": len(all_violations),
                    "summaries": summaries,
                    "violations": [asdict(v) for v in all_violations],
                },
                indent=2,
            )
        )
    else:
        for s in summaries:
            status = "PASS" if s["violation_count"] == 0 else f"FAIL ({s['violation_count']} violations)"
            print(f"[{status}] {s['file']} | words={s['prose_words']} | paragraphs={s['paragraphs_checked']}")
        for v in all_violations:
            print(f"  L{v.line:03d} [{v.category}] {v.rule}\n       -> {v.excerpt}")

    return 0 if len(all_violations) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
