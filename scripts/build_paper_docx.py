#!/usr/bin/env python3
"""Build a Word version of manuscript/paper.tex.

Run after compiling the paper, so that every number comes from the PDF build:

    tectonic --keep-intermediates --outdir <dir> manuscript/paper.tex
    python scripts/build_paper_docx.py <dir>

Section, table, figure, equation and citation numbers are read from the .aux
and .bbl files in <dir>. Needs pandoc and python-docx.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT = ROOT / "manuscript"
FONT = "Times New Roman"
TABLE_PT = {"tab:main": 8, "tab:tailtable": 7, "tab:latency": 8.5, "tab:outcomes": 8.5, "tab:data": 9, "tab:params": 8, "tab:synth": 8.5}
FIGURE_IN = {"fig:deciles": 6.5, "fig:relative": 6.5, "fig:tails": 4.0}


def braces(text: str, start: int) -> int:
    """Index just past the group that opens at text[start]."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{" and text[i - 1] != "\\":
            depth += 1
        elif text[i] == "}" and text[i - 1] != "\\":
            depth -= 1
            if depth == 0:
                return i + 1
    raise ValueError("unbalanced braces")


def argument(text: str, command: str) -> str:
    i = text.index(command) + len(command)
    return text[i + 1 : braces(text, i) - 1]


def read_numbers(aux: str) -> tuple[dict[str, str], dict[str, str]]:
    labels = dict(re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", aux))
    cites = dict(re.findall(r"\\bibcite\{([^}]+)\}\{\{(\d+)\}", aux))
    return labels, cites


def references(bbl: str) -> str:
    items = re.split(r"\\bibitem\[.*?\]%?\s*\{[^}]*\}", bbl[bbl.index("\\bibitem") :], flags=re.S)[1:]
    out = []
    for n, item in enumerate(items, 1):
        item = item.replace("\\end{thebibliography}", "")
        url = re.search(r"\\url\{(.*?)\}", item, re.S)
        item = re.sub(r"\\urldef\\tempurl%\s*\\url\{.*?\}", "", item, flags=re.S)
        item = re.sub(r"\\show(DOI|URL)\{%?\s*\\tempurl\s*\}", lambda _: "\\url{" + url.group(1) + "}", item)
        item = re.sub(r"\\showeprint(\[[^\]]*\])?\{([^}]*)\}", r"\\url{https://arxiv.org/abs/\2}", item)
        item = re.sub(r"\\natexlab\{[^}]*\}", "", item).replace("\\newblock", " ")
        item = re.sub(r"\\bibfield\{[^}]*\}", "", item)
        item = re.sub(r"\\bibinfo\{[^}]*\}", "", item)
        item = re.sub(r"\\(showarticletitle|shownote)\b", "", item)
        out.append(f"[{n}] " + re.sub(r"\s+", " ", item).strip())
    return "\n\n".join(out)


def interleave_floats(body: str) -> str:
    """Move each float behind the paragraph that follows it in the source."""
    parts = re.split(r"(\\begin\{(?:table|figure)\*?\}.*?\\end\{(?:table|figure)\*?\})", body, flags=re.S)
    out, waiting = parts[0], []
    for i in range(1, len(parts), 2):
        waiting.append(parts[i])
        text = parts[i + 1]
        if not text.strip() and i + 2 < len(parts):
            continue
        paragraphs = text.strip("\n").split("\n\n")
        if paragraphs[0].startswith("\\section"):
            out, waiting = "\n\n".join([out, *waiting]), []
        for paragraph in paragraphs:
            out += "\n\n" + paragraph
            if waiting:
                out += "\n\n" + waiting.pop(0)
        out, waiting = "\n\n".join([out, *waiting, ""]), []
    return out


def prepare(tex: str, aux: str, bbl: str) -> tuple[str, dict[str, str], dict[str, tuple[int, list[int]]]]:
    labels, cites = read_numbers(aux)
    title = argument(tex, "\\title[Conformal Subspace-Residual Pruning for MIPS]").replace("\\\\", " ")
    abstract = tex[tex.index("\\begin{abstract}") + 16 : tex.index("\\end{abstract}")]
    keywords = argument(tex, "\\keywords")
    body = tex[tex.index("\\section{Introduction}") : tex.index("\\end{document}")]

    body = re.sub(r"\\tablebody\{(\w+)\}", lambda m: (MANUSCRIPT / "tables" / f"{m.group(1)}.tex").read_text(encoding="utf-8"), body)
    body = re.sub(r"\\Description\{[^}]*\}\n?", "", body)
    body = re.sub(r"\\setlength\{\\tabcolsep\}\{[^}]*\}|\\(small|footnotesize|centering)\b|\\cmidrule(\([^)]*\))?\{[^}]*\}", "", body)
    body = re.sub(r"\\begin\{tabular\}\{(.*)\}\n", lambda m: "\\begin{tabular}{" + re.sub(r"@\{\}|\s", "", m.group(1)) + "}\n", body)
    body = body.replace("figures/deciles.pdf", "figures/deciles.png").replace("figures/relative_candidates.pdf", "figures/relative_candidates.png").replace("figures/tails.pdf", "figures/tails.png")

    # Algorithm as a titled list
    a0, a1 = body.index("\\begin{algorithm}"), body.index("\\end{algorithm}") + len("\\end{algorithm}")
    alg = body[a0:a1]
    lines = re.findall(r"\\(Require|State)\s+(.*)", alg)
    steps = [re.sub(r"\\Comment\{(.*?)\}", r" (\1)", s).replace("\\Return", "\\textbf{return}").replace("\\quad", " ") for k, s in lines if k == "State"]
    require = next(s for k, s in lines if k == "Require")
    listing = f"ALGSTART \\textbf{{Algorithm {labels['alg:csrp']}}} {argument(alg, chr(92) + 'caption')}\n\n\\textbf{{Require:}} {require}\n\n"
    listing += "\n\n".join(f"ALGLINE {i}: {s}" for i, s in enumerate(steps, 1)) + "\n\nALGEND\n\n"
    body = body[:a0] + listing + body[a1:]

    # Captions carry their number; labels disappear
    def float_env(match: re.Match[str]) -> str:
        env = match.group(0)
        label = re.search(r"\\label\{([^}]+)\}", env).group(1)
        kind = "Table" if label.startswith("tab") else "Figure"
        env = env.replace("\\caption{", f"\\caption{{\\textbf{{{kind} {labels[label]}.}} ", 1)
        return re.sub(r"\\begin\{(table|figure)\*?\}(\[\w+\])?", r"\\begin{\1}", env).replace("table*}", "table}").replace("figure*}", "figure}")

    body = interleave_floats(body)
    order: dict[str, str] = {"tables": "", "figures": ""}
    rules = {}
    for env in re.findall(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", body, re.S):
        head, *blocks = env.split("\\midrule")
        sizes = [block.count("\\\\") for block in blocks]
        rules[re.search(r"\\label\{([^}]+)\}", env).group(1)] = (head[head.index("\\toprule") :].count("\\\\"), sizes)
    for label in re.findall(r"\\label\{((?:tab|fig):[^}]+)\}", body):
        key = "tables" if label.startswith("tab") else "figures"
        order[key] += label + " "
    body = re.sub(r"\\begin\{(table\*?|figure\*?)\}.*?\\end\{\1\}", float_env, body, flags=re.S)

    # Display equations: number goes in as a marker that becomes native numbering
    def equation(match: re.Match[str]) -> str:
        inner = match.group(1)
        label = re.search(r"\\label\{([^}]+)\}", inner).group(1)
        inner = re.sub(r"\\label\{[^}]+\}", "", inner).strip()
        return f"\\[{inner}\\text{{\\#({labels[label]})}}\\]"

    body = re.sub(r"\\begin\{equation\}(.*?)\\end\{equation\}", equation, body, flags=re.S)

    # Headings with explicit numbers
    main, appendix = body.split("\\appendix")
    ack = main.index("\\begin{acks}")
    acks = main[ack:].replace("\\begin{acks}", "\\section*{Acknowledgments}\n").replace("\\end{acks}", "")
    acks = acks[: acks.index("\\bibliographystyle")]

    def number(text: str, letters: bool) -> str:
        sec = sub = 0

        def one(m: re.Match[str]) -> str:
            nonlocal sec, sub
            if m.group(1) == "sub":
                sub += 1
                return f"\\subsection*{{{sec}.{sub}\u2002 "
            sec, sub = sec + 1, 0
            return f"\\section*{{{chr(64 + sec) if letters else sec}\u2002 "

        return re.sub(r"\\(sub)?section\{", one, text)

    text = number(main[:ack], False) + acks + "\\section*{References}\n\nREFSTART\n\n" + references(bbl) + "\n\nREFEND\n\n" + number(appendix, True)

    # Theorem-like blocks as plain text, numbered as in the PDF
    count = iter("12")
    text = re.sub(r"\\begin\{proposition\}\s*(\\label\{[^}]+\})?", lambda _: f"\\textbf{{Proposition {next(count)}.}} ", text).replace("\\end{proposition}", "\n")
    text = re.sub(r"\\begin\{enumerate\}(.*?)\\end\{enumerate\}", lambda m: "\n" + re.sub(r"\\item\[(.*?)\]", r"\n\nPROPITEM \1", m.group(1)) + "\n\n", text, flags=re.S)
    text = text.replace("\\begin{proof}", "\\emph{Proof.} ").replace("\\end{proof}", " \u25a1\n")
    text = re.sub(r"\\paragraph\{(.*?)\}\s*", lambda m: f"\\textbf{{\\emph{{{m.group(1).rstrip('.')}.}}}} ", text)

    def cite(match: re.Match[str]) -> str:
        nums = sorted(int(cites[k.strip()]) for k in match.group(2).split(","))
        extra = f", {match.group(1)[1:-1]}" if match.group(1) else ""
        return "[" + ", ".join(map(str, nums)) + extra + "]"

    def finish(text: str) -> str:
        text = re.sub(r"\\cite(\[[^\]]*\])?\{([^}]+)\}", cite, text)
        text = re.sub(r"\\eqref\{([^}]+)\}", lambda m: f"({labels[m.group(1)]})", text)
        text = re.sub(r"\\ref\{([^}]+)\}", lambda m: labels[m.group(1)], text)
        text = re.sub(r"\\label\{[^}]+\}", "", text)
        return re.sub(r"\\path\{([^}]+)\}", lambda m: "\\texttt{" + m.group(1).replace("_", "\\_") + "}", text)

    macros = "\n".join(re.findall(r"^\\newcommand\{.*$", tex, flags=re.M)).replace("\\mbox", "")
    macros = "\n".join(line for line in macros.splitlines() if "tablebody" not in line)
    doc = "\\documentclass{article}\n\\usepackage{amsmath,amssymb,graphicx,booktabs,hyperref}\n" + macros + "\n\\begin{document}\n"
    doc += f"TITLELINE {title}\n\nAUTHORLINE Theerawit Waithayawan\n\nAFFILLINE Independent Researcher\n\nAFFILLINE Preprint, December 2026\n\n"
    doc += "\\section*{Abstract}\n" + finish(abstract).strip() + "\n\n\\textbf{Keywords:} " + keywords + "\n\n" + finish(text) + "\n\\end{document}\n"
    return doc, order, rules


def border(cell, **edges: int) -> None:
    pr = cell._tc.get_or_add_tcPr()
    box = pr.find(qn("w:tcBorders"))
    if box is None:
        box = OxmlElement("w:tcBorders")
        pr.append(box)
    for edge, size in edges.items():
        el = OxmlElement(f"w:{edge}")
        for k, v in (("val", "single"), ("sz", str(size)), ("space", "0"), ("color", "000000")):
            el.set(qn(f"w:{k}"), v)
        box.append(el)


def set_font(style, size: float, bold: bool | None = None, italic: bool | None = None) -> None:
    style.font.name, style.font.size, style.font.color.rgb = FONT, Pt(size), RGBColor(0, 0, 0)
    fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
    for key in list(fonts.attrib):
        if "Theme" in key:
            del fonts.attrib[key]
    for key in ("ascii", "hAnsi", "eastAsia", "cs"):
        fonts.set(qn(f"w:{key}"), FONT)
    if bold is not None:
        style.font.bold = bold
    if italic is not None:
        style.font.italic = italic


def strip_marker(paragraph, marker: str) -> None:
    for run in paragraph.runs:
        if marker in run.text:
            run.text = run.text.replace(marker, "", 1).lstrip()
            return


def number_equations(doc) -> int:
    """Turn a trailing '#(n)' into Word's own right-aligned equation number."""
    m = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
    done = 0
    for para in doc.element.body.iter(f"{m}oMathPara"):
        math = para.find(f"{m}oMath")
        text = "".join(t.text or "" for t in math.iter(f"{m}t"))
        if not re.search(r"#\(\d+\)$", text):
            continue
        for run in math.iter(f"{m}r"):
            if re.search(r"#\(\d+\)", "".join(t.text or "" for t in run.iter(f"{m}t"))):
                pr = run.find(f"{m}rPr")
                if pr is not None:
                    run.remove(pr)
        arr = OxmlElement("m:eqArr")
        pr, dist, cell = OxmlElement("m:eqArrPr"), OxmlElement("m:maxDist"), OxmlElement("m:e")
        dist.set(qn("m:val"), "1")
        pr.append(dist)
        for child in list(math):
            cell.append(child)
        arr.extend([pr, cell])
        math.append(arr)
        done += 1
    return done


def style_document(path: Path, order: dict[str, str], rules: dict[str, tuple[int, list[int]]]) -> None:
    doc = Document(path)
    section = doc.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.left_margin = section.right_margin = section.top_margin = section.bottom_margin = Inches(1)

    styles = {s.name: s for s in doc.styles}
    for name, size in (("Normal", 11), ("Body Text", 11), ("First Paragraph", 11), ("Compact", 11), ("Table Caption", 9.5), ("Image Caption", 9.5), ("Captioned Figure", 11)):
        if name in styles:
            set_font(styles[name], size, italic=False if "Caption" in name else None)
            styles[name].paragraph_format.space_before = Pt(0)
            styles[name].paragraph_format.space_after = Pt(6)
            styles[name].paragraph_format.line_spacing = 1.08
    for name, size, before in (("Heading 1", 13, 14), ("Heading 2", 11.5, 10)):
        set_font(styles[name], size, bold=True, italic=False)
        fmt = styles[name].paragraph_format
        fmt.space_before, fmt.space_after, fmt.keep_with_next = Pt(before), Pt(4), True

    number_equations(doc)

    in_refs = in_alg = False
    for p in list(doc.paragraphs):
        text = p.text.strip()
        if p.style.name in ("Body Text", "First Paragraph"):
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        if text.startswith(("TITLELINE", "AUTHORLINE", "AFFILLINE")):
            marker = text.split()[0]
            strip_marker(p, marker)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            size = {"TITLELINE": 17, "AUTHORLINE": 12, "AFFILLINE": 10.5}[marker]
            p.paragraph_format.space_after = Pt(10 if marker == "TITLELINE" else 2)
            for run in p.runs:
                run.font.size, run.font.bold = Pt(size), marker == "TITLELINE"
        elif text in ("REFSTART", "REFEND"):
            in_refs = text == "REFSTART"
            p._p.getparent().remove(p._p)
        elif in_refs:
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            fmt = p.paragraph_format
            fmt.left_indent, fmt.first_line_indent, fmt.space_after = Inches(0.33), Inches(-0.33), Pt(3)
            fmt.tab_stops.add_tab_stop(Inches(0.33))
            for run in p.runs:
                run.font.size = Pt(9.5)
            for link in p._p.iter(qn("w:hyperlink")):
                for r in link.iter(qn("w:r")):
                    pr = r.find(qn("w:rPr"))
                    if pr is None:
                        pr = OxmlElement("w:rPr")
                        r.insert(0, pr)
                    size = OxmlElement("w:sz")
                    size.set(qn("w:val"), "19")
                    pr.append(size)
            first = p.runs[0]
            first.text = re.sub(r"^(\[\d+\]) ?", "\\1\t", first.text)
            if first.text.endswith("\t") and len(p.runs) > 1:
                p.runs[1].text = p.runs[1].text.lstrip()
        elif text.startswith("PROPITEM"):
            strip_marker(p, "PROPITEM")
            p.paragraph_format.left_indent, p.paragraph_format.space_after = Inches(0.3), Pt(3)
        elif text.startswith("ALGSTART"):
            in_alg = True
            strip_marker(p, "ALGSTART")
            edge(p, "top", 8)
            edge(p, "bottom", 4)
        elif text == "ALGEND":
            in_alg = False
            previous = p._p.getprevious()
            edge(next(q for q in doc.paragraphs if q._p is previous), "bottom", 8)
            p._p.getparent().remove(p._p)
        if in_alg:
            strip_marker(p, "ALGLINE")
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            fmt = p.paragraph_format
            fmt.space_after, fmt.left_indent, fmt.keep_with_next, fmt.keep_together = Pt(2), Inches(0.1), True, True
        if p.style.name == "Table Caption":
            p.paragraph_format.keep_with_next, p.paragraph_format.space_before = True, Pt(10)
        if p.style.name == "Captioned Figure":
            p.alignment, p.paragraph_format.keep_with_next, p.paragraph_format.space_before = WD_ALIGN_PARAGRAPH.CENTER, True, Pt(8)
        if p.style.name == "Image Caption":
            p.paragraph_format.space_after = Pt(12)

    # python-docx hides figures and captions that pandoc wraps in layout tables
    tables = [t for t in doc.tables if not t._tbl.findall(".//" + qn("w:drawing"))]
    for table, label in zip(tables, order["tables"].split(), strict=True):
        style_table(table, TABLE_PT[label], *rules[label])
        after = table._tbl.getnext()
        for p in doc.paragraphs:
            if p._p is after:
                p.paragraph_format.space_before = Pt(12)

    captions = [p.text for p in doc.paragraphs if p.style.name == "Image Caption" and p.text]
    for shape, label, caption in zip(doc.inline_shapes, order["figures"].split(), captions, strict=True):
        ratio = shape.height / shape.width
        shape.width = Inches(FIGURE_IN[label])
        shape.height = int(shape.width * ratio)
        shape._inline.docPr.set("descr", caption)

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for kind, content in (("begin", None), (None, "PAGE"), ("end", None)):
        run = footer.add_run()
        if kind:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), kind)
        else:
            el = OxmlElement("w:instrText")
            el.text = content
        run._r.append(el)

    props = doc.core_properties
    props.title = "Conformal Subspace-Residual Pruning for Maximum Inner Product Search: A Comparison with Stratified List Lengths"
    props.author = "Theerawit Waithayawan"
    doc.save(path)


def edge(paragraph, side: str, size: int) -> None:
    pr = paragraph._p.get_or_add_pPr()
    box = pr.find(qn("w:pBdr"))
    if box is None:
        box = OxmlElement("w:pBdr")
        pr.insert_element_before(box, "w:shd", "w:tabs", "w:suppressAutoHyphens", "w:spacing", "w:ind", "w:jc", "w:rPr")
    el = OxmlElement(f"w:{side}")
    for k, v in (("val", "single"), ("sz", str(size)), ("space", "2"), ("color", "000000")):
        el.set(qn(f"w:{k}"), v)
    box.append(el)


def style_table(table, size: float, n_head: int, blocks: list[int]) -> None:
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    pr = table._tbl.tblPr
    for tag in ("w:tblW", "w:tblLayout", "w:tblBorders"):
        old = pr.find(qn(tag))
        if old is not None:
            pr.remove(old)
    width = OxmlElement("w:tblW")
    width.set(qn("w:w"), "0")
    width.set(qn("w:type"), "auto")
    pr.append(width)
    margins = OxmlElement("w:tblCellMar")
    for side in ("left", "right"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), "75" if size > 7 else "50")
        el.set(qn("w:type"), "dxa")
        margins.append(el)
    pr.append(margins)

    rows = table._tbl.findall(qn("w:tr"))
    assert len(rows) == n_head + sum(blocks), (len(rows), n_head, blocks)
    starts = {n_head + sum(blocks[:i]) for i in range(1, len(blocks))}
    numbered = [[c.text.strip() for c in table.rows[i].cells] for i in range(len(rows))]
    for i, row in enumerate(table.rows):
        cant = OxmlElement("w:cantSplit")
        row._tr.get_or_add_trPr().append(cant)
        seen = set()
        for j, cell in enumerate(row.cells):
            if id(cell._tc) in seen:
                continue
            seen.add(id(cell._tc))
            span = cell._tc.tcPr.gridSpan if cell._tc.tcPr is not None else None
            wide = span is not None and int(span.val) > 1
            for p in cell.paragraphs:
                p.paragraph_format.space_after = p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.keep_with_next = i < len(rows) - 1
                if wide:
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:
                    run.font.size = Pt(size)
                mark = p._p.get_or_add_pPr().get_or_add_rPr() if hasattr(p._p.get_or_add_pPr(), "get_or_add_rPr") else None
                if mark is None:
                    ppr = p._p.get_or_add_pPr()
                    mark = ppr.find(qn("w:rPr"))
                    if mark is None:
                        mark = OxmlElement("w:rPr")
                        ppr.append(mark)
                half = OxmlElement("w:sz")
                half.set(qn("w:val"), str(int(2 * size)))
                mark.append(half)
                for run in p._p.iter("{http://schemas.openxmlformats.org/officeDocument/2006/math}r"):
                    rpr = run.find(qn("w:rPr"))
                    if rpr is None:
                        rpr = OxmlElement("w:rPr")
                        run.insert(1 if run.find("{http://schemas.openxmlformats.org/officeDocument/2006/math}rPr") is not None else 0, rpr)
                    sz = OxmlElement("w:sz")
                    sz.set(qn("w:val"), str(int(2 * size)))
                    rpr.append(sz)
            if i == 0:
                border(cell, top=8)
            if i == n_head - 1:
                border(cell, bottom=4)
            elif i < n_head - 1 and numbered[i][j]:
                border(cell, bottom=2)
            if i == len(rows) - 1:
                border(cell, bottom=8)
            if i in starts:
                border(cell, top=3)


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    build = Path(sys.argv[1])
    tex = (MANUSCRIPT / "paper.tex").read_text(encoding="utf-8")
    text, order, rules = prepare(tex, (build / "paper.aux").read_text(encoding="utf-8"), (build / "paper.bbl").read_text(encoding="utf-8"))
    out = MANUSCRIPT / "paper.docx"
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "paper.tex"
        source.write_text(text, encoding="utf-8")
        subprocess.run(["pandoc", str(source), "-f", "latex", "-t", "docx", "--resource-path", str(MANUSCRIPT), "-o", str(out)], check=True)
        (build / "paper_for_word.tex").write_text(text, encoding="utf-8")
    style_document(out, order, rules)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
