#!/usr/bin/env python
"""Render README.md into a submission-ready Word document.

The competition asks for the README as a PDF or DOCX. Rather than paste the
markdown into Word by hand -- which would drift the moment the README changes --
this converts it, so `python scripts/build_readme_docx.py` always produces a
document that matches the repository exactly.

Handles the subset of markdown the README actually uses: ATX headings, pipe
tables, fenced code, bullet lists, blockquotes, horizontal rules, and inline
bold / italic / code / links.

Output: docs/DigitalTwin_ai_README.docx
Open it in Word and File > Save As > PDF if you need the PDF form.

NOTE ON DEPENDENCIES. This is submission packaging, not product code, and it is
the only thing in the repository that needs python-docx. That package is
deliberately absent from requirements.txt: the product's dependency set is
constrained on purpose, and `pip install -r requirements.txt` must never pull in
anything the twin does not use at runtime. Install it separately if you need to
regenerate the document:

    pip install python-docx
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

try:
    from docx import Document
except ImportError:
    sys.exit("This packaging script needs python-docx, which is intentionally "
             "not in requirements.txt. Install it with:  pip install python-docx")
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "README.md"
OUT = ROOT / "docs" / "DigitalTwin_ai_README.docx"

ACCENT = RGBColor(0xA1, 0x00, 0xFF)      # Accenture purple
INK = RGBColor(0x1A, 0x1A, 0x1A)
MUTED = RGBColor(0x60, 0x60, 0x60)
CODE_BG = "F4F1F8"
HEAD_BG = "EDE4F7"

INLINE = re.compile(
    r"(\*\*.+?\*\*"          # bold
    r"|`[^`]+`"              # code
    r"|\[[^\]]+\]\([^)]+\)"  # link
    r"|\*[^*]+\*)"           # italic
)


def _shade(el, hex_fill):
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:fill"), hex_fill)
    el.append(sh)


def add_runs(par, text):
    """Emit one paragraph's inline markdown as formatted runs."""
    for tok in INLINE.split(text):
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            par.add_run(tok[2:-2]).bold = True
        elif tok.startswith("`") and tok.endswith("`"):
            r = par.add_run(tok[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(9.5)
            r.font.color.rgb = RGBColor(0x6A, 0x1B, 0x9A)
        elif tok.startswith("[") and "](" in tok:
            label = tok[1: tok.index("]")]
            r = par.add_run(label)
            r.font.color.rgb = ACCENT
            r.underline = True
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            par.add_run(tok[1:-1]).italic = True
        else:
            par.add_run(tok)


def add_code(doc, lines):
    par = doc.add_paragraph()
    par.paragraph_format.space_before = Pt(6)
    par.paragraph_format.space_after = Pt(10)
    par.paragraph_format.left_indent = Inches(0.18)
    _shade(par._p.get_or_add_pPr(), CODE_BG)
    for k, ln in enumerate(lines):
        r = par.add_run(ln)
        r.font.name = "Consolas"
        r.font.size = Pt(8.5)
        r.font.color.rgb = INK
        if k < len(lines) - 1:
            r.add_break()


def add_table(doc, rows):
    header, body = rows[0], rows[1:]
    t = doc.add_table(rows=len(rows), cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, cell_text in enumerate(header):
        cell = t.cell(0, j)
        cell.text = ""
        _shade(cell._tc.get_or_add_tcPr(), HEAD_BG)
        p = cell.paragraphs[0]
        add_runs(p, cell_text)
        for r in p.runs:
            r.bold = True
            r.font.size = Pt(9)
    for i, row in enumerate(body, start=1):
        for j in range(len(header)):
            cell = t.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            add_runs(p, row[j] if j < len(row) else "")
            for r in p.runs:
                r.font.size = Pt(9)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def split_row(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def build():
    md = SRC.read_text(encoding="utf-8").splitlines()
    doc = Document()

    st = doc.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(10.5)
    st.paragraph_format.space_after = Pt(8)
    st.paragraph_format.line_spacing = 1.15

    for sec in doc.sections:
        sec.top_margin = sec.bottom_margin = Inches(0.85)
        sec.left_margin = sec.right_margin = Inches(0.9)

    i, n = 0, len(md)
    while i < n:
        line = md[i]

        if line.startswith("```"):                      # fenced code
            j = i + 1
            buf = []
            while j < n and not md[j].startswith("```"):
                buf.append(md[j])
                j += 1
            add_code(doc, buf)
            i = j + 1
            continue

        if re.match(r"^\s*\|.*\|\s*$", line) and i + 1 < n \
                and re.match(r"^\s*\|[\s:|-]+\|\s*$", md[i + 1]):
            rows = [split_row(line)]
            j = i + 2
            while j < n and re.match(r"^\s*\|.*\|\s*$", md[j]):
                rows.append(split_row(md[j]))
                j += 1
            add_table(doc, rows)
            i = j
            continue

        if line.startswith("# "):
            h = doc.add_heading(line[2:].strip(), level=0)
            for r in h.runs:
                r.font.color.rgb = ACCENT
        elif line.startswith("## "):
            h = doc.add_heading(line[3:].strip(), level=1)
            for r in h.runs:
                r.font.color.rgb = ACCENT
                r.font.size = Pt(15)
        elif line.startswith("### "):
            h = doc.add_heading(line[4:].strip(), level=2)
            for r in h.runs:
                r.font.color.rgb = INK
                r.font.size = Pt(12)
        elif line.startswith("> "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.3)
            p.paragraph_format.space_before = Pt(4)
            add_runs(p, line[2:].strip())
            for r in p.runs:
                r.italic = True
                r.font.color.rgb = RGBColor(0x3A, 0x2A, 0x4A)
        elif re.match(r"^\s*[*-]\s+", line):
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.space_after = Pt(3)
            add_runs(p, re.sub(r"^\s*[*-]\s+", "", line))
        elif line.strip() == "---":
            p = doc.add_paragraph()
            pPr = p._p.get_or_add_pPr()
            bd = OxmlElement("w:pBdr")
            bot = OxmlElement("w:bottom")
            bot.set(qn("w:val"), "single")
            bot.set(qn("w:sz"), "6")
            bot.set(qn("w:color"), "D8CCE8")
            bd.append(bot)
            pPr.append(bd)
        elif line.strip() == "":
            pass
        else:
            buf = [line]
            j = i + 1
            while j < n and md[j].strip() and not re.match(
                    r"^(#|>|\s*[*-]\s|```|\s*\|)", md[j]) and md[j].strip() != "---":
                buf.append(md[j])
                j += 1
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            add_runs(p, " ".join(x.strip() for x in buf))
            i = j
            continue
        i += 1

    foot = doc.sections[0].footer.paragraphs[0]
    foot.text = ("DigitalTwin.ai  |  Accenture Innovation Challenge 2026, Round 2, "
                 "Track 4  |  github.com/IITISM-YASH777/Digital_Twin_AIC")
    foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in foot.runs:
        r.font.size = Pt(7.5)
        r.font.color.rgb = MUTED

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    kb = OUT.stat().st_size / 1024
    print(f"wrote {OUT.relative_to(ROOT)}  ({kb:.0f} KB)")
    if kb > 20 * 1024:
        print("WARNING: over the 20 MB submission cap")
    return 0


if __name__ == "__main__":
    sys.exit(build())
