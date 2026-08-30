#!/usr/bin/env python
"""Render README.md into a submission-ready PDF.

Companion to build_readme_docx.py. Same reasoning: the competition wants a PDF,
and converting from the source beats pasting into a word processor, because the
document cannot drift away from the repository.

Uses fpdf2 with Windows TrueType fonts so the output is genuinely Unicode --
the ASCII architecture diagram in the README is drawn with box-drawing
characters, and fpdf's built-in Latin-1 core fonts would mangle every one of
them.

Output: docs/DigitalTwin_ai_README.pdf

NOTE ON DEPENDENCIES. Packaging only, like the DOCX builder. fpdf2 is
deliberately absent from requirements.txt so the product's dependency set stays
minimal. Install separately if needed:

    pip install fpdf2
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

try:
    from fpdf import FPDF
    from fpdf.enums import XPos, YPos
except ImportError:
    sys.exit("This packaging script needs fpdf2, which is intentionally not in "
             "requirements.txt. Install it with:  pip install fpdf2")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "README.md"
OUT = ROOT / "docs" / "DigitalTwin_ai_README.pdf"
FONTS = Path("C:/Windows/Fonts")

ACCENT = (0xA1, 0x00, 0xFF)
INK = (0x1A, 0x1A, 0x1A)
MUTED = (0x70, 0x70, 0x70)
CODE_BG = (0xF4, 0xF1, 0xF8)
HEAD_BG = (0xED, 0xE4, 0xF7)
RULE = (0xD8, 0xCC, 0xE8)

INLINE = re.compile(
    r"(\*\*.+?\*\*"          # bold
    r"|`[^`]+`"              # code
    r"|\[[^\]]+\]\([^)]+\)"  # link
    r"|\*[^*]+\*)"           # italic
)


class Doc(FPDF):
    def footer(self):
        self.set_y(-13)
        self.set_font("body", "", 7)
        self.set_text_color(*MUTED)
        self.cell(0, 5,
                  "DigitalTwin.ai  |  Accenture Innovation Challenge 2026, "
                  f"Round 2, Track 4  |  page {self.page_no()}",
                  align="C")


def tokens(text, inherited=""):
    """Split text into (styles, run) pairs, recursing so nesting survives.

    The README writes things like **`tests/test_isolation.py`** -- inline code
    inside bold. A flat single-pass split strips the ** and leaves the backticks
    visible, so bold and italic recurse into their own contents and accumulate
    styles rather than replacing them.
    """
    out = []
    for tok in INLINE.split(text):
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            out.extend(tokens(tok[2:-2], inherited + "B"))
        elif tok.startswith("`") and tok.endswith("`"):
            out.append((inherited + "C", tok[1:-1]))
        elif tok.startswith("[") and "](" in tok:
            out.append((inherited + "L", tok[1: tok.index("]")]))
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            out.extend(tokens(tok[1:-1], inherited + "I"))
        else:
            out.append((inherited, tok))
    return out


def write_rich(pdf, text, size=9.5, leading=4.6, indent=0.0):
    """Lay out inline-formatted text with explicit word wrapping.

    Each token is placed with cell() at coordinates we control, not write().
    write() does its own internal wrapping, which fights a manual wrap and was
    breaking lines mid-token and stranding punctuation on the next line.
    """
    left = pdf.l_margin + indent
    right = pdf.w - pdf.r_margin
    pdf.set_x(left)
    for style, chunk in tokens(text):
        mono = "C" in style
        weight = "B" if "B" in style else ("I" if "I" in style else "")
        # Only the body face was loaded bold/italic; mono is regular only.
        pdf.set_font("mono" if mono else "body", "" if mono else weight,
                     size - (0.6 if mono else 0))
        pdf.set_text_color(*(ACCENT if "L" in style else
                             (0x6A, 0x1B, 0x9A) if mono else INK))
        for word in re.split(r"(\s+)", chunk):
            if not word:
                continue
            w = pdf.get_string_width(word)
            if pdf.get_x() + w > right:
                if word.isspace():
                    continue
                pdf.ln(leading)
                pdf.set_x(left)
            pdf.cell(w, leading, word)
    pdf.ln(leading)


def heading(pdf, text, level):
    pdf.ln(3 if level > 1 else 4)
    size = {0: 20, 1: 13.5, 2: 11}[level]
    pdf.set_font("body", "B", size)
    pdf.set_text_color(*(ACCENT if level < 2 else INK))
    pdf.multi_cell(0, size * 0.5, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(1.5)


#: Consolas covers the box-drawing set but not every arrow. Substituting keeps
#: the diagram intact rather than dropping a glyph silently.
GLYPH_FALLBACK = {"▶": "→"}


def code_block(pdf, lines):
    lines = ["".join(GLYPH_FALLBACK.get(c, c) for c in ln) for ln in lines]
    pdf.ln(1)
    pdf.set_font("mono", "", 6.6)
    pdf.set_text_color(*INK)
    lh = 3.2
    h = len(lines) * lh + 3
    if pdf.get_y() + h > pdf.h - pdf.b_margin:
        pdf.add_page()
    pdf.set_fill_color(*CODE_BG)
    pdf.rect(pdf.l_margin, pdf.get_y(), pdf.w - pdf.l_margin - pdf.r_margin,
             h, style="F")
    pdf.ln(1.5)
    for ln in lines:
        pdf.set_x(pdf.l_margin + 1.5)
        pdf.cell(0, lh, ln, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(2.5)


def table(pdf, rows):
    header, body = rows[0], rows[1:]
    ncol = len(header)
    avail = pdf.w - pdf.l_margin - pdf.r_margin
    # First column narrower when it reads as a label column.
    widths = ([avail * 0.26] + [(avail * 0.74) / (ncol - 1)] * (ncol - 1)
              if ncol > 1 else [avail])

    def row_height(cells, size):
        pdf.set_font("body", "", size)
        n = 1
        for w, txt in zip(widths, cells):
            plain = re.sub(r"[*`]|\[|\]\([^)]*\)", "", txt)
            n = max(n, len(pdf.multi_cell(w - 3, 3.4, plain, dry_run=True,
                                          output="LINES")))
        return n * 3.4 + 2.4

    pdf.ln(1)
    for idx, cells in enumerate([header] + body):
        size = 7.6
        h = row_height(cells, size)
        if pdf.get_y() + h > pdf.h - pdf.b_margin:
            pdf.add_page()
        y0 = pdf.get_y()
        x = pdf.l_margin
        for w, txt in zip(widths, cells):
            if idx == 0:
                pdf.set_fill_color(*HEAD_BG)
                pdf.rect(x, y0, w, h, style="F")
            pdf.set_draw_color(*RULE)
            pdf.rect(x, y0, w, h)
            pdf.set_xy(x + 1.5, y0 + 1.2)
            plain = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", txt)
            plain = plain.replace("**", "").replace("`", "")
            pdf.set_font("body", "B" if idx == 0 else "", size)
            pdf.set_text_color(*INK)
            pdf.multi_cell(w - 3, 3.4, plain, align="L")
            x += w
        pdf.set_xy(pdf.l_margin, y0 + h)
    pdf.ln(3)


def split_row(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def build():
    md = SRC.read_text(encoding="utf-8").splitlines()
    pdf = Doc(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.set_margins(18, 16, 18)

    pdf.add_font("body", "", FONTS / "calibri.ttf")
    pdf.add_font("body", "B", FONTS / "calibrib.ttf")
    pdf.add_font("body", "I", FONTS / "calibrii.ttf")
    pdf.add_font("mono", "", FONTS / "consola.ttf")
    pdf.add_page()

    i, n = 0, len(md)
    while i < n:
        line = md[i]

        if line.startswith("```"):
            j, buf = i + 1, []
            while j < n and not md[j].startswith("```"):
                buf.append(md[j])
                j += 1
            code_block(pdf, buf)
            i = j + 1
            continue

        if re.match(r"^\s*\|.*\|\s*$", line) and i + 1 < n \
                and re.match(r"^\s*\|[\s:|-]+\|\s*$", md[i + 1]):
            rows = [split_row(line)]
            j = i + 2
            while j < n and re.match(r"^\s*\|.*\|\s*$", md[j]):
                rows.append(split_row(md[j]))
                j += 1
            table(pdf, rows)
            i = j
            continue

        if line.startswith("# "):
            heading(pdf, line[2:].strip(), 0)
        elif line.startswith("## "):
            heading(pdf, line[3:].strip(), 1)
        elif line.startswith("### "):
            heading(pdf, line[4:].strip(), 2)
        elif line.startswith("> "):
            # Join the whole quote before rendering: the README's headline claim
            # opens ** on one line and closes it three lines later, and a
            # per-line split would print the asterisks literally.
            buf = [line[2:].strip()]
            j = i + 1
            while j < n and md[j].startswith(">"):
                buf.append(md[j].lstrip(">").strip())
                j += 1
            write_rich(pdf, " ".join(x for x in buf if x), size=9.5, indent=5)
            i = j
            continue
        elif re.match(r"^\s*[*-]\s+", line):
            buf = [re.sub(r"^\s*[*-]\s+", "", line)]
            j = i + 1
            while (j < n and md[j].startswith("  ") and md[j].strip()
                   and not re.match(r"^\s*[*-]\s+", md[j])):
                buf.append(md[j].strip())
                j += 1
            write_rich(pdf, "\u2022  " + " ".join(buf), indent=3)
            i = j
            continue
        elif line.strip() == "---":
            pdf.ln(1.5)
            pdf.set_draw_color(*RULE)
            pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
            pdf.ln(3)
        elif line.strip() == "":
            pdf.ln(2)
        else:
            buf = [line]
            j = i + 1
            while j < n and md[j].strip() and not re.match(
                    r"^(#|>|\s*[*-]\s|```|\s*\|)", md[j]) and md[j].strip() != "---":
                buf.append(md[j])
                j += 1
            write_rich(pdf, " ".join(x.strip() for x in buf))
            i = j
            continue
        i += 1

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(OUT))
    kb = OUT.stat().st_size / 1024
    print(f"wrote {OUT.relative_to(ROOT)}  ({kb:.0f} KB, {pdf.page_no()} pages)")
    if kb > 20 * 1024:
        print("WARNING: over the 20 MB submission cap")
    return 0


if __name__ == "__main__":
    sys.exit(build())
