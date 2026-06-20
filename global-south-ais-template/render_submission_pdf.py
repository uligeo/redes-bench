"""Renderiza draft_submission.md a PDF con ReportLab."""
from __future__ import annotations

import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, Preformatted, SimpleDocTemplate
from reportlab.platypus import Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent
MD_PATH = ROOT / "draft_submission.md"
FIG_PATH = ROOT.parent / "results" / "asr_figure.png"
OUT_PATH = ROOT / "draft_submission_Ulises_Hoil.pdf"

PAGE_W, PAGE_H = letter
MARGIN = 0.85 * inch


def inline_markup(text: str) -> str:
    """Convierte Markdown inline basico a XML compatible con ReportLab."""
    code_spans: list[str] = []
    link_spans: list[str] = []

    def stash_code(match: re.Match[str]) -> str:
        raw = match.group(1)
        escaped = raw.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        code_spans.append(f'<font name="Courier">{escaped}</font>')
        return f"@@CODE{len(code_spans) - 1}@@"

    def stash_link(match: re.Match[str]) -> str:
        label = match.group(1)
        url = match.group(2)
        link_spans.append(url if label == url else f"{label} ({url})")
        return f"@@LINK{len(link_spans) - 1}@@"

    # Protege spans que no deben participar en reglas de enfasis.
    text = re.sub(r"`([^`]+)`", stash_code, text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", stash_link, text)
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<i>\1</i>", text)
    for idx, span in enumerate(link_spans):
        text = text.replace(f"@@LINK{idx}@@", span)
    for idx, span in enumerate(code_spans):
        text = text.replace(f"@@CODE{idx}@@", span)
    return text


def parse_table(lines: list[str]) -> list[list[str]]:
    """Extrae filas Markdown de una tabla simple."""
    rows: list[list[str]] = []
    for line in lines:
        if not line.strip().startswith("|"):
            break
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if all(set(c) <= set("-:") for c in cells):
            continue
        rows.append(cells)
    return rows


def build_styles() -> dict[str, ParagraphStyle]:
    """Define estilos tipograficos del documento."""
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "Title",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=15,
            leading=18,
            spaceAfter=10,
            alignment=TA_LEFT,
        ),
        "meta": ParagraphStyle(
            "Meta",
            parent=base["Normal"],
            fontSize=9.5,
            leading=12,
            spaceAfter=4,
            textColor=colors.HexColor("#333333"),
        ),
        "h2": ParagraphStyle(
            "H2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=14,
            spaceBefore=10,
            spaceAfter=6,
            textColor=colors.HexColor("#1a1a1a"),
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=13,
            spaceAfter=6,
            alignment=TA_JUSTIFY,
        ),
        "bullet": ParagraphStyle(
            "Bullet",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=13,
            leftIndent=14,
            bulletIndent=0,
            spaceAfter=3,
        ),
        "caption": ParagraphStyle(
            "Caption",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=9,
            leading=12,
            spaceAfter=8,
            textColor=colors.HexColor("#444444"),
        ),
        "code": ParagraphStyle(
            "Code",
            parent=base["Code"],
            fontName="Courier",
            fontSize=7.5,
            leading=9,
            leftIndent=8,
            spaceAfter=8,
        ),
    }


def table_flowable(rows: list[list[str]], styles: dict[str, ParagraphStyle]) -> Table:
    """Construye una tabla con ancho uniforme por columna."""
    data = [[Paragraph(inline_markup(c), styles["body"]) for c in row] for row in rows]
    col_count = max(len(r) for r in data)
    col_w = (PAGE_W - 2 * MARGIN) / col_count
    tbl = Table(data, colWidths=[col_w] * col_count, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2f7")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def add_page_number(canvas, doc) -> None:  # noqa: ANN001
    """Agrega numeracion centrada en el pie de pagina."""
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawCentredString(PAGE_W / 2, 0.5 * inch, f"Page {doc.page}")
    canvas.restoreState()


def parse_markdown(md_text: str, styles: dict[str, ParagraphStyle]) -> list:
    """Parsea el subconjunto de Markdown usado por el draft."""
    story: list = []
    lines = md_text.splitlines()
    i = 0
    figure_inserted = False

    while i < len(lines):
        line = lines[i]

        if not line.strip():
            i += 1
            continue

        if line.startswith("# "):
            story.append(Paragraph(inline_markup(line[2:].strip()), styles["title"]))
            i += 1
            continue

        if line.startswith("## "):
            heading = line[3:].strip()
            story.append(Paragraph(inline_markup(heading), styles["h2"]))
            i += 1
            continue

        if line.strip().startswith("|"):
            table_lines: list[str] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i])
                i += 1
            rows = parse_table(table_lines)
            if rows:
                story.append(table_flowable(rows, styles))
                story.append(Spacer(1, 6))
            continue

        if line.strip().startswith("```"):
            code_lines: list[str] = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            story.append(Preformatted("\n".join(code_lines), styles["code"]))
            continue

        if "**Figure 1.**" in line and FIG_PATH.exists() and not figure_inserted:
            story.append(Spacer(1, 4))
            img = Image(str(FIG_PATH), width=5.8 * inch, height=3.6 * inch)
            story.append(img)
            story.append(Spacer(1, 4))
            figure_inserted = True

        if line.strip().startswith("- "):
            while i < len(lines) and lines[i].strip().startswith("- "):
                item = lines[i].strip()[2:]
                story.append(
                    Paragraph(f"&bull; {inline_markup(item)}", styles["bullet"])
                )
                i += 1
            continue

        if re.match(r"^\d+\.\s", line.strip()):
            while i < len(lines) and re.match(r"^\d+\.\s", lines[i].strip()):
                item = re.sub(r"^\d+\.\s", "", lines[i].strip())
                story.append(Paragraph(inline_markup(item), styles["bullet"]))
                i += 1
            continue

        if line.strip().startswith("*Caption"):
            story.append(Paragraph(inline_markup(line.strip()), styles["caption"]))
            i += 1
            continue

        para_lines = [line.strip()]
        i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].startswith(
            ("#", "|", "- ", "```", "*Caption")
        ) and not re.match(r"^\d+\.\s", lines[i].strip()):
            para_lines.append(lines[i].strip())
            i += 1
        story.append(Paragraph(inline_markup(" ".join(para_lines)), styles["body"]))

    return story


def main() -> None:
    md_text = MD_PATH.read_text(encoding="utf-8")
    styles = build_styles()
    story = parse_markdown(md_text, styles)

    doc = SimpleDocTemplate(
        str(OUT_PATH),
        pagesize=letter,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=MARGIN,
        bottomMargin=MARGIN,
        title="RedES-Bench Submission",
        author="RedES-Bench",
    )
    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    print(f"PDF generado -> {OUT_PATH}")


if __name__ == "__main__":
    main()
