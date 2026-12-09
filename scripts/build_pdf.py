"""Build the report, slides and unsigned contribution form from project files.

Original code prepared with OpenAI tools, 2026-12-09. ReportLab handles PDF
layout; the numerical inputs come from saved simulation outputs, not this file.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import re

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, PageBreak, Image, Table, TableStyle,
    KeepTogether, HRFlowable,
)

ROOT = Path(__file__).resolve().parents[1]
INK = colors.HexColor("#172936")
ACCENT = colors.HexColor("#236875")
GREY = colors.HexColor("#60717a")


def fonts():
    candidates = [
        (Path("/System/Library/Fonts/Supplemental"), "Times New Roman.ttf", "Times New Roman Bold.ttf", "Times New Roman Italic.ttf"),
        (Path("/usr/share/fonts/truetype/dejavu"), "DejaVuSerif.ttf", "DejaVuSerif-Bold.ttf", "DejaVuSerif-Italic.ttf"),
    ]
    for folder, regular, bold, italic in candidates:
        if (folder / regular).exists():
            for name, file in (("Body", regular), ("BodyBold", bold), ("BodyItalic", italic)):
                pdfmetrics.registerFont(TTFont(name, str(folder / file)))
            pdfmetrics.registerFontFamily("Body", normal="Body", bold="BodyBold", italic="BodyItalic", boldItalic="BodyBold")
            return
    raise RuntimeError("A Unicode serif font is required. Install DejaVu Serif or provide Times New Roman.")


def styles():
    return {
        "body": ParagraphStyle("body", fontName="Body", fontSize=11, leading=15, spaceAfter=8, textColor=INK),
        "reference": ParagraphStyle("reference", fontName="Body", fontSize=10.5, leading=13.5, spaceAfter=6, textColor=INK),
        "small": ParagraphStyle("small", fontName="Body", fontSize=9, leading=12, spaceAfter=5, textColor=GREY),
        "caption": ParagraphStyle("caption", fontName="BodyItalic", fontSize=9.5, leading=12, spaceAfter=13, textColor=INK),
        "h1": ParagraphStyle("h1", fontName="BodyBold", fontSize=17, leading=21, spaceBefore=15, spaceAfter=10, textColor=INK, keepWithNext=True),
        "h2": ParagraphStyle("h2", fontName="BodyBold", fontSize=13, leading=17, spaceBefore=11, spaceAfter=7, textColor=INK, keepWithNext=True),
        "cell": ParagraphStyle("cell", fontName="Body", fontSize=9, leading=11, textColor=INK),
        "title": ParagraphStyle("title", fontName="BodyBold", fontSize=25, leading=30, spaceAfter=20, textColor=INK),
        "subtitle": ParagraphStyle("subtitle", fontName="Body", fontSize=13, leading=18, spaceAfter=17, textColor=INK),
    }


def inline(text):
    text = html.escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`([^`]+)`", r"<font size='9'>\1</font>", text)
    text = re.sub(r"\[([^]]+)\]\((https?://[^)]+)\)", r"<link href='\2' color='#236875'>\1</link>", text)
    return text


def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#d0d6db"))
    canvas.line(44, 34, A4[0] - 44, 34)
    canvas.setFont("Body", 8)
    canvas.setFillColor(GREY)
    canvas.drawString(44, 22, "Память волатильности и дельта-хеджирование")
    canvas.drawRightString(A4[0] - 44, 22, str(doc.page))
    canvas.restoreState()


def md_blocks(path, width, st):
    lines = path.read_text(encoding="utf-8").splitlines()
    blocks, paragraph = [], []

    def flush():
        if paragraph:
            text = " ".join(paragraph)
            style = st["reference"] if re.match(r"^\[\d+\] ", text) else st["body"]
            blocks.append(Paragraph(inline(text), style))
            paragraph.clear()

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            flush(); i += 1; continue
        if line == "---page---":
            flush(); blocks.append(PageBreak()); i += 1; continue
        if line.startswith("#"):
            flush()
            level = len(line) - len(line.lstrip("#"))
            blocks.append(Paragraph(inline(line.lstrip("# ")), st["h1" if level <= 2 else "h2"]))
            i += 1; continue
        match = re.fullmatch(r"!\[([^]]*)\]\(([^)]+)\)", line)
        if match:
            flush()
            image_path = (path.parent / match.group(2)).resolve()
            picture = Image(str(image_path))
            factor = min(width / picture.imageWidth, 330 / picture.imageHeight)
            picture.drawWidth = picture.imageWidth * factor
            picture.drawHeight = picture.imageHeight * factor
            blocks.append(KeepTogether([picture, Spacer(1, 5), Paragraph(inline(match.group(1)), st["caption"])]))
            i += 1; continue
        if line.startswith("|"):
            flush(); rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [x.strip() for x in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", x.replace(" ", "")) for x in cells):
                    rows.append(cells)
                i += 1
            ncols = len(rows[0])
            widths = [width / ncols] * ncols
            if ncols > 2:
                widths = [width * .34] + [width * .66 / (ncols - 1)] * (ncols - 1)
            if ncols == 6 and rows[0][0] == "Гипотеза":
                proportions = ([.10, .12, .25, .25, .12, .16]
                               if "bootstrap" in " ".join(rows[0])
                               else [.10, .14, .28, .16, .16, .16])
                widths = [width * value for value in proportions]
            data = [[Paragraph(inline(c), st["cell"]) for c in row] for row in rows]
            tab = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
            tab.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef0")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LINEBELOW", (0, 0), (-1, 0), .7, ACCENT),
                ("LINEBELOW", (0, 1), (-1, -1), .25, colors.HexColor("#d5dde0")),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]))
            if len(rows) <= 7:
                blocks.append(KeepTogether([tab, Spacer(1, 10)]))
            else:
                blocks.extend([tab, Spacer(1, 10)])
            continue
        if line.startswith("- "):
            flush(); blocks.append(Paragraph("• " + inline(line[2:]), st["body"])); i += 1; continue
        paragraph.append(line); i += 1
    flush()
    return blocks


def build_report(source, target, project):
    st = styles()
    doc = SimpleDocTemplate(str(target), pagesize=A4, rightMargin=44, leftMargin=44, topMargin=43, bottomMargin=48,
                            title=project["title"], author=", ".join(project["authors"]))
    blocks = [Paragraph(project["institution"], st["subtitle"]), Spacer(1, 35),
              Paragraph("Длина памяти волатильности<br/>и дельта-хеджирование", st["title"]),
              Paragraph(project["title"], st["subtitle"]),
              HRFlowable(width="100%", thickness=1, color=ACCENT), Spacer(1, 30),
              Paragraph("Проект по финансовой математике", st["subtitle"]),
              Paragraph("<br/>".join(project["authors"]), st["subtitle"]), Spacer(1, 95),
              Paragraph("Декабрь 2026", st["subtitle"]),
              Paragraph("Код, исходные параметры и воспроизводимые результаты:<br/><link href='" + project["repository"] + "'>" + project["repository"] + "</link>", st["small"]),
              PageBreak()]
    blocks += md_blocks(source, A4[0] - 88, st)
    doc.build(blocks, onFirstPage=footer, onLaterPages=footer)


def build_contribution(target, project):
    st = styles()
    doc = SimpleDocTemplate(str(target), pagesize=A4, leftMargin=44, rightMargin=44, topMargin=42, bottomMargin=42)
    blocks = [Paragraph("Заявление о вкладе участников", st["h1"]),
              Paragraph(project["title"], st["body"]),
              Paragraph("Бланк для заполнения и подписания участниками. Вписываются только фактически выполненные работы и соответствующие коммиты. Этот документ не утверждает, что перечисленные действия уже выполнены конкретным участником.", st["small"])]
    for author in project["authors"]:
        blocks.extend([Spacer(1, 10), Paragraph(author, st["h2"]),
                       Paragraph("Выполненная работа: __________________________________________________<br/>____________________________________________________________________<br/>____________________________________________________________________", st["body"]),
                       Paragraph("Коммиты / разделы / проверенные результаты: ___________________________<br/>____________________________________________________________________", st["body"]),
                       Paragraph("Подпись: ________________________ Дата: ________________________", st["body"])])
    blocks.extend([Spacer(1, 12), Paragraph("Использованные инструменты", st["h2"]),
                   Paragraph("Первоначальная реализация и часть материалов подготовлены с помощью ИИ от OpenAI. Источники и использование генерации отмечены в коде и SOURCE_NOTES.md. Участники указывают собственную проверку, исправления, эксперименты и интерпретацию; автоматически созданная история не заменяет личного вклада.", st["body"])])
    doc.build(blocks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=ROOT / "docs/report.md")
    parser.add_argument("--out", type=Path, default=ROOT / "deliverables")
    args = parser.parse_args()
    fonts(); args.out.mkdir(parents=True, exist_ok=True)
    project = json.loads((ROOT / "project.json").read_text(encoding="utf-8"))
    build_report(args.source, args.out / "report.pdf", project)
    build_contribution(args.out / "contributions-to-sign.pdf", project)
    print(args.out)


if __name__ == "__main__":
    main()
