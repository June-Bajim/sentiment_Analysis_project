from io import BytesIO
import re
from xml.sax.saxutils import escape

from flask import send_file
from analysis_service import LABELS


def summary(data):
    yield ["Senti | Batch report"]
    yield ["Reviews",len(data["results"])]
    yield ["Uncertain",sum(r.get("status")=="uncertain" for r in data["results"])]
    for label in LABELS:
        yield [label.title(), data["counts"].get(label,0)]
    evaluation = data["evaluation"]
    if evaluation:
        yield ["Labeled", evaluation["total"]]
        yield ["Accuracy", f"{evaluation['correct']/evaluation['total']:.1%}"]
        yield ["Macro F1", round(evaluation["report"]["macro avg"]["f1-score"],3)]
    yield ["Recommended actions | Check the supporting rows"]
    for item in data["recommendations"]:
        yield [item["topic"],item["action"],"Rows " + ", ".join(map(str,item["rows"][:20]))]
    if not data["recommendations"]:
        yield ["No negative signals detected."]


def spreadsheet(data, stream):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter
    book = Workbook()
    sheet = book.active
    sheet.title = "Summary"
    for row in summary(data):
        sheet.append(row)
    detail = book.create_sheet("Reviews")
    detail.append(["ID","Content","Expected","Final","Confidence (%)","Base","Transformer",
                   "Status","Decision","Aspects","Emotions","Base terms"])
    for i,r in enumerate(data["results"],1):
        detail.append([i,re.sub(r"[\x00-\x1f]", " ", r["review"]),r["expected"],r["sentiment"],
                       r["confidence"], r["base"],r["transformer"],r.get("status"),r["reason"],", ".join(r["topics"]),
                       ", ".join(r["emotions"]),", ".join(r.get("terms",[]))])
        detail.cell(i+1,2).data_type = "s"
    detail.auto_filter.ref = detail.dimensions
    for ws in book:
        ws.freeze_panes = "B2"
        for i in range(1,ws.max_column+1):
            ws.column_dimensions[get_column_letter(i)].width = 64 if i==2 else 28
        for row in ws:
            for cell in row:
                cell.alignment = Alignment(wrap_text=True,vertical="top")
                if cell.row == 1:
                    cell.fill = PatternFill("solid",fgColor="172D4B")
                    cell.font = Font(color="FFFFFF",bold=True)
    book.save(stream)


def pdf(data, stream):
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    from reportlab.lib.styles import getSampleStyleSheet
    styles = getSampleStyleSheet()
    content = []
    for i,row in enumerate(summary(data)):
        content.append(Paragraph(escape(" | ".join(map(str,row))),styles["Title" if not i else "BodyText"]))
    content.append(Spacer(1,16))
    content.append(Paragraph("Review excerpts | First 220 characters",styles["Heading2"]))
    for i,r in enumerate(data["results"],1):
        text = f"{i}. {r['sentiment'].upper()} / {r.get('status','')} / expected {r['expected'] or 'unlabeled'}"
        content.append(Paragraph(text,styles["Heading3"]))
        excerpt = re.sub(r"[\x00-\x1f]", " ", r["review"][:220])
        content.append(Paragraph(escape(excerpt),styles["BodyText"]))
    SimpleDocTemplate(stream,title="Senti review report").build(content)


def generate(data, fmt):
    stream = BytesIO()
    (pdf if fmt == "pdf" else spreadsheet)(data,stream)
    stream.seek(0)
    return send_file(stream,as_attachment=True,download_name="senti-report."+fmt)
