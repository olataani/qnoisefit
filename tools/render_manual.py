"""Render the maintained Markdown manual into a deterministic, paginated PDF."""
import hashlib
import html
import json
from pathlib import Path
import re
import textwrap

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Preformatted, PageBreak, KeepTogether
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]


def inline(text):
    text = html.escape(text)
    # DOI suffixes can contain balanced parentheses, as in the Kumaraswamy DOI.
    text = re.sub(r'\[([^\]]+)\]\((https://doi\.org/(?:[^()]|\([^()]*\))+)\)',
                  r'<link href="\2" color="#153E5C">\1</link>', text)
    text = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', r'\1 (\2)', text)
    text = re.sub(r'`([^`]+)`', r'<font name="Courier">\1</font>', text)
    text = re.sub(r'\*\*([^*]+)\*\*', r'<b>\1</b>', text)
    pieces = re.split(r'(<font name="Courier">.*?</font>)', text)
    return ''.join(piece if piece.startswith('<font ') else
                   re.sub(r'(?<!\*)\*([^*]+)\*(?!\*)', r'<i>\1</i>', piece)
                   for piece in pieces)


def page(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor('#CBD5E1'))
    canvas.line(doc.leftMargin, 755, 612-doc.rightMargin, 755)
    canvas.setFont('Helvetica', 8)
    canvas.setFillColor(colors.HexColor('#475569'))
    canvas.drawString(doc.leftMargin, 765, 'QNOISEFIT 0.3.0  /  USER MANUAL')
    canvas.drawString(doc.leftMargin, 28, "Ola Al-Ta'ani")
    canvas.drawRightString(612-doc.rightMargin, 28, str(doc.page))
    canvas.restoreState()


class DeterministicCanvas(Canvas):
    def __init__(self, *args, **kwargs):
        kwargs['invariant'] = 1
        super().__init__(*args, **kwargs)


def main():
    source = ROOT/'docs/USER_MANUAL.md'
    destination = ROOT/'docs/USER_MANUAL.pdf'
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='ManualBody', fontName='Helvetica', fontSize=10,
                             leading=14, spaceAfter=8, alignment=TA_LEFT))
    styles.add(ParagraphStyle(name='ManualCode', fontName='Courier', fontSize=8.1,
                             leading=10.5, spaceBefore=5, spaceAfter=10,
                             backColor=colors.HexColor('#F1F5F9'), borderPadding=7))
    for name in ('Title', 'Heading1', 'Heading2'):
        styles[name].textColor = colors.HexColor('#153E5C')
        styles[name].keepWithNext = True
    story, paragraph, code, in_code = [], [], [], False
    def flush():
        if paragraph:
            story.append(Paragraph(inline(' '.join(paragraph)), styles['ManualBody']))
            paragraph.clear()
    for line in source.read_text(encoding='utf-8').splitlines():
        if line.startswith('```'):
            flush()
            if in_code:
                wrapped = '\n'.join('\n'.join(textwrap.wrap(s, width=91,
                    subsequent_indent='    ', replace_whitespace=False, drop_whitespace=False)) if s else '' for s in code)
                story.append(Preformatted(wrapped, styles['ManualCode']))
                code = []
            in_code = not in_code
        elif in_code: code.append(line)
        elif line.startswith('# '):
            flush(); story.append(Spacer(1, 65)); story.append(Paragraph(inline(line[2:]), styles['Title']))
        elif line.startswith('## '):
            flush(); story.append(PageBreak()); story.append(Paragraph(inline(line[3:]), styles['Heading1']))
        elif line.startswith('### '):
            flush(); story.append(Paragraph(inline(line[4:]), styles['Heading2']))
        elif not line.strip(): flush()
        elif line.startswith('- '):
            flush(); paragraph.append(line)
        else: paragraph.append(line)
    flush()
    document = SimpleDocTemplate(str(destination), pagesize=(612, 792),
        leftMargin=45, rightMargin=45, topMargin=52, bottomMargin=45,
        title='QNoiseFit 0.3.0 User Manual', author="Ola Al-Ta'ani")
    document.build(story, onFirstPage=page, onLaterPages=page, canvasmaker=DeterministicCanvas)
    reader = PdfReader(destination)
    extracted = '\n'.join(p.extract_text() for p in reader.pages)
    for number in range(1, 17):
        if not re.search(r'\b'+str(number)+r'\. ', extracted):
            raise RuntimeError('Missing manual section '+str(number))
    payload = destination.read_bytes()
    manifest = {'schema': 1, 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'pages': len(reader.pages), 'files': {'docs/USER_MANUAL.pdf': {
            'sha256': hashlib.sha256(payload).hexdigest(), 'bytes': len(payload),
            'origin': 'Rendered locally from docs/USER_MANUAL.md by tools/render_manual.py'}}}
    (ROOT/'tools/release_assets.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8', newline='\n')
    print(f'PASS: rendered {len(reader.pages)} pages; {len(payload)} bytes')


if __name__ == '__main__': main()
