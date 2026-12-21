"""Create a verified three-page copy from the editable Word companion's content."""

from html import escape

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph
import pymupdf

from ortam_olc import HERE
from rapor_ornekleri import EXAMPLE_NAME


CSS = """
@page { margin: 0; }
body { color: #191c20; font-family: serif; font-size: 11pt; line-height: 1.2; }
h1 { color: #151515; font-size: 17pt; margin: 0 0 8pt; line-height: 1.15; }
p { margin: 0 0 7pt; }
img { display: block; width: 100%; }
.caption { font-size: 9.5pt; font-style: italic; color: #34383c; }
table { width: 447pt; border-collapse: collapse; font-size: 10pt; margin: 0 0 10pt; }
td, th { border: 1px solid #a9afb4; padding: 5pt 7pt; text-align: left; vertical-align: top; }
th { font-weight: bold; background-color: #edf0f2; }
.step { width: 116pt; min-width: 116pt; }
.value { width: 303pt; min-width: 303pt; }
"""


def word_pages(path, scratch):
    source = Document(path)
    pages = [[]]
    for element in source.element.body.iterchildren():
        if element.tag == qn("w:p"):
            paragraph = Paragraph(element, source)
            if any(el.get(qn("w:type")) == "page" for el in element.iter(qn("w:br"))):
                pages.append([])
                continue
            for blip in element.xpath(".//a:blip"):
                name = f"figure-{len(pages)}.png"
                (scratch / name).write_bytes(source.part.related_parts[blip.get(qn("r:embed"))].blob)
                pages[-1].append(f'<p><img src="{name}" alt="Uygulama kareleri"></p>')
            if paragraph.text:
                tag = "h1" if paragraph.style.name == "Title" else "p"
                cls = ' class="caption"' if paragraph.style.name == "Caption" else ""
                pages[-1].append(f"<{tag}{cls}>{escape(paragraph.text)}</{tag}>")
        elif element.tag == qn("w:tbl"):
            table = Table(element, source)
            rows = []
            for i, row in enumerate(table.rows):
                tag = "th" if i == 0 else "td"
                first, second = [escape(cell.text) for cell in row.cells]
                rows.append(f'<tr><{tag} class="step" width="116">{first}</{tag}>'
                            f'<{tag} class="value" width="303">{second}</{tag}></tr>')
            pages[-1].append('<table><colgroup><col width="116"><col width="303"></colgroup>'
                             + "".join(rows) + "</table>")
    if len(pages) != 3 or any(sum("<h1>" in p for p in page) != 1 for page in pages):
        raise ValueError("Expected one example per page in the Word document.")
    return ["".join(page) for page in pages]


def main():
    root = HERE / "ornekler"
    scratch = HERE / "onizleme" / "belge"
    scratch.mkdir(exist_ok=True)
    pages = word_pages(root / f"{EXAMPLE_NAME}.docx", scratch)
    target = root / f"{EXAMPLE_NAME}.pdf"
    pdf = pymupdf.open()
    archive = pymupdf.Archive(str(scratch))
    for i, html in enumerate(pages, 1):
        page = pdf.new_page(width=595.28, height=841.89)
        area = pymupdf.Rect(70.86, 65.2, 524.42, 775.0)
        spare, scale = page.insert_htmlbox(area, html, css=CSS, archive=archive, scale_low=1)
        if spare < 0 or scale != 1 or len(page.get_images()) != 1 or len(page.get_text()) < 450:
            raise ValueError(f"Example page {i} failed layout checks ({spare}, {scale}).")
        page.get_pixmap(dpi=120).save(scratch / f"page-{i}.png")
    pdf.save(target, garbage=4, deflate=True)
    pdf.close()


if __name__ == "__main__":
    main()
