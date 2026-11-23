"""Generate the tiny fixture files in tests/fixtures/.

Run once (or after changing it):  .venv/bin/python tests/make_fixtures.py
The generated files are committed so tests don't depend on this script.
"""

from pathlib import Path

import openpyxl
from docx import Document

FIXTURES = Path(__file__).parent / "fixtures"


def make_pdf(path: Path, pages: list[str]) -> None:
    """Write a minimal text PDF by hand (avoids adding a PDF-writing dependency)."""
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        None,  # pages object, filled in below once we know the page ids
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    page_ids = []
    for text in pages:
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
        content_id = len(objects)
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>"
        )
        page_ids.append(len(objects))
    kids = " ".join(f"{i} 0 R" for i in page_ids)
    objects[1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>"

    out = b"%PDF-1.4\n"
    offsets = []
    for i, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{obj}\nendobj\n".encode("latin-1")
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(out)


def make_docx(path: Path) -> None:
    doc = Document()
    doc.add_heading("Test Handbook", level=0)
    doc.add_paragraph("Intro paragraph before any heading.")
    doc.add_heading("Leave Policy", level=1)
    doc.add_paragraph("Employees get 25 days of leave.")
    doc.add_heading("Allowances", level=1)
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Item", "Amount"
    table.cell(1, 0).text, table.cell(1, 1).text = "Phone", "AED 200"
    doc.save(path)


def make_xlsx(path: Path) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sales"
    ws.append(["Region", "Revenue"])
    for region, revenue in [("UAE", 10), ("KSA", 20), ("Oman", 5)]:
        ws.append([region, revenue])
    ws2 = wb.create_sheet("Empty")
    ws2.append([None, None])
    wb.save(path)


def main() -> None:
    FIXTURES.mkdir(exist_ok=True)
    make_pdf(FIXTURES / "sample.pdf", ["First page about revenue.", "Second page about risks."])
    make_docx(FIXTURES / "sample.docx")
    make_xlsx(FIXTURES / "sample.xlsx")
    (FIXTURES / "sample.csv").write_text("Name,Score\nAna,90\nBen,85\n")
    (FIXTURES / "sample.md").write_text("Intro line.\n\n# Goals\nShip v1.\n\n## Risks\nTime.\n")
    (FIXTURES / "sample.txt").write_text("Just some plain notes.\n")
    print(f"Fixtures written to {FIXTURES}")


if __name__ == "__main__":
    main()
