"""Generators for the test files the extractor tests need.

Built at test time rather than committed as binaries: a repository should not
carry opaque multi-megabyte samples that nobody can review in a diff, and a
generated fixture states its own intent - "a PDF with a running header on every
page" is clearer as ten lines of reportlab than as a file called header.pdf.
"""

from __future__ import annotations

import csv
import io

from docx import Document as new_docx
from docx.shared import Pt
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

PAGE_WIDTH, PAGE_HEIGHT = A4


def pdf_with_running_header_and_footer(
    pages: int = 4,
    header: str = "Sunrise Institute of Technology",
    footer_prefix: str = "Page",
) -> bytes:
    """A multi-page PDF with the same header and footer on every page.

    The body text differs per page so that only the header/footer repeat - which
    is exactly what the repeated-line detector has to notice.
    """
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    for page in range(1, pages + 1):
        pdf.setFont("Helvetica", 9)
        pdf.drawString(72, PAGE_HEIGHT - 36, header)
        pdf.drawString(72, 36, f"{footer_prefix} {page} of {pages}")

        pdf.setFont("Helvetica", 12)
        pdf.drawString(72, PAGE_HEIGHT - 120, f"Body paragraph number {page} begins here.")
        pdf.drawString(
            72, PAGE_HEIGHT - 140, f"It continues with content unique to page {page} only."
        )
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def pdf_with_hyphenated_break(word_before: str = "admis", word_after: str = "sion") -> bytes:
    """A PDF where one word is split across two lines by a hyphen."""
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    pdf.setFont("Helvetica", 12)
    pdf.drawString(72, PAGE_HEIGHT - 100, f"Students must complete the {word_before}-")
    pdf.drawString(72, PAGE_HEIGHT - 120, f"{word_after} form before the deadline.")
    pdf.drawString(72, PAGE_HEIGHT - 160, "A second sentence keeps the page above the scan check.")
    pdf.drawString(72, PAGE_HEIGHT - 180, "And a third one, so the page clearly has a text layer.")
    pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def pdf_with_table(
    rows: list[list[str]] | None = None, intro: str = "Our course fees are listed below."
) -> bytes:
    """A PDF containing a ruled table plus prose above it.

    Drawn with explicit grid lines so pdfplumber's ruling-based detection finds
    it, which is what a real exported document looks like.
    """
    data = rows or [
        ["Course", "Fees", "Duration"],
        ["Full Stack Java", "45000", "6 months"],
        ["Data Science", "55000", "8 months"],
        ["Digital Marketing", "25000", "3 months"],
    ]

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    pdf.setFont("Helvetica", 12)
    pdf.drawString(72, PAGE_HEIGHT - 90, intro)
    pdf.drawString(72, PAGE_HEIGHT - 110, "Please read the refund policy before enrolling.")

    # Grid geometry.
    left = 72.0
    top = PAGE_HEIGHT - 160
    row_height = 24.0
    col_widths = [160.0, 90.0, 110.0]
    total_width = sum(col_widths)

    pdf.setFont("Helvetica", 10)
    for row_index, row in enumerate(data):
        y = top - row_index * row_height
        x = left
        for col_index, cell in enumerate(row):
            pdf.drawString(x + 4, y - 16, cell)
            x += col_widths[col_index]

    # Horizontal rules.
    for row_index in range(len(data) + 1):
        y = top - row_index * row_height
        pdf.line(left, y, left + total_width, y)
    # Vertical rules.
    x = left
    for width in [0.0, *col_widths]:
        x += width
        pdf.line(x, top, x, top - len(data) * row_height)

    pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def pdf_image_only(pages: int = 2) -> bytes:
    """A PDF with no text layer at all: drawn rectangles only.

    This is what a scan looks like to an extractor - pages that render fine and
    yield nothing.
    """
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    for _ in range(pages):
        pdf.rect(72, 200, 400, 400, stroke=1, fill=0)
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def docx_interleaved() -> bytes:
    """A DOCX whose body is heading / paragraph / table / paragraph / list.

    Order is the point: python-docx's `paragraphs` and `tables` lists would report
    the table last, so this fixture fails any extractor that uses them.
    """
    document = new_docx()
    document.add_heading("Courses", level=1)
    document.add_paragraph("We offer the following programmes for the 2026 intake.")

    table = document.add_table(rows=3, cols=2)
    table.cell(0, 0).text = "Course"
    table.cell(0, 1).text = "Fees"
    table.cell(1, 0).text = "Full Stack Java"
    table.cell(1, 1).text = "45000"
    table.cell(2, 0).text = "Data Science"
    table.cell(2, 1).text = "55000"

    document.add_paragraph("Fees may be paid in three instalments.")

    document.add_heading("Admissions", level=2)
    document.add_paragraph("Bring the following documents:", style="Normal")
    for item in ("Class 12 marksheet", "Aadhaar card", "Two photographs"):
        document.add_paragraph(item, style="List Bullet")

    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def docx_with_nested_headings() -> bytes:
    """Headings three deep, for heading_path assertions."""
    document = new_docx()
    document.add_heading("Courses", level=1)
    document.add_heading("Full Stack Java", level=2)
    document.add_heading("Fees", level=3)
    document.add_paragraph(
        "The total fee for the Full Stack Java programme is 45000 rupees, "
        "payable in three instalments across the six month duration."
    )
    document.add_heading("Data Science", level=2)
    document.add_paragraph("The Data Science programme costs 55000 rupees over eight months.")

    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def docx_long_prose(paragraphs: int = 12, sentences: int = 8) -> bytes:
    """Enough prose to force several chunks under one heading."""
    document = new_docx()
    document.add_heading("Prospectus", level=1)
    style = document.styles["Normal"]
    style.font.size = Pt(11)
    for index in range(paragraphs):
        body = " ".join(
            f"This is sentence {n} of paragraph {index}, written to occupy a "
            f"predictable number of tokens in the chunker."
            for n in range(sentences)
        )
        document.add_paragraph(body)

    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def csv_courses(rows: int = 4) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["Course", "Fees", "Duration"])
    for index in range(rows):
        writer.writerow([f"Course {index}", str(10000 + index * 1000), f"{index + 1} months"])
    return buffer.getvalue().encode("utf-8")


def text_hindi_utf8() -> bytes:
    """Devanagari text, UTF-8. Decoding this wrongly produces mojibake or an
    exception, so it is the sharpest possible encoding test."""
    return (
        "प्रवेश प्रक्रिया\n\n"
        "हमारे संस्थान में प्रवेश के लिए आवेदन करें। "
        "कक्षा बारहवीं की अंकतालिका आवश्यक है।\n\n"
        "शुल्क: 45000 रुपये\n"
    ).encode()


def text_windows_1252() -> bytes:
    """Windows-1252 text with bytes that are INVALID UTF-8.

    The smart quotes and the en dash are the giveaway: 0x91/0x92/0x96 are
    undefined in UTF-8, so a naive utf-8 decode raises rather than guessing.
    """
    return (
        "Principal\u2019s message\r\n\r\n"
        "Welcome to our institute \u2013 we are \u201cproud\u201d of our results.\r\n"
    ).encode("windows-1252")


def markdown_document() -> bytes:
    return (
        b"# Sunrise Institute\n\n"
        b"An introduction to the institute.\n\n"
        b"## Courses\n\n"
        b"We offer several programmes.\n\n"
        b"### Fees\n\n"
        b"- Full Stack Java: 45000\n"
        b"- Data Science: 55000\n"
    )


def windows_exe_bytes() -> bytes:
    """The leading bytes of a Windows executable (MZ header).

    Renamed to .pdf by the test, this is the canonical "extension is a lie" case.
    """
    return b"MZ\x90\x00\x03\x00\x00\x00\x04\x00\x00\x00\xff\xff\x00\x00" + b"\x00" * 256


def pdf_with_reversed_table_headers() -> bytes:
    """An approval table whose column headers come out backwards.

    Modelled on a real file: `AII_EOA_Approval_2026.pdf` on a college website put
    its rotated column headers through extraction as `emiT traP/lluF`,
    `devorppA ekatnI` and `noitaroballoC ngieroF`. The header cells are written
    reversed and the body is written normally, because that is exactly the shape
    the extractor sees - one column of a table backwards, everything else fine.
    """
    data = [
        # "Course", "Full/Part Time", "Intake Approved", "Foreign Collaboration"
        ["Course", "emiT traP/lluF", "devorppA ekatnI", "noitaroballoC ngieroF"],
        ["Computer Engineering", "Full Time", "180", "No"],
        ["Information Technology", "Full Time", "120", "No"],
    ]

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    pdf.setFont("Helvetica", 12)
    pdf.drawString(
        72,
        PAGE_HEIGHT - 90,
        "Extension of approval granted to the institute for the academic year.",
    )
    pdf.drawString(
        72,
        PAGE_HEIGHT - 110,
        "The sanctioned intake for each programme is shown in the table below.",
    )

    left = 60.0
    top = PAGE_HEIGHT - 160
    row_height = 26.0
    col_widths = [140.0, 110.0, 110.0, 130.0]
    total_width = sum(col_widths)

    pdf.setFont("Helvetica", 9)
    for row_index, row in enumerate(data):
        y = top - row_index * row_height
        x = left
        for col_index, cell in enumerate(row):
            pdf.drawString(x + 3, y - 17, cell)
            x += col_widths[col_index]

    for row_index in range(len(data) + 1):
        y = top - row_index * row_height
        pdf.line(left, y, left + total_width, y)
    x = left
    for width in [0.0, *col_widths]:
        x += width
        pdf.line(x, top, x, top - len(data) * row_height)

    pdf.showPage()
    pdf.save()
    return buffer.getvalue()
