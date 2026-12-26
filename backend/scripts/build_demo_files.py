"""Generates the demo DOCX and PDF from the content in this file.

The binaries are not committed: a .docx is a zip nobody can review in a diff, and
regenerating it from readable source means the demo data can be corrected like
code. Run via `make demo-load`, which builds them before loading.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Inside the container this is the bind mount; outside, the repo directory.
DEMO_DIR = Path(
    os.environ.get("DEMO_DATA_DIR")
    or (
        "/demo-data"
        if Path("/demo-data").is_dir()
        else Path(__file__).resolve().parents[2] / "demo-data"
    )
)

COURSES = [
    {
        "name": "Full Stack Java",
        "duration": "6 months",
        "fee": "45000",
        "eligibility": "Any graduate or final-year student with basic programming knowledge",
        "weekday": "Monday to Friday, 10:00 to 13:00",
        "weekend": "Saturday and Sunday, 10:00 to 14:00",
        "syllabus": (
            "Core Java, object-oriented design, Spring Boot, REST APIs, SQL and "
            "database design, HTML, CSS, JavaScript and React. The programme ends "
            "with a capstone project reviewed by a working practitioner."
        ),
    },
    {
        "name": "Data Science",
        "duration": "8 months",
        "fee": "55000",
        "eligibility": "A graduate degree in any discipline, with comfort in basic mathematics",
        "weekday": "Monday to Friday, 14:00 to 17:00",
        "weekend": "Saturday and Sunday, 15:00 to 19:00",
        "syllabus": (
            "Python, descriptive and inferential statistics, pandas and numpy, "
            "data visualisation, supervised and unsupervised machine learning, and "
            "a capstone on a real dataset."
        ),
    },
    {
        "name": "Python Programming",
        "duration": "3 months",
        "fee": "20000",
        "eligibility": "No prior requirement; beginners are welcome",
        "weekday": "Not available as a weekday batch",
        "weekend": "Saturday, 10:00 to 13:00",
        "syllabus": (
            "Python syntax, data structures, functions and modules, file handling, "
            "working with APIs, and automation scripting."
        ),
    },
    {
        "name": "Digital Marketing",
        "duration": "3 months",
        "fee": "25000",
        "eligibility": "Class 12 or above",
        "weekday": "Monday to Friday, 18:00 to 20:00",
        "weekend": "Not available as a weekend batch",
        "syllabus": (
            "Search engine optimisation, Google Ads, social media marketing, email "
            "marketing and campaign analytics."
        ),
    },
]


def build_prospectus(path: Path) -> None:
    from docx import Document

    document = Document()
    document.add_heading("Demo Tech Academy", level=0)
    document.add_paragraph(
        "Demo Tech Academy is a fictional training institute in Baner, Pune, used "
        "for product demonstrations. We run practical, job-focused programmes with "
        "weekday and weekend batches for working professionals. All courses are "
        "available both online and offline."
    )

    document.add_heading("Courses", level=1)
    for course in COURSES:
        document.add_heading(course["name"], level=2)

        document.add_heading("Duration and fees", level=3)
        document.add_paragraph(
            f"The {course['name']} programme runs for {course['duration']}. "
            f"The total course fee is {course['fee']} rupees, payable in three "
            f"instalments with no interest charge."
        )

        document.add_heading("Eligibility", level=3)
        document.add_paragraph(course["eligibility"] + ".")

        document.add_heading("Batch timings", level=3)
        document.add_paragraph(f"Weekday batch: {course['weekday']}.")
        document.add_paragraph(f"Weekend batch: {course['weekend']}.")

        document.add_heading("Syllabus", level=3)
        document.add_paragraph(course["syllabus"])

    document.add_heading("Mode of learning", level=1)
    document.add_paragraph(
        "Every course can be attended online or offline at the Baner campus. "
        "Online students join the same live sessions as offline students and "
        "receive recordings for twelve months. Offline students may attend online "
        "when they cannot travel."
    )

    document.add_heading("Placement support", level=1)
    document.add_paragraph(
        "Every full-length course includes placement support from the training and "
        "placement cell: resume review, three mock interviews with written "
        "feedback, and introductions to hiring partners in Pune, Mumbai and "
        "Bengaluru. Support begins in the final month and continues for six months "
        "after completion. We do not guarantee a job or a salary."
    )

    document.add_heading("Free demo class", level=1)
    document.add_paragraph(
        "Every prospective student may attend one free demo class in the course of "
        "their choice before enrolling. Demo classes run on the first Saturday of "
        "each month at 11:00 and must be booked two days in advance."
    )

    document.add_heading("Refund policy", level=1)
    document.add_paragraph(
        "A full refund of the first instalment, less a processing fee of 2000 "
        "rupees, is available if you withdraw within seven days of enrolment and "
        "before the fourth class. Between seven and 21 days, 50 per cent of the "
        "amount paid is refunded. After 21 days or after the eighth class, "
        "whichever is earlier, no refund is available."
    )

    document.add_heading("Fee summary", level=1)
    table = document.add_table(rows=1, cols=4)
    header = table.rows[0].cells
    header[0].text = "Course"
    header[1].text = "Duration"
    header[2].text = "Total fee"
    header[3].text = "Instalment"
    for course in COURSES:
        row = table.add_row().cells
        row[0].text = course["name"]
        row[1].text = course["duration"]
        row[2].text = f"{course['fee']} rupees"
        row[3].text = f"{int(course['fee']) // 3} rupees x 3"

    document.save(str(path))


def build_fee_pdf(path: Path) -> None:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    width, height = A4
    pdf = canvas.Canvas(str(path), pagesize=A4)

    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(72, height - 72, "Demo Tech Academy - Fee Structure 2026")
    pdf.setFont("Helvetica", 10)
    pdf.drawString(72, height - 92, "Fictional data for demonstration purposes.")
    pdf.drawString(72, height - 108, "All fees may be paid in three interest-free instalments.")

    rows = [["Course", "Duration", "Total fee", "Instalment 1", "Instalment 2", "Instalment 3"]]
    for course in COURSES:
        part = int(course["fee"]) // 3
        remainder = int(course["fee"]) - part * 2
        rows.append(
            [
                course["name"],
                course["duration"],
                f"{course['fee']}",
                f"{part}",
                f"{part}",
                f"{remainder}",
            ]
        )

    left = 50.0
    top = height - 150
    row_height = 26.0
    widths = [120.0, 70.0, 70.0, 75.0, 75.0, 75.0]

    pdf.setFont("Helvetica", 9)
    for row_index, row in enumerate(rows):
        y = top - row_index * row_height
        x = left
        for col_index, cell in enumerate(row):
            pdf.drawString(x + 4, y - 17, cell)
            x += widths[col_index]

    # Ruled, so pdfplumber's table detection finds it.
    total_width = sum(widths)
    for row_index in range(len(rows) + 1):
        y = top - row_index * row_height
        pdf.line(left, y, left + total_width, y)
    x = left
    for width_value in [0.0, *widths]:
        x += width_value
        pdf.line(x, top, x, top - len(rows) * row_height)

    pdf.setFont("Helvetica", 10)
    footer_y = top - len(rows) * row_height - 40
    pdf.drawString(72, footer_y, "Scholarships")
    pdf.setFont("Helvetica", 9)
    pdf.drawString(
        72,
        footer_y - 16,
        "Merit scholarship: 20 per cent off for 80 per cent or above in Class 12.",
    )
    pdf.drawString(
        72, footer_y - 30, "Early bird: 10 per cent off when enrolling 30 days before the batch."
    )
    pdf.drawString(
        72, footer_y - 44, "Sibling discount: 15 per cent off for a second family member."
    )
    pdf.drawString(72, footer_y - 58, "Only one scholarship may be applied to a course.")

    pdf.showPage()
    pdf.save()


def main() -> int:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    prospectus = DEMO_DIR / "prospectus.docx"
    fees = DEMO_DIR / "fee-structure.pdf"
    build_prospectus(prospectus)
    build_fee_pdf(fees)
    print(f"wrote {prospectus} ({prospectus.stat().st_size} bytes)")
    print(f"wrote {fees} ({fees.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
