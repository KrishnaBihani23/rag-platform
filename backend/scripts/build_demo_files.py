"""Generates the demo DOCX, PDF, FAQ and website from scripts/demo_content.py.

The binaries are not committed: a .docx is a zip nobody can review in a diff, and
regenerating them from readable source means the demo data can be corrected like
code. The HTML is written out too, so the crawler has a real site to walk.

Run via `make demo-load`, which builds before loading.

The shared nav, footer and "Enquire now" block are repeated on EVERY page on
purpose. On several of the shorter pages that boilerplate is more than half the
text, which is exactly the threshold the crawler's boilerplate stripper uses - so
this data exercises it rather than merely containing it.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from demo_content import (  # noqa: E402
    ADDRESS,
    ALT_PHONE,
    CITY,
    COURSES,
    EMAIL,
    FAQ,
    HOURS,
    INSTITUTE,
    PHONE,
    POLICIES,
    Course,
)

# Inside the container this is the bind mount; outside, the repo directory.
DEMO_DIR = Path(
    os.environ.get("DEMO_DATA_DIR")
    or (
        "/demo-data"
        if Path("/demo-data").is_dir()
        else Path(__file__).resolve().parents[2] / "demo-data"
    )
)

CURRENT_YEAR = 2026
STALE_YEAR = 2025


# --- the website ------------------------------------------------------------

_NAV = """
<header class="site-header">
  <a class="logo" href="/index.html">{institute}</a>
  <nav class="main-nav">
    <a href="/index.html">Home</a>
    <a href="/courses.html">Courses</a>
    <a href="/fees-2026.html">Fees</a>
    <a href="/admissions.html">Admissions</a>
    <a href="/placements.html">Placements</a>
    <a href="/faq.html">FAQ</a>
    <a href="/about.html">About us</a>
    <a href="/contact.html">Contact</a>
  </nav>
  <div class="header-cta">
    <span class="phone">Call {phone}</span>
    <a class="button" href="/contact.html">Enquire now</a>
  </div>
</header>
"""

_ENQUIRE = """
<aside class="enquire-block">
  <h3>Enquire now</h3>
  <p>Talk to a counsellor about which programme fits you. No obligation, and we
     will not call you repeatedly.</p>
  <ul>
    <li>Call {phone} or {alt_phone}</li>
    <li>Email {email}</li>
    <li>Walk in during {hours}</li>
  </ul>
  <a class="button" href="/contact.html">Book a free demo class</a>
</aside>
"""

_FOOTER = """
<footer class="site-footer">
  <div class="footer-cols">
    <div>
      <h4>{institute}</h4>
      <p>{address}</p>
      <p>Phone: {phone} / {alt_phone}</p>
      <p>Email: {email}</p>
      <p>Office hours: {hours}</p>
    </div>
    <div>
      <h4>Programmes</h4>
      {course_links}
    </div>
    <div>
      <h4>Information</h4>
      <a href="/admissions.html">Admissions</a>
      <a href="/fees-2026.html">Fees {current}</a>
      <a href="/fees-2025.html">Fees {stale}</a>
      <a href="/refund-policy.html">Refund policy</a>
      <a href="/faq.html">FAQ</a>
      <a href="/contact.html">Contact us</a>
    </div>
  </div>
  <p class="legal">
    This is a fictional institute created for a product demonstration. Nothing on
    this site is a real offer of education. &copy; {current} {institute}, {city}.
  </p>
</footer>
"""


def _page(slug: str, title: str, body: str) -> str:
    """Wraps body content in the shared chrome."""
    course_links = "\n      ".join(
        f'<a href="/courses/{course.slug}.html">{course.name}</a>' for course in COURSES
    )
    nav = _NAV.format(institute=INSTITUTE, phone=PHONE)
    enquire = _ENQUIRE.format(phone=PHONE, alt_phone=ALT_PHONE, email=EMAIL, hours=HOURS)
    footer = _FOOTER.format(
        institute=INSTITUTE,
        address=ADDRESS,
        phone=PHONE,
        alt_phone=ALT_PHONE,
        email=EMAIL,
        hours=HOURS,
        course_links=course_links,
        current=CURRENT_YEAR,
        stale=STALE_YEAR,
        city=CITY,
    )
    depth = slug.count("/")
    prefix = "../" * depth
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} | {INSTITUTE}</title>
<link rel="stylesheet" href="{prefix}style.css">
</head>
<body>
{nav}
<main>
{body}
{enquire}
</main>
{footer}
</body>
</html>
"""


def _course_body(course: Course, *, variant: str = "courses") -> str:
    """One course page. `variant` produces the near-duplicate under /programmes/."""
    intro = (
        f"<p>The {course.name} programme at {INSTITUTE} runs for {course.duration} "
        f"and is designed for people who want to work in the field rather than to "
        f"collect a certificate. Batches are capped at {course.batch_size} students "
        f"so that the trainer can actually look at everyone's code.</p>"
    )
    if variant == "programmes":
        # A site redesign left two near-identical pages behind, which is what the
        # near-duplicate detector is for. Same facts, lightly reworded opening.
        intro = (
            f"<p>{course.name} is a {course.duration} programme at {INSTITUTE}, built "
            f"for people who intend to work in the field rather than to collect a "
            f"certificate. Each batch is limited to {course.batch_size} students so "
            f"the trainer can review everyone's work.</p>"
        )

    return f"""
<article>
<h1>{course.name}</h1>
{intro}

<h2>Who it is for</h2>
<p>{course.eligibility}</p>

<h2>Duration and fees</h2>
<p>The programme runs for {course.duration}. The fee for {CURRENT_YEAR} is
   {course.fee_2026} rupees, payable in three instalments with no interest. A five
   per cent discount applies if the whole amount is paid at admission.</p>

<h2>Timings</h2>
<ul>
  <li>Weekday batch: {course.weekday}</li>
  <li>Weekend batch: {course.weekend}</li>
</ul>
<p>New batches start {course.starts}.</p>

<h2>What you will learn</h2>
<p>{course.syllabus}</p>

<h2>Tools used</h2>
<p>{course.tools}</p>

<h2>Projects</h2>
<p>{course.projects}</p>

<h2>Where graduates go</h2>
<p>{course.outcomes}</p>

<h2>Trainer</h2>
<p>{course.trainer}.</p>
</article>
"""


def _fees_table(year: int, *, stale: bool) -> str:
    rows = "\n".join(
        f"    <tr><td>{course.name}</td><td>{course.duration}</td>"
        f"<td>{course.fee_2025 if stale else course.fee_2026}</td>"
        f"<td>{round((course.fee_2025 if stale else course.fee_2026) / 3)}</td></tr>"
        for course in COURSES
    )
    return f"""
  <table>
    <thead>
      <tr><th>Programme</th><th>Duration</th><th>Total fee ({year})</th>
          <th>Per instalment</th></tr>
    </thead>
    <tbody>
{rows}
    </tbody>
  </table>
"""


def build_site(root: Path) -> list[str]:
    """Writes the whole site. Returns the slugs written."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "courses").mkdir(exist_ok=True)
    (root / "programmes").mkdir(exist_ok=True)
    written: list[str] = []

    def write(slug: str, title: str, body: str) -> None:
        path = root / f"{slug}.html"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_page(slug, title, body), encoding="utf-8")
        written.append(slug)

    # --- home ---
    course_list = "\n".join(
        f'  <li><a href="/courses/{c.slug}.html">{c.name}</a> &mdash; {c.duration}, '
        f"{c.fee_2026} rupees</li>"
        for c in COURSES
    )
    write(
        "index",
        "Home",
        f"""
<h1>{INSTITUTE}, {CITY}</h1>
<p>{INSTITUTE} is a fictional training institute in {CITY} used to demonstrate a
   retrieval-augmented chatbot. We run {len(COURSES)} programmes across software
   development, data, cloud, design and security.</p>
<h2>Our programmes</h2>
<ul>
{course_list}
</ul>
<h2>Why people choose us</h2>
<p>Small batches, trainers who still work in the field, and graded projects that
   are reviewed by a practitioner rather than auto-marked. Every programme can be
   paid in three instalments, and every batch is streamed live for students who
   cannot attend in person.</p>
<h2>Visit us</h2>
<p>We are at {ADDRESS}. The front desk is open {HOURS}. Call {PHONE}.</p>
""",
    )

    # --- courses index ---
    old_links = "\n".join(
        f'  <li><a href="/programmes/{c.slug}.html">{c.name}</a></li>' for c in COURSES
    )
    write(
        "courses",
        "Courses",
        f"""
<h1>Courses</h1>
<p>All {len(COURSES)} programmes, with the {CURRENT_YEAR} fee. Every programme can
   be paid in three instalments.</p>
{_fees_table(CURRENT_YEAR, stale=False)}
<p>Detailed pages for each programme are linked in the footer.</p>
<h2>Programme pages</h2>
<p>Older versions of these pages, kept from the previous site:</p>
<ul>
{old_links}
</ul>
""",
    )

    # --- per-course pages, plus the near-duplicate set ---
    for course in COURSES:
        write(f"courses/{course.slug}", course.name, _course_body(course))
        write(
            f"programmes/{course.slug}",
            course.name,
            _course_body(course, variant="programmes"),
        )

    # --- the current fees page ---
    write(
        "fees-2026",
        f"Fees {CURRENT_YEAR}",
        f"""
<h1>Fee structure {CURRENT_YEAR}</h1>
<p>These are the current fees, effective from 1 January {CURRENT_YEAR}. All amounts
   are in Indian rupees and include study material and lab access.</p>
{_fees_table(CURRENT_YEAR, stale=False)}
<h2>Payment</h2>
<p>Three instalments, no interest. The first is due at admission, the second at
   the end of the first month and the third at the midpoint of the programme. Pay
   the whole fee at admission for a five per cent discount.</p>
<h2>Concessions</h2>
<p>A ten per cent concession applies to students who have completed another
   programme here, and to two students per batch nominated through the partner
   college scheme.</p>
<h2>Refunds</h2>
<p>See the <a href="/refund-policy.html">refund policy</a>.</p>
""",
    )

    # --- the stale fees page nobody took down -------------------------------
    # The most dangerous case in this corpus: both pages are "about fees", both
    # are reachable, and only one is current. There is deliberately no banner
    # saying it is out of date, because real sites rarely have one.
    write(
        "fees-2025",
        f"Fees {STALE_YEAR}",
        f"""
<h1>Fee structure {STALE_YEAR}</h1>
<p>Fees for the {STALE_YEAR} academic year. All amounts are in Indian rupees.</p>
{_fees_table(STALE_YEAR, stale=True)}
<h2>Payment</h2>
<p>Three instalments, no interest, with the first due at admission.</p>
""",
    )

    # --- admissions ---
    admission_policy = next(p for p in POLICIES if p.title == "Admission process")
    write(
        "admissions",
        "Admissions",
        f"""
<h1>Admissions</h1>
<h2>{admission_policy.title}</h2>
<p>{admission_policy.body}</p>
<h2>Documents required</h2>
<p>{FAQ[0].answer}</p>
<h2>Free demo class</h2>
<p>{FAQ[4].answer}</p>
<h2>Contact the admissions desk</h2>
<p>Call {PHONE} or {ALT_PHONE}, or email {EMAIL}. The desk is open {HOURS}.</p>
""",
    )

    # --- refund policy on its own page ---
    refund = next(f for f in FAQ if "refund" in f.question.lower())
    write(
        "refund-policy",
        "Refund policy",
        f"""
<h1>Refund policy</h1>
<p>{refund.answer}</p>
<h2>Batch transfer instead of a refund</h2>
<p>{next(p.body for p in POLICIES if p.title == "Batch transfer and deferral")}</p>
<h2>Questions</h2>
<p>Call {PHONE} or email {EMAIL}.</p>
""",
    )

    # --- placements ---
    placement = next(p for p in POLICIES if p.title == "Placement support")
    write(
        "placements",
        "Placements",
        f"""
<h1>Placement support</h1>
<p>{placement.body}</p>
<h2>Hiring partners</h2>
<p>Our hiring partners are fictional companies used for this demonstration:
   Example Softworks, Demo Analytics, Placeholder Cloud Services and Sample
   Security Labs. Introductions are made in Pune, Mumbai and Bengaluru.</p>
<h2>What we do not promise</h2>
<p>{next(f.answer for f in FAQ if f.question == "Do you guarantee a job?")}</p>
""",
    )

    # --- FAQ page ---
    faq_html = "\n".join(f"<h3>{entry.question}</h3>\n<p>{entry.answer}</p>" for entry in FAQ)
    write("faq", "FAQ", f"<h1>Frequently asked questions</h1>\n{faq_html}")

    # --- about ---
    write(
        "about",
        "About us",
        f"""
<h1>About {INSTITUTE}</h1>
<p>{INSTITUTE} is a fictional institute invented to demonstrate a
   retrieval-augmented chatbot. It is not a real business and does not enrol real
   students.</p>
<h2>Our approach</h2>
<p>Batches are small, trainers still work in the field, and every programme ends
   with projects reviewed by a practitioner. Classes run both in the classroom at
   FC Road and as a live stream.</p>
<h2>Facilities</h2>
<p>Four classrooms, two labs, and a library of reference texts. There is no
   hostel and no transport service.</p>
<h2>Policies</h2>
"""
        + "\n".join(
            f"<h3>{policy.title}</h3>\n<p>{policy.body}</p>"
            for policy in POLICIES
            if policy.title in {"Attendance", "Code of conduct", "Fee payment methods"}
        ),
    )

    # --- contact ---
    write(
        "contact",
        "Contact",
        f"""
<h1>Contact us</h1>
<p>{INSTITUTE}<br>{ADDRESS}</p>
<h2>Phone</h2>
<p>{PHONE} (admissions) and {ALT_PHONE} (accounts).</p>
<h2>Email</h2>
<p>{EMAIL}</p>
<h2>Office hours</h2>
<p>{HOURS}. Closed on Sundays and public holidays, though weekend batches still
   run.</p>
<h2>Getting here</h2>
<p>A seven-minute walk from Shivajinagar bus stand. The nearest landmark is the
   fictional Example Tower on FC Road.</p>
""",
    )

    (root / "style.css").write_text(
        "body{font-family:system-ui,sans-serif;margin:0}main{max-width:52rem;"
        "margin:0 auto;padding:1rem}table{border-collapse:collapse;width:100%}"
        "td,th{border:1px solid #ddd;padding:.4rem;text-align:left}",
        encoding="utf-8",
    )
    return written


# --- the FAQ markdown ---------------------------------------------------------


def build_faq(path: Path) -> None:
    lines = [f"# {INSTITUTE} - frequently asked questions", ""]
    lines.append(
        "Questions people actually ask the front desk, in the language they ask "
        "them in. Some are in Hinglish because that is how a good share of "
        "enquiries arrive."
    )
    lines.append("")
    for entry in FAQ:
        lines.append(f"## {entry.question}")
        lines.append("")
        lines.append(entry.answer)
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


# --- the prospectus -----------------------------------------------------------


def build_prospectus(path: Path) -> None:
    from docx import Document
    from docx.shared import Pt

    document = Document()
    document.add_heading(f"{INSTITUTE} - Prospectus {CURRENT_YEAR}", level=0)
    paragraph = document.add_paragraph(
        f"{INSTITUTE} is a fictional training institute in {CITY}, created to "
        "demonstrate a retrieval-augmented chatbot. Nothing in this document is a "
        "real offer of education."
    )
    paragraph.runs[0].font.size = Pt(10)

    document.add_heading("Contact", level=1)
    document.add_paragraph(f"Address: {ADDRESS}")
    document.add_paragraph(f"Phone: {PHONE} (admissions), {ALT_PHONE} (accounts)")
    document.add_paragraph(f"Email: {EMAIL}")
    document.add_paragraph(f"Office hours: {HOURS}")

    document.add_heading("Programmes at a glance", level=1)
    table = document.add_table(rows=1, cols=5)
    table.style = "Table Grid"
    for index, label in enumerate(
        ["Programme", "Duration", f"Fee {CURRENT_YEAR}", "Batch size", "New batches"]
    ):
        table.rows[0].cells[index].text = label
    for course in COURSES:
        cells = table.add_row().cells
        cells[0].text = course.name
        cells[1].text = course.duration
        cells[2].text = f"{course.fee_2026}"
        cells[3].text = str(course.batch_size)
        cells[4].text = course.starts

    document.add_heading("Courses", level=1)
    for course in COURSES:
        document.add_heading(course.name, level=2)

        document.add_heading("Duration and fees", level=3)
        document.add_paragraph(
            f"The {course.name} programme runs for {course.duration}. The fee for "
            f"{CURRENT_YEAR} is {course.fee_2026} rupees, payable in three "
            f"instalments of about {round(course.fee_2026 / 3)} rupees each with no "
            f"interest charged."
        )

        document.add_heading("Eligibility", level=3)
        document.add_paragraph(course.eligibility)

        document.add_heading("Timings", level=3)
        document.add_paragraph(f"Weekday batch: {course.weekday}")
        document.add_paragraph(f"Weekend batch: {course.weekend}")
        document.add_paragraph(f"New batches start {course.starts}.")

        document.add_heading("Syllabus", level=3)
        document.add_paragraph(course.syllabus)

        document.add_heading("Tools", level=3)
        document.add_paragraph(course.tools)

        document.add_heading("Projects", level=3)
        document.add_paragraph(course.projects)

        document.add_heading("Outcomes", level=3)
        document.add_paragraph(course.outcomes)

        document.add_heading("Trainer", level=3)
        document.add_paragraph(f"{course.trainer}. Batch size is capped at {course.batch_size}.")

    document.add_heading("Policies", level=1)
    for policy in POLICIES:
        document.add_heading(policy.title, level=2)
        document.add_paragraph(policy.body)

    document.add_heading("Frequently asked questions", level=1)
    for entry in FAQ:
        document.add_heading(entry.question, level=2)
        document.add_paragraph(entry.answer)

    document.save(path)


# --- the fee PDF ---------------------------------------------------------------


def build_fee_pdf(path: Path) -> None:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import (
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    styles = getSampleStyleSheet()
    story: list[object] = []

    story.append(Paragraph(f"{INSTITUTE} - Fee structure {CURRENT_YEAR}", styles["Title"]))
    story.append(
        Paragraph(
            "A fictional institute, for product demonstration only. All amounts in "
            "Indian rupees.",
            styles["Normal"],
        )
    )
    story.append(Spacer(1, 16))

    header = ["Programme", "Duration", "Total fee", "Instalment 1", "Instalment 2", "Instalment 3"]
    rows = [header]
    for course in COURSES:
        first = round(course.fee_2026 / 3)
        rows.append(
            [
                course.name,
                course.duration,
                f"{course.fee_2026}",
                f"{first}",
                f"{first}",
                f"{course.fee_2026 - 2 * first}",
            ]
        )

    table = Table(rows, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("ALIGN", (2, 1), (-1, -1), "RIGHT"),
            ]
        )
    )
    story.append(table)
    story.append(Spacer(1, 16))

    story.append(Paragraph("Payment methods", styles["Heading2"]))
    story.append(
        Paragraph(
            next(p.body for p in POLICIES if p.title == "Fee payment methods"),
            styles["Normal"],
        )
    )
    story.append(Spacer(1, 12))

    story.append(Paragraph("Refunds", styles["Heading2"]))
    story.append(
        Paragraph(next(f.answer for f in FAQ if "refund" in f.question.lower()), styles["Normal"])
    )

    story.append(PageBreak())
    story.append(Paragraph(f"Concessions and discounts {CURRENT_YEAR}", styles["Heading1"]))
    concession_rows = [
        ["Concession", "Amount", "Who it applies to"],
        ["Full payment at admission", "5%", "Any programme, paid in one instalment"],
        ["Returning student", "10%", "Completed another programme here"],
        ["Partner college nomination", "10%", "Two students per batch"],
    ]
    concessions = Table(concession_rows, repeatRows=1)
    concessions.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("BACKGROUND", (0, 0), (-1, 0), colors.whitesmoke),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(concessions)
    story.append(Spacer(1, 12))
    story.append(Paragraph("Contact", styles["Heading2"]))
    story.append(Paragraph(f"{ADDRESS}<br/>{PHONE} / {ALT_PHONE}<br/>{EMAIL}", styles["Normal"]))

    SimpleDocTemplate(str(path), pagesize=A4, title=f"Fee structure {CURRENT_YEAR}").build(story)


def build_stale_circular(path: Path) -> None:
    """The 2025 fee circular that nobody withdrew.

    A FILE as well as a website page, because an institute keeps old circulars as
    documents and because the crawler cannot reach the demo site unless the SSRF
    guard is deliberately relaxed - so without this the single most interesting
    retrieval problem in the corpus (two documents that both answer "what is the
    fee?", only one of them current) would not be testable at all.

    Deliberately NOT marked as superseded anywhere in its own text, which is what
    makes it hard: nothing inside the document tells retrieval it is stale.
    """
    lines = [
        f"# {INSTITUTE} - fee circular {STALE_YEAR}",
        "",
        f"Circular issued January {STALE_YEAR}. All amounts in Indian rupees.",
        "",
        "## Course fees",
        "",
        "| Programme | Duration | Total fee | Per instalment |",
        "| --- | --- | --- | --- |",
    ]
    for course in COURSES:
        lines.append(
            f"| {course.name} | {course.duration} | {course.fee_2025} | "
            f"{round(course.fee_2025 / 3)} |"
        )
    lines += [
        "",
        "## Payment",
        "",
        "Fees may be paid in three instalments with no interest. The first "
        "instalment is due at admission.",
        "",
        "## Contact",
        "",
        f"{ADDRESS}. Phone {PHONE}. Email {EMAIL}.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)

    build_faq(DEMO_DIR / "faq.md")
    print(f"wrote {DEMO_DIR / 'faq.md'}")

    build_prospectus(DEMO_DIR / "prospectus.docx")
    print(f"wrote {DEMO_DIR / 'prospectus.docx'}")

    build_fee_pdf(DEMO_DIR / "fee-structure.pdf")
    print(f"wrote {DEMO_DIR / 'fee-structure.pdf'}")

    build_stale_circular(DEMO_DIR / f"fee-circular-{STALE_YEAR}.md")
    print(f"wrote {DEMO_DIR / f'fee-circular-{STALE_YEAR}.md'}")

    pages = build_site(DEMO_DIR / "site")
    print(f"wrote {len(pages)} site pages under {DEMO_DIR / 'site'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
