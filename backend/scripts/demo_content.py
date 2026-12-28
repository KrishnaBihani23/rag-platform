"""The content of the demo knowledge base, as data.

Everything about "Demo Tech Academy, Pune" is FICTIONAL. The name, the courses,
the fees, the trainers and the phone numbers are invented; the phone numbers use
the 99999 / 90000 prefixes that are not issued, and every address and email is on
example.com or .example. Nothing here should be mistaken for a real institute,
because a RAG demo that looks like a real business is a liability.

Kept separate from build_demo_files.py so the content can be read and corrected
without wading through python-docx calls.

THE MESS IS DELIBERATE. A knowledge base built from tidy, non-overlapping,
internally consistent documents tests nothing: real institutes have an outdated
fees page nobody took down, two near-identical course pages from a site redesign,
contact details repeated on nine pages, and an FAQ written half in Hinglish. Each
of those is a retrieval problem, and they are here on purpose:

* fees-2025.html next to fees-2026.html - the single most dangerous case for this
  product, because both pages are "about fees" and only one is current.
* course pages duplicated under /courses/ and /programmes/ - tests near-duplicate
  detection.
* nav, footer and an "Enquire now" block on every page - tests boilerplate
  stripping, since that text is >50% of several pages.
* Hinglish FAQ entries - tests the transliterated stopword path in retrieval.
"""

from __future__ import annotations

from dataclasses import dataclass, field

INSTITUTE = "Demo Tech Academy"
CITY = "Pune"
# Not a real number: 99999 is not an issued Indian mobile prefix.
PHONE = "+91 99999 10101"
ALT_PHONE = "+91 90000 20202"
EMAIL = "admissions@demotechacademy.example"
ADDRESS = "3rd Floor, Example Tower, FC Road, Shivajinagar, Pune 411005"
HOURS = "Monday to Saturday, 09:30 to 18:30"


@dataclass
class Course:
    name: str
    slug: str
    duration: str
    months: int
    # The CURRENT fee (2026). The 2025 page deliberately disagrees.
    fee_2026: int
    fee_2025: int
    eligibility: str
    weekday: str
    weekend: str
    syllabus: str
    tools: str
    projects: str
    outcomes: str
    trainer: str
    batch_size: int
    starts: str


COURSES: list[Course] = [
    Course(
        name="Full Stack Java",
        slug="full-stack-java",
        duration="6 months",
        months=6,
        fee_2026=52000,
        fee_2025=45000,
        eligibility=(
            "Any graduate or final-year student. Basic programming knowledge in any "
            "language is expected; candidates without it are advised to take the "
            "four-week Programming Foundations bridge first."
        ),
        weekday="Monday to Friday, 10:00 to 13:00",
        weekend="Saturday and Sunday, 10:00 to 14:00",
        syllabus=(
            "Core Java and the collections framework, object-oriented design, "
            "exception handling and generics, JDBC and connection pooling, Spring "
            "Core and dependency injection, Spring Boot, REST API design, Spring "
            "Data JPA, Hibernate mappings, SQL and relational design, indexing and "
            "query plans, HTML, CSS, modern JavaScript, React with hooks, state "
            "management, authentication and session handling, unit testing with "
            "JUnit and Mockito, and an introduction to CI pipelines."
        ),
        tools="IntelliJ IDEA, Maven, Git, PostgreSQL, Postman, Docker, GitHub Actions",
        projects=(
            "Three graded projects: a REST API for a library catalogue, a React "
            "front end for an appointment booking system, and a capstone of the "
            "student's own design reviewed by a working practitioner."
        ),
        outcomes=(
            "Graduates typically apply for Java developer, backend developer and "
            "full stack developer roles."
        ),
        trainer="Anita Deshpande, 11 years in enterprise Java",
        batch_size=24,
        starts="the first Monday of every month",
    ),
    Course(
        name="Data Science",
        slug="data-science",
        duration="8 months",
        months=8,
        fee_2026=68000,
        fee_2025=60000,
        eligibility=(
            "Graduates in any discipline with comfort in mathematics at the "
            "twelfth-standard level. A statistics or engineering background helps "
            "but is not required."
        ),
        weekday="Monday to Friday, 14:00 to 17:00",
        weekend="Saturday and Sunday, 15:00 to 19:00",
        syllabus=(
            "Python for data analysis, NumPy and pandas, data cleaning and feature "
            "engineering, descriptive and inferential statistics, hypothesis "
            "testing, regression and classification, decision trees and ensembles, "
            "clustering and dimensionality reduction, model evaluation and "
            "cross-validation, time series analysis, SQL for analysts, data "
            "visualisation with matplotlib and seaborn, dashboarding, and an "
            "introduction to neural networks."
        ),
        tools="Python, Jupyter, pandas, scikit-learn, PostgreSQL, Power BI, Git",
        projects=(
            "A customer churn model, a sales forecasting study on real retail data, "
            "and a capstone analysing a dataset the student brings."
        ),
        outcomes=(
            "Graduates apply for data analyst, business analyst and junior data " "scientist roles."
        ),
        trainer="Rohit Kulkarni, 9 years in analytics consulting",
        batch_size=20,
        starts="the first week of January, April, July and October",
    ),
    Course(
        name="Digital Marketing",
        slug="digital-marketing",
        duration="4 months",
        months=4,
        fee_2026=32000,
        fee_2025=28000,
        eligibility=(
            "Open to anyone who has completed the twelfth standard. No technical "
            "background is required."
        ),
        weekday="Monday to Friday, 11:00 to 13:00",
        weekend="Saturday and Sunday, 11:00 to 14:00",
        syllabus=(
            "Search engine optimisation including on-page, off-page and technical "
            "SEO, keyword research, Google Ads and search campaign structure, "
            "social media strategy across Instagram, LinkedIn and YouTube, content "
            "marketing and copywriting, email marketing and automation, Google "
            "Analytics 4, conversion tracking, landing page optimisation, and "
            "campaign budgeting."
        ),
        tools=(
            "Google Ads, Google Analytics 4, Search Console, Meta Business Suite, "
            "Canva, Mailchimp"
        ),
        projects=(
            "A full SEO audit of a live website, a paid search campaign run on a "
            "small real budget, and a three-month content plan."
        ),
        outcomes=(
            "Graduates apply for digital marketing executive, SEO analyst and "
            "social media manager roles."
        ),
        trainer="Sneha Patil, 7 years agency-side",
        batch_size=30,
        starts="the first Monday of every month",
    ),
    Course(
        name="Cloud and DevOps",
        slug="cloud-devops",
        duration="6 months",
        months=6,
        fee_2026=58000,
        fee_2025=52000,
        eligibility=(
            "Graduates with a working knowledge of Linux command line and at least "
            "one scripting language. Working system administrators are welcome."
        ),
        weekday="Monday to Friday, 18:00 to 21:00",
        weekend="Saturday and Sunday, 09:00 to 13:00",
        syllabus=(
            "Linux administration, networking fundamentals, shell scripting, Git "
            "branching strategies, Docker and image optimisation, Kubernetes "
            "objects and scheduling, Helm, infrastructure as code with Terraform, "
            "configuration management with Ansible, AWS core services including "
            "EC2, S3, RDS, VPC and IAM, CI/CD with GitHub Actions and Jenkins, "
            "monitoring with Prometheus and Grafana, and incident response basics."
        ),
        tools="Linux, Docker, Kubernetes, Terraform, Ansible, AWS, Jenkins, Prometheus",
        projects=(
            "Containerise and deploy a three-tier application, build a complete "
            "CI/CD pipeline, and provision a reproducible environment with "
            "Terraform."
        ),
        outcomes=(
            "Graduates apply for DevOps engineer, cloud engineer and site " "reliability roles."
        ),
        trainer="Imran Shaikh, 12 years in infrastructure",
        batch_size=18,
        starts="the first week of February, June and October",
    ),
    Course(
        name="UI/UX Design",
        slug="ui-ux-design",
        duration="5 months",
        months=5,
        fee_2026=42000,
        fee_2025=38000,
        eligibility=(
            "Open to graduates and final-year students from any stream. A portfolio "
            "is not required to join."
        ),
        weekday="Monday to Friday, 10:00 to 13:00",
        weekend="Saturday and Sunday, 14:00 to 18:00",
        syllabus=(
            "Design thinking, user research and interviewing, personas and journey "
            "maps, information architecture, wireframing, interaction design, "
            "visual hierarchy, typography and colour theory, design systems and "
            "component libraries, prototyping, usability testing, accessibility to "
            "WCAG AA, and handoff to developers."
        ),
        tools="Figma, FigJam, Maze, Adobe Illustrator, Notion",
        projects=(
            "Redesign a government service form, design a mobile banking flow end "
            "to end, and build a small design system."
        ),
        outcomes="Graduates apply for UI designer, UX designer and product designer roles.",
        trainer="Meera Joshi, 8 years in product design",
        batch_size=22,
        starts="the first Monday of alternate months",
    ),
    Course(
        name="Python Automation and Testing",
        slug="python-automation-testing",
        duration="4 months",
        months=4,
        fee_2026=36000,
        fee_2025=32000,
        eligibility=(
            "Graduates with basic programming exposure. Manual testers looking to "
            "move into automation are a common fit."
        ),
        weekday="Monday to Friday, 19:00 to 21:00",
        weekend="Saturday and Sunday, 10:00 to 13:00",
        syllabus=(
            "Python fundamentals, data structures, file and API handling, pytest "
            "and fixtures, parameterised tests, Selenium WebDriver, Playwright, "
            "page object patterns, API testing with requests, test data "
            "management, reporting, parallel execution, and integrating suites "
            "into CI."
        ),
        tools="Python, pytest, Selenium, Playwright, Postman, Jenkins, Git",
        projects=(
            "Automate a public e-commerce flow end to end, build an API regression "
            "suite, and wire both into a CI pipeline."
        ),
        outcomes=("Graduates apply for automation test engineer and SDET roles."),
        trainer="Vikram Rao, 10 years in quality engineering",
        batch_size=26,
        starts="the first Monday of every month",
    ),
    Course(
        name="Business Analytics with Excel and SQL",
        slug="business-analytics",
        duration="3 months",
        months=3,
        fee_2026=24000,
        fee_2025=22000,
        eligibility=(
            "Open to anyone who has completed the twelfth standard. Suited to "
            "working professionals in operations, finance and sales."
        ),
        weekday="Monday, Wednesday and Friday, 19:00 to 21:00",
        weekend="Sunday, 10:00 to 14:00",
        syllabus=(
            "Excel formulas and lookup functions, pivot tables, Power Query, data "
            "modelling, dashboard design, SQL SELECT and joins, aggregation and "
            "window functions, writing queries for reporting, and presenting "
            "findings to non-technical stakeholders."
        ),
        tools="Microsoft Excel, Power Query, PostgreSQL, Power BI",
        projects=(
            "Build an operations dashboard, and write a reporting query set "
            "against a sample sales database."
        ),
        outcomes=(
            "Graduates apply for MIS executive, reporting analyst and operations " "analyst roles."
        ),
        trainer="Priya Nair, 6 years in business reporting",
        batch_size=35,
        starts="the first and third Monday of every month",
    ),
    Course(
        name="Cyber Security Essentials",
        slug="cyber-security",
        duration="5 months",
        months=5,
        fee_2026=54000,
        fee_2025=48000,
        eligibility=(
            "Graduates with networking fundamentals. Candidates from IT support "
            "backgrounds adapt quickly."
        ),
        weekday="Monday to Friday, 18:30 to 21:00",
        weekend="Saturday and Sunday, 14:00 to 18:00",
        syllabus=(
            "Networking and the TCP/IP stack, operating system hardening, "
            "cryptography basics, authentication and access control, the OWASP Top "
            "Ten, web application testing, network scanning and enumeration, "
            "vulnerability assessment, logging and SIEM basics, incident response, "
            "and an introduction to governance and compliance."
        ),
        tools=(
            "Kali Linux, Wireshark, Burp Suite Community, Nmap, Metasploit Framework, "
            "Splunk Free"
        ),
        projects=(
            "A full vulnerability assessment of a deliberately insecure "
            "application, and a written incident response plan."
        ),
        outcomes=(
            "Graduates apply for security analyst, SOC analyst and junior "
            "penetration tester roles."
        ),
        trainer="Arjun Menon, 9 years in security operations",
        batch_size=16,
        starts="the first week of March, July and November",
    ),
    Course(
        name="Programming Foundations",
        slug="programming-foundations",
        duration="4 weeks",
        months=1,
        fee_2026=8000,
        fee_2025=7000,
        eligibility=(
            "Complete beginners. This is the bridge course recommended before Full "
            "Stack Java or Python Automation for candidates with no coding "
            "background."
        ),
        weekday="Monday to Friday, 09:00 to 11:00",
        weekend="Saturday and Sunday, 09:00 to 12:00",
        syllabus=(
            "How programs run, variables and types, conditionals, loops, "
            "functions, lists and dictionaries, reading and writing files, "
            "debugging, and an introduction to version control."
        ),
        tools="Python, VS Code, Git",
        projects="Two small programs: a text-based quiz and a file organiser.",
        outcomes=(
            "Prepares a complete beginner to join any of the longer technical " "programmes."
        ),
        trainer="Rotating faculty",
        batch_size=40,
        starts="every Monday",
    ),
]


@dataclass
class FaqEntry:
    question: str
    answer: str
    # 'en' or 'hinglish'. The Hinglish entries exist because half the real
    # enquiries arrive code-switched, and the retrieval path has a transliterated
    # stopword list specifically for them.
    language: str = "en"


FAQ: list[FaqEntry] = [
    FaqEntry(
        "What documents do I need for admission?",
        "Bring your class 10 and class 12 marksheets, your degree marksheet or "
        "latest semester result, a government photo ID such as Aadhaar or a "
        "passport, and four passport-size photographs. If you are employed, a "
        "letter from your employer is helpful for the weekend batches but is not "
        "mandatory.",
    ),
    FaqEntry(
        "Can I pay the fee in instalments?",
        "Yes. Every programme can be paid in three instalments with no interest "
        "charged. The first instalment is due at admission, the second at the end "
        "of the first month, and the third at the midpoint of the programme. A "
        "five per cent discount applies if the whole fee is paid at admission.",
    ),
    FaqEntry(
        "Fees kitni hai aur instalment me de sakte hain kya?",
        "Haan, aap teen instalment me fee de sakte hain aur koi interest nahi "
        "lagta. Pehla instalment admission ke time, doosra pehle mahine ke end "
        "me, aur teesra course ke beech me. Poori fee ek saath dene par paanch "
        "percent discount milta hai.",
        language="hinglish",
    ),
    FaqEntry(
        "Demo class milti hai kya?",
        "Haan. Har mahine ke pehle Saturday ko subah 11 baje free demo class hoti "
        "hai. Do din pehle phone ya email se seat book karni padti hai.",
        language="hinglish",
    ),
    FaqEntry(
        "Is there a free demo class?",
        "Yes. One free demo class is held on the first Saturday of every month at "
        "11:00. Seats must be booked at least two days in advance by phone or "
        "email, because the demo room holds thirty people.",
    ),
    FaqEntry(
        "What is the refund policy?",
        "The first instalment is refundable in full, less a two thousand rupee "
        "administration charge, if the request is made within seven days of "
        "admission and before the fourth class. After the fourth class no refund "
        "is given, though a one-time transfer to a later batch of the same "
        "programme is allowed.",
    ),
    FaqEntry(
        "Placement support milega?",
        "Haan. Resume review, teen mock interviews, aur Pune, Mumbai aur "
        "Bengaluru ki hiring partner companies me introductions milte hain. "
        "Placement guarantee nahi hai - koi bhi institute honestly guarantee nahi "
        "de sakta.",
        language="hinglish",
    ),
    FaqEntry(
        "Do you guarantee a job?",
        "No, and we would be cautious of any institute that does. What is provided "
        "is resume review, three mock interviews with written feedback, and "
        "introductions to hiring partners in Pune, Mumbai and Bengaluru. Of the "
        "students who completed a programme in the last cycle and were actively "
        "looking, most found a role within six months.",
    ),
    FaqEntry(
        "Are classes online or in person?",
        "Both. Every batch runs in the classroom at FC Road and is streamed live "
        "for students who have chosen the online option. Recordings stay available "
        "for six months after the batch ends. Lab sessions for Cloud and DevOps and "
        "for Cyber Security are in person only, because they use the physical lab "
        "network.",
    ),
    FaqEntry(
        "Can I switch from the weekday batch to the weekend batch?",
        "Yes, once per programme and subject to seats being available in the "
        "target batch. Ask the front desk at least a week before the switch so the "
        "attendance record can be moved across.",
    ),
    FaqEntry(
        "Certificate milta hai course ke baad?",
        "Haan. Course complete karne par aur saare graded projects submit karne "
        "par certificate milta hai. Certificate par aapka naam, course ka naam "
        "aur duration hoti hai.",
        language="hinglish",
    ),
    FaqEntry(
        "Is a certificate provided?",
        "Yes. A completion certificate is issued once the programme is finished "
        "and all graded projects have been submitted. It names the student, the "
        "programme and its duration. It is an institute certificate and is not a "
        "university qualification.",
    ),
    FaqEntry(
        "What happens if I miss a class?",
        "Every session is recorded and the recording is available within "
        "twenty-four hours. If more than four sessions are missed in a month, the "
        "trainer will suggest a catch-up slot, which is free of charge.",
    ),
    FaqEntry(
        "Do you have a hostel?",
        "No. The institute does not provide accommodation and does not have tie-ups "
        "with hostels or paying-guest facilities. Students relocating to Pune "
        "usually arrange accommodation independently in the Shivajinagar or "
        "Deccan area.",
    ),
    FaqEntry(
        "Is there any scholarship or fee concession?",
        "A ten per cent concession is offered to candidates who have completed "
        "another programme at the institute, and to two students per batch "
        "nominated through the partner college scheme. There is no means-tested "
        "scholarship.",
    ),
]


@dataclass
class Policy:
    title: str
    body: str


POLICIES: list[Policy] = [
    Policy(
        "Admission process",
        "Admission is in four steps. First, a counselling call or walk-in "
        "conversation to confirm the programme is a sensible fit. Second, a short "
        "aptitude conversation for the technical programmes, which is not an exam "
        "and is used only to decide whether the bridge course is advisable. Third, "
        "document submission and payment of the first instalment. Fourth, batch "
        "allocation, which is confirmed by email and SMS within two working days. "
        "Walk-in counselling is available during office hours without an "
        "appointment.",
    ),
    Policy(
        "Attendance",
        "Seventy-five per cent attendance is required to receive the completion "
        "certificate. Attendance is recorded per session, and students on the "
        "online option are marked present if they join the live stream for at "
        "least half the session. Students who fall below the threshold may make up "
        "sessions with a later batch at no charge, subject to seats.",
    ),
    Policy(
        "Fee payment methods",
        "Fees can be paid by UPI, by NEFT or IMPS bank transfer, by debit or "
        "credit card at the front desk, or in cash up to the limit permitted by "
        "law. A receipt is issued for every payment. Cheques are not accepted. The "
        "bank details for transfers are provided on the admission form and are not "
        "published on the website, so please confirm them with the front desk "
        "before transferring.",
    ),
    Policy(
        "Batch transfer and deferral",
        "A student may defer to a later batch of the same programme once, at no "
        "charge, provided the request is made before the programme is half "
        "complete. A second deferral is treated as a fresh admission. Transfers "
        "between programmes are not permitted after the first instalment has been "
        "paid; the refund policy applies instead.",
    ),
    Policy(
        "Code of conduct",
        "Lab equipment and the lab network are for coursework only. Recording or "
        "redistributing class recordings is not permitted. Any security tooling "
        "taught in the Cyber Security programme is to be used solely against the "
        "institute's own deliberately vulnerable practice targets; using it "
        "against any other system is grounds for immediate removal from the "
        "programme without refund.",
    ),
    Policy(
        "Placement support",
        "Placement support begins in the final month of every programme and "
        "continues for six months after completion. It consists of a reviewed "
        "resume, a LinkedIn profile review, three mock interviews with written "
        "feedback, and introductions to hiring partners. There is no placement "
        "guarantee and no placement fee. Students are not required to accept any "
        "role they are introduced to.",
    ),
    Policy(
        "Contacting the institute",
        f"The front desk is open {HOURS}. Call {PHONE} or {ALT_PHONE}, or write to "
        f"{EMAIL}. The campus is at {ADDRESS}, a seven-minute walk from "
        "Shivajinagar bus stand. For admission queries outside office hours, leave "
        "a message and the counselling team will call back on the next working "
        "day.",
    ),
]


@dataclass
class SitePage:
    """One HTML page. `boilerplate` pages carry the shared nav and footer."""

    slug: str
    title: str
    heading: str
    sections: list[tuple[str, str]] = field(default_factory=list)
    # Pages that intentionally duplicate another, to exercise near-duplicate
    # detection.
    duplicate_of: str | None = None
