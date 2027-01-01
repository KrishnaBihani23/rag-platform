"""First-run copy, chosen by what kind of institute this is.

The shipped default welcome talked about "batch timings". On a coaching class
that is exactly right - a batch IS the product. On a college it is wrong in a way
a visitor notices immediately, because colleges have semesters and departments,
not batches, and this is the first sentence anyone reads. The demo corpus was a
coaching-style institute, so nobody saw it until a real college was loaded.

The fix is not better wording. It is that there is no single right wording, and
the product already knows which kind of customer it is serving - so
`institute_type` selects it. Four suggested questions come with each type for the
same reason: "What are the weekend batch timings?" is a useful prompt on a
coaching site and an embarrassment on a college one.

`{institute_name}` is substituted at render time rather than baked in at signup,
so an owner who corrects the spelling of their institute's name sees the
correction everywhere instead of in some places.

NOTHING HERE OVERWRITES A CUSTOMISED MESSAGE. These are defaults for a bot that
has never been configured; an owner who has written their own welcome keeps it,
including one that mentions batches.
"""

from __future__ import annotations

from typing import Final, Literal

InstituteType = Literal["college", "coaching", "training", "school", "other"]

INSTITUTE_TYPES: Final[tuple[str, ...]] = ("college", "coaching", "training", "school", "other")

# A college is the default for a new tenant: it is the largest segment, and of the
# five it is the one where the old copy read worst.
DEFAULT_INSTITUTE_TYPE: Final[str] = "college"

_WELCOME: Final[dict[str, str]] = {
    "college": (
        "Hi! Ask me anything about {institute_name} \u2014 courses, fees, "
        "admissions, placements or the campus."
    ),
    "coaching": (
        "Hi! Ask me anything about {institute_name} \u2014 courses, batch timings, "
        "fees or admissions."
    ),
    "training": (
        "Hi! Ask me anything about {institute_name} \u2014 courses, schedules, "
        "fees or placements."
    ),
    "school": (
        "Hi! Ask me anything about {institute_name} \u2014 admissions, fees, "
        "classes or the campus."
    ),
    "other": "Hi! Ask me anything about {institute_name} \u2014 courses, fees or admissions.",
}

_SUGGESTED: Final[dict[str, tuple[str, ...]]] = {
    "college": (
        "What courses do you offer?",
        "What is the fee structure?",
        "What is the admission process?",
        "How are the placements?",
    ),
    "coaching": (
        "What courses do you offer?",
        "What are the batch timings?",
        "What is the fee structure?",
        "How do I enrol?",
    ),
    "training": (
        "What courses do you offer?",
        "What is the course duration?",
        "What is the fee structure?",
        "Do you help with placements?",
    ),
    "school": (
        "How do I apply for admission?",
        "What is the fee structure?",
        "Which classes do you teach?",
        "What are the school timings?",
    ),
    "other": (
        "What courses do you offer?",
        "What is the fee structure?",
        "What is the admission process?",
        "How do I contact you?",
    ),
}


def normalise_type(value: object) -> str:
    text = str(value).strip().lower() if isinstance(value, str) else ""
    return text if text in INSTITUTE_TYPES else DEFAULT_INSTITUTE_TYPE


def default_welcome(institute_type: object, institute_name: str) -> str:
    template = _WELCOME[normalise_type(institute_type)]
    return template.format(institute_name=institute_name or "us")


def default_suggested_questions(institute_type: object) -> list[str]:
    return list(_SUGGESTED[normalise_type(institute_type)])
