"""The bot's widget settings: what the customer configures, validated on write.

`bots.config` is jsonb, which means anything can be written into it and the
widget has to cope with whatever comes back. A Pydantic model on the write path
is what stops that: the dashboard cannot save a colour that is not a colour or
nine suggested questions, so the widget can render the values without defending
against each one.

Read is deliberately forgiving in the other direction - `from_stored` falls back
to defaults rather than raising - because a bot saved by an older version of this
schema must still answer questions. A validation error on read would take a
working chatbot off a customer's website.

PUBLIC FIELDS ONLY is the other job here. The widget's config endpoint is
unauthenticated and reachable by anyone with a site key, so `public_fields()`
exists to make the boundary a list someone can read rather than a property of
whichever serialiser the endpoint happens to use.
"""

from __future__ import annotations

import re
from typing import Any, Literal, cast

from pydantic import BaseModel, Field, field_validator

from app.modules.widget.defaults import (
    DEFAULT_INSTITUTE_TYPE,
    InstituteType,
    default_suggested_questions,
    default_welcome,
)

MAX_SUGGESTED_QUESTIONS = 4
MAX_WELCOME_CHARS = 300
MAX_QUESTION_CHARS = 120
MAX_CONSENT_CHARS = 400

# #rgb or #rrggbb. A named colour or an arbitrary CSS value is refused because
# the widget interpolates this into a style attribute, and "anything the browser
# accepts" there includes things that are not colours.
_HEX_COLOUR_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")

DEFAULT_PRIMARY_COLOUR = "#1d4ed8"
# Kept for the one thing it is still needed for: recognising a stored value as
# "the old default" rather than something the owner wrote. New bots leave
# welcome_message empty and get a message chosen by institute_type instead -
# see widget/defaults.py and effective_welcome().
LEGACY_DEFAULT_WELCOME = "Hello! Ask me anything about our courses, fees or admissions."
DEFAULT_WELCOME = ""
DEFAULT_LAUNCHER_LABEL = "Chat with us"

LeadField = Literal["name", "phone", "email", "course_interest"]
# Name and phone are always collected; the others are optional per bot. An
# enquiry without a way to call the person back is not a lead.
REQUIRED_LEAD_FIELDS: tuple[LeadField, ...] = ("name", "phone")


class LeadFormConfig(BaseModel):
    enabled: bool = True
    fields: list[LeadField] = Field(
        default_factory=lambda: cast("list[LeadField]", ["name", "phone", "email"])
    )
    consent_text: str = Field(default="", max_length=MAX_CONSENT_CHARS)

    @field_validator("fields")
    @classmethod
    def _always_collect_a_way_to_reply(cls, value: list[LeadField]) -> list[LeadField]:
        ordered: list[LeadField] = []
        for field in (*REQUIRED_LEAD_FIELDS, "email", "course_interest"):
            wanted = field in REQUIRED_LEAD_FIELDS or field in value
            if wanted and field not in ordered:
                ordered.append(field)
        return ordered

    def consent_text_for(self, institute_name: str) -> str:
        """The exact words shown next to the checkbox.

        Stored verbatim on the lead, so this is the function that decides what a
        person is agreeing to. The default names the institute because "I agree
        to be contacted" by an unnamed party is not meaningful consent.
        """
        if self.consent_text.strip():
            return self.consent_text.strip()
        return f"I agree that {institute_name} may contact me about admissions."


class WidgetConfig(BaseModel):
    """Everything a customer can configure about the widget."""

    display_name: str = Field(default="", max_length=60)
    logo_url: str | None = None
    primary_colour: str = DEFAULT_PRIMARY_COLOUR
    position: Literal["bottom-right", "bottom-left"] = "bottom-right"
    # Empty means "not customised": the message is then chosen by institute_type
    # at render time, so it also follows a corrected institute name. A non-empty
    # value is the owner's own words and is never replaced.
    welcome_message: str = Field(default=DEFAULT_WELCOME, max_length=MAX_WELCOME_CHARS)
    launcher_label: str = Field(default=DEFAULT_LAUNCHER_LABEL, max_length=40)
    suggested_questions: list[str] = Field(default_factory=list)
    lead_form: LeadFormConfig = Field(default_factory=LeadFormConfig)
    # The institute's own number, shown by "Talk to a counsellor" when the lead
    # form is off.
    contact_phone: str | None = None

    # --- settings the widget never sees ------------------------------------
    # Kept in the same model so there is one schema per bot, but excluded from
    # public_fields(). fallback_message and tone are read by the answer pipeline.
    fallback_message: str | None = None
    tone: str | None = None
    # What kind of institute this is. Drives the default welcome message and
    # suggested questions, which are wrong in different ways for a college and a
    # coaching class.
    institute_type: InstituteType = DEFAULT_INSTITUTE_TYPE  # type: ignore[assignment]
    # The institute's own name and the other names its pages use for itself.
    # Defaulted from the tenant name at signup. Read by retrieval, which
    # substitutes them for "the college" before embedding - see
    # retrieval/query_rewrite.py.
    institute_name: str = Field(default="", max_length=120)
    institute_aliases: list[str] = Field(default_factory=list)

    @field_validator("institute_aliases")
    @classmethod
    def _at_most_five_aliases(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for alias in value:
            text = str(alias).strip()
            if text and text not in cleaned:
                cleaned.append(text)
        if len(cleaned) > 5:
            raise ValueError("At most 5 alternative names")
        return cleaned

    def effective_welcome(self, institute_name: str) -> str:
        """The welcome the visitor sees.

        The owner's own words if they wrote any, otherwise one chosen by
        institute_type. The old shipped default counts as "not customised": an
        owner who never touched the field should get the better copy, and that is
        only knowable by recognising the string nobody chose.
        """
        written = self.welcome_message.strip()
        if written and written != LEGACY_DEFAULT_WELCOME:
            return written
        return default_welcome(self.institute_type, institute_name or self.display_name)

    def effective_suggested_questions(self) -> list[str]:
        if self.suggested_questions:
            return self.suggested_questions[:MAX_SUGGESTED_QUESTIONS]
        return default_suggested_questions(self.institute_type)[:MAX_SUGGESTED_QUESTIONS]

    @field_validator("primary_colour")
    @classmethod
    def _must_be_a_hex_colour(cls, value: str) -> str:
        text = (value or "").strip()
        if not text:
            return DEFAULT_PRIMARY_COLOUR
        if not _HEX_COLOUR_RE.match(text):
            raise ValueError("Use a hex colour such as #1d4ed8")
        return text.lower()

    @field_validator("suggested_questions")
    @classmethod
    def _at_most_four_non_empty(cls, value: list[str]) -> list[str]:
        cleaned = [q.strip() for q in value if q and q.strip()]
        if len(cleaned) > MAX_SUGGESTED_QUESTIONS:
            raise ValueError(f"At most {MAX_SUGGESTED_QUESTIONS} suggested questions")
        for question in cleaned:
            if len(question) > MAX_QUESTION_CHARS:
                raise ValueError(
                    f"Keep each suggested question under {MAX_QUESTION_CHARS} characters"
                )
        return cleaned

    @field_validator("logo_url")
    @classmethod
    def _logo_must_be_ours(cls, value: str | None) -> str | None:
        """Only a path we serve.

        An arbitrary URL here would be rendered by the widget in an <img> on the
        customer's page, which makes it a way to point every visitor's browser at
        a third party - a tracking pixel at best. Uploaded logos are re-encoded
        and served from /w/v1/assets/, so a relative path is all that is valid.
        """
        if value is None or not value.strip():
            return None
        text = value.strip()
        if not text.startswith("/w/v1/assets/"):
            raise ValueError("The logo must be an uploaded file")
        return text

    @classmethod
    def from_stored(cls, raw: dict[str, Any] | None) -> WidgetConfig:
        """Reads a stored config, falling back rather than raising.

        A bot written by an older schema must still answer questions: a
        ValidationError on this path would take a working chatbot off a
        customer's website, which is a far worse outcome than one odd colour.
        """
        try:
            return cls.model_validate(raw or {})
        except Exception:  # noqa: BLE001 - deliberately forgiving on read
            data = dict(raw or {})
            safe: dict[str, Any] = {}
            for name in cls.model_fields:
                if name in data:
                    safe[name] = data[name]
            # Try again field by field, dropping whatever will not validate.
            for name in list(safe):
                try:
                    cls.model_validate({name: safe[name]})
                except Exception:  # noqa: BLE001
                    safe.pop(name)
            return cls.model_validate(safe)

    def public_fields(self, *, institute_name: str, status: str) -> dict[str, Any]:
        """What the unauthenticated config endpoint may return.

        An explicit list, not a serialiser exclusion: the cost of forgetting to
        exclude something here is publishing it to anyone holding a site key, and
        a list is reviewable in a way that `exclude=` is not.
        """
        return {
            "display_name": self.display_name or institute_name,
            "logo_url": self.logo_url,
            "primary_colour": self.primary_colour,
            "position": self.position,
            "welcome_message": self.effective_welcome(institute_name),
            "launcher_label": self.launcher_label,
            "suggested_questions": self.effective_suggested_questions(),
            "lead_form": {
                "enabled": self.lead_form.enabled,
                "fields": self.lead_form.fields,
                "consent_text": self.lead_form.consent_text_for(institute_name),
            },
            "contact_phone": self.contact_phone,
            "status": status,
        }
