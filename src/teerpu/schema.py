"""What we extract from a judgment, as one validated record.

Fields are chosen to be checkable against the text by a non-lawyer: every value should be
findable in the judgment. Free-text interpretation is limited to `relief_summary`, which is
not scored automatically.
"""

from __future__ import annotations

import json
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

COURTS = ("Telangana HC", "Andhra Pradesh HC")
OUTCOMES = (
    "allowed",          # petition/appeal succeeds
    "partly_allowed",
    "dismissed",
    "disposed",         # "disposed of" with directions, closed, infructuous
    "bail_granted",
    "bail_rejected",
    "withdrawn",
    "remanded",         # sent back to a lower court/authority for fresh decision
    "other",
)

Court = Literal["Telangana HC", "Andhra Pradesh HC"]
Outcome = Literal["allowed", "partly_allowed", "dismissed", "disposed", "bail_granted", "bail_rejected",
                  "withdrawn", "remanded", "other"]


class StatuteRef(BaseModel):
    act: str = Field(description='Act or code as written, e.g. "Code of Criminal Procedure, 1973", "Constitution of India"')
    section: str = Field(description='One section or article number, e.g. "438" or "226" or "13(1)(e)"')


class Judgment(BaseModel):
    court: Optional[Court] = Field(None, description="Which High Court delivered the judgment")
    case_numbers: List[str] = Field(default_factory=list,
                                    description='Every case number decided, e.g. "W.P. No. 12345 of 2023"')
    case_type: Optional[str] = Field(None, description='Type of the main case as abbreviated, e.g. "WP", "CRLP", "WA"')
    decision_date: Optional[str] = Field(None, description="Date the judgment was delivered, as YYYY-MM-DD")
    judges: List[str] = Field(default_factory=list, description="Judges on the bench, names only")
    petitioners: List[str] = Field(default_factory=list,
                                   description="Petitioner/appellant names (first party), without '...Petitioner' labels")
    respondents: List[str] = Field(default_factory=list,
                                   description="Respondent names (opposing party), without '...Respondent' labels")
    statutes: List[StatuteRef] = Field(default_factory=list,
                                       description="Every statutory provision cited (act + section/article), one entry per section")
    outcome: Optional[Outcome] = Field(None, description="Final result for the main case")
    relief_summary: Optional[str] = Field(None, description="One sentence: what the court ordered")

    @field_validator("decision_date")
    @classmethod
    def _iso_date(cls, v: Optional[str]) -> Optional[str]:
        if v in (None, ""):
            return None
        from datetime import date

        date.fromisoformat(v)  # raises ValueError for anything that isn't YYYY-MM-DD
        return v

    @field_validator("case_numbers", "judges", "petitioners", "respondents")
    @classmethod
    def _strip_items(cls, v: List[str]) -> List[str]:
        return [s.strip() for s in v if s and s.strip()]


FIELDS = list(Judgment.model_fields)
LIST_FIELDS = ["case_numbers", "judges", "petitioners", "respondents", "statutes"]
SCALAR_FIELDS = ["court", "case_type", "decision_date", "outcome"]
UNSCORED_FIELDS = ["relief_summary"]


def json_schema_text() -> str:
    """Compact JSON schema for the prompt."""
    return json.dumps(Judgment.model_json_schema(), ensure_ascii=False, separators=(",", ":"))


def empty() -> Judgment:
    return Judgment()
