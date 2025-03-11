"""Schemas for the SNF coverage pipeline.

`Extraction` and its children are the LLM's output contract (OpenAI structured outputs,
strict mode: every field required, no defaults). Everything else is produced by
deterministic code.
"""
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


# ---------------------------------------------------------------- enums
class AssistLevel(str, Enum):
    ind = "ind"    # 1 Independent
    modi = "modi"  # 2 Modified Independent
    sup = "sup"    # 3 Supervision or Setup
    cga = "cga"    # 4 Contact Guard Assist
    mina = "mina"  # 5 Minimal Assist        (hands-on)
    moda = "moda"  # 6 Moderate Assist       (hands-on)
    maxa = "maxa"  # 7 Maximal Assist        (hands-on)
    dep = "dep"    # 8 Dependent             (hands-on)


class Timeframe(str, Enum):
    PLOF = "PLOF"
    CLOF = "CLOF"


class Category(str, Enum):
    transfers = "transfers"
    ambulation = "ambulation"
    other = "other"


class Route(str, Enum):
    IV = "IV"
    PO = "PO"
    other = "other"


class AbxStatus(str, Enum):
    active = "active"
    completed = "completed"
    discontinued = "discontinued"
    unknown = "unknown"


class CriterionResult(str, Enum):
    MET = "MET"
    NOT_MET = "NOT_MET"
    INSUFFICIENT = "INSUFFICIENT"


class Decision(str, Enum):
    QUALIFIES = "QUALIFIES"
    DOES_NOT_QUALIFY = "DOES_NOT_QUALIFY"
    NEEDS_REVIEW = "NEEDS_REVIEW"


# ---------------------------------------------------------------- LLM extraction contract
class FunctionalEntry(BaseModel):
    timeframe: Timeframe
    activity: str = Field(description="Raw activity label as written, e.g. 'Sit to stand'")
    category: Category
    level: AssistLevel
    evidence: str = Field(description="Verbatim quote from the document supporting this entry")


class AntibioticCourse(BaseModel):
    agent: str
    route: Route
    start_date: str | None = Field(description="ISO date YYYY-MM-DD, or null if not stated")
    end_date: str | None = Field(
        description="ISO date YYYY-MM-DD of the actual stop or planned end, or null if not stated"
    )
    status: AbxStatus
    evidence: str = Field(description="Verbatim quote from the document supporting this course")


class Extraction(BaseModel):
    functional: list[FunctionalEntry]
    antibiotics: list[AntibioticCourse]


# ---------------------------------------------------------------- deterministic outputs
class CriterionOutcome(BaseModel):
    result: CriterionResult
    reason: str
    evidence: list[str] = []


class Criteria(BaseModel):
    therapy: CriterionOutcome
    iv_antibiotics: CriterionOutcome


class EvaluationResult(BaseModel):
    decision: Decision
    as_of_date: str
    criteria: Criteria
    warnings: list[str] = []
    extraction: Extraction
    meta: dict[str, str] = {}
