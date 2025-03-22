"""Deterministic SNF coverage rules (spec section 3). Pure functions, no I/O, no LLM."""
from __future__ import annotations

from datetime import date

from .models import (
    AbxStatus,
    AntibioticCourse,
    AssistLevel,
    Category,
    Criteria,
    CriterionOutcome,
    CriterionResult,
    Decision,
    FunctionalEntry,
    Route,
    Timeframe,
)

RULES_VERSION = "v1"
DEFAULT_AS_OF = date(2026, 9, 28)

RANK: dict[AssistLevel, int] = {
    AssistLevel.ind: 1,
    AssistLevel.modi: 2,
    AssistLevel.sup: 3,
    AssistLevel.cga: 4,
    AssistLevel.mina: 5,
    AssistLevel.moda: 6,
    AssistLevel.maxa: 7,
    AssistLevel.dep: 8,
}
HANDS_ON_THRESHOLD = 5
THERAPY_CATEGORIES = (Category.transfers, Category.ambulation)
ENDED_STATUSES = {AbxStatus.completed, AbxStatus.discontinued}


def is_hands_on(level: AssistLevel) -> bool:
    return RANK[level] >= HANDS_ON_THRESHOLD


# ---------------------------------------------------------------- normalization (3.2)
# Deterministic category guard: the activity label decides when it is recognisable;
# the LLM's category is only a fallback. Order matters ("bed mobility" before "transfer").
_CATEGORY_KEYWORDS: list[tuple[str, Category]] = [
    ("stair", Category.other),
    ("bed mobility", Category.other),
    ("bath", Category.other),
    ("dress", Category.other),
    ("toilet", Category.other),
    ("sit to stand", Category.transfers),
    ("sit-to-stand", Category.transfers),
    ("transfer", Category.transfers),
    ("ambulat", Category.ambulation),
    ("gait", Category.ambulation),
    ("walk", Category.ambulation),
]


def categorize(activity: str, llm_category: Category) -> Category:
    label = activity.lower()
    for keyword, category in _CATEGORY_KEYWORDS:
        if keyword in label:
            return category
    return llm_category


def normalize_categories(
    entries: list[FunctionalEntry],
) -> tuple[list[FunctionalEntry], list[str]]:
    """Apply the category guard; report every override as a warning."""
    out, warnings = [], []
    for e in entries:
        cat = categorize(e.activity, e.category)
        if cat != e.category:
            warnings.append(
                f"recategorized {e.timeframe.value} '{e.activity}': {e.category.value} -> {cat.value}"
            )
            e = e.model_copy(update={"category": cat})
        out.append(e)
    return out, warnings


def worst_level(
    entries: list[FunctionalEntry], timeframe: Timeframe, category: Category
) -> FunctionalEntry | None:
    """Most dependent (highest-rank) entry in a (timeframe, category) bucket, or None."""
    bucket = [e for e in entries if e.timeframe == timeframe and e.category == category]
    if not bucket:
        return None
    return max(bucket, key=lambda e: RANK[e.level])


# ---------------------------------------------------------------- criterion 1 (3.3)
def evaluate_therapy(entries: list[FunctionalEntry]) -> CriterionOutcome:
    reasons: list[str] = []
    evidence: list[str] = []
    missing = False

    for cat in THERAPY_CATEGORIES:
        plof = worst_level(entries, Timeframe.PLOF, cat)
        clof = worst_level(entries, Timeframe.CLOF, cat)
        if plof is None or clof is None:
            missing = True
            reasons.append(
                f"{cat.value}: missing {'PLOF' if plof is None else ''}"
                f"{' and ' if plof is None and clof is None else ''}{'CLOF' if clof is None else ''}"
            )
            continue

        p, c = RANK[plof.level], RANK[clof.level]
        declined = c > p
        hands_on = c >= HANDS_ON_THRESHOLD
        desc = (
            f"{cat.value}: PLOF {plof.level.value}({p}) -> CLOF {clof.level.value}({c}); "
            f"{'declined' if declined else 'no decline'}, "
            f"{'hands-on' if hands_on else 'no hands-on assist'}"
        )
        if declined and hands_on:
            return CriterionOutcome(
                result=CriterionResult.MET, reason=desc, evidence=[plof.evidence, clof.evidence]
            )
        reasons.append(desc)
        evidence += [plof.evidence, clof.evidence]

    result = CriterionResult.INSUFFICIENT if missing else CriterionResult.NOT_MET
    return CriterionOutcome(result=result, reason="; ".join(reasons), evidence=evidence)


# ---------------------------------------------------------------- criterion 2 (3.4)
def _parse(d: str | None) -> date | None:
    if not d:
        return None
    try:
        return date.fromisoformat(d)
    except ValueError:
        return None


def evaluate_iv_antibiotics(courses: list[AntibioticCourse], as_of: date) -> CriterionOutcome:
    iv = [c for c in courses if c.route == Route.IV]
    if not iv:
        oral = [c.agent for c in courses if c.route != Route.IV]
        suffix = f" (non-IV only: {', '.join(oral)})" if oral else ""
        return CriterionOutcome(
            result=CriterionResult.NOT_MET, reason=f"no IV antibiotic courses{suffix}"
        )

    reasons: list[str] = []
    ambiguous: list[AntibioticCourse] = []
    for c in iv:
        start, end = _parse(c.start_date), _parse(c.end_date)
        if c.status in ENDED_STATUSES and (end is None or end < as_of):
            reasons.append(f"{c.agent} IV {c.status.value}" + (f" {end}" if end else ""))
            continue
        if end is not None and end < as_of:
            reasons.append(f"{c.agent} IV ended {end} (< as_of {as_of})")
            continue
        if start is not None and start > as_of:
            reasons.append(f"{c.agent} IV starts {start} (> as_of {as_of})")
            continue
        if start is None or end is None:
            ambiguous.append(c)
            reasons.append(f"{c.agent} IV status={c.status.value} but start/end date unknown")
            continue
        if c.status in ENDED_STATUSES:
            # dates say current but the note says ended: contradiction -> review
            ambiguous.append(c)
            reasons.append(f"{c.agent} IV dates span as_of but status={c.status.value}")
            continue
        return CriterionOutcome(
            result=CriterionResult.MET,
            reason=f"{c.agent} IV {start} -> {end} covers as_of {as_of}",
            evidence=[c.evidence],
        )

    result = CriterionResult.INSUFFICIENT if ambiguous else CriterionResult.NOT_MET
    return CriterionOutcome(
        result=result, reason="; ".join(reasons), evidence=[c.evidence for c in iv]
    )


# ---------------------------------------------------------------- final decision (3.5)
def decide(criteria: Criteria) -> Decision:
    results = (criteria.therapy.result, criteria.iv_antibiotics.result)
    if CriterionResult.MET in results:
        return Decision.QUALIFIES
    if all(r == CriterionResult.NOT_MET for r in results):
        return Decision.DOES_NOT_QUALIFY
    return Decision.NEEDS_REVIEW
