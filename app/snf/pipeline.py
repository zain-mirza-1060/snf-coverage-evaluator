"""Orchestrates extract -> ground -> rules -> decide (spec section 2)."""
from __future__ import annotations

from datetime import date
from typing import Callable

from . import rules
from .grounding import ground
from .models import Criteria, EvaluationResult, Extraction

Extractor = Callable[[str], Extraction]


def evaluate(
    document: str,
    as_of: date = rules.DEFAULT_AS_OF,
    extractor: Extractor | None = None,
) -> EvaluationResult:
    """Evaluate one discharge summary. `extractor` is injectable so tests can run offline."""
    meta = {"rules_version": rules.RULES_VERSION}
    if extractor is None:
        from . import extractor as llm

        extractor = llm.extract
        meta |= {"model": llm.model_name(), "prompt_version": llm.PROMPT_VERSION}

    raw = extractor(document)
    grounded, warnings = ground(raw, document)
    functional, cat_warnings = rules.normalize_categories(grounded.functional)
    grounded = grounded.model_copy(update={"functional": functional})
    warnings += cat_warnings

    criteria = Criteria(
        therapy=rules.evaluate_therapy(grounded.functional),
        iv_antibiotics=rules.evaluate_iv_antibiotics(grounded.antibiotics, as_of),
    )
    return EvaluationResult(
        decision=rules.decide(criteria),
        as_of_date=as_of.isoformat(),
        criteria=criteria,
        warnings=warnings,
        extraction=grounded,
        meta=meta,
    )
