"""End-to-end pipeline on the 3 sample scenarios with the LLM replaced by golden extractions.

Proves that IF extraction is correct, the deterministic pipeline (ground -> normalize ->
rules -> decide) produces the right answer, and that the answer flips for the right reasons
when individual facts change.
"""
from datetime import date

import pytest

from app.snf.models import AbxStatus, AssistLevel as L, Category as C, CriterionResult as R, Decision as D, Route
from app.snf.pipeline import evaluate
from tests.scenarios import EXPECTED, GOLDEN, load_doc


def run(n, extraction=None, as_of=date(2026, 9, 28)):
    ex = extraction or GOLDEN[n].model_copy(deep=True)
    return evaluate(load_doc(n), as_of=as_of, extractor=lambda _t: ex)


def mutated(n):
    return GOLDEN[n].model_copy(deep=True)


def clof(ex, activity):
    return next(e for e in ex.functional if e.timeframe.value == "CLOF" and e.activity == activity)


# ------------------------------------------------------------------ baseline scenarios
@pytest.mark.parametrize("n", [1, 2, 3])
def test_scenario_outcome(n):
    decision, c1, c2 = EXPECTED[n]
    r = run(n)
    assert (r.decision, r.criteria.therapy.result, r.criteria.iv_antibiotics.result) == (decision, c1, c2)
    assert r.warnings == []


def test_doc01_reasons():
    r = run(1)
    assert "modi(2) -> CLOF maxa(7)" in r.criteria.therapy.reason
    assert "Cefazolin IV completed" in r.criteria.iv_antibiotics.reason


def test_doc02_reasons():
    r = run(2)
    assert "no decline" in r.criteria.therapy.reason
    assert "2026-10-31 covers as_of 2026-09-28" in r.criteria.iv_antibiotics.reason
    assert any("10/31/2026" in e for e in r.criteria.iv_antibiotics.evidence)


def test_doc03_reasons():
    r = run(3)
    assert r.criteria.therapy.reason.count("declined, no hands-on assist") == 2
    assert "Ceftriaxone IV discontinued" in r.criteria.iv_antibiotics.reason


def test_result_is_json_serializable_with_meta():
    payload = run(1).model_dump(mode="json")
    assert payload["decision"] == "QUALIFIES"
    assert payload["meta"]["rules_version"] == "v1"


# ------------------------------------------------------------------ what-if mutations
def test_doc01_if_clof_were_cga_it_would_not_qualify():
    ex = mutated(1)
    for e in ex.functional:
        if e.timeframe.value == "CLOF" and e.category in (C.transfers, C.ambulation):
            e.level = L.cga
    assert run(1, ex).decision == D.DOES_NOT_QUALIFY


def test_doc01_therapy_is_date_independent():
    assert run(1, as_of=date(2026, 9, 15)).decision == D.QUALIFIES


def test_doc02_if_iv_ended_before_as_of_it_would_not_qualify():
    ex = mutated(2)
    ex.antibiotics[-1].end_date = "2026-09-27"
    assert run(2, ex).decision == D.DOES_NOT_QUALIFY


def test_doc02_after_course_ends_it_would_not_qualify():
    assert run(2, as_of=date(2026, 11, 1)).decision == D.DOES_NOT_QUALIFY


def test_doc02_missing_end_date_needs_review():
    ex = mutated(2)
    ex.antibiotics[-1].end_date = None
    assert run(2, ex).decision == D.NEEDS_REVIEW


def test_doc03_if_cipro_were_iv_it_would_qualify():
    ex = mutated(3)
    ex.antibiotics[-1].route = Route.IV
    assert run(3, ex).decision == D.QUALIFIES


def test_doc03_if_transfers_needed_min_assist_it_would_qualify():
    ex = mutated(3)
    clof(ex, "Transfers").level = L.mina
    r = run(3, ex)
    assert r.decision == D.QUALIFIES and r.criteria.therapy.result == R.MET


def test_doc03_stairs_miscategorized_by_llm_is_corrected():
    """Real failure seen from the LLM: Stairs tagged as transfers. Even at dep it must not count."""
    ex = mutated(3)
    stairs = clof(ex, "Stairs")
    stairs.category, stairs.level = C.transfers, L.dep
    r = run(3, ex)
    assert r.decision == D.DOES_NOT_QUALIFY
    assert any("recategorized CLOF 'Stairs'" in w for w in r.warnings)


def test_hallucinated_fact_is_dropped_and_cannot_qualify():
    """LLM claims an ongoing IV course with a quote the doc never contains -> dropped."""
    ex = mutated(3)
    bad = ex.antibiotics[0]
    bad.end_date, bad.status = "2026-10-15", AbxStatus.active
    bad.evidence = "Ceftriaxone 1 g IV daily through 10/15/2026"
    r = run(3, ex)
    assert r.decision == D.DOES_NOT_QUALIFY
    assert any("dropped ungrounded antibiotic Ceftriaxone" in w for w in r.warnings)


def test_ungrounded_therapy_facts_lead_to_review_not_a_guess():
    ex = mutated(1)
    for e in ex.functional:
        e.evidence = "made up"
    r = run(1, ex)
    assert r.criteria.therapy.result == R.INSUFFICIENT
    assert r.decision == D.NEEDS_REVIEW
