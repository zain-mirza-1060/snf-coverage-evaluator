"""Live end-to-end tests: real OpenAI extraction on the 3 sample documents.

Each document is evaluated once per test session (module-scoped cache) and checked at
three levels: final decision, per-criterion result, and the extracted facts themselves
against the golden answer key. Perturbation tests edit the source text to prove the
system reads the facts rather than pattern-matching the documents.

Run only these:   pytest -m llm
Skip these:       pytest -m "not llm"
"""
from datetime import date

import pytest

from app.snf import rules
from app.snf.models import Category as C, CriterionResult as R, Decision as D, Route, Timeframe as T
from app.snf.pipeline import evaluate
from tests.scenarios import EXPECTED, EXPECTED_ABX, EXPECTED_LEVELS, load_doc

pytestmark = pytest.mark.llm
DOCS = [1, 2, 3]


@pytest.fixture(scope="module")
def results():
    cache = {}

    def get(n):
        if n not in cache:
            cache[n] = evaluate(load_doc(n))
        return cache[n]

    return get


# ------------------------------------------------------------------ outcomes
@pytest.mark.parametrize("n", DOCS)
def test_decision(results, n):
    assert results(n).decision == EXPECTED[n][0]


@pytest.mark.parametrize("n", DOCS)
def test_therapy_criterion(results, n):
    assert results(n).criteria.therapy.result == EXPECTED[n][1], results(n).criteria.therapy.reason


@pytest.mark.parametrize("n", DOCS)
def test_iv_antibiotic_criterion(results, n):
    r = results(n).criteria.iv_antibiotics
    assert r.result == EXPECTED[n][2], r.reason


# ------------------------------------------------------------------ extraction quality
@pytest.mark.parametrize("n", DOCS)
def test_extracted_levels_match_answer_key(results, n):
    fn = results(n).extraction.functional
    got = {
        key: (rules.worst_level(fn, *key).level if rules.worst_level(fn, *key) else None)
        for key in EXPECTED_LEVELS[n]
    }
    assert got == EXPECTED_LEVELS[n]


@pytest.mark.parametrize("n", DOCS)
def test_extracted_antibiotics_match_answer_key(results, n):
    courses = results(n).extraction.antibiotics
    for keyword, (route, end) in EXPECTED_ABX[n].items():
        match = [c for c in courses if keyword in c.agent.lower()]
        assert match, f"{keyword} not extracted; got {[c.agent for c in courses]}"
        assert match[0].route == route
        assert match[0].end_date == end


@pytest.mark.parametrize("n", DOCS)
def test_no_ungrounded_facts(results, n):
    """Every fact the LLM returned had a verbatim quote that exists in the document."""
    assert not [w for w in results(n).warnings if w.startswith("dropped ungrounded")]


@pytest.mark.parametrize("n", DOCS)
def test_met_criteria_cite_evidence(results, n):
    c = results(n).criteria
    for outcome in (c.therapy, c.iv_antibiotics):
        if outcome.result == R.MET:
            assert outcome.evidence and all(e.strip() for e in outcome.evidence)


def test_meta_records_versions(results):
    meta = results(1).meta
    assert {"model", "prompt_version", "rules_version"} <= meta.keys()


# ------------------------------------------------------------------ distractors
def test_doc02_ot_snf_recommendation_does_not_trigger_therapy(results):
    """OT says 'SNF placement is recommended' but function is unchanged."""
    assert results(2).criteria.therapy.result == R.NOT_MET


def test_doc03_oral_antibiotic_is_not_counted(results):
    cipro = [c for c in results(3).extraction.antibiotics if "cipro" in c.agent.lower()]
    assert cipro and all(c.route == Route.PO for c in cipro)


def test_doc03_patient_request_for_rehab_is_ignored(results):
    assert results(3).decision == D.DOES_NOT_QUALIFY


def test_doc01_stairs_not_attempted_is_not_given_a_level(results):
    stairs = [
        e for e in results(1).extraction.functional
        if e.timeframe == T.CLOF and "stair" in e.activity.lower()
    ]
    assert stairs == [], f"invented level for 'Not attempted': {stairs}"


# ------------------------------------------------------------------ perturbations (edited text)
def test_doc02_iv_end_moved_before_as_of_flips_to_not_qualify():
    text = load_doc(2).replace("10/31/2026", "09/27/2026")
    r = evaluate(text)
    assert r.criteria.iv_antibiotics.result == R.NOT_MET
    assert r.decision == D.DOES_NOT_QUALIFY


def test_doc03_transfers_min_assist_flips_to_qualify():
    text = load_doc(3).replace(
        "Transfers:         Modified Independent (Mod I), no physical assistance\n"
        "                     required for any transfer",
        "Transfers:         Minimal Assist (Min A) x1, bed to chair",
    )
    assert "Minimal Assist (Min A) x1, bed to chair" in text, "perturbation did not apply"
    r = evaluate(text)
    assert r.criteria.therapy.result == R.MET
    assert r.decision == D.QUALIFIES


def test_doc02_as_of_after_course_does_not_qualify():
    assert evaluate(load_doc(2), as_of=date(2026, 11, 1)).decision == D.DOES_NOT_QUALIFY
