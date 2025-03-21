"""Unit tests for the deterministic rules (spec section 3). No LLM, no I/O."""
from datetime import date

import pytest

from app.snf import rules
from app.snf.models import (
    AbxStatus as S,
    AssistLevel as L,
    Category as C,
    Criteria,
    CriterionOutcome,
    CriterionResult as R,
    Decision as D,
    Route,
    Timeframe as T,
)
from tests.scenarios import abx, fe

AS_OF = date(2026, 9, 28)
ALL_LEVELS = list(L)


def therapy(plof_t, clof_t, plof_a=L.modi, clof_a=L.modi):
    return [
        fe(T.PLOF, "Transfers", C.transfers, plof_t, "x"),
        fe(T.CLOF, "Transfers", C.transfers, clof_t, "x"),
        fe(T.PLOF, "Ambulation", C.ambulation, plof_a, "x"),
        fe(T.CLOF, "Ambulation", C.ambulation, clof_a, "x"),
    ]


# ================================================================ assistance levels (3.1)
def test_rank_order_matches_spec():
    assert [rules.RANK[lvl] for lvl in ALL_LEVELS] == list(range(1, 9))


@pytest.mark.parametrize("level", ALL_LEVELS)
def test_hands_on_is_exactly_levels_5_to_8(level):
    assert rules.is_hands_on(level) == (level in {L.mina, L.moda, L.maxa, L.dep})


# ================================================================ category guard (3.2)
@pytest.mark.parametrize(
    "activity, llm_cat, expected",
    [
        ("Stairs", C.transfers, C.other),          # real LLM mistake seen on doc 03
        ("Bed mobility", C.transfers, C.other),
        ("Sit to stand", C.other, C.transfers),
        ("Sit-to-stand", C.other, C.transfers),
        ("Transfers", C.other, C.transfers),
        ("Toilet transfer", C.transfers, C.other),  # ADL wins over 'transfer'
        ("Ambulation", C.other, C.ambulation),
        ("Gait", C.other, C.ambulation),
        ("Walking", C.other, C.ambulation),
        ("Bathing", C.ambulation, C.other),
        ("Wheelchair mobility", C.ambulation, C.ambulation),  # unknown label -> LLM fallback
    ],
)
def test_categorize(activity, llm_cat, expected):
    assert rules.categorize(activity, llm_cat) == expected


def test_normalize_categories_reports_overrides():
    entries = [fe(T.CLOF, "Stairs", C.transfers, L.maxa, "x"), fe(T.CLOF, "Transfers", C.transfers, L.modi, "x")]
    out, warnings = rules.normalize_categories(entries)
    assert [e.category for e in out] == [C.other, C.transfers]
    assert len(warnings) == 1 and "Stairs" in warnings[0]


def test_worst_level_picks_most_dependent():
    entries = [
        fe(T.CLOF, "Transfers", C.transfers, L.mina, "a"),
        fe(T.CLOF, "Sit to stand", C.transfers, L.maxa, "b"),
        fe(T.PLOF, "Transfers", C.transfers, L.dep, "c"),  # other timeframe, ignored
    ]
    assert rules.worst_level(entries, T.CLOF, C.transfers).level == L.maxa
    assert rules.worst_level(entries, T.CLOF, C.ambulation) is None


# ================================================================ criterion 1 (3.3)
@pytest.mark.parametrize("plof", ALL_LEVELS)
@pytest.mark.parametrize("clof", ALL_LEVELS)
def test_therapy_full_matrix_on_transfers(plof, clof):
    """Every PLOF x CLOF combination: MET iff declined AND hands-on."""
    out = rules.evaluate_therapy(therapy(plof, clof, plof_a=L.ind, clof_a=L.ind))
    expected = rules.RANK[clof] > rules.RANK[plof] and rules.RANK[clof] >= 5
    assert out.result == (R.MET if expected else R.NOT_MET)


def test_therapy_met_via_ambulation_only():
    out = rules.evaluate_therapy(therapy(L.modi, L.modi, plof_a=L.modi, clof_a=L.mina))
    assert out.result == R.MET and out.reason.startswith("ambulation")


def test_therapy_cga_is_not_hands_on():
    """Boundary: decline to CGA (rank 4) is not hands-on per the bolding (assumption A3)."""
    assert rules.evaluate_therapy(therapy(L.ind, L.cga)).result == R.NOT_MET


def test_therapy_min_assist_is_hands_on():
    """Boundary: decline to Min A (rank 5) is the first hands-on level."""
    assert rules.evaluate_therapy(therapy(L.ind, L.mina)).result == R.MET


def test_therapy_hands_on_without_decline_is_not_met():
    """Chronically dependent patient: hands-on now but same as before."""
    assert rules.evaluate_therapy(therapy(L.maxa, L.maxa, L.maxa, L.maxa)).result == R.NOT_MET


def test_therapy_improvement_is_not_met():
    assert rules.evaluate_therapy(therapy(L.dep, L.moda, L.dep, L.moda)).result == R.NOT_MET


def test_therapy_decline_must_be_in_same_activity():
    """Assumption A1: transfers declined (not hands-on), ambulation hands-on (no decline)."""
    out = rules.evaluate_therapy(therapy(L.ind, L.sup, plof_a=L.moda, clof_a=L.moda))
    assert out.result == R.NOT_MET


def test_therapy_other_categories_ignored():
    entries = therapy(L.modi, L.modi) + [
        fe(T.PLOF, "Stairs", C.other, L.ind, "x"),
        fe(T.CLOF, "Stairs", C.other, L.dep, "x"),
    ]
    assert rules.evaluate_therapy(entries).result == R.NOT_MET


def test_therapy_missing_plof_is_insufficient():
    entries = [e for e in therapy(L.modi, L.modi) if not (e.timeframe == T.PLOF and e.category == C.ambulation)]
    out = rules.evaluate_therapy(entries)
    assert out.result == R.INSUFFICIENT and "ambulation: missing PLOF" in out.reason


def test_therapy_missing_data_does_not_block_a_met():
    entries = [e for e in therapy(L.modi, L.maxa) if e.category == C.transfers]
    assert rules.evaluate_therapy(entries).result == R.MET


def test_therapy_no_entries_is_insufficient():
    assert rules.evaluate_therapy([]).result == R.INSUFFICIENT


def test_therapy_met_carries_both_evidence_quotes():
    entries = [
        fe(T.PLOF, "Transfers", C.transfers, L.modi, "before"),
        fe(T.CLOF, "Transfers", C.transfers, L.maxa, "after"),
    ]
    assert rules.evaluate_therapy(entries).evidence == ["before", "after"]


# ================================================================ criterion 2 (3.4)
def iv(start, end, status=S.active, route=Route.IV, agent="Cefazolin"):
    return abx(agent, route, start, end, status, "x")


@pytest.mark.parametrize(
    "course, expected",
    [
        (iv("2026-09-18", "2026-10-31"), R.MET),                         # doc 02 shape
        (iv("2026-09-18", "2026-09-28"), R.MET),                         # ends on as_of (inclusive)
        (iv("2026-09-28", "2026-10-05"), R.MET),                         # starts on as_of (inclusive)
        (iv("2026-09-18", "2026-09-27"), R.NOT_MET),                     # ended day before
        (iv("2026-09-29", "2026-10-05"), R.NOT_MET),                     # starts day after
        (iv("2026-09-15", "2026-09-16", S.completed), R.NOT_MET),        # doc 01 shape
        (iv("2026-09-18", "2026-09-22", S.discontinued), R.NOT_MET),     # doc 03 shape
        (iv("2026-09-22", "2026-10-01", route=Route.PO), R.NOT_MET),     # oral, active
        (iv("2026-09-22", "2026-10-01", route=Route.other), R.NOT_MET),  # IM etc.
        (iv("2026-09-18", None), R.INSUFFICIENT),                        # active, no end date
        (iv(None, "2026-10-31"), R.INSUFFICIENT),                        # no start date
        (iv("2026-09-18", None, S.discontinued), R.NOT_MET),             # stopped, no date
        (iv("2026-09-18", "2026-10-31", S.completed), R.INSUFFICIENT),   # contradiction
        (iv("2026-09-18", "not a date"), R.INSUFFICIENT),                # unparseable
    ],
)
def test_iv_antibiotic_cases(course, expected):
    assert rules.evaluate_iv_antibiotics([course], AS_OF).result == expected


def test_iv_no_courses_is_not_met():
    assert rules.evaluate_iv_antibiotics([], AS_OF).result == R.NOT_MET


def test_iv_any_current_course_wins():
    courses = [
        iv("2026-09-16", "2026-09-18", S.discontinued, agent="Vancomycin"),
        iv("2026-09-18", None, agent="Mystery"),
        iv("2026-09-18", "2026-10-31", agent="Cefazolin"),
    ]
    out = rules.evaluate_iv_antibiotics(courses, AS_OF)
    assert out.result == R.MET and "Cefazolin" in out.reason


def test_iv_as_of_is_a_parameter():
    course = [iv("2026-09-18", "2026-10-31")]
    assert rules.evaluate_iv_antibiotics(course, date(2026, 11, 1)).result == R.NOT_MET
    assert rules.evaluate_iv_antibiotics(course, date(2026, 10, 31)).result == R.MET


# ================================================================ decision (3.5)
def outcome(r):
    return CriterionOutcome(result=r, reason="")


@pytest.mark.parametrize("c1", list(R))
@pytest.mark.parametrize("c2", list(R))
def test_decision_table(c1, c2):
    d = rules.decide(Criteria(therapy=outcome(c1), iv_antibiotics=outcome(c2)))
    if R.MET in (c1, c2):
        assert d == D.QUALIFIES
    elif c1 == c2 == R.NOT_MET:
        assert d == D.DOES_NOT_QUALIFY
    else:
        assert d == D.NEEDS_REVIEW
