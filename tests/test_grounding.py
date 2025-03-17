"""Evidence grounding (spec 3.6)."""
import pytest

from app.snf.grounding import ground, is_grounded
from app.snf.models import AbxStatus, AssistLevel as L, Category as C, Extraction, Route, Timeframe as T
from tests.scenarios import GOLDEN, abx, fe, load_doc

SOURCE = """Transfers:         Maximal Assist (Max A) x1, bed to chair,
                   squat pivot"""


@pytest.mark.parametrize(
    "evidence, expected",
    [
        ("Transfers: Maximal Assist (Max A) x1", True),           # whitespace collapsed
        ("TRANSFERS: maximal assist", True),                       # case-insensitive
        ("bed to chair, squat pivot", True),                       # spans a line break
        ("Transfers: Minimal Assist (Min A)", False),              # hallucinated level
        ("Transfers: Max A", False),                               # paraphrase
        ("", False),
        ("   ", False),
    ],
)
def test_is_grounded(evidence, expected):
    assert is_grounded(evidence, SOURCE) == expected


def test_ground_drops_only_ungrounded_facts():
    ex = Extraction(
        functional=[
            fe(T.CLOF, "Transfers", C.transfers, L.maxa, "Transfers: Maximal Assist (Max A) x1"),
            fe(T.CLOF, "Ambulation", C.ambulation, L.maxa, "Ambulation: Maximal Assist"),
        ],
        antibiotics=[abx("Vancomycin", Route.IV, "2026-09-18", "2026-10-31", AbxStatus.active, "vanc IV")],
    )
    out, warnings = ground(ex, SOURCE)
    assert [e.activity for e in out.functional] == ["Transfers"]
    assert out.antibiotics == []
    assert len(warnings) == 2


@pytest.mark.parametrize("n", [1, 2, 3])
def test_golden_evidence_is_grounded_in_real_docs(n):
    """Guards the answer key itself: every golden quote must exist in its document."""
    _, warnings = ground(GOLDEN[n], load_doc(n))
    assert warnings == []
