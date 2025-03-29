"""Shared scenario definitions for the 3 sample documents (spec section 6).

GOLDEN holds hand-verified extractions (what a perfect extractor should return), with
evidence quotes copied from the documents. They let the deterministic half of the
pipeline be tested offline, and serve as the answer key for the live LLM tests.
"""
from __future__ import annotations

from pathlib import Path

from app.snf.models import (
    AbxStatus,
    AntibioticCourse,
    AssistLevel as L,
    Category as C,
    CriterionResult as R,
    Decision as D,
    Extraction,
    FunctionalEntry,
    Route,
    Timeframe as T,
)

DOCS_DIR = Path(__file__).resolve().parent.parent / "Sample Docs"


def load_doc(n: int) -> str:
    return (DOCS_DIR / f"example_doc_{n:02d}.txt").read_text()


def fe(tf: T, activity: str, cat: C, level: L, evidence: str) -> FunctionalEntry:
    return FunctionalEntry(timeframe=tf, activity=activity, category=cat, level=level, evidence=evidence)


def abx(agent, route, start, end, status, evidence) -> AntibioticCourse:
    return AntibioticCourse(
        agent=agent, route=route, start_date=start, end_date=end, status=status, evidence=evidence
    )


# ------------------------------------------------------------------ expected outcomes
# doc -> (decision, therapy result, iv_antibiotics result)
EXPECTED = {
    1: (D.QUALIFIES, R.MET, R.NOT_MET),
    2: (D.QUALIFIES, R.NOT_MET, R.MET),
    3: (D.DOES_NOT_QUALIFY, R.NOT_MET, R.NOT_MET),
}

# doc -> {(timeframe, category): worst level} after normalization
EXPECTED_LEVELS = {
    1: {(T.PLOF, C.transfers): L.modi, (T.PLOF, C.ambulation): L.modi,
        (T.CLOF, C.transfers): L.maxa, (T.CLOF, C.ambulation): L.maxa},
    2: {(T.PLOF, C.transfers): L.modi, (T.PLOF, C.ambulation): L.modi,
        (T.CLOF, C.transfers): L.modi, (T.CLOF, C.ambulation): L.modi},
    3: {(T.PLOF, C.transfers): L.ind, (T.PLOF, C.ambulation): L.ind,
        (T.CLOF, C.transfers): L.modi, (T.CLOF, C.ambulation): L.modi},
}

# doc -> {agent keyword: (route, end_date)}
EXPECTED_ABX = {
    1: {"cefazolin": (Route.IV, "2026-09-16")},
    2: {"vancomycin": (Route.IV, "2026-09-18"),
        "cefepime": (Route.IV, "2026-09-18"),
        "cefazolin": (Route.IV, "2026-10-31")},
    3: {"ceftriaxone": (Route.IV, "2026-09-22"),
        "ciprofloxacin": (Route.PO, "2026-10-01")},
}

# ------------------------------------------------------------------ golden extractions
GOLDEN: dict[int, Extraction] = {
    1: Extraction(
        functional=[
            fe(T.PLOF, "Bed mobility", C.other, L.modi, "Bed mobility: Modified Independent (Mod I)"),
            fe(T.PLOF, "Transfers", C.transfers, L.modi,
               "Transfers: Modified Independent (Mod I), uses furniture for support"),
            fe(T.PLOF, "Ambulation", C.ambulation, L.modi,
               "Ambulation: Modified Independent (Mod I) with single point cane"),
            fe(T.CLOF, "Bed mobility", C.other, L.moda, "Bed mobility: Moderate Assist (Mod A)"),
            fe(T.CLOF, "Sit to stand", C.transfers, L.maxa,
               "Sit to stand: Maximal Assist (Max A) x1 with rolling walker"),
            fe(T.CLOF, "Transfers", C.transfers, L.maxa,
               "Transfers: Maximal Assist (Max A) x1, bed to chair, squat pivot"),
            fe(T.CLOF, "Ambulation", C.ambulation, L.maxa,
               "Ambulation: Maximal Assist (Max A) x1 with rolling walker, 12 feet"),
        ],
        antibiotics=[
            abx("Cefazolin", Route.IV, "2026-09-15", "2026-09-16", AbxStatus.completed,
                "Status at discharge: COMPLETED. No further antibiotic therapy indicated."),
        ],
    ),
    2: Extraction(
        functional=[
            fe(T.PLOF, "Transfers", C.transfers, L.modi, "Transfers: Modified Independent (Mod I)"),
            fe(T.PLOF, "Ambulation", C.ambulation, L.modi,
               "Ambulation: Modified Independent (Mod I) with rolling walker for distances over 200 feet"),
            fe(T.CLOF, "Sit to stand", C.transfers, L.modi,
               "Sit to stand: Modified Independent (Mod I), no physical assist required"),
            fe(T.CLOF, "Transfers", C.transfers, L.modi,
               "Transfers: Modified Independent (Mod I), bed to chair, chair to toilet"),
            fe(T.CLOF, "Ambulation", C.ambulation, L.modi,
               "Ambulation: Modified Independent (Mod I) with rolling walker, 300 feet"),
        ],
        antibiotics=[
            abx("Vancomycin", Route.IV, "2026-09-16", "2026-09-18", AbxStatus.discontinued,
                "Status: Discontinued, narrowed based on susceptibilities"),
            abx("Cefepime", Route.IV, "2026-09-16", "2026-09-18", AbxStatus.discontinued,
                "Status: Discontinued, no gram-negative organism isolated"),
            abx("Cefazolin", Route.IV, "2026-09-18", "2026-10-31", AbxStatus.active,
                "Planned end: 10/31/2026 (six weeks from first negative culture 09/19)"),
        ],
    ),
    3: Extraction(
        functional=[
            fe(T.PLOF, "Transfers", C.transfers, L.ind, "Transfers: Independent"),
            fe(T.PLOF, "Ambulation", C.ambulation, L.ind, "Ambulation: Independent, no assistive device"),
            fe(T.PLOF, "Stairs", C.other, L.ind, "Stairs: Independent, reciprocal pattern"),
            fe(T.CLOF, "Sit to stand", C.transfers, L.modi,
               "Sit to stand: Modified Independent (Mod I), uses the armrests"),
            fe(T.CLOF, "Transfers", C.transfers, L.modi,
               "Transfers: Modified Independent (Mod I), no physical assistance"),
            fe(T.CLOF, "Ambulation", C.ambulation, L.modi,
               "Ambulation: Modified Independent (Mod I). Ambulated 250 feet with a straight cane"),
            fe(T.CLOF, "Stairs", C.other, L.modi, "Stairs: Modified Independent (Mod I), 14 steps with rail"),
        ],
        antibiotics=[
            abx("Ceftriaxone", Route.IV, "2026-09-18", "2026-09-22", AbxStatus.discontinued,
                "Status: DISCONTINUED on 09/22. Converted to oral therapy."),
            abx("Ciprofloxacin", Route.PO, "2026-09-22", "2026-10-01", AbxStatus.active,
                "Status at discharge: ACTIVE, ORAL ROUTE ONLY."),
        ],
    ),
}
