"""Evidence grounding (spec 3.6): keep only facts whose quote appears in the source."""
from __future__ import annotations

import re

from .models import Extraction

_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    return _WS.sub(" ", text).strip().lower()


def is_grounded(evidence: str, source: str) -> bool:
    ev = normalize(evidence)
    return bool(ev) and ev in normalize(source)


def ground(extraction: Extraction, source: str) -> tuple[Extraction, list[str]]:
    """Return (extraction with ungrounded facts removed, warnings)."""
    src = normalize(source)
    warnings: list[str] = []

    def ok(evidence: str, label: str) -> bool:
        ev = normalize(evidence)
        if ev and ev in src:
            return True
        warnings.append(f"dropped ungrounded {label}: evidence not found in source: {evidence!r}")
        return False

    functional = [
        e for e in extraction.functional
        if ok(e.evidence, f"{e.timeframe.value} {e.activity}")
    ]
    antibiotics = [a for a in extraction.antibiotics if ok(a.evidence, f"antibiotic {a.agent}")]
    return Extraction(functional=functional, antibiotics=antibiotics), warnings
