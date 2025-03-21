"""LLM extraction step: the ONLY non-deterministic component (spec step 1)."""
from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv
from openai import OpenAI

from .models import Extraction

load_dotenv()

PROMPT_VERSION = "v2"

SYSTEM_PROMPT = """\
You extract structured facts from a hospital discharge summary. You do NOT decide
eligibility or coverage. Extract only what the document states; never infer.

FUNCTIONAL STATUS (field `functional`)
- Read ONLY the "PRIOR LEVEL OF FUNCTION (PLOF)" and "CURRENT LEVEL OF FUNCTION" lists in
  the FUNCTIONAL STATUS section. Ignore therapy evaluation narratives, recommendations,
  case management notes, and patient/family requests.
- Emit one entry per activity row in each list. timeframe = PLOF or CLOF.
- category:
    transfers  -> "Transfers", "Sit to stand", bed/chair/toilet transfers
    ambulation -> "Ambulation", walking, gait
    other      -> everything else (bed mobility, stairs, bathing, dressing, toileting,
                  living situation, driving, etc.)
  Skip rows that state no assistance level: Living situation, Driving, Other, and rows
  like "Not attempted" / "Not tested". Never invent a level the row does not state.
- level codes:
    ind  = Independent
    modi = Modified Independent / Mod I
    sup  = Supervision / Setup / SBA
    cga  = Contact Guard Assist / CGA
    mina = Minimal Assist / Min A
    moda = Moderate Assist / Mod A
    maxa = Maximal Assist / Max A
    dep  = Dependent / Total Assist
  If one row lists several levels, use the MOST dependent one.

ANTIBIOTICS (field `antibiotics`)
- One entry per antibiotic course in the ANTIMICROBIAL THERAPY section (do not duplicate
  courses from the medication list).
- route: IV for intravenous, PO for oral, otherwise other.
- Dates must be ISO YYYY-MM-DD. Documents use MM/DD/YYYY.
- end_date = actual stop date if stopped, otherwise the planned end date; null if neither
  is stated.
- status: active (ongoing at discharge), completed, discontinued, or unknown.

EVIDENCE
- Every entry's `evidence` must be copied VERBATIM from the document: a short contiguous
  span (usually one line) that contains the level or date you extracted. Do not
  paraphrase, reorder, or fix typos.
"""


@lru_cache(maxsize=1)
def _client() -> OpenAI:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set. Add it to your .env file.")
    return OpenAI()


def model_name() -> str:
    return os.getenv("OPENAI_MODEL", "gpt-4o-mini")


def extract(document: str) -> Extraction:
    completion = _client().chat.completions.parse(
        model=model_name(),
        temperature=0,
        response_format=Extraction,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": document},
        ],
    )
    message = completion.choices[0].message
    if message.parsed is None:
        raise RuntimeError(f"LLM returned no parseable extraction (refusal={message.refusal!r})")
    return message.parsed
