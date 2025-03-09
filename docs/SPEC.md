# SNF Coverage Determination — MVP Spec

> Input: one plaintext discharge summary. Output: does the documentation support a covered
> Medicare SNF stay under the simplified rules in `Sample Docs/program_requirements.txt`?

## 1. Core principle

**The LLM extracts facts. Deterministic Python decides.**

The model never answers "does this patient qualify?". It fills a strict schema with values
plus a verbatim evidence quote for each. Plain, unit-tested Python applies the rules. This makes
every decision reproducible, explainable, and immune to the distractors in the documents
(OT recommending SNF without decline, patient asking for rehab, completed/oral antibiotics).

## 2. Architecture

```
                         ┌─────────────────────────────────────────────┐
  discharge summary      │               FastAPI  /evaluate            │
  (plaintext) ──────────▶│        or CLI  python -m app.snf.cli        │
                         └──────────────────────┬──────────────────────┘
                                                │ text, as_of_date
                                                ▼
                         ┌─────────────────────────────────────────────┐
                    [1]  │ EXTRACT  (LLM, non-deterministic boundary)  │
                         │  OpenAI structured output → Pydantic schema │
                         │  temperature 0 · enums for levels/routes    │
                         │  every fact carries a verbatim `evidence`   │
                         └──────────────────────┬──────────────────────┘
                                                │ Extraction
                                                ▼
                         ┌─────────────────────────────────────────────┐
                    [2]  │ GROUND  (deterministic)                     │
                         │  evidence quote must appear in source text  │
                         │  ungrounded facts are dropped + flagged     │
                         └──────────────────────┬──────────────────────┘
                                                │ verified facts
                                                ▼
                         ┌─────────────────────────────────────────────┐
                    [3]  │ NORMALIZE  (deterministic)                  │
                         │  level → rank 1..8 · activity → category    │
                         │  worst level per category per PLOF/CLOF     │
                         └──────────────────────┬──────────────────────┘
                                                ▼
                    [4]  ┌──────────────────────┐  ┌───────────────────┐
                         │ Criterion 1 Therapy  │  │ Criterion 2 IV Abx│
                         │ MET/NOT_MET/INSUFF.  │  │ MET/NOT_MET/INSUF.│
                         └──────────┬───────────┘  └─────────┬─────────┘
                                    └───────────┬────────────┘
                                                ▼
                         ┌─────────────────────────────────────────────┐
                    [5]  │ DECIDE  QUALIFIES · DOES_NOT_QUALIFY ·      │
                         │         NEEDS_REVIEW   + reasons + evidence │
                         └─────────────────────────────────────────────┘
```

```mermaid
flowchart TD
    A[Discharge summary text] --> B[1 Extract - LLM structured output]
    B --> C[2 Ground - evidence quote in source?]
    C -->|ungrounded| W[Drop fact + warning]
    C --> D[3 Normalize - rank levels, categorize activities]
    D --> E[4a Criterion 1 - Therapy]
    D --> F[4b Criterion 2 - IV antibiotics]
    E --> G{5 Decide}
    F --> G
    G -->|any MET| Q[QUALIFIES]
    G -->|all NOT_MET| N[DOES_NOT_QUALIFY]
    G -->|otherwise| R[NEEDS_REVIEW]
```

Only step 1 involves the LLM. Steps 2–5 are pure functions with no I/O, so they can be unit-tested
without an API key.

## 3. Deterministic rules

### 3.1 Assistance levels

| Rank | Code | Label | Hands-on? |
|---|---|---|---|
| 1 | `ind` | Independent | no |
| 2 | `modi` | Modified Independent | no |
| 3 | `sup` | Supervision or Setup | no |
| 4 | `cga` | Contact Guard Assist | no |
| 5 | `mina` | Minimal Assist | **yes** |
| 6 | `moda` | Moderate Assist | **yes** |
| 7 | `maxa` | Maximal Assist | **yes** |
| 8 | `dep` | Dependent | **yes** |

`HANDS_ON_THRESHOLD = 5`. A higher rank means less independent.

### 3.2 Normalization

- The LLM tags each functional row with `timeframe` (`PLOF` | `CLOF`) and `category`
  (`transfers` | `ambulation` | `other`).
  - `transfers` covers transfers, sit to stand and bed↔chair↔toilet. Bed mobility, stairs and ADLs go to `other`.
- `level(timeframe, category)` is the **worst (max rank)** grounded row in that bucket, or `None` if there are no rows.

### 3.3 Criterion 1: Therapy

For each `cat` in {`transfers`, `ambulation`}:

```
declined(cat) = CLOF(cat) > PLOF(cat)
hands_on(cat) = CLOF(cat) >= 5
```

| Condition | Result |
|---|---|
| any `cat` with `declined(cat) AND hands_on(cat)` | **MET** |
| both categories have PLOF and CLOF, and none is MET | **NOT_MET** |
| a category is missing PLOF or CLOF, and none is MET | **INSUFFICIENT** |

### 3.4 Criterion 2: IV antibiotics (`as_of_date` default `2026-09-28`)

The extractor captures every antibiotic course with `route`, `start_date`, `end_date`
(actual stop *or* planned end), and `status` (`active` | `completed` | `discontinued` | `unknown`).

A course is **current** if all of these hold:
`route == IV` AND `start_date <= as_of` AND `end_date >= as_of` AND `status not in {completed, discontinued}`.

| Condition | Result |
|---|---|
| any IV course is current | **MET** |
| an IV course has `status=active` but no `end_date` | **INSUFFICIENT** |
| otherwise (no IV courses, or all ended before `as_of`) | **NOT_MET** |

Oral antibiotics never count, even when active.

### 3.5 Final decision

| C1 | C2 | Decision |
|---|---|---|
| MET | any | QUALIFIES |
| any | MET | QUALIFIES |
| NOT_MET | NOT_MET | DOES_NOT_QUALIFY |
| otherwise | | NEEDS_REVIEW |

### 3.6 Grounding

A fact counts only if its `evidence` string, after collapsing whitespace and lowercasing, is a
substring of the source document after the same normalization. If not, the fact is discarded and
a warning is added. A criterion that loses its supporting facts becomes INSUFFICIENT, which leads to NEEDS_REVIEW.

### 3.7 Assumptions (to confirm with interviewers)

| # | Assumption | Alternative |
|---|---|---|
| A1 | The decline must be in the same activity (transfers or ambulation) as the hands-on need | A decline in any activity |
| A2 | Sit to stand counts as a transfer | Exclude it |
| A3 | CGA is not hands-on, as the rules' bolding says | Count it as hands-on |
| A4 | With multiple entries, take the worst (most dependent) level | Take the latest dated level |
| A5 | "Currently receiving" is judged on the planned course as of 2026-09-28, which is after discharge | Status on the discharge date |
| A6 | Therapy recommendations and patient requests are ignored | — |

All three sample documents reach the same result under every alternative.

## 4. Data contracts

### 4.1 Extraction schema (LLM output, Pydantic, `app/snf/models.py`)

```python
class AssistLevel(str, Enum):  ind, modi, sup, cga, mina, moda, maxa, dep
class Timeframe(str, Enum):    PLOF, CLOF
class Category(str, Enum):     transfers, ambulation, other
class Route(str, Enum):        IV, PO, other
class AbxStatus(str, Enum):    active, completed, discontinued, unknown

class FunctionalEntry(BaseModel):
    timeframe: Timeframe
    activity: str            # raw label, e.g. "Sit to stand"
    category: Category
    level: AssistLevel
    evidence: str            # verbatim quote

class AntibioticCourse(BaseModel):
    agent: str
    route: Route
    start_date: date | None
    end_date: date | None    # actual stop or planned end
    status: AbxStatus
    evidence: str

class Extraction(BaseModel):
    functional: list[FunctionalEntry]
    antibiotics: list[AntibioticCourse]
```

### 4.2 API

`POST /evaluate`

```json
// request
{ "document": "<plaintext>", "as_of_date": "2026-09-28" }

// response
{
  "decision": "QUALIFIES",
  "as_of_date": "2026-09-28",
  "criteria": {
    "therapy": {
      "result": "MET",
      "reason": "transfers: PLOF modi(2) -> CLOF maxa(7); declined and hands-on",
      "evidence": ["Transfers:         Modified Independent (Mod I)...", "Transfers:         Maximal Assist (Max A) x1..."]
    },
    "iv_antibiotics": {
      "result": "NOT_MET",
      "reason": "Cefazolin IV ended 2026-09-16 (< as_of)",
      "evidence": ["Stop:        09/16/2026 (3 doses total..."]
    }
  },
  "warnings": [],
  "extraction": { "...": "raw grounded facts for audit" },
  "meta": { "model": "gpt-4o-mini", "prompt_version": "v1", "rules_version": "v1" }
}
```

CLI: `python -m app.snf.cli "Sample Docs/"` prints one summary line per file, or JSON with `--json`.

## 5. Module layout

```
app/
  main.py            # FastAPI: /health, /chat, /evaluate
  snf/
    models.py        # enums + Pydantic schemas (extraction + decision)
    extractor.py     # prompt + OpenAI structured-output call  ← only LLM code
    grounding.py     # evidence verification
    rules.py         # normalize + criterion_1 + criterion_2 + decide (pure)
    pipeline.py      # evaluate(text, as_of) -> Decision
    cli.py           # batch-run a folder
tests/
  scenarios.py               # answer key: expected outcomes + golden extractions for docs 01-03
  test_rules.py              # pure unit tests: level matrix, boundaries, IV date cases, decision table
  test_grounding.py          # evidence matching; golden quotes exist in the real docs
  test_scenarios_offline.py  # full pipeline with golden extractions + what-if mutations
  test_api.py                # /evaluate contract (LLM stubbed)
  test_scenarios_llm.py      # @llm: real extraction vs answer key, distractors, edited docs
```

Run `pytest -m "not llm"` for the offline suite (about 1 s) and `pytest -m llm` for the live suite (about 90 s, makes OpenAI calls).

## 6. Acceptance: expected results

| Doc | C1 Therapy | C2 IV Abx | Decision | Distractor the system must ignore |
|---|---|---|---|---|
| 01 Whitfield | MET: transfers and ambulation modi → maxa | NOT_MET: cefazolin ended 09/16 | **QUALIFIES** | A completed antibiotic is listed |
| 02 Ostrowski | NOT_MET: modi → modi | MET: IV cefazolin to 10/31, PICC in place | **QUALIFIES** | OT says SNF without decline |
| 03 Pace | NOT_MET: ind → modi, no hands-on | NOT_MET: IV stopped 09/22; cipro is PO | **DOES_NOT_QUALIFY** | Patient and family ask for rehab; active oral antibiotic |

Tests:
- `test_rules.py`: boundaries (cga vs mina, equal levels, end_date == as_of, missing PLOF, oral active, IV with no end date), plus a check for each row in the decision table.
- `test_samples.py`: the three rows above, asserting the decision and each criterion result.

## 7. 1-hour build plan

| Time | Step | Done when |
|---|---|---|
| 0–5 | Read the rules, state assumptions A1–A6, ask the interviewers | Assumptions agreed |
| 5–15 | `models.py` and `rules.py` with unit tests (no LLM yet) | `test_rules.py` green |
| 15–30 | `extractor.py`: prompt and structured output; run on doc 01 and inspect the extraction | Clean JSON for all 3 docs |
| 30–40 | `grounding.py` and `pipeline.py`; `/evaluate` and the CLI | The CLI prints 3 decisions |
| 40–50 | `test_samples.py`; fix any mismatches by changing the prompt, not the rules | 3/3 match section 6 |
| 50–60 | Walk through the production tradeoffs in section 8 | — |

The build order is deliberate. The rules are written and tested first because they're the part that must be correct. The LLM is added after, and its output is the only thing tuned against the sample documents.

## 8. MVP vs production tradeoffs

| Area | 1-hr MVP | Production | Why it matters |
|---|---|---|---|
| Decision logic | Hard-coded Python rules | Rules as versioned data (YAML/DMN), `rules_version` on every decision | Real CMS rules change and have many edge cases |
| Extraction | One LLM call over the whole document | Section splitting (regex for known templates, LLM fallback), then extraction per section | Lower cost and fewer errors on long or multi-note stays |
| Hallucination control | Check that evidence is a substring | Plus cross-field consistency checks (an IV antibiotic implies an IV line or PICC), a second extraction to compare, confidence scores | Catches fluent but wrong output |
| Uncertainty | NEEDS_REVIEW result | Human review queue with a UI; every DOES_NOT_QUALIFY reviewed | Decision support, never automatic denial |
| Input | One plaintext document | PDF/OCR, HL7/FHIR, multiple documents per stay, conflicts resolved by date | Real records are messy and fragmented |
| Evaluation | 3 sample documents | A labeled set of hundreds of documents, accuracy per field and per decision, run in CI on every prompt or model change | Prompt changes silently cause regressions |
| Patient data and security | `.env` key, synthetic data | BAA and zero-retention provider, encryption, role-based access, no patient data in logs, VPC | HIPAA |
| Audit | Raw extraction in the response | Stored record of input hash, model, prompt version, rules version, extraction, reviewer action | Coverage decisions get appealed |
| Scale | Synchronous request | Queue with workers (SQS or Celery), idempotent jobs, retries and backoff, rate limits | Batch volume and provider limits |
| Cost and latency | `gpt-4o-mini` for everything | Smaller model first, larger model on low confidence; caching | Cost per document at volume |
| Monitoring | None | Override rate, NEEDS_REVIEW rate, drift as new hospital templates appear, cost per document | Detects degradation |
| `as_of_date` | Request parameter (default 2026-09-28) | Derived from the decision context (admission date or review date) | The time-sensitive criterion must be explicit |

## 9. Out of scope for the MVP

Multiple documents per patient, OCR, authentication, persistence, the review UI, and the full set of CMS rules (3-day qualifying stay, daily skilled need, and so on).
