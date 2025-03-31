# SNF Coverage Evaluator

> LLM extraction meets deterministic rules to decide Medicare SNF coverage from discharge summaries, with every fact grounded in source text.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-E92063?logo=pydantic&logoColor=white)
![OpenAI](https://img.shields.io/badge/OpenAI-Structured%20Outputs-412991?logo=openai&logoColor=white)
![Uvicorn](https://img.shields.io/badge/Uvicorn-ASGI-499848)
![pytest](https://img.shields.io/badge/pytest-tested-0A9EDC?logo=pytest&logoColor=white)

## Overview

SNF Coverage Evaluator is a FastAPI service and command-line tool that reads plaintext hospital discharge summaries and decides whether they support a Medicare skilled nursing facility (SNF) stay under a simplified rule set: either a functional decline that needs hands-on therapy assistance, or a current course of IV antibiotics.

The design keeps the non-deterministic part small. An OpenAI model performs structured extraction only. A grounding step then discards any fact whose quoted evidence cannot be found verbatim in the source, and pure-Python rules make the final decision. Because the extractor is injectable, the rules and pipeline are fully testable offline, and every decision comes with reasons, evidence, warnings and version metadata so it can be audited.

## Features

- **Structured LLM extraction**: Pulls functional status entries (prior and current level of function) and antibiotic courses from discharge summaries using OpenAI structured parsing at temperature 0 with a versioned prompt.
- **Evidence grounding**: Every extracted fact carries a verbatim quote. Facts whose quote is not found in the source (after whitespace and case normalization) are dropped, and a warning is emitted.
- **Therapy criterion**: Ranks assistance levels from 1 to 8, compares prior and current function for transfers and ambulation, and requires both a decline and hands-on assistance (level 5 or higher).
- **IV antibiotic criterion**: Determines whether an IV course covers the as-of date. Ended, future, unknown-date and contradictory cases resolve to "not met" or "insufficient" rather than guesses.
- **Category guard**: Overrides LLM category labels using keyword matching on activity names, and reports each recategorization as a warning.
- **Three-way decision with audit trail**: Returns `qualifies`, `does_not_qualify` or `needs_review`, with per-criterion reasons, supporting evidence, warnings, and rules, model and prompt version metadata.
- **REST API**: `/evaluate`, `/chat` and `/health` endpoints, with OpenAI failures mapped to HTTP 502 and empty documents rejected with 422.
- **Batch CLI**: Evaluate a single file or a whole folder of documents, with summary or full JSON output and a configurable as-of date.
- **Offline and live tests**: Scenario suites run offline with an injected fake extractor, and a separate suite exercises the real model.

## Architecture

A document enters through the FastAPI `/evaluate` endpoint or the batch CLI and flows into a single evaluation pipeline. The only non-deterministic component is the OpenAI-backed extractor. Everything after it (grounding, category normalization, criteria evaluation and the final decision) is made of deterministic functions.

```mermaid
flowchart LR
    subgraph sg1["Client"]
        n_client["API client / CLI user"]
        n_cli["Batch CLI"]
    end
    subgraph sg2["Backend"]
        n_api["FastAPI app (main.py)"]
        n_pipeline["Evaluation pipeline"]
        n_extractor["LLM extractor"]
        n_grounding["Evidence grounding"]
        n_rules["Deterministic rules engine"]
    end
    subgraph sg5["External services"]
        n_openai{{"OpenAI API"}}
    end
    n_client -->|POST /evaluate document| n_api
    n_cli -->|evaluate files| n_pipeline
    n_api -->|evaluate document, as_of| n_pipeline
    n_pipeline -->|extract facts| n_extractor
    n_extractor -->|structured parse request| n_openai
    n_pipeline -->|verify evidence quotes| n_grounding
    n_pipeline -->|evaluate criteria and decide| n_rules
```

**How it works**

1. A client posts a discharge summary and an optional as-of date to `/evaluate`, or the CLI reads files from disk.
2. The pipeline asks the extractor for a Pydantic-typed `Extraction` via an OpenAI structured-parse request.
3. The grounding step verifies each evidence quote against the source text and drops unsupported facts, recording warnings.
4. The rules engine normalizes categories, evaluates the therapy and IV antibiotic criteria, and produces the final decision with reasons and metadata.

## Tech Stack

| Layer | Technology |
| --- | --- |
| Language | Python 3.10+ |
| Web framework | FastAPI |
| Server | Uvicorn |
| Validation / models | Pydantic |
| AI | OpenAI API (structured outputs), default model `gpt-4o-mini` |
| Configuration | python-dotenv |
| Testing | pytest, httpx |

## Project Structure

```
.
├── app/
│   ├── main.py          # FastAPI app: /evaluate, /chat, /health
│   └── snf/
│       ├── extractor.py # OpenAI structured extraction
│       ├── grounding.py # Verbatim evidence verification
│       ├── rules.py     # Deterministic criteria and decision
│       ├── pipeline.py  # extract -> ground -> rules
│       ├── models.py    # Pydantic models
│       └── cli.py       # Batch CLI
├── tests/               # Rules, grounding, API and scenario tests
├── Sample Docs/         # Example discharge summaries and requirements
├── docs/SPEC.md
├── requirements.txt
└── .env.example
```

## Getting Started

### Prerequisites

- Python 3.10+
- An OpenAI API key

### Installation

```bash
git clone https://github.com/zain-mirza-1060/snf-coverage-evaluator.git
cd snf-coverage-evaluator
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # then set OPENAI_API_KEY
```

### Environment Variables

| Variable | Description | Required |
| --- | --- | --- |
| `OPENAI_API_KEY` | OpenAI API key; the app raises at startup if missing | Yes |
| `OPENAI_MODEL` | Model name, defaults to `gpt-4o-mini` | No |

### Running locally

```bash
# API server
uvicorn app.main:app --reload

# Batch CLI
python -m app.snf.cli "Sample Docs/" --json
```

### Running tests

```bash
pytest
```

Offline scenario tests use an injected fake extractor. The LLM-backed scenario tests require a real API key.

## Usage

Evaluate a discharge summary:

```bash
curl -X POST http://127.0.0.1:8000/evaluate \
  -H "Content-Type: application/json" \
  -d '{"document": "<discharge summary text>", "as_of_date": "2026-09-28"}'
```

`as_of_date` is optional and defaults to 2026-09-28, per the program requirements. The response contains the decision (`qualifies`, `does_not_qualify` or `needs_review`), per-criterion reasons and evidence, warnings, and version metadata.

Other endpoints:

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
  -d '{"message": "Hello"}'
```

The CLI accepts a file or a folder. Use `--json` for full output.

## License

Released under the MIT License, see [LICENSE](LICENSE).
