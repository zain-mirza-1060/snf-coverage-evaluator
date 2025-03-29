"""Batch-evaluate discharge summaries.

    python -m app.snf.cli "Sample Docs/"            # one line per file
    python -m app.snf.cli "Sample Docs/" --json     # full JSON results
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from .pipeline import evaluate
from .rules import DEFAULT_AS_OF


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("path", type=Path, help="a .txt file or a folder of example_doc_*.txt files")
    p.add_argument("--as-of", type=date.fromisoformat, default=DEFAULT_AS_OF)
    p.add_argument("--json", action="store_true")
    args = p.parse_args()

    files = sorted(args.path.glob("example_doc_*.txt")) if args.path.is_dir() else [args.path]
    out = {}
    for f in files:
        r = evaluate(f.read_text(), as_of=args.as_of)
        out[f.name] = r.model_dump(mode="json")
        if not args.json:
            c = r.criteria
            print(f"{f.name}: {r.decision.value}")
            print(f"    therapy        {c.therapy.result.value:<12} {c.therapy.reason}")
            print(f"    iv_antibiotics {c.iv_antibiotics.result.value:<12} {c.iv_antibiotics.reason}")
            for w in r.warnings:
                print(f"    WARNING {w}")
    if args.json:
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
