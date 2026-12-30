#!/usr/bin/env python3
"""Evaluate hotword recall and false insertions from text predictions.

Input files are JSON Lines. Cases contain ``id``, ``reference``,
``hotwords`` (terms present in the reference), and
``distractor_hotwords`` (terms absent from the reference).
Predictions contain ``id`` and ``prediction``.

This script intentionally does not run a model or read audio, so the
same scoring can be reused for any ASR system and reviewed in text.

A term counts as written when ``count()`` in
``src/blackbear_ice/evaluation/hotwords.py`` finds it at least once, so
the matching rules are the same as in ``scripts/hotword_report.py``.
Needs: opencc (installed with the package).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from blackbear_ice.evaluation.hotwords import count  # noqa: E402


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
    return rows


def evaluate(cases: list[dict], predictions: list[dict]) -> dict:
    predicted = {row["id"]: row.get("prediction", "") for row in predictions}
    missing = [case["id"] for case in cases if case["id"] not in predicted]
    if missing:
        raise ValueError(f"missing predictions for: {', '.join(missing)}")

    present_total = present_found = 0
    distractor_total = distractor_inserted = 0
    details = []

    for case in cases:
        prediction = predicted[case["id"]]
        present = case.get("hotwords", [])
        distractors = case.get("distractor_hotwords", [])
        found = [term for term in present if count(prediction, term)]
        inserted = [term for term in distractors if count(prediction, term)]
        present_total += len(present)
        present_found += len(found)
        distractor_total += len(distractors)
        distractor_inserted += len(inserted)
        details.append(
            {
                "id": case["id"],
                "hotwords_found": found,
                "hotwords_missed": [term for term in present if term not in found],
                "distractors_inserted": inserted,
            }
        )

    return {
        "cases": len(cases),
        "hotword_recall": present_found / present_total if present_total else None,
        "hotwords_found": present_found,
        "hotwords_total": present_total,
        "false_insertion_rate": (
            distractor_inserted / distractor_total if distractor_total else None
        ),
        "distractors_inserted": distractor_inserted,
        "distractors_total": distractor_total,
        "details": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, help="JSONL file with reference cases")
    parser.add_argument("predictions", type=Path, help="JSONL file with predictions")
    args = parser.parse_args()
    result = evaluate(load_jsonl(args.cases), load_jsonl(args.predictions))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
