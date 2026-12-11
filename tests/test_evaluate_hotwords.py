import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "evaluate_hotwords.py"
spec = importlib.util.spec_from_file_location("evaluate_hotwords", SCRIPT)
evaluate_hotwords = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate_hotwords)


def test_recall_and_false_insertion_are_reported_separately():
    cases = [
        {
            "id": "a",
            "reference": "安排胃鏡檢查",
            "hotwords": ["胃鏡"],
            "distractor_hotwords": ["大腸鏡"],
        },
        {
            "id": "b",
            "reference": "這次只有外用藥膏",
            "hotwords": [],
            "distractor_hotwords": ["止痛藥"],
        },
    ]
    predictions = [
        {"id": "a", "prediction": "安排胃鏡檢查"},
        {"id": "b", "prediction": "這次開止痛藥"},
    ]

    result = evaluate_hotwords.evaluate(cases, predictions)

    assert result["hotword_recall"] == 1.0
    assert result["false_insertion_rate"] == 0.5
    assert result["details"][1]["distractors_inserted"] == ["止痛藥"]


def test_missing_prediction_is_an_error():
    with pytest.raises(ValueError, match="missing predictions"):
        evaluate_hotwords.evaluate(
            [{"id": "a", "reference": "測試", "hotwords": [], "distractor_hotwords": []}],
            [],
        )
