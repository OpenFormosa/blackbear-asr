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


@pytest.mark.parametrize(
    ("term", "prediction", "written"),
    [
        ("胃鏡", "安排胃镜检查", True),  # Simplified
        ("MRI", "安排ＭＲＩ檢查", True),  # full-width
        ("MRI", "安排 mri 檢查", True),  # case
        ("臺大醫院", "轉診到台大醫院", True),  # 臺 / 台
        ("ROE", "use a PROBE", False),  # inside another Latin word
        ("15", "150 毫克", False),  # inside another number
        ("甲狀腺", "副甲狀腺", True),  # Han characters have no word boundary
        ("胃鏡", "安排大腸鏡檢查", False),
    ],
)
def test_terms_are_matched_with_the_hotword_report_rules(term, prediction, written):
    cases = [
        {"id": "a", "reference": "", "hotwords": [term], "distractor_hotwords": []},
        {"id": "b", "reference": "", "hotwords": [], "distractor_hotwords": [term]},
    ]
    predictions = [{"id": i, "prediction": prediction} for i in "ab"]

    result = evaluate_hotwords.evaluate(cases, predictions)

    assert result["details"][0]["hotwords_found"] == ([term] if written else [])
    assert result["details"][0]["hotwords_missed"] == ([] if written else [term])
    assert result["details"][1]["distractors_inserted"] == ([term] if written else [])


def test_a_term_written_twice_is_one_insertion():
    cases = [{"id": "a", "reference": "", "hotwords": [], "distractor_hotwords": ["血糖"]}]

    result = evaluate_hotwords.evaluate(cases, [{"id": "a", "prediction": "血糖，血糖"}])

    assert result["distractors_inserted"] == 1
    assert result["false_insertion_rate"] == 1.0
