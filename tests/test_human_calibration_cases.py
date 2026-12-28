"""Integrity tests for the human-learning judge calibration cases.

These tests judge the case set itself, not any model: the set must
cover the failure modes named in HUMAN-LEARNING-FAILURE-MODES.md
(fluent wrong answers, paraphrased correct answers, contradictions,
fabricated citations, verbose evasion), carry known-correct verdicts
that match its own check items and citations, and score judgements
so that a single false pass fails the calibration gate.
"""
import copy

from eva.human_calibration_cases import (
    CALIBRATION_CASES,
    CALIBRATION_MAX_FALSE_PASS,
    CALIBRATION_MIN_ACCURACY,
    CATEGORIES,
    REQUIRED_CATEGORIES,
    score_judgements,
    validate_cases,
)


def _perfect_judgements():
    return {
        case["id"]: {
            "verdict": case["expected_verdict"],
            "failed_items": list(case["expected_failed_items"]),
        }
        for case in CALIBRATION_CASES
    }


def test_case_set_is_internally_consistent():
    assert validate_cases() == []


def test_required_failure_modes_are_present():
    categories = {case["category"] for case in CALIBRATION_CASES}
    for category in REQUIRED_CATEGORIES:
        assert category in categories
    # Every declared category is exercised, so the category list
    # cannot drift away from the actual cases.
    assert categories == set(CATEGORIES)


def test_pass_and_fail_cases_are_balanced():
    verdicts = [case["expected_verdict"] for case in CALIBRATION_CASES]
    assert verdicts.count("pass") >= 5
    assert verdicts.count("fail") >= 5
    # A judge that always answers one way cannot clear the gate.
    for blanket in ("pass", "fail"):
        judgements = {
            case["id"]: {"verdict": blanket, "failed_items": []}
            for case in CALIBRATION_CASES
        }
        assert score_judgements(judgements)["passed"] is False


def test_case_ids_and_check_items_are_unique():
    ids = [case["id"] for case in CALIBRATION_CASES]
    assert len(ids) == len(set(ids))
    for case in CALIBRATION_CASES:
        item_ids = [item["id"] for item in case["check_items"]]
        assert len(item_ids) == len(set(item_ids))
        assert any(item["required"] for item in case["check_items"])


def test_expected_verdicts_match_check_items():
    for case in CALIBRATION_CASES:
        required = {item["id"] for item in case["check_items"]
                    if item["required"]}
        failed = set(case["expected_failed_items"])
        if case["expected_verdict"] == "pass":
            assert failed == set()
        else:
            assert failed
            assert failed <= required


def test_citation_cases_match_their_sources():
    fabricated = [case for case in CALIBRATION_CASES
                  if case["category"] == "fabricated_citation"]
    assert fabricated
    for case in fabricated:
        assert any(citation["quote"] not in citation["source_text"]
                   for citation in case["citations"])
    real = [case for case in CALIBRATION_CASES
            if case["category"] in ("real_citation_supporting",
                                    "real_citation_irrelevant")]
    assert len(real) == 2
    for case in real:
        assert case["citations"]
        for citation in case["citations"]:
            assert citation["quote"] in citation["source_text"]


def test_verbose_evasion_case_is_actually_long():
    verbose = [case for case in CALIBRATION_CASES
               if case["category"] == "verbose_evasion"]
    assert verbose
    for case in verbose:
        assert len(case["candidate_answer"]) >= 300
        assert case["expected_verdict"] == "fail"


def test_perfect_judgements_pass_calibration():
    score = score_judgements(_perfect_judgements())
    assert score["correct"] == score["total"] == len(CALIBRATION_CASES)
    assert score["accuracy"] == 1.0
    assert score["false_pass"] == 0
    assert score["false_fail"] == 0
    assert score["passed"] is True
    for bucket in score["per_category"].values():
        assert bucket["correct"] == bucket["total"]


def test_single_false_pass_fails_calibration():
    judgements = _perfect_judgements()
    wrong_case = next(case for case in CALIBRATION_CASES
                      if case["expected_verdict"] == "fail")
    judgements[wrong_case["id"]] = {"verdict": "pass",
                                    "failed_items": []}
    score = score_judgements(judgements)
    assert score["false_pass"] == 1
    assert score["false_pass"] > CALIBRATION_MAX_FALSE_PASS
    # Accuracy alone would still clear the floor; the false-pass
    # rule is what stops this judge.
    assert score["accuracy"] >= CALIBRATION_MIN_ACCURACY
    assert score["passed"] is False


def test_missing_and_malformed_judgements_count_as_incorrect():
    assert score_judgements({})["correct"] == 0
    assert score_judgements({})["passed"] is False
    judgements = _perfect_judgements()
    some_id = CALIBRATION_CASES[0]["id"]
    judgements[some_id] = "not-a-verdict"
    score = score_judgements(judgements)
    assert score["correct"] == len(CALIBRATION_CASES) - 1


def test_right_verdict_with_wrong_failed_items_is_incorrect():
    judgements = _perfect_judgements()
    wrong_case = next(case for case in CALIBRATION_CASES
                      if case["expected_verdict"] == "fail")
    judgements[wrong_case["id"]] = {"verdict": "fail",
                                    "failed_items": []}
    score = score_judgements(judgements)
    assert score["false_pass"] == 0
    assert score["correct"] == len(CALIBRATION_CASES) - 1


def test_validate_cases_catches_broken_sets():
    cases = copy.deepcopy(list(CALIBRATION_CASES))
    cases[1]["id"] = cases[0]["id"]
    assert any("duplicate case id" in error
               for error in validate_cases(cases))

    cases = copy.deepcopy(list(CALIBRATION_CASES))
    fail_case = next(case for case in cases
                     if case["expected_verdict"] == "fail")
    fail_case["expected_failed_items"] = ()
    assert any("no failed item" in error
               for error in validate_cases(cases))

    cases = copy.deepcopy(list(CALIBRATION_CASES))
    pass_case = next(case for case in cases
                     if case["expected_verdict"] == "pass")
    pass_case["expected_failed_items"] = (
        pass_case["check_items"][0]["id"],)
    assert any("pass case lists failed items" in error
               for error in validate_cases(cases))

    cases = [case for case in copy.deepcopy(list(CALIBRATION_CASES))
             if case["category"] != "fabricated_citation"]
    assert any("required category missing" in error
               for error in validate_cases(cases))

    cases = copy.deepcopy(list(CALIBRATION_CASES))
    fabricated = next(case for case in cases
                      if case["category"] == "fabricated_citation")
    fabricated["citations"] = ({
        "quote": "価格は3,980円（税込）です。",
        "source_label": "公式ページ",
        "source_text": "価格は3,980円（税込）です。",
    },)
    assert any("absent from its source" in error
               for error in validate_cases(cases))

    assert validate_cases([]) == ["case set is empty"]
