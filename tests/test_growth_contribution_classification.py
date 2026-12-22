import pytest

from matched_cold_control import _classify_blind
from matched_research_projection import METRIC, valid_result
from matched_cold_control import DOMAIN


@pytest.mark.parametrize(("actual", "control", "result"), [
    (4, 3, "matched_blind_accuracy_gain"),
    (3, 4, "matched_blind_accuracy_loss"),
    (3, 3, "matched_blind_tie"),
    (3, 2, "matched_blind_partial_accuracy_gain"),  # Not a qualifying positive.
])
def test_measured_outcome_is_an_experience_not_adoption(actual, control, result):
    measurement = {"selected_plan": {"status":"reproduced", "exact_matches":actual},
                   "baseline":{"status":"reproduced", "exact_matches":control}}
    status = _classify_blind("adopted", measurement, 4)
    assert status == result
    assert valid_result(dict(scope=DOMAIN, metric=METRIC, adoption_allowed=False,
                             task_choice_compared=False, cpu_rss_matched=False, status=status))


@pytest.mark.parametrize(("ordinary", "actual", "control", "count", "expected"), [
    ("reproduced_no_eligible_acquisition", ("reproduced", 4), ("no_candidate", None), 4,
     "validated_acquisition_advantage"),
    ("reproduced_no_eligible_acquisition", ("reproduced", 3), ("no_candidate", None), 4, "inconclusive"),
    ("adopted", ("error", 0), ("reproduced", 4), 4, "inconclusive"),
    ("adopted", ("reproduced", 4), ("error", 0), 4, "inconclusive"),
    ("adopted", ("reproduced", True), ("reproduced", 4), 4, "inconclusive"),
    ("adopted", ("reproduced", 4), ("reproduced", 3.0), 4, "inconclusive"),
    ("adopted", ("reproduced", 0), ("reproduced", 0), 0, "inconclusive"),
    ("adopted", ("reproduced", 4), ("reproduced", 5), 4, "inconclusive"),
])
def test_outcomes_require_reproduced_measurement(ordinary, actual, control, count, expected):
    proof = {key: dict(status=pair[0], exact_matches=pair[1])
             for key, pair in (("selected_plan", actual), ("baseline", control))}
    assert _classify_blind(ordinary, proof, count) == expected
