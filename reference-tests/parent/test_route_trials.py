import asyncio

import pytest

from eva.cognition.route_trials import Case, compare, propose


def frame(i):
    return {
        "Association":{"related":["saved anchor"] if i%2 else []},
        "Criticism":{"last_assessment":"tested" if i%3 else None},
        "Reflection":{"recent_verified":i%4},
        "Prediction":{"recent_reproducible":i%5},
        "Curiosity":{"open_gap":bool(i%2)},
        "Metacognition":{"stagnation":i/100},
        "Imagination":{"analogy_available":bool((i+1)%2)},
        "Learning":{"preparing":bool(i%3)},
        "Planning":{"unresolved_dependencies":i%8},
    }


@pytest.mark.parametrize("family",["hydrology-analysis","archive-recovery","instrumentation"])
def test_route_search_discovers_add_replace_and_remove_without_holdout(family,tmp_path):
    # The oracles are specified separately, do not call the route evaluator,
    # and deliberately cover different source, destination and type contracts.
    if family=="hydrology-analysis":
        baseline=()
        expected=lambda i: {"Learning":{"Imagination":bool((i+1)%2)}}
        answer=(("Imagination","Learning"),)
    elif family=="archive-recovery":
        baseline=(("Prediction","Learning"),)
        expected=lambda i: {"Planning":{"Reflection":i%4}}
        answer=(("Reflection","Planning"),)
    else:
        baseline=(("Criticism","Reflection"),("Planning","Prediction"))
        expected=lambda i: {"Prediction":{"Planning":i%8}}
        answer=(("Planning","Prediction"),)
    train=[Case(frame(i),expected(i)) for i in (1,2,3)]
    holdout=[Case(frame(i),expected(i)) for i in (13,18,27)]
    draft=propose(baseline,train)
    assert draft.routes==answer
    checked=asyncio.run(compare(draft,holdout,tmp_path))
    assert checked["repeatable"] and checked["passed"]
    assert checked["baseline_exact"]==0 and checked["candidate_exact"]==3
    with pytest.raises(ValueError,match="route_trial_training_overlap"):
        asyncio.run(compare(draft,[train[0],*holdout[1:]],tmp_path))


def test_isolated_compare_rejects_a_training_only_win(tmp_path):
    training=[Case(frame(i),{"Learning":{"Imagination":bool((i+1)%2)}}) for i in (1,2,3)]
    draft=propose((),training)
    assert draft is not None
    result=asyncio.run(compare(draft,[Case(frame(i),{}) for i in (51,58,65)],tmp_path))
    assert result["repeatable"] and not result["passed"]
    assert result["baseline_exact"]==3 and result["candidate_exact"]==0


def test_frame_metadata_cannot_manufacture_training_or_holdout_cases(tmp_path):
    expected = {"Learning":{"Imagination":True}}
    def entry(i):
        return Case({**frame(2),"audit_time":i},expected)
    with pytest.raises(ValueError,match="duplicate_route_trial_frame"):
        propose((),[entry(1),entry(2)])
    good=propose((),[Case(frame(i),{"Learning":{"Imagination":bool((i+1)%2)}})
                     for i in [1,2,3]])
    with pytest.raises(ValueError,match="duplicate_route_trial_frame"):
        asyncio.run(compare(good,[entry(i) for i in (7,8,9)],tmp_path))
    with pytest.raises(ValueError,match="route_trial_training_overlap"):
        asyncio.run(compare(good,[entry(1),Case(frame(20),{}),Case(frame(30),{})],tmp_path))


def test_signed_zero_cannot_duplicate_a_projected_case():
    left,right=frame(0),frame(0)
    right["Metacognition"]["stagnation"]=-0.0
    with pytest.raises(ValueError,match="duplicate_route_trial_frame"):
        propose((),[Case(left,{}),Case(right,{})])
