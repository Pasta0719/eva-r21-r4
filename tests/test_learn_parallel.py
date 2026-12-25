import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "work", "EVA"))
from eva.cognition import learning_parallel as lp


def row(rid, dataset="ds_a", state="ready", **kw):
    r = {"id": rid, "state": state,
         "learning_preparation": {"dataset": dataset,
                                  "input_type": "docs",
                                  "output_type": "table"},
         "journal": []}
    r.update(kw)
    return r


def test_lane_limit_full_when_clean():
    assert lp.lane_limit(["interpretation"] * 30) == lp.MAX_LANES
    assert lp.lane_limit([]) == lp.MAX_LANES


def test_lane_limit_shrinks_on_failures():
    kinds = ["format_failure"] * 10 + ["interpretation"] * 10
    assert lp.lane_limit(kinds) == 1
    kinds = ["technical_failure"] * 4 + ["interpretation"] * 16
    assert lp.lane_limit(kinds) == 2


def test_pick_lane_skips_running_and_duplicate_shape():
    rows = [row("a"), row("b"), row("c", dataset="ds_b")]
    # a running; b same shape as a -> skipped; c different -> picked
    picked = lp.pick_lane_session(rows, {"a"}, {lp.proposal_shape(rows[0])})
    assert picked["id"] == "c"


def test_pick_lane_only_learning_sessions():
    plain = {"id": "x", "state": "ready", "journal": []}
    assert lp.pick_lane_session([plain], set(), set()) is None
    assert lp.pick_lane_session([row("y", state="waiting")], set(), set()) is None
    assert lp.pick_lane_session(
        [row("z", inference_inflight="reason")], set(), set()) is None


def test_is_learning_session():
    assert lp.is_learning_session(row("a"))
    assert lp.is_learning_session(
        {"pending": {"action": "learn"}, "journal": []})
    assert not lp.is_learning_session({"journal": []})
    assert not lp.is_learning_session(None)
