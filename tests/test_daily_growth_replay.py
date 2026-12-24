"""Matched replay must reproduce acquisition under its recorded conditions."""
import asyncio
from dataclasses import replace

from eva.dsl import node
from eva.kernel import digest
from eva.learning import Task, synthesize
from eva.learning.daily_growth import paired, schedule_for


def test_schedule_for_recorded_and_legacy_traces():
    # Recorded stages are the prefix acquisition needed; both arms are
    # offered the method's whole schedule.
    assert schedule_for({"stages": [{"strategy": "reuse"}],
                         "schedule": ["reuse", "compose"]}) == ["reuse", "compose"]
    assert schedule_for({"stages": [{"strategy": "compose"}],
                         "schedule": ["compose", "novelty"]}) == ["compose", "novelty"]
    # Legacy traces without a stored schedule: a lone reuse stage keeps
    # its compose fallthrough, and a multi-stage run replays every
    # recorded stage instead of only the first.
    assert schedule_for({"stages": [{"strategy": "reuse"}]}) == ["reuse", "compose"]
    assert schedule_for({"stages": [{"strategy": "compose"},
                                    {"strategy": "novelty"}]}) == ["compose", "novelty"]
    # A declared schedule that does not extend the recorded stages is
    # not trusted.
    assert schedule_for({"stages": [{"strategy": "compose"}],
                         "schedule": ["novelty", "compose"]}) == ["compose"]


def _acquired():
    prior = {"input_type": "num", "output_type": "num",
             "ast": node("abs", "num",
                         node("sub", "num", node("input", "num"),
                              node("const", "num", value=2)))}
    training = [[x, 3 * abs(x - 2) + 14] for x in (-18, -7, 0, 5, 19, 26)]
    holdout = [[x, 3 * abs(x - 2) + 14] for x in (-21, -6, 3, 24)]
    blind = [[x, 3 * abs(x - 2) + 14] for x in (-30, -11, 8, 31)]
    task = Task("replay-fixture", "fixture", "num", "num", training, holdout)
    found, attempts = synthesize(replace(task, holdout=[]), {"a": prior}, "compose", 40)
    best = max(found, key=lambda proposal: proposal["train_score"])
    assert best["train_score"] >= .999
    # The nomination trace shape: per-stage budget and best score are
    # recorded alongside attempts and frontier, with no stored
    # schedule/recipes (the legacy form).
    trace = {"stages": [{"strategy": "compose", "attempts": attempts, "budget": 40,
                         "best_train_score": best["train_score"],
                         "frontier": [digest(p["program"]) for p in found]}],
             "training": digest(training)}
    return task, prior, best["program"], trace, blind


def _measure(task, prior, program, trace, blind, scratch):
    return asyncio.run(paired(
        task, trace, program, "a", {"a": prior}, {}, schedule_for(trace),
        blind, digest(blind), scratch, lambda: None,
        lambda **entry: {"status": "unmeasured", **entry}, training_only=True))


def test_paired_reproduces_nomination_trace_shape(tmp_path):
    task, prior, program, trace, blind = _acquired()
    report = _measure(task, prior, program, trace, blind, tmp_path)
    assert report["status"] == "positive" and report["prior_skill"] == "a"


def test_paired_rejects_tampered_recorded_conditions(tmp_path):
    task, prior, program, trace, blind = _acquired()
    # The factual check is a full equality over recorded fields:
    # altering the recorded best score or attempt count breaks
    # reproduction instead of being projected away.
    for field, value in (("best_train_score", 0.5),
                         ("attempts", trace["stages"][0]["attempts"] + 1)):
        tampered = {"stages": [{**trace["stages"][0], field: value}],
                    "training": trace["training"]}
        report = _measure(task, prior, program, tampered, blind, tmp_path)
        assert report == {"status": "unmeasured",
                          "reason": "factual_acquisition_not_reproduced"}, field
