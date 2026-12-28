"""Generation-path stalls found on the real DB, 2026-12-28.

1. A holdout-1.0 candidate was rejected by the regression gate
   (an inherited skill no longer reproducing its cases), later
   weaker candidates overwrote the reason with holdout_failed,
   and the learning record carried no reason at all.
2. The pre-learning baseline (3 rounds) never fit the 60s
   measurement arm; cancelling discarded completed rounds and
   the pending record, so it timed out on every attempt.
3. Supply holds (input_overlap_or_exposure) had no dated exit
   shown to EVA, and the 24h retry regenerated with the identical
   seed, reproducing the identical overlap.
4. Supplied learning sessions ranked like ordinary research in a
   full ready queue, so supplied material sat unexecuted.
"""
import asyncio
import time
from types import SimpleNamespace

from eva.cognition import independent_material, session_policy
from eva.cognition.independent_material import (
    HELD_RETRY_SECONDS, REQUEST, hold_request, rejudge_held,
    supply_reason_text)
from eva.kernel import digest
from eva.learning import Task
from eva.learning.model_baseline import cached_measure
from eva.memory import Store


def _task():
    return Task(
        "experience:test", "各文字列の文字数→数列の合計 [lens]",
        "texts", "num",
        [(["a"], 1), (["ab", "c"], 3), (["abc"], 3),
         (["d", "ef"], 3)],
        [(["abcd"], 4), (["e", "fg"], 3),
         (["hij", "k"], 4), (["lmno", "p"], 5)])


class FakeStore:
    def __init__(self):
        self.data = {}

    def get(self, table, key, default=None):
        return self.data.get((table, key), default)

    def put(self, table, key, value):
        self.data[(table, key)] = value

    def local_experience(self, *a, **kw):
        from contextlib import nullcontext
        return nullcontext()


class ChunkedDeliberation:
    """Answers per chunk; fails after ``fail_after`` answers."""

    def __init__(self, fail_after=None):
        self.calls = 0
        self.fail_after = fail_after
        self.answers = {4: 4, 3: 3, 5: 5}

    async def infer(self, name, instructions, packet, schema, **kw):
        self.calls += 1
        if (self.fail_after is not None
                and self.calls > self.fail_after):
            raise TimeoutError("model busy")
        inputs = packet["inputs"]
        return {"answers": [sum(len(x) for x in row)
                            for row in inputs]}, "fake-model"


def test_baseline_budget_resume_completes_instead_of_restarting():
    store = FakeStore()
    # Budgeted call: chunked rounds, model dies after round one.
    first = asyncio.run(cached_measure(
        store, ChunkedDeliberation(fail_after=2), _task(),
        budget_seconds=60))
    assert first["status"] == "unmeasured"
    assert first["rounds_completed"] == 1, first
    assert first["retryable"] and first["recheck_condition"]
    pending = list(store.data.values())[0]
    assert pending["partial"]["completed_rounds"] == 1
    # Next attempt resumes the remaining rounds and completes;
    # it does not need three fresh rounds in one budget.
    second = asyncio.run(cached_measure(
        store, ChunkedDeliberation(), _task(), budget_seconds=60))
    assert second["status"] == "measured", second
    assert second["exact_rate"] == 1.0
    assert second["rounds"] == 3


def test_supply_hold_has_dated_exit_and_retry_varies(tmp_path):
    assert "再試行" in supply_reason_text("input_overlap_or_exposure")
    assert "書き直しても" in supply_reason_text(
        "input_overlap_or_exposure")
    store = Store(tmp_path / "eva.db")
    ident = digest(["overlap-held"])
    session_id = "cognition-session:" + digest(["overlap-session"])
    store.put("operational", session_id, dict(
        id=session_id, kind="cognition_session", state="waiting",
        reason="pending_independent_material",
        seed=dict(label="q"), reasoning=dict(question="q"),
        journal=[], independent_request=ident))
    wants = dict(
        kind=REQUEST, id=ident, session=session_id,
        identity=store.identity()["id"],
        task=dict(criterion="general/1:compare+dialogue",
                  operation="x", input_type="texts",
                  output_type="texts", dataset="d"),
        sources=[], question="q", missing="m",
        required=["training", "holdout", "replay"],
        status="pending_independent_material",
        resume_when="matched_signed_material_fully_indexed",
        at="2026-12-28T02:18:40+00:00")
    store.put("operational", REQUEST + ":" + ident, wants)
    held_at = time.time()
    assert hold_request(
        store, wants, "input_overlap_or_exposure", at=held_at,
        rejection={"reason": "input_overlap_or_exposure",
                   "at": "2026-12-28T02:18:55+00:00"})
    wants = store.get("operational", REQUEST + ":" + ident)
    assert wants["supply_state"] == "held"
    assert wants["retry_after"] > wants["held_at"]
    row = store.get("operational", session_id)
    entry = [e for e in row["journal"]
             if e["kind"] == "independent_material_held"][-1]
    assert entry["retry_after"] == wants["retry_after"]
    assert "重なった" in entry["summary"]
    # Before the retry time the hold stands; after it, the request
    # is pending again with a retry count the supply side uses to
    # vary its generation seed.
    assert rejudge_held(store, at=held_at + 60) == 0
    assert rejudge_held(
        store, at=held_at + HELD_RETRY_SECONDS + 60) == 1
    wants = store.get("operational", REQUEST + ":" + ident)
    assert "supply_state" not in wants
    assert wants["held_retry_count"] == 1
    assert "retry_after" not in wants
    store.close()


def test_supplied_learning_outranks_ordinary_research():
    base = dict(seed=dict(table="research_followup", label="q"),
                stage="reason", journal=[], reason_calls=0,
                action_calls=0, at="2026-12-28T00:00:00+00:00",
                reasoning=dict(question="q"))
    ordinary = {**base, "id": "ordinary"}
    supplied = {**base, "id": "supplied",
                "independent_request": "req",
                "learning_preparation": {"criterion": "x"}}
    app = SimpleNamespace(
        store=SimpleNamespace(
            rows=lambda *a, **k: [],
            get=lambda table, key, default=None: (
                {"supply_state": "supplied"}
                if key.startswith("daily-evaluation-request:")
                else {}),
            identity=lambda: {"principle": __import__(
                "eva.kernel", fromlist=["PRINCIPLE"]).PRINCIPLE}))
    interests, emotion = [], {}
    plain, _ = session_policy._features(
        app, ordinary, interests, emotion)
    boosted, _ = session_policy._features(
        app, supplied, interests, emotion)
    assert boosted["supplied_learning"] is True
    assert plain["supplied_learning"] is False
    assert boosted["priority"] > plain["priority"] + 0.5
