"""Baseline re-measurement must survive route outages.

2026-12-28 real machine: both re-measure sweeps (13:05 and
13:15 JST) recorded unmeasured with three instant
InferenceUnavailable rounds and zero trials, while the Glimmer
endpoint itself answered.  The records show why: one connection
reset flips the backend offline (transport_lost clears
availability) until discovery refresh restores it seconds
later, and startup clears availability until the first refresh
succeeds.  Background think inference is then rejected
instantly (no_viable_route) with no generation attempted --
dialogue waits for the route, background measurement did not,
so all three rounds failed inside one outage window and the
one-hour cooldown buried the skill.

These tests pin the exit without relaxing any ruler: transient
route rejections are waited out (bounded) inside the
measurement, the failure record names the code, a persistent
outage still ends unmeasured (never a pass, never a zero), and
a transient failure retries on the next sweep instead of after
an hour.  Thresholds and identity checks are untouched.
"""
import asyncio
from datetime import datetime, timedelta, timezone

from eva.intelligence.backends import InferenceUnavailable
from eva.learning import Task
from eva.learning.daily_growth import _baseline_attempt_recent
from eva.learning.model_baseline import measure

TASK = Task("experience:route", "fixture", "num", "num",
            [(x, 2 * x) for x in range(1, 7)],
            [(x, 2 * x) for x in range(10, 14)])
ANSWERS = [20, 22, 24, 26]


def _transient(code, **attrs):
    exc = InferenceUnavailable("route down")
    setattr(exc, code, True)
    for key, value in attrs.items():
        setattr(exc, key, value)
    return exc


class FlakyRoute:
    """Fails transiently ``failures`` times, then answers."""

    def __init__(self, failures, code="no_viable_route", **attrs):
        self.failures = failures
        self.code = code
        self.attrs = attrs
        self.calls = 0

    async def infer(self, name, instructions, packet, schema, **kw):
        self.calls += 1
        if self.calls <= self.failures:
            raise _transient(self.code, **self.attrs)
        return {"answers": ANSWERS}, "fake-model"


def _sleep_recorder():
    waits = []

    async def sleep(seconds):
        waits.append(seconds)

    return waits, sleep


def test_route_outage_is_waited_out_and_measured():
    # The 13:15 shape: outage at sweep start, route back seconds
    # later.  Rounds must not be spent on the outage.
    fake = FlakyRoute(2)
    waits, sleep = _sleep_recorder()
    record = asyncio.run(measure(
        fake, TASK, route_wait_seconds=120, route_poll_seconds=5,
        sleep=sleep))
    assert record["status"] == "measured"
    assert record["exact_rate"] == 1.0
    assert record["route_waits"] == 2
    assert waits == [5, 5]
    assert fake.calls == 2 + 3  # 2 rejections + 3 rounds


def test_circuit_open_waits_retry_after():
    fake = FlakyRoute(1, code="circuit_open", retry_after_s=42.0)
    waits, sleep = _sleep_recorder()
    record = asyncio.run(measure(
        fake, TASK, route_wait_seconds=120, route_poll_seconds=5,
        sleep=sleep))
    assert record["status"] == "measured"
    assert waits == [42.5]


def test_persistent_outage_ends_unmeasured_with_code():
    fake = FlakyRoute(999)
    waits, sleep = _sleep_recorder()
    record = asyncio.run(measure(
        fake, TASK, route_wait_seconds=12, route_poll_seconds=5,
        sleep=sleep))
    assert record["status"] == "unmeasured"
    assert record["exact_rate"] is None
    assert record["retryable"] is True
    # Bounded wait, then ordinary failed rounds -- and the
    # record names why, instead of a bare exception type.
    assert sum(waits) <= 12
    assert record["failures"] == [
        "InferenceUnavailable:no_viable_route"] * 3
    assert "no_viable_route" in record["reason"]


def test_non_transient_failure_is_not_waited_out():
    class Empty:
        async def infer(self, name, instructions, packet, schema,
                        **kw):
            raise InferenceUnavailable("empty content")

    waits, sleep = _sleep_recorder()
    record = asyncio.run(measure(
        Empty(), TASK, route_wait_seconds=120,
        route_poll_seconds=5, sleep=sleep))
    assert record["status"] == "unmeasured"
    assert waits == []
    # No route wait, but the unreadable rounds are retried a
    # bounded number of times before giving up unmeasured.
    assert record["round_retries"] == 4
    assert record["failures"] == ["InferenceUnavailable"] * 7


def _attempt(reason, failures, *, minutes_ago, route_waits=None):
    measurement = {"failures": failures, "trials": 0}
    if route_waits is not None:
        measurement["route_waits"] = route_waits
    at = datetime.now(timezone.utc) - timedelta(
        minutes=minutes_ago)
    return {"status": "unmeasured", "reason": reason,
            "fingerprint": "fp", "at": at.isoformat(),
            "measurement": measurement}


def test_transient_cooldown_is_one_sweep_not_one_hour():
    attempt = _attempt(
        "model_unavailable:InferenceUnavailable:no_viable_route",
        ["InferenceUnavailable:no_viable_route"] * 3,
        minutes_ago=11, route_waits=24)
    assert _baseline_attempt_recent(attempt, "fp") is False
    fresh = _attempt(
        "model_unavailable:InferenceUnavailable:no_viable_route",
        ["InferenceUnavailable:no_viable_route"] * 3,
        minutes_ago=5, route_waits=24)
    assert _baseline_attempt_recent(fresh, "fp") is True


def test_legacy_instant_failure_record_retries_next_sweep():
    # Pre-code records from 2026-12-28 13:05/13:15 JST.
    attempt = _attempt(
        "model_unavailable:InferenceUnavailable,"
        "InferenceUnavailable,InferenceUnavailable",
        ["InferenceUnavailable"] * 3, minutes_ago=11)
    assert _baseline_attempt_recent(attempt, "fp") is False


def test_skill_specific_failure_keeps_full_cooldown():
    attempt = _attempt("model_identity_unconfirmed", [],
                       minutes_ago=11, route_waits=0)
    assert _baseline_attempt_recent(attempt, "fp") is True
    old = _attempt("model_identity_unconfirmed", [],
                   minutes_ago=61, route_waits=0)
    assert _baseline_attempt_recent(old, "fp") is False


def test_router_marks_queue_full_and_no_route():
    import asyncio as aio

    from eva.intelligence.backends import InferenceRequest
    from eva.intelligence.router import Router

    class Store:
        def get(self, table, key, default=None):
            return default if default is not None else {}

        def rows(self, table, limit=100, **filters):
            return []

        def put(self, *args):
            pass

    class Registry:
        backends = {}

    class Resources:
        def budget(self):
            class B:
                inference_workers = 2
            return B()

        def vram_available_gib(self):
            return None

        def pressure(self, budget):
            return 0.0

    router = Router(Store(), Registry(), Resources())
    request = InferenceRequest("think", [], priority=14,
                               local_only=True)
    # No ranked options: coded no_viable_route, not a bare error.
    try:
        aio.run(router._generate(request))
    except InferenceUnavailable as exc:
        assert getattr(exc, "no_viable_route", False) is True
    else:  # pragma: no cover
        raise AssertionError("expected InferenceUnavailable")
    # Full background queue: coded queue_full.
    for index in range(63):
        router.queue.put_nowait((14, index, request, None, None))
    try:
        aio.run(router._submit(request, router._generate))
    except InferenceUnavailable as exc:
        assert getattr(exc, "queue_full", False) is True
    else:  # pragma: no cover
        raise AssertionError("expected InferenceUnavailable")


def test_unreadable_rounds_retry_until_answered():
    # 2026-12-28 13:33 JST shape: rounds die on schema
    # validation / empty content while other rounds answer
    # cleanly.  The measurement must collect its answered
    # rounds instead of discarding the clean one.
    class FlakyAnswers:
        def __init__(self):
            self.calls = 0
            self.priorities = []

        async def infer(self, name, instructions, packet, schema,
                        **kw):
            self.calls += 1
            self.priorities.append(kw.get("priority"))
            if self.calls in (1, 3):
                exc = InferenceUnavailable("推論に失敗しました")
                exc.failure_kind = "ValidationError"
                raise exc
            return {"answers": ANSWERS}, "fake-model"

    fake = FlakyAnswers()
    record = asyncio.run(measure(fake, TASK))
    assert record["status"] == "measured"
    assert record["exact_rate"] == 1.0
    assert record["trials"] == 12
    assert record["round_retries"] == 2
    assert record["failures"] == [
        "InferenceUnavailable:ValidationError"] * 2
    # Ahead of ordinary background cognition, behind dialogue.
    assert fake.priorities == [6] * fake.calls
