"""A stale-code supply resident must not seal supply forever.

Real machine 2026-12-24: the resident started 15:22 with code from
before research/general evaluation existed.  Stop-ScheduledTask killed
only the PowerShell wrapper; the Python child kept the ledger lock and
its old code, so the instances started at 00:39 and 00:44 both refused
to start and no draft was ever generated, even though the policy was
fully authorized and a valid exposure snapshot existed.
"""
import json
import os
import time

import pytest

from daily_evaluation_supply import (
    InstanceLock, acquire_or_takeover, code_stamp, holder_path,
    read_holder, read_takeover, should_yield, takeover_path,
    write_takeover)


def test_code_stamp_tracks_content(tmp_path):
    target = tmp_path / "mod.py"
    target.write_text("x = 1\n", encoding="utf8")
    first = code_stamp([target])
    assert code_stamp([target]) == first
    target.write_text("x = 2\n", encoding="utf8")
    assert code_stamp([target]) != first


def test_should_yield_only_to_fresh_different_code():
    now = time.time()
    base = {"pid": 999999, "stamp": "new", "at": now}
    assert should_yield(base, os.getpid(), "old", now=now)
    # Same code duplicate never displaces the resident.
    assert not should_yield(base, os.getpid(), "new", now=now)
    # Own request, stale request, and malformed requests do not yield.
    assert not should_yield({**base, "pid": os.getpid()},
                            os.getpid(), "old", now=now)
    assert not should_yield({**base, "at": now - 3600},
                            os.getpid(), "old", now=now)
    assert not should_yield(None, os.getpid(), "old", now=now)
    assert not should_yield({"pid": 1}, os.getpid(), "old", now=now)


def test_lock_records_holder_and_release_clears_it(tmp_path):
    lock = InstanceLock(tmp_path / "ledger.lock", stamp="stamp-a")
    lock.acquire()
    holder = read_holder(holder_path(lock.path))
    assert holder["pid"] == os.getpid()
    assert holder["stamp"] == "stamp-a"
    # A second lock on the same path refuses while held.
    with pytest.raises((RuntimeError, OSError)):
        InstanceLock(lock.path, stamp="stamp-b").acquire()
    lock.release()
    assert read_holder(holder_path(lock.path)) is None


class FakeLock:
    def __init__(self, path, failures):
        self.path = path
        self.failures = failures

    def acquire(self):
        if self.failures > 0:
            self.failures -= 1
            raise RuntimeError("supply_already_running")
        return self


def test_takeover_waits_for_stale_resident_to_yield(tmp_path):
    lock = FakeLock(tmp_path / "ledger.lock", failures=2)
    holder_path(lock.path).write_text(json.dumps(
        {"pid": 999999, "stamp": "old"}), encoding="utf8")
    outcome = acquire_or_takeover(
        lock, watch=True, stamp="new", timeout=10, poll=0,
        sleep=lambda _s: None)
    assert outcome == "acquired"
    # The request was written for the resident, then cleaned up.
    assert read_takeover(takeover_path(lock.path)) is None


def test_takeover_reports_already_current_resident(tmp_path):
    lock = FakeLock(tmp_path / "ledger.lock", failures=99)
    holder_path(lock.path).write_text(json.dumps(
        {"pid": 999999, "stamp": "new"}), encoding="utf8")
    outcome = acquire_or_takeover(
        lock, watch=True, stamp="new", timeout=10, poll=0,
        sleep=lambda _s: None)
    assert outcome == "already_current"
    # No takeover request is left for a current-code resident.
    assert read_takeover(takeover_path(lock.path)) is None


def test_takeover_timeout_when_holder_never_yields(tmp_path):
    lock = FakeLock(tmp_path / "ledger.lock", failures=99)
    holder_path(lock.path).write_text(json.dumps(
        {"pid": 999999, "stamp": "ancient"}), encoding="utf8")
    ticks = iter([0.0, 0.0, 5.0, 11.0])
    outcome = acquire_or_takeover(
        lock, watch=True, stamp="new", timeout=10, poll=0,
        sleep=lambda _s: None, now=lambda: next(ticks))
    assert outcome == "timeout"
    # The fresh request stays visible for diagnosis.
    request = read_takeover(takeover_path(lock.path))
    assert request["stamp"] == "new"


def test_one_shot_never_requests_takeover(tmp_path):
    lock = FakeLock(tmp_path / "ledger.lock", failures=1)
    with pytest.raises(RuntimeError):
        acquire_or_takeover(lock, watch=False, stamp="new")
    assert read_takeover(takeover_path(lock.path)) is None


def test_generated_draft_names_matching_failure(tmp_path):
    from daily_evaluation_supply import generated_draft
    # Operation missing but the original wording re-derives the same
    # reference: matching must not refuse (acceptance/supply condition
    # consistency).  The failure here is the missing exposure file, and
    # the reason must name it instead of collapsing to a generic code.
    row = {"id": "a" * 64, "identity": "id", "sources": ["b" * 64],
           "task": {"criterion": "research/1:texts>texts:compare",
                    "criterion_original": "条件と結論の一致点を列挙する",
                    "operation": "", "input_type": "texts",
                    "output_type": "texts", "dataset": "d"}}
    policy = {"scope": "standing-domain/1",
              "research_authoring": {"grammar": "research/1", "version": 1}}
    reason = generated_draft(row, [(policy, tmp_path)],
                             tmp_path / "evaluation-exposure.json",
                             tmp_path / "drafts")
    assert reason != "matching_reference_unavailable"
    assert reason.startswith("generated_domain_unavailable:")
