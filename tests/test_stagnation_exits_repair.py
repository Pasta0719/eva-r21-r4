"""Stagnation exits: resume attempts, exception isolation, real data.

Pins the 2026-12-28 repair of four audited traps:

* a sweep resume counted its own journal entry as progress, so
  the no-progress attempt count reset forever and stuck sessions
  never expired;
* one skill raising stopped the certification / practical
  sweeps, and a practical-verification failure skipped
  re-measurement and certification in the daily loop;
* table / state_action / dialogue / procedure_record / record
  skills were unmeasured forever (no stage in the oracle), and
  other unmeasured reasons had no exit short of a judge-version
  bump;
* certified/rejected judgements were fixed even when the
  evidence (e.g. the practical result) changed.
"""
import asyncio
import os
import sys
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "work", "EVA"))
from eva.cognition import session_sweep
from eva.dsl import SIGNATURES, node
from eva.kernel import digest
from eva.learning import certification, practical_verification
from eva.learning.certification import certify_sweep, is_certified
from eva.learning.practical_verification import (
    DATASETS, JUDGE_VERSION, _STAGE_OPS, _program_digest,
    verify_skill, verify_unverified)
from eva.memory import Store

NOW = datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)


def stamp(hours_ago):
    return (NOW - timedelta(hours=hours_ago)).isoformat()


# ------------------------------------------------------------------
# Session sweep: the resume itself is not progress.
def _session_row(ident, **extra):
    return {"id": ident, "kind": "cognition_session",
            "state": "paused", "reason": "generation_incomplete",
            "stage": "reason", "reason_calls": 12,
            "action_calls": 8, "failures": 3, "pending": None,
            "inference_inflight": None, "refs": [],
            "seed": {"table": "research_followup", "record": ident,
                     "content": ident, "label": ident},
            "journal": [{"kind": "technical_failure",
                         "at": stamp(30)}],
            "at": stamp(30), **extra}


def _pause_again(store, ident, progress=False):
    """Back to paused after a resume, time passed, no progress.

    Journal timestamps are aged so the cooldown has elapsed;
    validated work-product entries are what the progress mark judges.
    """
    row = store.get("operational", ident)
    journal = [{"kind": entry.get("kind", "x"), "at": stamp(30)}
               for entry in row["journal"]]
    if progress:
        # A validated plan is work product; failure/no-progress
        # entries are activity, not progress (2026-12-28).
        journal.append({"kind": "validated_plan", "at": stamp(29)})
    store.put("operational", ident,
              {**row, "state": "paused",
               "reason": "generation_incomplete",
               "journal": journal, "at": stamp(30)})


def test_resume_without_progress_eventually_expires(tmp_path):
    store = Store(tmp_path / "eva.db")
    store.put("operational", "stuck", _session_row("stuck"))
    app = SimpleNamespace(store=store)
    for expected_attempts in (1, 2, 3):
        counts = session_sweep.sweep_sessions(app, moment=NOW)
        assert counts["resumed"] == 1
        row = store.get("operational", "stuck")
        assert row["sweep"]["attempts"] == expected_attempts
        # The mark includes the resume's own journal entry, so
        # pausing again with no new entry is not progress.
        assert row["sweep"]["progress_mark"] == \
            session_sweep.progress_mark(row)
        _pause_again(store, "stuck")
    counts = session_sweep.sweep_sessions(app, moment=NOW)
    assert counts["expired"] == 1
    closed = store.get("operational", "stuck")
    assert closed["state"] == "expired"
    assert closed["reason"] == \
        "resume_attempts_exhausted_without_progress"
    store.close()


def test_real_progress_resets_resume_attempts(tmp_path):
    store = Store(tmp_path / "eva.db")
    store.put("operational", "s", _session_row("s"))
    app = SimpleNamespace(store=store)
    session_sweep.sweep_sessions(app, moment=NOW)
    _pause_again(store, "s")
    session_sweep.sweep_sessions(app, moment=NOW)
    assert store.get("operational", "s")["sweep"]["attempts"] == 2
    _pause_again(store, "s", progress=True)
    session_sweep.sweep_sessions(app, moment=NOW)
    assert store.get("operational", "s")["sweep"]["attempts"] == 1
    store.close()


def test_poisoned_revision_mark_does_not_reset_attempts(tmp_path):
    # Rows resumed under session-sweep-1 carry a mark one short
    # (taken before the resumed entry); that one entry must not
    # read as progress under the fixed revision either.
    row = _session_row(
        "old", sweep={"attempts": 2, "progress_mark": 1,
                      "revision": "session-sweep-1"})
    row["journal"] = [{"kind": "technical_failure", "at": stamp(30)},
                      {"kind": "resumed", "at": stamp(29)}]
    store = Store(tmp_path / "eva.db")
    store.put("operational", "old", row)
    app = SimpleNamespace(store=store)
    session_sweep.sweep_sessions(app, moment=NOW)
    resumed = store.get("operational", "old")
    assert resumed["sweep"]["attempts"] == 3
    _pause_again(store, "old")
    counts = session_sweep.sweep_sessions(app, moment=NOW)
    assert counts["expired"] == 1
    store.close()


# ------------------------------------------------------------------
# Practical verification: the open-learning acts are measurable.
def _program(op, source, target):
    return {"input_type": source, "output_type": target,
            "ast": node(op, target, node("input", source))}


def _chain_skill(skill_id, ops):
    ast = node("input", ops[0][1])
    for op, source, target in ops:
        ast = node(op, target, ast)
    program = {"input_type": ops[0][1],
               "output_type": ops[-1][2], "ast": ast}
    return {"id": skill_id, "task": "→".join(op for op, _, _ in ops),
            "input_type": program["input_type"],
            "output_type": program["output_type"],
            "executable_representation": program}


OPEN_OPS = ("general_table", "general_state_action",
            "general_dialogue", "general_procedure_record",
            "general_record")


def test_every_general_op_is_a_measurable_stage():
    missing = [op for op in SIGNATURES
               if op.startswith("general_") and op not in _STAGE_OPS]
    assert missing == []


def test_open_learning_acts_verified_on_real_data():
    for op in OPEN_OPS:
        skill = _chain_skill(f"s-{op}", [(op, "texts", "texts")])
        record = verify_skill(skill, {})
        assert record["status"] == "verified", (op, record)
        assert record["passed"] == record["cases"] == 8


def test_open_learning_acts_compose_both_ways():
    texts = ("texts", "texts")
    chains = [
        [("general_table", *texts), ("general_missing", *texts)],
        [("general_missing", *texts), ("general_table", *texts)],
        [("general_plan", "text", "texts"),
         ("general_procedure_record", *texts)],
        [("general_procedure", "text", "texts"),
         ("general_procedure_record", *texts)],
        [("general_select", *texts), ("general_record", *texts)],
        [("general_dialogue", *texts),
         ("research_compare", *texts)],
        # Sentinel output (行動なし) into a fact act.
        [("general_state_action", *texts),
         ("general_summarize", *texts)],
        [("general_choose", "text", "texts"),
         ("general_table", *texts)],
        [("general_table", *texts), ("general_dialogue", *texts)],
    ]
    for ops in chains:
        record = verify_skill(_chain_skill("s-chain", ops), {})
        assert record["status"] == "verified", (ops, record)
    # record->contradict: the record act emits only the latest
    # value per cell, so the contradiction stage answers 矛盾なし
    # on every case.  A constant program would pass, so this is
    # honestly unmeasured, never verified.
    record = verify_skill(_chain_skill("s-chain", [
        ("general_record", *texts),
        ("general_contradict", *texts)]), {})
    assert record["status"] == "unmeasured", record
    assert record["reason"] == "non_discriminating_cases"


class FakeStore:
    def __init__(self, skills, seen=()):
        self.tables = {"skills": {s["id"]: dict(s) for s in skills},
                       "operational": {},
                       "observed_documents": {
                           f"doc{i}": {"url": url}
                           for i, url in enumerate(seen)},
                       "research_sources": {}}
        self._genome = {"generation": 7,
                        "inherited_skill_ids": [s["id"]
                                                for s in skills]}

    def genome(self):
        return self._genome

    def get(self, table, key, default=None):
        return self.tables.get(table, {}).get(key, default)

    def put(self, table, key, row):
        self.tables.setdefault(table, {})[key] = row

    def rows(self, table, limit=100, **filters):
        out = []
        for key, row in self.tables.get(table, {}).items():
            if all(row.get(name) == value
                   for name, value in filters.items()):
                out.append((key, row))
        return out[:limit]


def test_unmeasured_unsupported_rechecks_on_program_change():
    skill = _chain_skill("s-shape",
                         [("reverse_texts", "texts", "texts")])
    store = FakeStore([skill])
    checked = verify_unverified(store)
    assert checked["s-shape"]["status"] == "unmeasured"
    assert checked["s-shape"]["reason"] == "unsupported_shape"
    assert checked["s-shape"]["recheck_condition"] == \
        "program_or_judge_change"
    # Unchanged shape: not rechecked every sweep.
    assert verify_unverified(store) == {}
    # The program changes to a measurable act: measured again
    # without waiting for a judge-version bump.
    fixed = _chain_skill("s-shape",
                         [("general_table", "texts", "texts")])
    fixed["practical_verification"] = \
        store.get("skills", "s-shape")["practical_verification"]
    store.tables["skills"]["s-shape"] = fixed
    checked = verify_unverified(store)
    assert checked["s-shape"]["status"] == "verified"


def test_unmeasured_all_sources_seen_rechecks_when_source_unseen():
    skill = _chain_skill("s-compare",
                         [("research_compare", "texts", "texts")])
    seen = [dataset["source_url"] for dataset in DATASETS]
    store = FakeStore([skill], seen=seen)
    checked = verify_unverified(store)
    assert checked["s-compare"]["status"] == "unmeasured"
    assert checked["s-compare"]["reason"] == "all_sources_seen"
    assert checked["s-compare"]["recheck_condition"] == \
        "unseen_source_available"
    assert verify_unverified(store) == {}
    store.tables["observed_documents"] = {}
    checked = verify_unverified(store)
    assert checked["s-compare"]["status"] == "verified"


def test_unmeasured_unknown_call_waits_for_the_part():
    skill = {"id": "s-waits", "task": "矛盾→不足",
             "executable_representation": {
                 "input_type": "texts", "output_type": "texts",
                 "ast": node(
                     "call", "texts",
                     node("general_contradict", "texts",
                          node("input", "texts")),
                     skill="s-missing")}}
    store = FakeStore([skill])
    checked = verify_unverified(store)
    assert checked["s-waits"]["reason"] == "unknown_call"
    assert checked["s-waits"]["recheck_condition"] == \
        "called_skill_inherited"
    # Part still missing: no pointless recheck each sweep.
    assert verify_unverified(store) == {}
    part = _chain_skill("s-missing",
                        [("general_missing", "texts", "texts")])
    store.tables["skills"]["s-missing"] = part
    store._genome["inherited_skill_ids"].append("s-missing")
    checked = verify_unverified(store)
    assert checked["s-waits"]["status"] == "verified"


def test_verify_unverified_isolates_one_skill_error(monkeypatch):
    good = _chain_skill("s-good",
                        [("general_table", "texts", "texts")])
    bad = _chain_skill("s-bad",
                       [("general_record", "texts", "texts")])
    store = FakeStore([bad, good])
    original = practical_verification.verify_skill

    def flaky(skill, programs, *, seen_urls=()):
        if skill["id"] == "s-bad":
            raise RuntimeError("boom")
        return original(skill, programs, seen_urls=seen_urls)

    monkeypatch.setattr(practical_verification, "verify_skill",
                        flaky)
    checked = verify_unverified(store)
    assert checked["s-bad"]["status"] == "error"
    assert checked["s-bad"]["error_type"] == "RuntimeError"
    assert checked["s-good"]["status"] == "verified"
    error_row = store.get("operational", "practical-error:s-bad")
    assert error_row["kind"] == "practical_verification_error"
    # The failed skill's judgement is untouched, so it retries.
    assert "practical_verification" not in \
        store.get("skills", "s-bad")
    checked = verify_unverified(store)
    assert set(checked) == {"s-bad"}
    assert checked["s-bad"]["status"] == "error"


# ------------------------------------------------------------------
# Certification: evidence change re-judges; errors are isolated.
def _cert_skill(skill_id, practical_status="verified", **extra):
    skill = {
        "id": skill_id, "description": "不足→比較",
        "task": "experience:docs", "input_type": "texts",
        "output_type": "texts",
        "executable_representation": {
            "input_type": "texts", "output_type": "texts",
            "ast": {"op": "general_compare"}},
        "practical_verification": {
            "status": practical_status,
            "judge_version": JUDGE_VERSION,
            "passed": 8, "cases": 8, "distinct_expected": 4,
            "majority_share": 0.25, "trivial_best_passed": 2,
            "trivial_best_strategy": "constant_majority",
            "discriminating": True,
            "sides": ["agree", "differ"],
            "stages": ["missing", "compare"]},
        "certification": {"status": "provisional",
                          "version": certification.CERTIFICATION_VERSION,
                          "generation_counted": False},
        "certification_evidence": {
            "capability_claim": {"claim": "new_capability"},
            "model_baseline": {
                "status": "measured", "exact_rate": 0.0,
                "classification": "beyond_model",
                "model_id": "fake-model", "models": ["fake-model"],
                "format_mismatch_rate": 0.0},
            "holdout_score": 1.0,
            "skill_precheck": {"status": "not_covered",
                               "covered_by": []},
            "part_claim": {"part_skill_ids": ["p1"],
                           "called_part_skill_ids": ["p1"],
                           "missing_part_skill_ids": []},
            "contribution": {
                "status": "positive",
                "reproducibility": {
                    "verdict": "pass", "trials": 5,
                    "with_successes": 5, "without_successes": 1,
                    "with_success_rate": 1.0,
                    "without_success_rate": 0.2}}},
        "evaluation_results": [],
    }
    skill.update(extra)
    practical = skill.get("practical_verification") or {}
    if practical.get("status") in ("verified", "missed"):
        practical.setdefault(
            "program_digest", _program_digest(skill, {}))
    return skill


def _cert_store(tmp_path, skills, generation=5):
    store = Store(tmp_path / "eva.db")
    genome = store.genome()
    # The named part p1 is a real certified inherited skill
    # (first-capability exception), not a dangling id.
    part = _cert_skill("p1")
    part["certification"] = {
        "status": "certified",
        "version": certification.CERTIFICATION_VERSION,
        "generation_counted": True, "generation_certified": 2,
        "gates": {"part_contribution": {
            "status": "pass",
            "reason": "first_capability_exception"}}}
    part["certification_evidence"] = {
        k: v for k, v in part["certification_evidence"].items()
        if k not in ("part_claim", "contribution")}
    store.put("skills", "p1", part)
    for skill in skills:
        store.put("skills", skill["id"], skill)
    child = {**genome, "generation": generation,
             "inherited_skill_ids": ["p1",
                                     *[s["id"] for s in skills]]}
    child.pop("genome_id", None)
    target = digest(child)
    store.put("genomes", target, {"genome_id": target, **child})
    assert store.move_genome(genome["genome_id"], target)
    return store


def test_rejected_rejudged_when_practical_evidence_changes(tmp_path):
    store = _cert_store(tmp_path, [_cert_skill("s1", "missed")])
    judged = certify_sweep(store)
    assert judged["s1"]["status"] == "rejected"
    # The fixture genome (5) disagrees with 1 + certified count
    # (only p1 certified); the mark repair rewrites it to 2.
    assert store.genome()["generation"] == 2
    # Unchanged evidence: the rejection stands, no re-judgement.
    assert certify_sweep(store) == {}
    skill = store.get("skills", "s1")
    skill["practical_verification"] = {
        "status": "verified", "judge_version": JUDGE_VERSION,
        "passed": 8, "cases": 8, "distinct_expected": 4,
        "majority_share": 0.25, "trivial_best_passed": 2,
        "trivial_best_strategy": "constant_majority",
        "discriminating": True, "sides": ["agree", "differ"],
        "program_digest": _program_digest(skill, {}),
        "stages": ["missing", "compare"]}
    store.put("skills", "s1", skill)
    judged = certify_sweep(store)
    assert judged["s1"]["status"] == "certified"
    assert is_certified(store.get("skills", "s1"))
    assert store.genome()["generation"] == 3
    # And now unchanged again.
    assert certify_sweep(store) == {}
    store.close()


def test_certified_demoted_when_practical_evidence_changes(tmp_path):
    store = _cert_store(tmp_path, [_cert_skill("s1")])
    judged = certify_sweep(store)
    assert judged["s1"]["status"] == "certified"
    # 1 + certified count (p1 and s1), repaired from the fixture 5.
    assert store.genome()["generation"] == 3
    assert certify_sweep(store) == {}
    skill = store.get("skills", "s1")
    skill["practical_verification"] = {
        "status": "missed", "judge_version": JUDGE_VERSION,
        "passed": 0, "cases": 8, "distinct_expected": 4,
        "program_digest": _program_digest(skill, {}),
        "stages": ["missing", "compare"]}
    store.put("skills", "s1", skill)
    judged = certify_sweep(store)
    assert judged["s1"]["status"] == "rejected"
    assert not is_certified(store.get("skills", "s1"))
    # Demotion reconciles the generation to 1 + certified count
    # (the certified part p1 remains).
    assert store.genome()["generation"] == 2
    assert judged["s1"]["history"][-1]["status"] == "certified"
    store.close()


def test_certify_sweep_isolates_one_skill_error(tmp_path,
                                                monkeypatch):
    store = _cert_store(
        tmp_path, [_cert_skill("bad"), _cert_skill("good")])
    original = certification.assess

    def flaky(skill, evidence=None):
        if skill.get("id") == "bad":
            raise RuntimeError("boom")
        return original(skill, evidence)

    monkeypatch.setattr(certification, "assess", flaky)
    judged = certify_sweep(store)
    assert judged["bad"]["status"] == "error"
    assert judged["bad"]["error_type"] == "RuntimeError"
    assert judged["good"]["status"] == "certified"
    error_row = store.get("operational", "certification-error:bad")
    assert error_row["kind"] == "certification_error"
    # Untouched judgement: retried next sweep, not parked.
    assert store.get("skills", "bad")["certification"]["status"] \
        == "provisional"
    store.close()


def test_reconcile_pending_retried_and_cleared(tmp_path,
                                               monkeypatch):
    store = _cert_store(tmp_path, [_cert_skill("s1", "unverified")])
    store.put("operational", "certification-reconcile-pending",
              {"kind": "certification_reconcile_pending",
               "status": "pending"})
    calls = []
    monkeypatch.setattr(
        certification, "_reconcile_generation",
        lambda store, **kw: calls.append(kw))
    certify_sweep(store)
    assert len(calls) == 1
    pending = store.get("operational",
                        "certification-reconcile-pending")
    assert pending["status"] == "cleared"
    store.close()


def test_reconcile_failure_keeps_pending_and_returns(tmp_path,
                                                     monkeypatch):
    store = _cert_store(tmp_path, [_cert_skill("s1", "unverified")])
    store.put("operational", "certification-reconcile-pending",
              {"kind": "certification_reconcile_pending",
               "status": "pending"})

    def broken(store, **kw):
        raise RuntimeError("genome moved")

    monkeypatch.setattr(certification, "_reconcile_generation",
                        broken)
    judged = certify_sweep(store)
    assert judged["s1"]["status"] == "undetermined"
    pending = store.get("operational",
                        "certification-reconcile-pending")
    assert pending["status"] == "pending"
    assert pending["error_type"] == "RuntimeError"
    store.close()


# ------------------------------------------------------------------
# Daily loop: verify / remeasure / certify fail independently.
def test_daily_phases_isolated(monkeypatch):
    from eva.daily import Daily
    from eva.learning import daily_growth

    daily = object.__new__(Daily)
    daily.loop_errors = {}
    episodes = []
    app = SimpleNamespace(
        closed=False,
        store=SimpleNamespace(
            episode=lambda *args: episodes.append(args)),
        experience_learning=SimpleNamespace(lock=asyncio.Lock()))

    def broken_verify(store):
        raise RuntimeError("verify boom")

    async def broken_remeasure(owner):
        raise RuntimeError("remeasure boom")

    certified_calls = []

    def fake_certify(store):
        certified_calls.append(store)
        app.closed = True
        return {}

    async def no_sleep(seconds):
        return None

    monkeypatch.setattr(practical_verification, "verify_unverified",
                        broken_verify)
    monkeypatch.setattr(daily_growth, "remeasure_undetermined",
                        broken_remeasure)
    monkeypatch.setattr(certification, "certify_sweep", fake_certify)
    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    asyncio.run(daily.practical_verification(app))
    # Certification still ran after both earlier phases failed.
    assert len(certified_calls) == 1
    assert "verify boom" in daily.loop_errors["practical_verification"]
    assert "remeasure boom" in \
        daily.loop_errors["remeasure_undetermined"]
    assert "certification" not in daily.loop_errors
