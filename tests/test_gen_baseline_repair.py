"""Baseline-evidence repair: gate 3 must have an exit.

The 2026-12-28 audit found every provisional skill stuck the
same way: gate 3 (beyond_prior) undetermined because the stored
baseline predates the complete-evidence form (digest-only model,
no model_id/models/format_mismatch_rate), gate 6 blocked, and
the overall status hiding the undetermined gate behind the
blocked one -- so the undetermined count read zero and the
re-measurement sweep, which targeted only overall-undetermined
skills' reproducibility, never touched them.  Retrying the
adopted task returns at the precheck before any baseline runs.

These tests pin the exits without relaxing any ruler: the
overall status surfaces undetermined gates, a later complete
baseline replaces an incomplete one, the bare model is measured
again post-adoption on the recorded unseen inputs (and the
record says so), unconfirmed model identity never passes, a
high re-measured rate rejects exactly as before, unbound
material is not measured on, and a timeout retries split.
"""
import asyncio
import hashlib

from eva.kernel import canonical, digest
from eva.learning import Task
from eva.learning.certification import (
    assess, certify_sweep, evidence_for)
from eva.learning.daily_growth import remeasure_undetermined
from eva.learning.model_baseline import is_complete_baseline, measure
from eva.memory import Store
from eva.perception.documents import save_chunks

TRAINING = [[x, 2 * x + 1] for x in (1, 2, 3, 4, 5, 6)]
HOLDOUT = [[x, 2 * x + 1] for x in (10, 20, 30, 40)]
OLD_BASELINE = {"status": "measured", "exact_rate": 0.0,
                "classification": "beyond_model",
                "model": "deadbeefdigest", "at": "2026-12-27T00:00:00+00:00"}
COMPLETE_BASELINE = {
    "status": "measured", "exact_rate": 0.0,
    "classification": "beyond_model", "model_id": "glimmer-1.5",
    "models": ["glimmer-1.5"], "format_mismatch_rate": 0.0}


class FakeDeliberation:
    def __init__(self, store, rounds, model_key="reg-glimmer"):
        self.store = store
        self.rounds = list(rounds)
        self.model_key = model_key
        self.packets = []

    async def infer(self, name, instructions, packet, schema, **kw):
        self.packets.append(packet)
        answers = self.rounds.pop(0)
        if isinstance(answers, Exception):
            raise answers
        return {"answers": answers}, self.model_key


class Owner:
    def __init__(self, store, deliberation=None):
        self.store = store
        self.deliberation = deliberation


def _store(tmp_path, *, training_examples=None, routes=True):
    store = Store(tmp_path / "eva.db")
    spec = {"dataset": "fixture", "context": "fixture",
            "criterion": "fixture", "input_type": "num",
            "output_type": "num"}
    documents = {}
    for split, rows in (("training", TRAINING),
                        ("holdout", HOLDOUT)):
        body = canonical({"format": "eva-observed-examples/1",
                          "split": split, "schema": spec,
                          "rows": rows})
        doc_id = "doc-" + split
        sha = hashlib.sha256(body.encode()).hexdigest()
        count = save_chunks(store, doc_id, body)
        store.put("observed_documents", doc_id, {
            "id": doc_id, "ext": ".json", "status": "complete",
            "sha256": sha, "characters": len(body),
            "chunk_count": count})
        documents[split] = {"id": doc_id, "sha": sha}
    store.put("operational", "daily-evaluation-ticket:req1", {
        "id": "req1", "kind": "daily-evaluation-ticket",
        "state": "ready", "documents": documents})
    store.put("operational", "daily-growth-attribution:req1", {
        "kind": "daily-growth-attribution", "task": "experience:x",
        "new_skill": "s1", "request": "req1", "status": "unmeasured",
        "at": "2026-12-27T00:00:00+00:00"})
    store.put("model_registry", "reg-glimmer", {
        "model_id": "glimmer-1.5", "display_name": "Glimmer 1.5",
        "backend_id": "local"})
    if routes:
        store.put("operational", "inference", {
            "routes": {"think": "reg-glimmer",
                       "chat": "reg-glimmer"}})
    skill = {
        "id": "s1", "description": "fixture",
        "task": "experience:x", "input_type": "num",
        "output_type": "num",
        "executable_representation": {
            "input_type": "num", "output_type": "num",
            "ast": {"op": "add", "type": "num", "args": [
                {"op": "mul", "type": "num", "args": [
                    {"op": "const", "type": "num", "value": 2},
                    {"op": "input", "type": "num"}]},
                {"op": "const", "type": "num", "value": 1}]}},
        "training_examples": (TRAINING if training_examples is None
                              else training_examples),
        "dependencies": [],
        "practical_verification": {"status": "unverified"},
        # The old overall status: provisional, hiding gate 3.
        "certification": {
            "status": "provisional", "version": 6,
            "generation_counted": False,
            "gates": {
                "beyond_prior": {
                    "status": "undetermined",
                    "reason":
                        "baseline_evidence_incomplete_or_inconsistent"},
                "part_contribution": {
                    "status": "blocked",
                    "reason": "no_named_certified_parts"}}},
        "certification_evidence": {
            "model_baseline": dict(OLD_BASELINE),
            "capability_claim": {"claim": "new_capability"},
            "holdout_score": 1.0,
            "part_claim": {"part_skill_ids": [],
                           "called_part_skill_ids": [],
                           "missing_part_skill_ids": []}},
        "evaluation_results": [],
    }
    store.put("skills", "s1", skill)
    genome = store.genome()
    child = {**genome, "inherited_skill_ids": ["s1"]}
    child.pop("genome_id", None)
    target = digest(child)
    store.put("genomes", target, {"genome_id": target, **child})
    assert store.move_genome(genome["genome_id"], target)
    return store, skill


def test_complete_baseline_ruler():
    assert is_complete_baseline(COMPLETE_BASELINE)
    assert not is_complete_baseline(OLD_BASELINE)
    assert not is_complete_baseline(
        {**COMPLETE_BASELINE, "classification": "already_capable"})
    assert not is_complete_baseline(
        {**COMPLETE_BASELINE, "format_mismatch_rate": 0.9})
    assert not is_complete_baseline(
        {**COMPLETE_BASELINE, "models": ["glimmer-1.5", "qwen"]})
    assert not is_complete_baseline({"status": "unmeasured"})


def test_undetermined_gate_not_hidden_behind_blocked(tmp_path):
    store, skill = _store(tmp_path)
    verdict = assess(skill, skill["certification_evidence"])
    assert verdict["gates"]["beyond_prior"]["status"] == \
        "undetermined"
    assert verdict["gates"]["part_contribution"]["status"] == \
        "blocked"
    # The whole point: counted and targeted as undetermined.
    assert verdict["status"] == "undetermined"
    store.close()


def test_blocked_only_still_provisional(tmp_path):
    store, skill = _store(tmp_path)
    evidence = {**skill["certification_evidence"],
                "model_baseline": dict(COMPLETE_BASELINE)}
    skill = {**skill,
             "practical_verification": {"status": "unverified"}}
    verdict = assess(skill, evidence)
    # Practical is undetermined here too; make every other gate
    # pass except the blocked part gate by checking the gate
    # combination directly through a verified practical record.
    from eva.learning.practical_verification import (
        JUDGE_VERSION, _program_digest)
    skill["practical_verification"] = {
        "status": "verified", "judge_version": JUDGE_VERSION,
        "passed": 8, "cases": 8, "distinct_expected": 4,
        "majority_share": 0.25, "trivial_best_passed": 2,
        "discriminating": True, "sides": ["agree", "differ"],
        "stages": ["a", "b"]}
    skill["practical_verification"]["program_digest"] = \
        _program_digest(skill, {})
    verdict = assess(skill, evidence)
    assert verdict["gates"]["beyond_prior"]["status"] == "pass"
    assert verdict["gates"]["part_contribution"]["status"] == \
        "blocked"
    assert verdict["status"] == "provisional"
    store.close()


def test_later_complete_baseline_replaces_incomplete(tmp_path):
    store, skill = _store(tmp_path)
    # First adopted row carries the old form, a later one the
    # complete form: the first must not hide the second.
    store.put("learning_results", "r1", {
        "task": "experience:x", "status": "adopted",
        "model_baseline": dict(OLD_BASELINE),
        "capability_claim": {"claim": "new_capability"}})
    store.put("learning_results", "r2", {
        "task": "experience:x", "status": "adopted",
        "model_baseline": dict(COMPLETE_BASELINE),
        "capability_claim": {"claim": "new_capability"}})
    evidence = evidence_for(store, skill)
    assert evidence["model_baseline"]["model_id"] == "glimmer-1.5"
    # A complete stored baseline is never replaced by a later one.
    skill2 = {**skill, "certification_evidence": {
        **skill["certification_evidence"],
        "model_baseline": {**COMPLETE_BASELINE,
                           "exact_rate": 0.25}}}
    evidence2 = evidence_for(store, skill2)
    assert evidence2["model_baseline"]["exact_rate"] == 0.25
    store.close()


def test_remeasure_baseline_post_adoption(tmp_path):
    store, _skill = _store(tmp_path)
    fake = FakeDeliberation(store, [[0, 0, 0, 0]] * 3)
    results = asyncio.run(
        remeasure_undetermined(Owner(store, fake)))
    attempt = results["s1"]
    assert attempt["status"] == "measured"
    assert attempt["baseline"]["classification"] == "beyond_model"
    assert attempt["baseline"]["measured_after_adoption"] is True
    # Model alone: unseen holdout inputs only, no training rows,
    # no answers, no skills in the packet.
    for packet in fake.packets:
        assert set(packet) == {"current_eva", "task", "input_type",
                               "output_type", "inputs"}
        assert packet["inputs"] == [row[0] for row in HOLDOUT]
    skill = store.get("skills", "s1")
    baseline = skill["certification_evidence"]["model_baseline"]
    assert is_complete_baseline(baseline)
    assert baseline["model_id"] == "glimmer-1.5"
    assert baseline["models"] == ["glimmer-1.5"]
    assert baseline["format_mismatch_rate"] == 0.0
    assert baseline["measured_after_adoption"] is True
    assert baseline["measurement_timing"] == \
        "post_adoption_remeasure"
    assert baseline["training_overlap_checked"] is True
    assert baseline["replaced_baseline"]["model"] == \
        "deadbeefdigest"
    assert skill["certification_evidence"][
        "capability_claim"]["claim"] == "new_capability"
    # The next certify sweep judges gate 3 on the new evidence.
    judged = certify_sweep(store)
    assert judged["s1"]["gates"]["beyond_prior"]["status"] == \
        "pass"
    # Complete now: not re-measured again.
    assert asyncio.run(
        remeasure_undetermined(Owner(store, fake))) == {}
    store.close()


def test_remeasure_high_rate_rejects_claim(tmp_path):
    # Criteria are not relaxed: if the bare model can already do
    # it, the re-measurement says so and the claim is rejected.
    store, _skill = _store(tmp_path)
    answers = [row[1] for row in HOLDOUT]
    fake = FakeDeliberation(store, [answers] * 3)
    results = asyncio.run(
        remeasure_undetermined(Owner(store, fake)))
    assert results["s1"]["baseline"]["classification"] == \
        "already_capable"
    judged = certify_sweep(store)
    assert judged["s1"]["gates"]["beyond_prior"]["status"] == \
        "fail"
    assert judged["s1"]["status"] == "rejected"
    store.close()


def test_remeasure_identity_unconfirmed_never_passes(tmp_path):
    store, _skill = _store(tmp_path)
    fake = FakeDeliberation(store, [[0, 0, 0, 0]] * 3,
                            model_key="unknown-digest")
    results = asyncio.run(
        remeasure_undetermined(Owner(store, fake)))
    assert results["s1"]["status"] == "unmeasured"
    assert results["s1"]["reason"] == "model_identity_unconfirmed"
    skill = store.get("skills", "s1")
    assert skill["certification_evidence"]["model_baseline"] == \
        OLD_BASELINE
    # Same failure inside the cooldown is not retried every sweep.
    fake2 = FakeDeliberation(store, [[0, 0, 0, 0]] * 3)
    assert asyncio.run(
        remeasure_undetermined(Owner(store, fake2))) == {}
    assert fake2.packets == []
    # After the cooldown the exit is open again.
    attempt = store.get("operational", "baseline-remeasure:s1")
    store.put("operational", "baseline-remeasure:s1", {
        **attempt, "at": "2026-12-27T00:00:00+00:00"})
    results = asyncio.run(
        remeasure_undetermined(Owner(store, fake2)))
    assert results["s1"]["status"] == "measured"
    store.close()


def test_remeasure_fallback_model_not_configured(tmp_path):
    store, _skill = _store(tmp_path)
    store.put("model_registry", "reg-qwen", {
        "model_id": "qwen-fallback", "display_name": "Qwen",
        "backend_id": "local"})
    fake = FakeDeliberation(store, [[0, 0, 0, 0]] * 3,
                            model_key="reg-qwen")
    results = asyncio.run(
        remeasure_undetermined(Owner(store, fake)))
    assert results["s1"]["status"] == "unmeasured"
    assert results["s1"]["reason"] == \
        "baseline_model_not_configured"
    skill = store.get("skills", "s1")
    assert skill["certification_evidence"]["model_baseline"] == \
        OLD_BASELINE
    store.close()


def test_remeasure_unbound_material_not_measured(tmp_path):
    store, _skill = _store(
        tmp_path, training_examples=[[99, 199], [98, 197],
                                     [97, 195], [96, 193]])
    fake = FakeDeliberation(store, [[0, 0, 0, 0]] * 3)
    results = asyncio.run(
        remeasure_undetermined(Owner(store, fake)))
    assert results["s1"]["status"] == "unmeasured"
    assert fake.packets == []
    store.close()


def test_measure_timeout_retries_split():
    holdout = [(x, 2 * x) for x in range(10, 18)]
    task = Task("experience:timeout", "fixture", "num", "num",
                [(x, 2 * x) for x in range(1, 7)], holdout)

    class TimingOut:
        def __init__(self):
            self.packets = []

        async def infer(self, name, instructions, packet, schema,
                        **kw):
            self.packets.append(packet)
            if len(packet["inputs"]) > 4:
                raise TimeoutError("slow")
            return {"answers": [0] * len(packet["inputs"])}, \
                "fake-model"

    fake = TimingOut()
    record = asyncio.run(measure(fake, task))
    assert record["status"] == "measured"
    assert record["remeasured_after"] == "timeout_split"
    assert record["measurement_attempts"] == 2
    assert [len(p["inputs"]) for p in fake.packets] == \
        [8, 8, 8, 4, 4, 4]
    # First four unseen inputs, same deterministic order.
    assert fake.packets[-1]["inputs"] == [10, 11, 12, 13]


def test_measure_timeout_still_unmeasured_is_retryable():
    task = Task("experience:timeout2", "fixture", "num", "num",
                [(x, 2 * x) for x in range(1, 7)],
                [(x, 2 * x) for x in range(10, 14)])

    class AlwaysTimeout:
        async def infer(self, name, instructions, packet, schema,
                        **kw):
            raise TimeoutError("slow")

    record = asyncio.run(measure(AlwaysTimeout(), task))
    assert record["status"] == "unmeasured"
    assert record["exact_rate"] is None
    assert record["retryable"] is True
    assert record["recheck_condition"]
    assert record["measurement_attempts"] == 2
