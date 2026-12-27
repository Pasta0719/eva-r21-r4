"""Matched replay must reproduce acquisition under its recorded conditions."""
import asyncio
from dataclasses import replace

from eva.dsl import node
from eva.kernel import digest
from eva.learning import Task, synthesize
from eva.learning.daily_growth import (
    paired, reproducibility_verdict, schedule_for)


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


def _trial(exact):
    return ([], 1, None, exact, [], 0, 1.0 if exact else 0.0)


def test_reproducibility_verdict_thresholds():
    stable = [_trial(True)] * 5
    rare = [_trial(True), _trial(False), _trial(False),
            _trial(False), _trial(False)]
    assert reproducibility_verdict(stable, rare)["verdict"] == "pass"
    # Stable without the parts: measured negative, not missing.
    assert reproducibility_verdict(stable, stable)["verdict"] == \
        "blocked"
    # Not stable even with the parts.
    assert reproducibility_verdict(rare, rare)["verdict"] == "blocked"
    # Borderline gap: undetermined, never decided by one trial.
    borderline = [_trial(True)] * 4 + [_trial(False)]
    mostly = [_trial(True)] * 3 + [_trial(False)] * 2
    assert reproducibility_verdict(
        borderline, mostly)["verdict"] == "undetermined"
    # Too few trials is undetermined even when all succeed/fail.
    assert reproducibility_verdict(
        stable[:2], rare[:2])["verdict"] == "undetermined"


def test_paired_records_reproducibility_trials(tmp_path):
    task, prior, program, trace, blind = _acquired()
    report = _measure(task, prior, program, trace, blind, tmp_path)
    assert report["reproducibility"]["trials"] == 5
    assert len(report["with_trials"]) == 5
    assert len(report["without_trials"]) == 5
    assert report["with_trials"][0]["exact"] is True


def _undetermined_store(tmp_path, *, with_material=True):
    """Store holding one undetermined skill with an old attribution."""
    import hashlib
    import json as _json

    from eva.kernel import canonical, digest as _digest
    from eva.memory import Store
    from eva.perception.documents import save_chunks

    task, prior, program, trace, blind = _acquired()
    store = Store(tmp_path / "eva.db")
    spec = {"dataset": "fixture", "context": "fixture",
            "criterion": "fixture", "input_type": "num",
            "output_type": "num"}
    documents = {}
    for split, rows in (("training", task.training),
                        ("holdout", task.holdout)):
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
    blind_body = canonical({"format": "eva-observed-examples/1",
                            "split": "holdout", "schema": spec,
                            "rows": blind})
    witness = {"id": "witness1",
               "sha": hashlib.sha256(
                   blind_body.encode()).hexdigest()}
    if with_material:
        staging = tmp_path / "evaluation-material"
        staging.mkdir()
        (staging / "witness1.json").write_text(blind_body)
    store.put("operational", "daily-evaluation-ticket:req1", {
        "id": "req1", "kind": "daily-evaluation-ticket",
        "state": "ready", "documents": documents,
        "comparison": witness})
    skill = {
        "id": "new1", "description": "fixture composite",
        "task": task.key, "input_type": "num", "output_type": "num",
        "executable_representation": program,
        "dependencies": ["a"],
        "certification": {
            "status": "undetermined", "version": 3,
            "generation_counted": True,
            "gates": {"part_contribution": {
                "status": "undetermined",
                "reason": "reproducibility_unmeasured"}}},
    }
    prior_skill = {"id": "a", "description": "prior",
                   "task": "experience:prior",
                   "input_type": "num", "output_type": "num",
                   "executable_representation": prior,
                   "certification": {"status": "provisional"}}
    store.put("skills", "a", prior_skill)
    store.put("skills", "new1", skill)
    genome = store.genome()
    child = {**genome, "inherited_skill_ids": ["a", "new1"]}
    child.pop("genome_id", None)
    target = _digest(child)
    store.put("genomes", target, {"genome_id": target, **child})
    assert store.move_genome(genome["genome_id"], target)
    trace = {**trace, "holdout": _digest(task.holdout),
             "available_in_order": ["a"],
             "available_sha256": _digest({"a": prior}),
             "schedule": ["compose"], "budget": 40,
             "part_skill_ids": ["a"]}
    store.put("evolution_candidates", "cand1", {
        "id": "cand1", "target_capability": task.key,
        "status": "adopted", "proposed_structure": program,
        "ordinary_search": trace})
    store.put("operational", "daily-growth-attribution:req1", {
        "kind": "daily-growth-attribution", "task": task.key,
        "new_skill": "new1", "request": "req1",
        "status": "positive", "at": "2026-12-27T00:00:00+00:00",
        "certified_dependencies": ["a"],
        "collective_contributions": {"all_certified_parts": {
            "necessary_for_acquisition": True}}})
    return store, skill


class _Owner:
    def __init__(self, store, scratch):
        self.store = store

        class _Lab:
            pass

        class _Evolution:
            pass

        self.evolution = _Evolution()
        self.evolution.lab = _Lab()
        self.evolution.lab.scratch = scratch


def test_remeasure_undetermined_replays_recorded_acquisition(
        tmp_path, monkeypatch):
    from eva.learning import daily_growth
    from eva.learning.daily_growth import remeasure_undetermined

    # The staging read goes through the local file policy, which
    # refuses root in this test environment; the bytes and their
    # hash check are what this test exercises.
    monkeypatch.setattr(
        daily_growth.file_access, "read",
        lambda path, policy, *, mode, root=None, limit: (
            path.read_bytes()[:limit + 1], None))

    store, _skill = _undetermined_store(tmp_path)
    owner = _Owner(store, tmp_path)
    results = asyncio.run(remeasure_undetermined(owner))
    assert results["new1"]["status"] == "measured"
    reproducibility = results["new1"]["reproducibility"]
    assert reproducibility["trials"] == 5
    assert reproducibility["with_success_rate"] == 1.0
    # The attribution row now carries the reproducibility verdict
    # certification reads.
    row = store.get("operational", "daily-growth-attribution:req1")
    collective = row["collective_contributions"]["all_certified_parts"]
    assert collective["reproducibility"]["trials"] == 5
    # Deterministic trials: a second sweep does not replay again.
    assert asyncio.run(remeasure_undetermined(owner)) == {}


def test_remeasure_missing_material_keeps_old_attribution(tmp_path):
    from eva.learning.daily_growth import remeasure_undetermined

    store, _skill = _undetermined_store(tmp_path,
                                        with_material=False)
    owner = _Owner(store, tmp_path)
    results = asyncio.run(remeasure_undetermined(owner))
    assert results["new1"]["status"] == "unmeasured"
    assert results["new1"]["reason"] == \
        "comparison_material_unavailable"
    row = store.get("operational", "daily-growth-attribution:req1")
    assert row["status"] == "positive"
    # The same failure is not retried every sweep.
    assert asyncio.run(remeasure_undetermined(owner)) == {}
