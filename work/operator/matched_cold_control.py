"""Protected same-choice ordinary acquisition ablation for a disposable cold trial.

Runs the same live Evolution.improve path, including all ordinary finalists,
same holdout admission and normal fallback. Only the typed offer is absent.
It does not simulate research/task choice or mint an evaluator authorization.
The actual-run capture and stopped profile leases must come from a trusted
launcher; nothing in an ordinary EVA record alone makes them true.
"""
import asyncio
from contextlib import closing
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import time

from eva.app import EVA
from eva.cognition import graph_runtime, learning_origin
from eva.cognition.parent_result import running_attempt
from eva.dsl import typecheck, validate
from eva.kernel import canonical, digest
from eva.laboratory import Laboratory
from eva.laboratory.guarded_input import TransactionalInput
from eva.learning import Task, input_signature
from eva.learning.method_lifecycle import _hex
from eva.learning.method_outcomes import _equal
from eva.learning.proposal_replay_measure import measure_group
from eva.memory import Store
from eva.memory.genome_scope import local_only
from evaluator_ledger import Ledger
from post_cold_attribution import (
    Precommit, _readonly, _verify_use, blind_commitment, ordinary_task_hash,
)

DOMAIN = "eva-post-cold-matched-ordinary-acquisition/1"
MAX_CANDIDATES = 32


@dataclass(frozen=True)
class Match:
    base: Precommit
    state_sha256: str
    resource_policy_sha256: str
    attempt_sha256: str
    capture_sha256: str


def _task_copy(task):
    if type(task) is not Task or not task.key.startswith("experience:"):
        raise PermissionError("matched_acquisition_nonordinary_task")
    task.validate()
    return Task(**json.loads(canonical(asdict(task))))


def _pre_attempt_state(store, task, attempt, scope):
    if (not running_attempt(store,task.key,attempt)
            or store.get("operational","learned:"+task.key) is not None
            or not local_only(store.genome())):
        raise PermissionError("matched_acquisition_no_exact_pending_task")
    origin = store.get("operational",attempt["parent"],{})
    experience = store.get("experience_learning",attempt["owner"],{})
    if digest(["typed-observed-task/1",task.key,experience.get("sources")]) != scope:
        raise PermissionError("matched_acquisition_exact_sources_changed")
    genome = store.genome()
    skills = {key: store.get("skills",key) for key in genome["inherited_skill_ids"]}
    return digest([DOMAIN,"entry-state",store.identity(),genome,skills,
                   store.get("operational","settings",{}),graph_runtime._background_revision(store),
                   store.get("resource_settings","current",{}),origin,experience,
                   asdict(task),attempt,scope])


def configured_aperture(app):
    """Exact prescriptive budget and admission, not an equality claim for CPU/RSS."""
    if type(app) is not EVA or app.closed:
        raise PermissionError("matched_acquisition_no_native_app")
    runtime = app._capture_method_cost_admission()
    mode = app.resources.mode
    configured = asdict(app.resources.configured_budget())
    effective = asdict(app.resources.budget())
    admitted = bool(runtime() and app.resources.storage_available()
                    and app.resources.pressure() < .98 and effective["experiment_workers"] >= 1)
    if not admitted:
        raise PermissionError("matched_acquisition_resources_not_admitted")
    return digest([DOMAIN,"native-aperture",mode,configured,effective])


def capture_entry_binding(app, task, attempt, *, task_scope):
    """Narrow live hook convenience: hash controls; no DB copy, write or authority.

    Call immediately at actual ordinary acquisition entry while task is owned.
    The protected launcher still needs to preserve that exact original live
    snapshot and enforce a shared configured timeout on the factual run.
    """
    t = _task_copy(task)
    if not _hex(task_scope):
        raise PermissionError("matched_acquisition_invalid_task_scope")
    with app.store.transaction():
        return (_pre_attempt_state(app.store,t,attempt,task_scope),configured_aperture(app),digest(attempt))


def _verify_sealed_measurement(store, candidate, task, attempt, skills):
    exp, = candidate["experiment_ids"]
    measured = store.get("experiments",exp,{})
    seal = store.get("operational","isolated-learning-check:"+exp,{})
    program = candidate.get("proposed_structure")
    if (candidate.get("measured_results") != measured or measured.get("error") is not None
            or measured.get("repeatable") is not True or measured.get("independent_replay") is not True
            or measured.get("local_examples") is not True
            or len(measured.get("outputs",())) != len(task.holdout)
            or len(measured.get("expected",())) != len(task.holdout)
            or canonical(measured.get("inputs")) != canonical([x for x,_ in task.holdout])
            or canonical(measured.get("expected")) != canonical([y for _,y in task.holdout])
            or seal.get("parent_attempt") != attempt or seal.get("archive_task") != task.key
            or seal.get("experiment_hash") != digest(measured)
            or seal.get("skills_hash") != digest(skills) or seal.get("program_hash") != digest(program)):
        raise PermissionError("matched_acquisition_unbound_native_measurement")
    validate(program,skills)
    exact = all(_equal(out, y) for out,(_,y) in zip(measured["outputs"],task.holdout))
    if measured.get("all_examples_matched") is not exact:
        raise PermissionError("matched_acquisition_native_measurement_conflict")
    return program, exact


async def _native_control(before, task, attempt, match, source_check):
    """Private new scratch; do not call EVA.start, choose task, or install method."""
    source_check()
    if _pre_attempt_state(before,task,attempt,match.base.task_scope) != match.state_sha256:
        raise PermissionError("matched_acquisition_capture_state_changed")
    former = {k for k,_ in before.rows("evolution_candidates",MAX_CANDIDATES+1,target_capability=task.key)}
    if len(former) > MAX_CANDIDATES:
        raise PermissionError("matched_acquisition_predecessor_history_unbounded")
    with TemporaryDirectory(prefix="eva-matched-control-") as path:
        root = Path(path)
        dbfile = root/"control.sqlite"
        with closing(sqlite3.connect(dbfile)) as clone:
            before.db.backup(clone)
        source_check()
        app = EVA(dbfile,root/"lab")
        try:
            if (getattr(app.evolution,"_trusted_typed_nomination",None) is not None
                    or _pre_attempt_state(app.store,task,attempt,match.base.task_scope) != match.state_sha256):
                raise PermissionError("matched_acquisition_invalid_counterfactual")
            skills = app.evolution.inherited()
            def still():
                source_check()
                if configured_aperture(app) != match.resource_policy_sha256:
                    raise PermissionError("matched_acquisition_budget_drift")
            still()
            async with asyncio.timeout(match.base.wall_s):
                # Preserve actual training scope, owner, parent and attempt.
                # Do not run a different search or choose a weaker finalist.
                out = await app.evolution.improve(task,source_check=still,
                    cognition_origin=attempt["parent"],experience_attempt=attempt,
                    _typed_scope_ref=match.base.task_scope)
            still()
            current = app.store.rows("evolution_candidates",MAX_CANDIDATES+1,target_capability=task.key)
            if len(current) > MAX_CANDIDATES:
                raise PermissionError("matched_acquisition_counterfactual_history_unbounded")
            owned = [(k,v) for k,v in current if k not in former]
            if out.get("status") == "adopted":
                if out.get("typed_method_use") is not None:
                    raise PermissionError("matched_acquisition_unexpected_typed_control")
                hits = [v for _,v in owned if v["status"]=="adopted"]
                if len(hits) != 1 or app.store.genome().get("parent_genome_ids") != [match.base.origin_genome]:
                    raise PermissionError("matched_acquisition_counterfactual_commit_unproved")
                used, exact = _verify_sealed_measurement(app.store,hits[0],task,attempt,skills)
                events = app.store.rows("events",MAX_CANDIDATES+1,source="laboratory",event_type="learning_result")
                if len(events) > MAX_CANDIDATES:
                    raise PermissionError("matched_acquisition_control_events_unbounded")
                verified = [evt for eid,evt in events
                            if (before.get("events",eid) is None
                                and app.store.get("operational",learning_origin.COMMIT+eid,{}).get("candidate")==hits[0]["id"]
                                and learning_origin.verify(app.store,eid,evt)[1]=="learning_event_already_handled_by_parent_session")]
                if not exact or len(verified) != 1:
                    raise PermissionError("matched_acquisition_control_adoption_unverified")
                return "adopted", used, skills
            if out.get("reason") == "already_covered_by_inherited_skill":
                return "existing_skill_sufficient", None, skills
            terminal = app.store.get("operational","learned:"+task.key,{})
            if (out.get("status") == "rejected" and terminal.get("status") == "rejected"
                    and app.store.genome()["genome_id"] == match.base.origin_genome and owned
                    and all(v.get("status") == "rejected" and
                            not _verify_sealed_measurement(app.store,v,task,attempt,skills)[1] for _,v in owned)):
                return "reproduced_no_eligible_acquisition", None, skills
            return "inconclusive", None, skills
        finally:
            await app.close()


async def compare_matched_acquisition(*, before, after, task, public_replay, match, attempt,
                                      event_id, experience_id, read_blind, checked_capture,
                                      source_check, ledger, coordinates):
    """One-shot native compare. Private aggregate result; no signing/authority.

    checked_capture is evaluator-host verification of protected actual-run
    evidence: exactly this Match, shared wall limit enforced at the original
    task entry, measured duration, actual snapshot digest, same resource
    policy through original completion, exact event/experiment IDs, and
    lineage of the installed signed method. Without that native capture
    path, the new scope must fail closed rather than diagnose causation.
    """
    t = _task_copy(task)
    if (type(match) is not Match or type(match.base) is not Precommit or not _readonly(before)
            or not _readonly(after) or before.db is after.db or type(attempt) is not dict
            or not all(_hex(s) for s in (match.state_sha256,match.attempt_sha256,
                                       match.resource_policy_sha256,match.capture_sha256))
            or digest(attempt) != match.attempt_sha256 or type(source_check) is not TransactionalInput
            or not callable(read_blind) or not callable(checked_capture)
            or type(ledger) is not Ledger or type(coordinates) is not tuple or len(coordinates) != 4
            or not all(_hex(x) for x in coordinates)
            or coordinates[1] != digest([DOMAIN,asdict(match)]) or coordinates[2] != match.base.blind_commitment
            or type(match.base.wall_s) is not int or not 1 <= match.base.wall_s <= 90
            or type(match.base.expires) is not int
            or ordinary_task_hash(t,public_replay) != match.base.ordinary_task_hash):
        raise PermissionError("matched_acquisition_scope_required")
    attempt = json.loads(canonical(attempt))
    replay = json.loads(canonical(public_replay))
    p = match.base
    def current():
        if (source_check() is not True or ledger.current(*coordinates) != coordinates
                or time() >= p.expires or checked_capture(match,event_id,experience_id) is not True
                or before.identity()["id"] != p.owner or after.identity()["id"] != p.owner
                or before.genome()["genome_id"] != p.origin_genome
                or before.genome_pointer_epoch(p.owner,p.origin_genome) != p.origin_pointer_epoch
                or _pre_attempt_state(before,t,attempt,p.task_scope) != match.state_sha256):
            raise PermissionError("matched_acquisition_native_scope_drift")

    # Do not give an unprotected optimizer a callback or blind access.
    from eva.laboratory.guarded_input import bound_source
    check = bound_source(current,source_check.transaction)
    with check.transaction():
        check()
        used = _verify_use(after,t,p,event_id,experience_id)
        origin = after.get("experience_learning",experience_id,{})
        if origin.get("evaluation_attempt") != attempt or experience_id != attempt["owner"]:
            raise PermissionError("matched_acquisition_actual_attempt_changed")
        if not ledger.begin_measurement(*coordinates):
            raise PermissionError("matched_acquisition_already_spent")
    ordinary, baseline, skills = await _native_control(before,t,attempt,match,check)
    check()
    base = {"scope":DOMAIN,"metric":"same_choice_native_acquisition_then_blind_reference",
            "adoption_allowed":False,"task_choice_compared":False,"cpu_rss_matched":False}
    if ordinary in {"inconclusive","existing_skill_sufficient"}:
        return {**base,"status":ordinary}
    payload = read_blind()
    if type(payload) is not tuple or len(payload) != 3:
        raise PermissionError("matched_acquisition_blind_scope")
    inputs, reference, salt = payload
    if (type(inputs) is not list or not 2 <= len(inputs) <= 4
            or any(not typecheck(x,t.input_type) for x in inputs)
            or type(reference) is not dict
            or (reference.get("input_type"),reference.get("output_type")) != (t.input_type,t.output_type)):
        raise PermissionError("matched_acquisition_blind_shape")
    seen = {input_signature(x) for x,_ in t.training+t.holdout} | {input_signature(x) for x in replay}
    fresh = {input_signature(x) for x in inputs}
    if (len(fresh) != len(inputs) or seen.intersection(fresh)
            or blind_commitment(inputs,reference,nonce=salt) != p.blind_commitment):
        raise PermissionError("matched_acquisition_blind_scope_changed")
    validate(reference,{})
    check()
    with TemporaryDirectory(prefix="eva-matched-independent-blind-") as path:
        root = Path(path)
        with closing(Store(root/"private.sqlite")) as scratch:
            proof = await measure_group(Laboratory(scratch,root/"lab"),(inputs,reference),
                                        baseline,used,skills,source_check=check)
    with check.transaction():
        check()
        if _verify_use(after,t,p,event_id,experience_id) != used:
            raise PermissionError("matched_acquisition_typed_outcome_changed")
    return {**base, "status": _classify_blind(ordinary, proof, len(inputs))}


def _classify_blind(ordinary, proof, count):
    """Preserve measured losses and ties without broadening the positive gate."""
    if type(count) is not int or not 2 <= count <= 4:
        return "inconclusive"
    new, old = proof["selected_plan"], proof["baseline"]
    if new["status"] != "reproduced":
        return "inconclusive"
    actual = new["exact_matches"]
    if type(actual) is not int or not 0 <= actual <= count:
        return "inconclusive"
    if ordinary == "reproduced_no_eligible_acquisition" and old["status"] == "no_candidate":
        return "validated_acquisition_advantage" if actual == count else "inconclusive"
    if ordinary != "adopted" or old["status"] != "reproduced":
        return "inconclusive"
    control = old["exact_matches"]
    if type(control) is not int or not 0 <= control <= count:
        return "inconclusive"
    if actual < control:
        return "matched_blind_accuracy_loss"
    if actual == control:
        return "matched_blind_tie"
    return "matched_blind_accuracy_gain" if actual == count else "matched_blind_partial_accuracy_gain"
