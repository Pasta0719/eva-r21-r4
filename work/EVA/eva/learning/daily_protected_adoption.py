"""Atomic adoption of an independently signed Daily receipt."""
from dataclasses import dataclass
import json
import re

from eva.evolution import Evolution
from eva.kernel import canonical, digest, now as timestamp
from eva.learning import Task, calls_all_named_parts, input_signature, named_part_claim, record_method, typecheck
from eva.learning.daily_protected_receipt import verify

from eva.cognition.daily_training_nomination import NOMINATION_DOMAIN


@dataclass(frozen=True)
class Nomination:
    task: str
    description: str
    input_type: str
    output_type: str
    training: list
    program: dict

    @property
    def commitment(self):
        return digest([NOMINATION_DOMAIN, vars(self)])


def apply(evolution, nomination, expected, raw, signature, *, pinned_public_key, clock, live,
          daily_request=None):
    """Atomically consume a measured outcome, moving DNA only on authentic pass.

    The protected signer must check that scope is bound to the very same
    nomination and its approved evaluator-side corpus. 'live' rechecks the local
    exclusive profile lease throughout the write and must not trust receipt data.
    """
    if (type(evolution) is not Evolution or type(nomination) is not Nomination
            or type(expected) is not dict or not callable(clock) or not callable(live)):
        raise PermissionError("daily_protected_adoption_input")
    # Use only immutable snapshots while entering and holding the transaction.
    nomination = Nomination(**json.loads(canonical(vars(nomination))))
    expected = dict(expected)
    if (type(nomination.task) is not str or not nomination.task.startswith("experience:")
            or not 11 < len(nomination.task) <= 120
            or type(nomination.description) is not str or len(nomination.description) > 2048
            or type(nomination.training) is not list or not 4 <= len(nomination.training) <= 60
            or not all(type(row) is list and len(row) == 2 and typecheck(row[0], nomination.input_type)
                       and typecheck(row[1], nomination.output_type) for row in nomination.training)
            or len({input_signature(row[0]) for row in nomination.training}) < 4
            or type(nomination.program) is not dict
            or (nomination.program.get("input_type"), nomination.program.get("output_type"))
                != (nomination.input_type, nomination.output_type)
            or nomination.commitment != expected.get("scope")
            or digest(nomination.program) != expected.get("candidate")):
        raise PermissionError("daily_protected_adoption_nomination_mismatch")
    store = evolution.store
    if store.db.in_transaction:
        raise PermissionError("daily_protected_adoption_needs_outer_transaction")
    with store.transaction(), store.local_experience():
        pending = None
        if daily_request is not None:
            from eva.cognition.daily_training_nomination import KIND
            from eva.cognition.independent_material import HELD_REASON, PENDING_REASON, REQUEST
            from eva.cognition.research_origin import source
            if type(daily_request) is not str or not re.fullmatch("[0-9a-f]{64}", daily_request):
                raise PermissionError("daily_protected_pending_request_invalid")
            pending_key = KIND + ":" + daily_request
            request_key = REQUEST + ":" + daily_request
            pending = store.get("operational", pending_key, {})
            request = store.get("operational", request_key, {})
            session = store.get("operational", request.get("session") or "", {})
            if (pending.get("status") != "pending_evaluation"
                    or pending.get("nomination") != vars(nomination)
                    or any(pending.get(k) != expected.get(k) for k in
                           ("owner", "parent", "epoch", "scope", "candidate", "inventory"))
                    or request.get("identity") != expected.get("owner")
                    or request.get("resume_when") != "protected_assessment"
                    or request.get("status") != "pending_independent_material"
                    or not request.get("sources") or not all(source(store, ref) for ref in request["sources"])
                    or session.get("state") != "waiting"
                    # A wait-limit-held session revives on the verdict,
                    # exactly like a waiting one.
                    or session.get("reason") not in (PENDING_REASON, HELD_REASON)
                    or session.get("independent_request") != daily_request):
                raise PermissionError("daily_protected_pending_request_changed")
        verdict = verify(raw, signature, expected=expected, pinned_public_key=pinned_public_key, now=clock())
        key = "daily-protected-consumed:" + verdict["trial"]
        owner, head, epoch = (verdict[field] for field in ("owner", "parent", "epoch"))
        if (store.get("operational", key) is not None
                or store.genome_pointer_epoch(owner, head) != epoch
                or digest(evolution.inherited()) != verdict["inventory"]
                or live(dict(expected), head, epoch) is not True):
            raise PermissionError("daily_protected_adoption_stale")
        generation = store.genome()["generation"]
        result = {"status": "rejected", "generation": generation, "task": nomination.task,
                  "receipt_sha256": verdict["receipt_sha256"], "_local_experience": True}
        task = Task(nomination.task, nomination.description, nomination.input_type,
                    nomination.output_type, nomination.training, [])
        measured = (pending or {}).get("ordinary_training", {})
        method = None
        if measured:
            stages = measured.get("stages") or []
            strategy = measured.get("strategy")
            # Evidence accrues to the method that was actually selected
            # and executed, including an EVA-proposed method; the stage
            # name alone would credit the wrong method.
            method_id = measured.get("method") or strategy
            attempts = pending.get("attempts")
            if (type(attempts) is not int or not 1 <= attempts <= 1600
                    or not 1 <= len(stages) <= 4
                    or attempts != sum(stage.get("attempts", -1)
                                       for stage in stages)
                    or any(type(stage.get("attempts")) is not int
                           or not 0 <= stage["attempts"]
                           <= stage.get("budget", 40) for stage in stages)
                    or measured.get("training") != digest(task.training)
                    or strategy not in {"reuse", "compose", "novelty"}
                    or not (method_id in {"reuse", "compose", "novelty"}
                            or (isinstance(method_id, str)
                                and method_id.startswith("method:")))
                    or stages[-1].get("strategy") != strategy
                    or not any(verdict["candidate"] in stage.get(
                        "frontier", ()) for stage in stages)):
                raise PermissionError("daily_protected_training_trace_invalid")
            from eva.evolution import dependencies
            # The named certified parts the proposal was accepted
            # as a composite of, and whether the measured recipe
            # actually calls them all.  Adoption itself is decided
            # by the signed verdict alone; this record is what
            # keeps a composite / cumulative-growth claim from
            # riding on a recipe that ignores the named parts.
            # Traces recorded before part binding carry no list
            # and stay unmeasured rather than claiming either way.
            named_parts = measured.get("part_skill_ids")
            if named_parts is not None and not (
                    isinstance(named_parts, list) and len(named_parts) <= 3
                    and all(isinstance(value, str) and value
                            for value in named_parts)):
                raise PermissionError("daily_protected_training_trace_invalid")
            result["used_skills"] = dependencies(nomination.program["ast"])
            if named_parts is not None:
                result["part_claim"] = named_part_claim(
                    named_parts, nomination.program["ast"])
            result["attempts"] = attempts
            result["strategy"] = strategy
            result["method"] = method_id
            # Whether reusing an inherited skill beat not reusing one
            # on the training frontier, carried into the adoption
            # record alongside the used skills of the measured
            # candidate.  Older traces without it stay unmeasured.
            if isinstance(measured.get("reuse_comparison"), dict):
                result["reuse_comparison"] = measured["reuse_comparison"]
            # One record for the whole task, with the used skills of
            # the very candidate the verdict measured.
            method = record_method(store, task, method_id, verdict["decision"] == "passed", attempts,
                {"evaluation_scope": "protected_signed_verdict", "receipt_sha256": result["receipt_sha256"],
                 "outcome_kind": "protected_verdict", "quality_measured": True,
                 # No-degradation evidence for method adoption: the
                 # signed verdict's own regression result, on the
                 # trial record instead of only in the result row.
                 "prior_capabilities_preserved":
                     verdict["prior_capabilities_preserved"],
                 "reuse_comparison": result.get("reuse_comparison"),
                 "used_skills": dependencies(nomination.program["ast"])}, admit_recipe=False)
        # Hard part binding (owner instruction 2026-12-27): a
        # proposal accepted as using named certified parts must
        # not be adopted through a recipe that ignores them, even
        # if the signed verdict passed that recipe.  The verdict
        # is consumed and the rejection reason recorded; no
        # substitute adoption.
        named_parts_bound = (measured.get("part_skill_ids")
                             if measured else None)
        part_binding_failed = bool(named_parts_bound) and not \
            calls_all_named_parts(nomination.program["ast"],
                                  named_parts_bound)
        if part_binding_failed:
            result["reason"] = "named_parts_not_all_called"
            result["part_binding"] = {
                "part_skill_ids": list(named_parts_bound),
                "bound": True,
                "reason": "named_parts_not_all_called"}
        if verdict["decision"] == "passed" and not part_binding_failed:
            ref = verdict["receipt_sha256"]
            cand = {"id": digest(["daily-protected-candidate/1", verdict["trial"], verdict["candidate"]]),
                    "target_capability": task.key, "parent_genome_id": head,
                    "identified_problem": task.description, "proposed_structure": nomination.program,
                    "experiment_ids": [ref], "compatibility": True, "_local_experience": True}
            result.update(status="adopted", generation=evolution._commit_capability(
                store.genome(), task, cand, method, protected=True,
                regression={"protected_regression_ref": ref}))
            history = store.get("generation_history", store.genome()["genome_id"])
            result["skill_id"] = history["skills"][0]
        result.update(holdout_passed=verdict["holdout_passed"],
                      prior_capabilities_preserved=verdict["prior_capabilities_preserved"])
        head = store.genome()["genome_id"]
        final_epoch = epoch + (result["status"] == "adopted")
        if (store.genome_pointer_epoch(owner, head) != final_epoch
                or live(dict(expected), head, final_epoch) is not True
                or not clock() < verdict["expires"]):
            raise PermissionError("daily_protected_adoption_interrupted")
        store.put("operational", key, {**result, "recorded_at": timestamp()})
        if pending is not None:
            from eva.cognition.session import record, save
            status = "protected_assessment_" + result["status"]
            store.put("operational", pending_key, {**pending, "status": status, "result": result})
            store.put("operational", request_key, {**request, "status": status})
            store.put("learning_results", digest(["daily-protected-result", verdict["trial"]]),
                      {**result, "request": daily_request,
                       "evaluation_scope": "protected_signed_verdict", "recorded_at": timestamp()})
            session = record(store, session, "protected_assessment", status=status, proof=result["receipt_sha256"])
            save(store, session, state="ready", stage="reason", reason=None, pending=None)
        return result
