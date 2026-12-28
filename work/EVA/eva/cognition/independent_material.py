"""A signed evaluator inbox for evidence-bound Daily research requests."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import time

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from ..kernel import canonical, digest, now
from ..learning import Task, input_signature
from ..perception import file_access
from ..perception.documents import chunks, evaluation_only
from ..perception.example_manifest import parse_selected_table, parse_table, unique
from .research_origin import source
from .session_prompt import criterion_acceptance

REQUEST = "daily-evaluation-request"
TICKET = "daily-evaluation-ticket"
SPLITS = ("training", "holdout", "replay")
# A request the independent supply cannot accept (triple outside the
# pre-approved references), or that has waited past the limit, is held:
# the session stops waiting, the reason is recorded, and the request itself
# stays pending so material arriving late can still revive it.  Holding is
# not rejection and never relaxes what counts as independent material.
PENDING_REASON = "pending_independent_material"
HELD_REASON = "independent_material_held"
WAIT_LIMIT_SECONDS = 3 * 24 * 3600
# A held request whose reason is not an acceptance/authorization state
# (deterministic generation failure, wait limit, expired material) is
# retried after this interval: supply code and policy change over
# time, and a hold with no re-judgment path is a dead end even though
# the request stays pending.  The retry resets the wait window once,
# so it cannot churn every cycle.
HELD_RETRY_SECONDS = 24 * 3600
SUPPLY_NOTICE_FORMAT = "eva-independent-supply-notice/1"
# Reason codes the independent supply side may report back to the
# learner.  A notice carries only the code (plus request/identity/time):
# never material, inputs, or answers.  The protected station/training
# supply codes are included so a protected request that cannot be
# supplied is held with its reason instead of waiting in silence; the
# request stays pending either way, so late material still revives it.
NOTICE_REASONS = {"criterion_triple_outside_approved_references",
    "supply_authorization_missing_spec", "supply_authorization_missing_research",
    "supply_authorization_missing_general",
    "supply_authorization_missing_paraphrase",
    "supply_authorization_missing_references",
    "no_unique_authorized_method", "request_outside_approved_scope",
    "input_overlap_or_exposure", "bank_separation", "method_input_type",
    "unknown_delivery", "training_binding_changed",
    "review_or_exposure_changed", "input_generation_exhausted",
    "screening_failed", "insufficient_evidence", "review_required",
    "invalid_request", "reserved_or_changed", "destination_conflict",
    "expired_requires_new_review_and_request",
    "training_offer_wrong_task", "training_offer_unbound",
    "training_offer_invalid", "unsupported_reference",
    "evaluator_policy_digest_mismatch", "no_approved_match",
    "matching_reference_unavailable", "generated_domain_unavailable",
    # Deterministic generation failures, reported in the same supply
    # cycle instead of after the wait limit: the declared form has
    # no generation path, the dual oracles disagree, or sampling /
    # schema bounds cannot be met for this shape.  The notice may
    # also carry a bounded detail and the forms that would pass.
    "unsupported_reference_form", "inconsistent_reference_calculation",
    "reference_program_type_mismatch", "material_schema_invalid",
    "unsupported_generated_input", "out_of_reference_scope",
    "auto_review_refused"}


def formal_protected_task(task):
    """(task, acceptance) with a protected task bound by formal triple.

    A paraphrase, an authored spec, or a general/research wording is
    re-derived to its formal semantic kind here, and the request then
    carries the formal (criterion, input_type, output_type) triple --
    the same triple the independent material schema carries -- with the
    original wording preserved in ``criterion_original`` (and the
    operation wording untouched) so the independent side re-derives the
    mapping itself before supplying anything.  The proposal's exact
    wording and declared types therefore no longer have to match the
    material field-for-field, while acceptance itself is unchanged: a
    wording that maps to nothing (taste-only) is returned as-is.
    """
    acceptance = criterion_acceptance(task)
    canonical = acceptance.get("canonical_criterion")
    if acceptance.get("status") != "criterion_triple_authorized" \
            or not canonical:
        return task, acceptance
    from .criterion_general import general_triple, is_general
    from .criterion_research import is_research, research_triple
    from .criterion_spec import is_spec, spec_triple
    triple = None
    if is_general(canonical):
        triple = general_triple(canonical)
    elif is_research(canonical):
        triple = research_triple(canonical)
    elif is_spec(canonical):
        triple = spec_triple(canonical)
    if triple is not None:
        criterion, source_type, target_type = triple
    else:
        # Paraphrase/composition: the canonical wording is the formal
        # criterion and the declared types are already the kind's types.
        criterion = canonical
        source_type = task.get("input_type")
        target_type = task.get("output_type")
    formal = {**task, "criterion": criterion,
              "input_type": source_type, "output_type": target_type,
              "criterion_original": task.get("criterion_original")
              or task.get("criterion"),
              "canonical_reference": canonical,
              "paraphrase_mapped_from": acceptance.get("mapped_from"),
              "paraphrase_mapper": acceptance.get("mapper")}
    return formal, acceptance


# Limits match the prepare_learning guide/schema exactly
# (dataset64 / operation160 / criterion160 / collection1000 /
# method4000), so a brief the guide invites is never refused here for a
# smaller hidden cap.
EXPERIENCE_BRIEF_LIMITS = dict(dataset=64, criterion=160, operation=160,
                               collection=1000, method=4000,
                               single_reason=600, prevention_action=600)


def normalize_experience_brief(brief):
    """(task_or_None, field_errors) for an experience-derived brief.

    ``method`` is kept as a learning-method candidate and extra fields
    are ignored (their names recorded), instead of the whole brief
    silently falling for one extra key.  Omitted dataset/operation/
    collection are filled from the criterion, exactly as the
    prepare_learning executor fills them; collection/method over the
    limit are trimmed to the limit (they are plans, not the task
    identity).  What cannot be repaired is reported per field in
    ``field_errors`` ({field: code}) instead of a silent None.
    """
    from ..dsl import TYPES
    errors = {}
    if not isinstance(brief, dict):
        return None, {"brief": "not_an_object"}
    known = set(EXPERIENCE_BRIEF_LIMITS) | {
        "input_type", "output_type", "part_skill_ids", "candidate_ids"}
    extra = sorted(str(k) for k in brief if k not in known)
    task = {}
    for field, limit in EXPERIENCE_BRIEF_LIMITS.items():
        value = brief.get(field)
        if value is None:
            task[field] = ""
            continue
        if not isinstance(value, str):
            errors[field] = "not_a_string"
            continue
        value = value.strip()
        if field in ("collection", "method"):
            value = value[:limit]
        elif len(value) > limit:
            errors[field] = f"too_long:{len(value)}>{limit}"
            continue
        task[field] = value
    for field in ("input_type", "output_type"):
        value = brief.get(field)
        if value is None or (isinstance(value, str) and not value.strip()):
            task[field] = "texts"
        elif not isinstance(value, str) or value.strip() not in TYPES:
            errors[field] = "unknown_type"
        else:
            task[field] = value.strip()
    if not task.get("criterion") and task.get("operation"):
        task["criterion"] = task["operation"]
    if not task.get("operation") and task.get("criterion"):
        task["operation"] = task["criterion"]
    if not task.get("dataset") and task.get("criterion"):
        task["dataset"] = task["criterion"][:EXPERIENCE_BRIEF_LIMITS["dataset"]]
    if not task.get("collection"):
        task["collection"] = "独立評価側の供給を待つ"
    parts = brief.get("part_skill_ids")
    if parts is None:
        task["part_skill_ids"] = []
    elif (isinstance(parts, list) and len(parts) <= 3
          and all(isinstance(p, str) and len(p) <= 64 for p in parts)):
        task["part_skill_ids"] = parts
    else:
        errors["part_skill_ids"] = "not_a_short_string_list"
    declared = brief.get("candidate_ids")
    if declared is None:
        task["candidate_ids"] = []
    elif (isinstance(declared, list) and len(declared) <= 3
          and all(isinstance(c, str) and len(c) <= 96 for c in declared)):
        task["candidate_ids"] = declared
    else:
        errors["candidate_ids"] = "not_a_short_string_list"
    if not task.get("criterion"):
        errors.setdefault("criterion", "empty")
    if extra:
        task["brief_extra_fields"] = extra[:16]
    if errors:
        return None, errors
    return task, {}


def experience_request(app,diagnosis,origin,brief,missing,errors=None):
    """Re-use a grounded public seed and the same waiting state as prepare_learning.

    Returns the request id or None; when ``errors`` (a dict) is passed,
    the per-field reason for a refusal is recorded into it instead of
    the attempt falling silently.
    """
    from . import session, research_origin, session_search
    store=app.store
    def refuse(field_errors):
        if isinstance(errors, dict):
            errors.update(field_errors)
        return None
    if getattr(getattr(app,"daily",None),"protected_training",None) is None \
            or not store.get("operational","daily-protected-training-profile"):
        return refuse({"protected_training": "unavailable"})
    task, field_errors = normalize_experience_brief(brief)
    if task is None:
        return refuse(field_errors)
    if not isinstance(missing,str) or not missing.strip():
        missing = task["criterion"]
    task={**task,"dataset":session_search.normalized(task["dataset"])}
    if not task["dataset"]:
        return refuse({"dataset": "empty_after_normalization"})
    # Optional candidate link, presented ids only (same rule as
    # prepare_learning); invalid ids are stripped, never blocking.
    if task.get("candidate_ids"):
        from . import signal_adapter
        valid,_rejected = signal_adapter.validate_candidate_ids(
            store, task["candidate_ids"])
        if valid:
            task = {**task, "candidate_ids": valid}
        else:
            task = {k: v for k, v in task.items() if k != "candidate_ids"}
    else:
        task = {k: v for k, v in task.items() if k != "candidate_ids"}
    # Same proposal gate as prepare_learning: this path used to
    # save the task and create the supply request without any
    # composite/single judgement, so a small-operation or
    # part-free task bypassed the steering entirely.
    from .learning_flow import (noncumulative_return_feedback,
                                old_known_reason_check,
                                old_known_return_feedback,
                                same_form_return_feedback,
                                single_attempt_count,
                                single_reason_check, single_skill_covered)
    from .session_prompt import criterion_acceptance
    acceptance = criterion_acceptance(task)
    covered = single_skill_covered(store, task, acceptance)
    if covered:
        attempt = single_attempt_count(
            store, {"id": "", "journal": []}, task) + 1
        # Same owned form cannot be explained through: evaluation
        # would only report "already able".  A different form,
        # single with a reason or composite, passes as before.
        _reason_ok = (old_known_reason_check(
                          task, covered, store,
                          {"id": "", "journal": []})
                      if covered.get("old_known_combination")
                      else single_reason_check(
                          task, attempt, store,
                          {"id": "", "journal": []}))
        if covered.get("same_form") or not _reason_ok:
            feedback = same_form_return_feedback(
                store, {"id": "", "journal": []}, task, covered) \
                if covered.get("same_form") else \
                old_known_return_feedback(
                    store, {"id": "", "journal": []}, task, covered) \
                if covered.get("old_known_combination") else \
                noncumulative_return_feedback(
                    store, {"id": "", "journal": []}, task, covered) \
                if covered.get("noncumulative") else None
            return refuse({"single_reason":
                           (feedback or {}).get(
                               "summary",
                               "既存スキルを部品に使わない課題は、"
                               "提示された複合候補のスキル名を挙げて"
                               "その複合では解けない理由が要る")})
    if task.get("method"):
        # A written-in learning method is kept as a candidate compared
        # on evidence, exactly as on the prepare_learning path; it is
        # not adopted by claim and never a reason to drop the brief.
        try:
            from ..learning.method_evidence import register_proposed_method
            candidate = register_proposed_method(
                store, task["method"],
                f"{task['input_type']}>{task['output_type']}")
            if candidate:
                task["method_candidate"] = candidate
        except Exception:
            pass  # the method text itself stays on the task either way
    with store.transaction(),store.local_experience():
        # References must still exist in the original activity. Model-supplied IDs are never used.
        actual=next((item for table,key,item in app.experience_learning._contexts()
                     if table==diagnosis["origin_table"] and key==diagnosis["origin_id"] and item==origin),None)
        if not actual:return refuse({"origin": "context_changed"})
        ids=[x for x in actual["refs"] if isinstance(x,str) and source(store,x)]
        seed=research_origin.event_seed(store,diagnosis["id"],{"content":{
            "question":actual["aim"],"source_ids":ids}})
        if not seed or not seed["refs"]:
            return refuse({"origin": "insufficient_public_evidence"})
        seed["origin_source_ids"]=sorted({x["document_id"] for x in seed["refs"]})
        ident="cognition-session:"+digest([seed["table"],seed["record"],seed["content"]])
        if store.get("operational",ident):
            return refuse({"session": "already_exists"})
        row=session.new(app,seed)
        row=session.save(store,row,reasoning={"question":actual["aim"]},learning_preparation=task)
        key=request(store,row,task,missing,protected=True)
        if not key:raise ValueError("experience_source_changed")
        row=session.save(store,row,independent_request=key)
        if task.get("candidate_ids"):
            from . import signal_adapter
            signal_adapter.append_candidate_result(
                store, task["candidate_ids"], "proposal_accepted",
                session_id=row["id"], source="declared")
            signal_adapter.append_candidate_result(
                store, task["candidate_ids"],
                "supply_held" if session_reason(store,key)==HELD_REASON
                else "supply_waiting",
                session_id=row["id"], source="declared")
        session.stop(app,row,"waiting",session_reason(store,key))
        return key


def request(store, row, task, missing, *, protected=False, signal_anchor=None):
    # The candidate link is EVA-side bookkeeping (which presented
    # candidate this task learns from); it is not part of the task the
    # independent side supplies material for.
    task = {k: v for k, v in (task or {}).items() if k != "candidate_ids"}
    seed = row["seed"]
    cited = sorted(set(seed.get("origin_source_ids", [])))
    anchor = None
    if signal_anchor and not protected and not cited:
        # Experience-derived request: provenance is a hash of the signal
        # candidate only. The candidate must really exist in the store
        # and match the seed; no label or experience text is published.
        candidate = store.get("operational", signal_anchor.get("candidate_id") or "")
        if (not isinstance(candidate, dict)
                or candidate.get("kind") != "signal_candidate"
                or candidate.get("cluster_key") != signal_anchor.get("cluster_key")
                or seed.get("signal_candidate_id") != signal_anchor.get("candidate_id")):
            return None
        anchor = digest([signal_anchor["candidate_id"],
                         signal_anchor["cluster_key"],
                         signal_anchor.get("evidence_bucket", 0)])
    # Paraphrase canonicalization: a free-wording criterion that maps
    # unambiguously onto a canonical kind is requested under its canonical
    # form, with the original wording preserved for the independent side
    # to re-derive the mapping.  Unmapped wording is requested as-is and
    # held with its reason, exactly as before.
    # Protected training binds by the formal triple instead of the
    # proposal's exact wording: the request carries the formal
    # criterion and the family's types (the same triple the training
    # material schema carries), with the original wording preserved for
    # independent re-derivation.  Serving the task "as nominated"
    # field-for-field discarded every paraphrase/spec/general proposal
    # at the station, the screening, and the training-offer decode,
    # even though the independent side could derive the kind.
    if protected:
        task, _acceptance = formal_protected_task(task)
    _result = {} if protected else criterion_acceptance(task)
    if _result.get("canonical_criterion"):
        task = {**task, "criterion": _result["canonical_criterion"],
                "criterion_original": task["criterion"],
                "paraphrase_mapped_from": _result.get("mapped_from"),
                "paraphrase_mapper": _result.get("mapper")}
        # A general family's evaluated form fixes its input/output
        # types; the proposal's declared types do not gate acceptance,
        # so the request carries the family's types from here on.
        from .criterion_general import general_triple, is_general
        if is_general(task["criterion"]):
            _criterion, _source, _target = general_triple(task["criterion"])
            task = {**task, "input_type": _source, "output_type": _target}
        from .criterion_research import is_research, research_triple
        if is_research(task["criterion"]):
            _criterion, _source, _target = research_triple(task["criterion"])
            task = {**task, "input_type": _source, "output_type": _target}
    if not cited and not anchor:
        return None
    if any(not source(store, item) for item in cited):
        return None
    identifier = digest([row["id"], task, cited, "protected_training/1"] if protected
                        else [row["id"], task, cited, anchor])
    key = REQUEST + ":" + identifier
    existing = store.get("operational", key)
    if existing and existing.get("supply_state") == "held":
        # Acceptance may have widened since the request was held; the
        # request identity stays, the held state is re-judged.
        if criterion_acceptance(task)["status"] == "criterion_triple_authorized":
            store.put("operational", key, {k: v for k, v in existing.items()
                        if k not in {"supply_state", "held_reason", "held_at"}})
    if not existing:
        # A re-proposal for the same session under changed wording is a
        # new request identity; the old pending request must not stay
        # pending forever as an orphan the supply side keeps serving.
        # Only a still-pending request for this session and the same
        # resume path is superseded; registered material is untouched.
        resume = "protected_assessment" if protected else \
            "matched_signed_material_fully_indexed"
        db = getattr(store, "db", None)
        for old_key, old_body in (db.execute(
                "SELECT id,body FROM operational WHERE "
                "json_extract(body,'$.kind')=? "
                "AND json_extract(body,'$.session')=? "
                "AND json_extract(body,'$.status')="
                "'pending_independent_material'", (REQUEST, row["id"])) if db else []):
            old = json.loads(old_body)
            if old.get("id") != identifier \
                    and old.get("resume_when") == resume:
                store.put("operational", old_key, {
                    **old, "status": "superseded_by_new_wording",
                    "superseded_by": identifier, "superseded_at": now()})
        acceptance = criterion_acceptance(task)
        held = {}
        # Protected training supply is not triple-gated: it serves the
        # task as nominated, so holding it would falsely record that
        # supply cannot accept it and break the protected verdict path.
        if not protected and acceptance["status"] != "criterion_triple_authorized":
            # Generated supply can never accept this triple; hold it with the
            # reason recorded instead of entering an unbounded wait.  The
            # request stays pending, so independently supplied material that
            # does match can still arrive late and revive the session.
            held = {"supply_state": "held", "held_reason": acceptance["status"],
                    "held_at": now()}
        store.put("operational", key, {"kind": REQUEST, "id": identifier, "session": row["id"],
            "identity": store.identity()["id"], "task": task, "sources": cited,
            **({"signal_anchor": anchor} if anchor else {}),
            "question": row["reasoning"].get("question") or seed.get("label"), "missing": missing,
            "required": ["training"] if protected else list(SPLITS), "status": "pending_independent_material",
            "resume_when": "protected_assessment" if protected else "matched_signed_material_fully_indexed",
            "at": now(), **held})
    return identifier


def supply_reason_text(reason, acceptance=None) -> str:
    """Plain-language reason supply cannot serve a proposal, for EVA.

    Returned in the session journal (recent_outcomes summary) whenever
    a request is held, so an unknown-evaluability proposal accepted
    into the exploration lane never waits in silence: EVA reads why,
    and that rewriting the task or late material can revive it.  The
    reason code stays alongside; this text adds no material, inputs,
    or answers, and relaxes no acceptance criterion."""
    detail = ""
    if isinstance(acceptance, dict) and acceptance.get("reason"):
        detail = str(acceptance["reason"])
    known = {
        "criterion_triple_outside_approved_references":
            "この課題の形（採点条件と入出力の型の組み合わせ）は、"
            "独立評価側が今のところ材料を作れる範囲の外にあるため、"
            "供給できない。",
        "independent_material_wait_limit_exceeded":
            "独立評価側の材料が期限内に届かなかったため、待ちを"
            "止めた。要求自体は残っており、遅れて届けば再開する。",
        "independent_material_expired":
            "届いた材料の期限が切れたため供給できない。"
            "要求自体は残っており、再供給されれば再開する。",
        "no_approved_match":
            "独立評価側に、この課題に合う承認済みの材料の型が"
            "無いため供給できない。",
        "matching_reference_unavailable":
            "この課題に合う参照材料が今は使えないため供給できない。",
        "generated_domain_unavailable":
            "この領域の材料を独立評価側が生成できないため"
            "供給できない。",
        "input_generation_exhausted":
            "独立評価側がこの課題の入力を作り切れなかったため"
            "供給できない。",
        "screening_failed":
            "独立評価側の審査を通らなかったため供給できない。",
        "insufficient_evidence":
            "材料を作る根拠が不足しているため供給できない。",
        "review_required":
            "独立評価側の審査が必要なため、今は供給できない。",
        "invalid_request":
            "要求の形が独立評価側で受理できないため供給できない。",
        "input_overlap_or_exposure":
            "独立評価側が生成した入力が、既に見た入力や露出済みの"
            "材料と重なったため供給できない。同じ形のまま書き直しても"
            "解消しない。要求は残り、再試行時刻を過ぎると生成の種を"
            "変えて再試行される。それまでは別の課題を選べる。",
        "bank_separation":
            "独立評価側の材料の分離条件を満たせないため供給できない。"
            "要求は残り、再試行時刻を過ぎると再試行される。",
        "method_input_type":
            "この課題の入力の型では独立評価側が材料を作れないため"
            "供給できない。",
    }
    text = known.get(reason)
    if text is None:
        if isinstance(reason, str) and reason.startswith(
                "supply_authorization_missing"):
            text = ("独立評価側にこの種類の課題を供給する許可が"
                    "まだ無いため供給できない。")
        else:
            text = (f"独立評価側が供給できないと返した（理由コード: "
                    f"{reason}）。")
    if detail and detail not in text:
        text = f"{text} {detail}"
    if reason == "input_overlap_or_exposure":
        return text + "評価基準が緩んだわけではない。"
    return (text + "課題の書き方を変えて再提案するか、材料の到着を"
            "待つか、別の課題を選べる。評価基準が緩んだわけではない。")


def session_reason(store, identifier):
    """Waiting reason for a request: held when supply cannot accept it."""
    wants = store.get("operational", REQUEST + ":" + identifier, {})
    return HELD_REASON if wants.get("supply_state") == "held" else PENDING_REASON


def hold_request(store, wants, reason, *, at=None, rejection=None):
    """Move one pending request and its session from waiting to held."""
    from . import session
    if wants.get("status") != PENDING_REASON:
        return False
    if wants.get("supply_state") == "held" \
            and wants.get("held_reason") == reason \
            and (rejection is None
                 or (wants.get("supply_rejection") or {}).get("reason")
                 == rejection.get("reason")):
        return False  # already held for this reason; do not churn held_at
    moment = time.time() if at is None else at
    stamp = datetime.fromtimestamp(moment, timezone.utc).isoformat()
    # The exit is dated, not implied: EVA and the operator can see
    # when this hold is re-judged and supply retries with a varied
    # generation seed (held_retry_count feeds that seed).
    retry_after = datetime.fromtimestamp(
        moment + HELD_RETRY_SECONDS, timezone.utc).isoformat()
    updated = {**wants, "supply_state": "held", "held_reason": reason,
               "held_at": stamp, "retry_after": retry_after,
               "held_retry_count": wants.get("held_retry_count") or 0}
    if rejection is not None:
        updated["supply_rejection"] = rejection
    if updated == wants:
        return False
    with store.transaction():
        if store.get("operational", REQUEST + ":" + wants["id"]) != wants:
            return False
        store.put("operational", REQUEST + ":" + wants["id"], updated)
        current = store.get("operational", wants["session"], {})
        if (current.get("independent_request") == wants["id"]
                and current.get("state") == "waiting"
                and current.get("reason") == PENDING_REASON):
            current = session.record(
                store, current, "independent_material_held",
                status=reason, request=wants["id"],
                summary=supply_reason_text(reason),
                retry_after=retry_after,
                **({"detail": rejection["detail"]}
                   if rejection and rejection.get("detail") else {}),
                **({"accepted_forms": rejection["accepted_forms"]}
                   if rejection and rejection.get("accepted_forms")
                   else {}))
            session.save(store, current, state="waiting", reason=HELD_REASON)
    return True


def _request_started(wants):
    """Epoch seconds the request started waiting, or None.

    Falls back to the held/original stamps; a request with no
    parseable stamp at all returns None and its callers must give it
    an exit instead of skipping it on every scan forever.
    """
    for field in ("at", "original_at", "held_at"):
        value = wants.get(field)
        if isinstance(value, str) and value:
            try:
                return datetime.fromisoformat(
                    value.replace("Z", "+00:00")).timestamp()
            except ValueError:
                continue
    return None


def hold_expired(app, *, at=None):
    """Hold requests that have waited past the limit without supply.

    The request remains pending for the supply side; only the session stops
    waiting.  Late material revives it through refresh() or the training
    inbox, whose state checks accept the held reason as well.
    """
    store = app.store
    moment = time.time() if at is None else at
    # Rotate by id so a block of unparseable or not-yet-expired rows at
    # the head cannot starve every later request out of the scan.
    cursor = getattr(app, "_hold_cursor", "")
    rows = store.db.execute("""SELECT id,body FROM operational
        WHERE id>? AND json_extract(body,'$.kind')=?
        AND json_extract(body,'$.status')='pending_independent_material'
        AND coalesce(json_extract(body,'$.supply_state'),'waiting')!='held'
        ORDER BY id LIMIT 49""", (cursor, REQUEST)).fetchall()
    app._hold_cursor = rows[47][0] if len(rows) > 48 else ""
    rows = rows[:48]
    held = 0
    for _key, body in rows:
        wants = json.loads(body)
        started = _request_started(wants)
        if started is None:
            held += hold_request(
                store, wants, "independent_material_timestamp_invalid",
                at=moment)
        elif started + WAIT_LIMIT_SECONDS <= moment:
            held += hold_request(store, wants, "independent_material_wait_limit_exceeded",
                                 at=moment)
    return held


def migrate_protected_requests(store):
    """Supersede legacy protected requests stated in free wording.

    Requests created before formal-triple binding carry the proposal's
    exact wording/types, which the station, screening, and training
    offer decode match field-for-field -- so a paraphrase/spec/general
    request could never be supplied, however long it waited (held
    included).  The stored task cannot simply be rewritten: the
    request id digests it.  Instead a new request under the formal
    triple supersedes the old one and the waiting session is pointed
    at it; the original wording stays on the new task for independent
    re-derivation.  A request with a nomination already recorded is
    left alone -- its evaluation is already bound to the old identity.
    """
    from . import session
    cursor = getattr(store, "_protected_migrate_cursor", "")
    rows = store.db.execute("""SELECT id,body FROM operational
        WHERE id>? AND json_extract(body,'$.kind')=?
        AND json_extract(body,'$.status')='pending_independent_material'
        AND json_extract(body,'$.resume_when')='protected_assessment'
        ORDER BY id LIMIT 49""", (cursor, REQUEST)).fetchall()
    store._protected_migrate_cursor = rows[47][0] if len(rows) > 48 else ""
    migrated = 0
    for key, body in rows[:48]:
        wants = json.loads(body)
        task = wants.get("task") or {}
        formal, acceptance = formal_protected_task(task)
        if formal == task \
                or acceptance.get("status") != "criterion_triple_authorized":
            continue
        if store.get("operational",
                     "daily-protected-nomination:" + wants["id"]):
            continue
        identifier = digest([wants["session"], formal, wants["sources"],
                             "protected_training/1"])
        if identifier == wants["id"]:
            continue
        with store.transaction():
            if store.get("operational", key) != wants:
                continue
            if not store.get("operational", REQUEST + ":" + identifier):
                store.put("operational", REQUEST + ":" + identifier, {
                    **{k: v for k, v in wants.items()
                       if k not in {"supply_state", "held_reason",
                                    "held_at", "supply_rejection"}},
                    "id": identifier, "task": formal,
                    "status": "pending_independent_material",
                    "at": now(), "supersedes": wants["id"],
                    "original_at": wants.get("at")})
            store.put("operational", key, {
                **wants, "status": "superseded_by_canonical_triple",
                "superseded_by": identifier, "superseded_at": now()})
            current = store.get("operational", wants.get("session") or "", {})
            if current.get("independent_request") == wants["id"] \
                    and current.get("state") == "waiting":
                current = session.record(
                    store, current, "learning_task_acceptance",
                    status=acceptance["status"], acceptance=acceptance,
                    request=identifier, supersedes=wants["id"])
                session.save(store, current, state="waiting",
                             reason=PENDING_REASON,
                             independent_request=identifier,
                             learning_task_acceptance=acceptance)
            migrated += 1
    return migrated


_ACCEPTANCE_HELD_REASONS = frozenset({
    "criterion_triple_outside_approved_references",
    "supply_authorization_missing_spec",
    "supply_authorization_missing_research",
    "supply_authorization_missing_general",
    "supply_authorization_missing_paraphrase",
    "supply_authorization_missing_references"})


def rejudge_held(store, *, at=None):
    """Re-judge held requests against current acceptance, every cycle.

    Acceptance widens over time (new evaluation families); a request
    held as outside the approved references must not stay held until
    the learner happens to re-propose the identical task.  Those
    acceptance/authorization holds clear as soon as the task is
    authorized.  Every other hold (deterministic generation failure,
    wait limit, expired material, invalid timestamp) also has an
    exit: after HELD_RETRY_SECONDS it is cleared back to pending
    with a fresh wait window, so a supply-side fix deployed since
    the hold is actually retried instead of the request sitting
    held until the session lifetime expires.  A task that is still
    not authorized stays held with its reason.
    """
    from . import session
    migrated = migrate_protected_requests(store)
    cursor = getattr(store, "_rejudge_cursor", "")
    rows = store.db.execute("""SELECT id,body FROM operational
        WHERE id>? AND json_extract(body,'$.kind')=?
        AND json_extract(body,'$.status')='pending_independent_material'
        AND json_extract(body,'$.supply_state')='held'
        ORDER BY id LIMIT 49""", (cursor, REQUEST)).fetchall()
    store._rejudge_cursor = rows[47][0] if len(rows) > 48 else ""
    rows = rows[:48]
    cleared = 0
    for key, body in rows:
        wants = json.loads(body)
        task = wants.get("task") or {}
        acceptance = criterion_acceptance(task)
        if acceptance["status"] != "criterion_triple_authorized":
            continue
        retry = wants.get("held_reason") not in _ACCEPTANCE_HELD_REASONS
        if retry:
            moment = time.time() if at is None else at
            held_since = _request_started(
                {"at": wants.get("held_at")}) or _request_started(wants)
            if held_since is not None and \
                    held_since + HELD_RETRY_SECONDS > moment:
                continue
        updated_task = task
        if (acceptance.get("canonical_criterion")
                and wants.get("resume_when") != "protected_assessment"):
            updated_task = {**task,
                "criterion": acceptance["canonical_criterion"],
                "criterion_original": task.get("criterion_original",
                                               task.get("criterion")),
                "paraphrase_mapped_from": acceptance.get("mapped_from"),
                "paraphrase_mapper": acceptance.get("mapper")}
            from .criterion_general import general_triple, is_general
            from .criterion_research import is_research, research_triple
            for is_family, triple_of in ((is_general, general_triple),
                                         (is_research, research_triple)):
                if is_family(updated_task["criterion"]):
                    _c, _src, _dst = triple_of(updated_task["criterion"])
                    updated_task = {**updated_task, "input_type": _src,
                                    "output_type": _dst}
        with store.transaction():
            if store.get("operational", key) != wants:
                continue
            store.put("operational", key, {
                k: v for k, v in {**wants, "task": updated_task,
                                  **({"at": now(),
                                      "held_retry_at": now(),
                                      "held_retry_count":
                                          (wants.get(
                                              "held_retry_count")
                                           or 0) + 1}
                                     if retry else {})}.items()
                # supply_rejection stays: it is what stops the stale
                # notice file from re-holding a retried request.
                # held_retry_count is published with the request so
                # the supply side varies its generation seed; a
                # retry with the identical seed regenerates the
                # identical overlapping inputs and fails identically.
                if k not in {"supply_state", "held_reason", "held_at",
                             "retry_after"}})
            current = store.get("operational", wants.get("session") or "", {})
            if current.get("independent_request") == wants["id"]:
                current = session.record(
                    store, current, "learning_task_acceptance",
                    status=acceptance["status"], acceptance=acceptance)
                if (current.get("state") == "waiting"
                        and current.get("reason") == HELD_REASON):
                    current = session.save(store, current, state="waiting",
                                           reason=PENDING_REASON,
                                           learning_task_acceptance=acceptance)
                else:
                    current = session.save(
                        store, current, learning_task_acceptance=acceptance)
            cleared += 1
    return cleared + migrated


def request_page(store, kind, cursor):
    # A bounded exposure snapshot must cover exactly the published page.
    # Pending requests come first so held/registered history can never push
    # a waiting request out of the page; rotation happens within pending.
    def page(after):
        return store.db.execute("""SELECT id,body FROM operational WHERE id>?
            AND json_extract(body,'$.kind')=?
            AND json_extract(body,'$.status')='pending_independent_material'
            ORDER BY id LIMIT 49""",(after,kind)).fetchall()
    rows=page(cursor)
    if not rows and cursor:
        rows=page("")
    if len(rows)<48:
        seen={row[0] for row in rows}
        rest=store.db.execute("""SELECT id,body FROM operational
            WHERE json_extract(body,'$.kind')=?
            AND coalesce(json_extract(body,'$.status'),'')!=
                'pending_independent_material'
            ORDER BY id LIMIT 96""",
            (kind,)).fetchall()
        rows=rows+[row for row in rest if row[0] not in seen][:48-len(rows)]
    return [json.loads(body) for _,body in rows[:48]], rows[47][0] if len(rows)>48 else ""


def reserved(store, identifier):
    return store.get("operational", TICKET + ":" + identifier, {})


def usable(store, identifier, *, at=None):
    row = reserved(store, identifier)
    authority = store.get("operational", "daily-evaluation-authority", {})
    return (row.get("state") == "ready" and row["expiry"] > (time.time() if at is None else at)
            and authority.get("signer") == row.get("signer")
            and row["identity"] == store.identity()["id"]
            and bool(row.get("research_sources")) != bool(row.get("signal_anchor"))
            and all(source(store, ref) for ref in row.get("research_sources") or []))


def visible_examples(store):
    """Training inputs the learner has actually seen, over all documents.

    Paginated by id with no inventory cap: a large document library must
    not stop registration, and the non-exposure check is never weakened
    by silently skipping documents -- an oversized document that cannot
    be scanned raises instead of being treated as unseen.
    """
    seen = set()
    for ext in (".json", ".csv"):
        cursor = ""
        while True:
            rows = store.db.execute(
                "SELECT id,body FROM observed_documents WHERE id>? "
                "AND json_extract(body,'$.ext')=? ORDER BY id LIMIT 512",
                (cursor, ext)).fetchall()
            if not rows:
                break
            cursor = rows[-1][0]
            for key, body in rows:
                answer = json.loads(body)
                if (answer.get("status") not in {"read", "processing", "complete"}
                        or evaluation_only(store, answer)):
                    continue
                # Scan the actual chunks, not the characters metadata:
                # a missing/stale metadata field on an otherwise
                # complete document must not stop every registration,
                # and the metadata must not be trusted over the bytes
                # either.  Fail closed only when the content itself
                # cannot be scanned completely, naming the document.
                def incomplete(defect):
                    document = str(key)
                    if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", document):
                        document = hashlib.sha256(
                            document.encode()).hexdigest()
                    return ValueError(
                        "evaluation_exposure_inventory_incomplete"
                        f":document={document}:{defect}")
                count = answer.get("chunk_count")
                if type(count) is not int or not 0 <= count <= 100_000:
                    raise incomplete("chunk_count_invalid")
                texts = []
                total = 0
                try:
                    for part in chunks(store, answer):
                        if not isinstance(part, dict) \
                                or not isinstance(part.get("text"), str):
                            raise incomplete("chunks_incomplete")
                        total += len(part["text"])
                        if total > 2_000_000:
                            raise incomplete("characters_too_large")
                        texts.append(part["text"])
                except ValueError:
                    raise
                except (file_access.ReadDenied, UnicodeError, TypeError,
                        KeyError, RecursionError) as exc:
                    raise incomplete("chunks_unreadable") from exc
                if len(texts) != count:
                    raise incomplete("chunks_incomplete")
                try:
                    parsed = parse_selected_table("".join(texts), ext)
                except (ValueError, UnicodeError, TypeError,
                        RecursionError):
                    parsed = None
                if parsed and parsed[1] == "training":
                    seen.update(digest(input_signature(pair[0]))
                                for pair in parsed[2])
    return seen


def register_bundle(store, raw, signer, *, at=None, wire=None):
    """Verify permission and reserve one exact set before any import."""
    if not 0 < len(raw) <= 120_000:
        raise ValueError("evaluation_bundle_size")
    signed = json.loads(raw, object_pairs_hook=unique)
    value = signed["manifest"]
    key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(signer))
    try:
        key.verify(bytes.fromhex(signed["signature"]), canonical(value).encode())
    except InvalidSignature:
        raise ValueError("evaluation_signature_invalid") from None
    if value.get("format") != "eva-independent-daily/1":
        raise ValueError("evaluation_bundle_format")
    identifier = value["request"]
    wants = store.get("operational", REQUEST + ":" + identifier, {})
    if not wants or wants.get("resume_when") == "protected_assessment" or value["identity"] != wants["identity"] or value["identity"] != store.identity()["id"]:
        raise ValueError("evaluation_request_unbound")
    if store.get("operational", "daily-evaluation-authority", {}).get("signer") != signer:
        raise ValueError("evaluation_signer_unconfigured")
    if (sorted(value.get("research_sources") or []) != sorted(wants["sources"])
            or value.get("signal_anchor") != wants.get("signal_anchor")
            or bool(wants["sources"]) == bool(wants.get("signal_anchor"))
            or not all(source(store, ref) for ref in wants["sources"])):
        raise ValueError("evaluation_research_provenance")
    expiry = datetime.fromisoformat(value["expires"])
    if expiry.tzinfo is None or expiry <= datetime.fromtimestamp(time.time() if at is None else at, timezone.utc):
        raise ValueError("evaluation_expired")
    if value.get("non_exposure_attested") is not True:
        raise ValueError("evaluation_exposure_unattested")
    provenance = value["provenance"]
    if (set(provenance) != set(SPLITS) or any(not isinstance(v, str) or not 8 <= len(v.strip()) <= 300
                                            for v in provenance.values())
            or len(set(v.strip().casefold() for v in provenance.values())) != 3):
        raise ValueError("evaluation_split_provenance")
    material = {}
    inputs = set()
    for split in SPLITS:
        body = (canonical(value["material"][split]) + "\n").encode()
        check = parse_table(body.decode())
        if not check or check[1] != split:
            raise ValueError("evaluation_split_invalid")
        spec, _, rows = check
        from .criterion_paraphrase import criteria_equivalent
        from .criterion_spec import spec_from_wording
        from .session_prompt import AUTHORIZED_CRITERION_TRIPLES
        authored = any(
            spec_from_wording(wants["task"].get(field),
                              spec["input_type"], spec["output_type"])[0]
            == spec["criterion"]
            for field in ("criterion", "operation"))
        # General/research kinds are requested under their reference id
        # while material carries the canonical criterion wording; bind
        # by the family's exact triple instead of wording equivalence.
        from .criterion_general import general_triple, is_general
        from .criterion_research import is_research, research_triple
        _ref = wants["task"].get("criterion")
        _triple = (general_triple(_ref) if is_general(_ref) else
                   research_triple(_ref) if is_research(_ref) else None)
        family_bound = _triple is not None and _triple == (
            spec["criterion"], spec["input_type"], spec["output_type"])
        if (spec["dataset"] != wants["task"]["dataset"]
                or (not family_bound and any(
                    spec[k] != wants["task"][k]
                    for k in ("input_type", "output_type")))
                or not (authored or family_bound or criteria_equivalent(
                    spec["criterion"], wants["task"]["criterion"],
                    spec["input_type"], spec["output_type"],
                    AUTHORIZED_CRITERION_TRIPLES))
                or (material and digest(spec) != material["training"]["spec"])):
            raise ValueError("evaluation_task_unbound")
        row_keys = [digest(input_signature(row[0])) for row in rows]
        if len(set(row_keys)) != len(row_keys) or any(item in inputs for item in row_keys):
            raise ValueError("evaluation_split_overlap")
        inputs.update(row_keys)
        material[split] = {"body": body, "sha": hashlib.sha256(body).hexdigest(),
                           "spec": digest(spec), "inputs": row_keys, "rows": rows}
    spec = value["material"]["training"]["schema"]
    Task(identifier, spec["criterion"], spec["input_type"], spec["output_type"],
         material["training"]["rows"], material["holdout"]["rows"]).validate()
    comparison = value.get("comparison")
    if comparison is not None:
        origin = comparison["provenance"]
        if (not isinstance(origin, str) or not 8 <= len(origin.strip()) <= 300
                or origin.strip().casefold() in {s.strip().casefold() for s in provenance.values()}):
            raise ValueError("comparison_source_unbound")
        body = (canonical(comparison["data"]) + "\n").encode()
        parsed = parse_table(body.decode())
        if not parsed or parsed[0] != spec or parsed[1] != "holdout" or len(parsed[2]) < 4:
            raise ValueError("comparison_material_invalid")
        row_keys = [digest(input_signature(row[0])) for row in parsed[2]]
        if len(set(row_keys)) != len(row_keys) or inputs.intersection(row_keys):
            raise ValueError("comparison_material_overlaps")
        material["comparison"] = {"body": body, "sha": hashlib.sha256(body).hexdigest(),
                                  "inputs": row_keys, "provenance": origin, "rows": parsed[2]}
    binding = digest(value)
    receipt_id = TICKET + ":" + identifier
    with store.local_experience(), store.transaction():
        prior = store.get("operational", receipt_id, {})
        if prior and prior.get("state") != "expired" \
                and prior.get("expiry", 0) > time.time():
            if prior["binding"] != binding:
                raise ValueError("evaluation_request_already_reserved")
            return prior, material
        # An expired ticket is replaced by the fresh bundle: the old
        # inputs stay reserved below (single use is not relaxed, and a
        # new bundle reusing any of them is still refused), but the
        # request itself can be supplied again instead of being sealed
        # by a dead reservation.
        if "exposure_check" in value:
            from .daily_wire_exposure import CHECK
            if value["exposure_check"] != CHECK or wire is None or wire.identity != wants["identity"]:
                raise ValueError("evaluation_wire_inventory_unbound")
            if wire.rejects(row[0] for key, group in material.items() if key != "training" for row in group["rows"]):
                raise ValueError("evaluation_wire_previously_observed")
        for fingerprint in material["training"]["inputs"]:
            prior_input = store.get("operational", "daily-evaluation-input:" + fingerprint, {})
            if prior_input.get("split") in {"holdout", "replay", "comparison"}:
                raise ValueError("protected_material_cannot_be_training")
        exposed = visible_examples(store)
        for split in [*("holdout", "replay"), *(["comparison"] if comparison is not None else [])]:
            item = material[split]
            if exposed.intersection(item["inputs"]) or store.rows("observed_documents", 1, sha256=item["sha"]):
                raise ValueError("evaluation_material_previously_observed")
            # IDs prevent reuse across different requests and manifests, even
            # when rows are reordered or wrapped under another dataset name.
            for fingerprint in item["inputs"]:
                if store.get("operational", "daily-evaluation-input:" + fingerprint):
                    raise ValueError("evaluation_material_already_reserved")
        for split in material:
            for fingerprint in material[split]["inputs"]:
                store.put("operational", "daily-evaluation-input:" + fingerprint, {"request": identifier, "split": split})
        receipt = {"kind": TICKET, "id": identifier, "state": "staging", "binding": binding,
                   "signer": signer, "session": wants["session"], "identity": wants["identity"],
                   "research_sources": wants["sources"],
                   **({"signal_anchor": wants["signal_anchor"]} if wants.get("signal_anchor") else {}),
                   "expiry": expiry.timestamp(), "provenance": provenance,
                   "documents": {split: {"id": digest([identifier, split]), "sha": material[split]["sha"]}
                                 for split in SPLITS}, "at": now()}
        if comparison is not None:
            receipt["comparison"] = {"id": digest([identifier, "comparison"]),
                **{k: material["comparison"][k] for k in ("sha", "provenance")}}
        store.put("operational", receipt_id, receipt)
    return receipt, material


async def accept(app, raw, signer, staging):
    store = app.store
    receipt, material = register_bundle(store, raw, signer, wire=getattr(getattr(app, "daily", None), "wire", None))
    if receipt["state"] == "ready":
        return
    identifier = receipt["id"]
    staging.mkdir(exist_ok=True)
    artifacts = {**receipt["documents"], **({"comparison": receipt["comparison"]} if "comparison" in receipt else {})}
    for split, entry in artifacts.items():
        recorded = store.get("observed_documents", entry["id"], {})
        if (recorded.get("status") in {"read", "complete"} and recorded.get("sha256") == entry["sha"]
                and recorded.get("independent_ticket") == identifier):
            continue
        target = staging / (entry["id"] + ".json")
        temp = target.with_suffix(".pending")
        with temp.open("wb") as handle:
            handle.write(material[split]["body"])
            handle.flush()
            os.fsync(handle.fileno())
        temp.replace(target)
        if split == "comparison":
            # This witness never enters the episode/chunk/index store.
            continue
        await app.perception.import_file(target, job_id=entry["id"], expected_sha256=entry["sha"],
                                         independent_ticket=identifier)
    app.activity_sleep.set()


def sweep_orphan_requests(app, *, at=None):
    """Close pending material requests whose session has ended.

    A request stays pending for late supply while its session waits;
    once the session finished/expired/was superseded (or vanished)
    and a week has passed, nobody can receive the material, so the
    request closes with the reason instead of pending forever.
    """
    store = app.store
    moment = time.time() if at is None else at
    closed = 0
    rows = store.db.execute(
        "SELECT id,body FROM operational WHERE json_extract(body,'$.kind')=? "
        "AND json_extract(body,'$.status')='pending_independent_material'",
        (REQUEST,)).fetchall()
    for key, body in rows:
        wants = json.loads(body)
        started = _request_started(wants)
        # No parseable stamp: the session-ended check below is the
        # exit; skipping would leave the request pending forever.
        if started is not None and started + 7 * 24 * 3600 > moment:
            continue
        current = store.get("operational", wants.get("session") or "", {})
        if current.get("state") in ("ready", "paused", "waiting",
                                     "waiting_for_human"):
            continue
        with store.transaction():
            latest = store.get("operational", key, {})
            if latest.get("status") != "pending_independent_material":
                continue
            store.put("operational", key, {
                **latest, "status": "superseded_session_closed",
                "superseded_at": now(),
                "superseded_reason": "session_ended_without_supply"})
        closed += 1
    return closed


def refresh(app):
    from . import session
    hold_expired(app)
    sweep_orphan_requests(app)
    store = app.store
    # A ready ticket that expires before study starts must not leave the
    # session ready forever, failing source checks with no way back.
    # Return it to held (request pending again) so supply can re-issue
    # fresh material; the expired inputs stay reserved on the supply side.
    ready_rows = store.db.execute(
            "SELECT id,body FROM operational WHERE id>? "
            "AND json_extract(body,'$.kind')=? "
            "AND json_extract(body,'$.state')='ready' ORDER BY id LIMIT 41",
            (getattr(app, "_ready_cursor", ""), TICKET)).fetchall()
    app._ready_cursor = ready_rows[39][0] if len(ready_rows) > 40 else ""
    for key, body in ready_rows[:40]:
        row = json.loads(body)
        if row.get("expiry", 0) > time.time():
            continue
        with store.transaction():
            store.put("operational", key,
                      {**row, "state": "expired",
                       "expired_reason": "independent_material_expired"})
            request_key = REQUEST + ":" + row["id"]
            wants = store.get("operational", request_key, {})
            if wants:
                store.put("operational", request_key,
                          {**wants, "status": "pending_independent_material",
                           "supply_state": "held",
                           "held_reason": "independent_material_expired"})
            current = store.get("operational", row.get("session"), {})
            if current.get("independent_request") == row["id"]:
                current = session.record(
                    store, current, "independent_material_held",
                    status="independent_material_expired",
                    summary=supply_reason_text(
                        "independent_material_expired"))
                session.save(store, current, state="waiting",
                             reason=HELD_REASON)
        app.activity_sleep.set()
    rows=store.db.execute("""SELECT id,body FROM operational WHERE id>?
        AND json_extract(body,'$.kind')=? AND json_extract(body,'$.state')='staging'
        ORDER BY id LIMIT 41""",(getattr(app,"_ticket_cursor",""),TICKET)).fetchall()
    app._ticket_cursor=rows[39][0] if len(rows)>40 else ""
    for key, body in rows[:40]:
        row=json.loads(body)
        if row["expiry"] <= time.time():
            store.put("operational", key, {**row, "state": "expired"})
            continue
        records = [store.get("observed_documents", entry["id"], {}) for entry in row["documents"].values()]
        if any(record.get("status") != "complete" for record in records):
            if row.get("staging_reason") != "documents_incomplete":
                store.put("operational", key, {**row, "staging_reason": "documents_incomplete"})
            continue
        if any(record.get("sha256") != entry["sha"] or record.get("independent_ticket") != row["id"]
               for record, entry in zip(records, row["documents"].values())):
            if row.get("staging_reason") != "document_mismatch":
                store.put("operational", key, {**row, "staging_reason": "document_mismatch"})
            continue
        with store.transaction():
            store.put("operational", key, {**row, "state": "ready", "at": now()})
            request_key = REQUEST + ":" + row["id"]
            wants = store.get("operational", request_key)
            store.put("operational", request_key, {**wants, "status": "independent_material_registered",
                                                   "supply_state": "supplied"})
            current = store.get("operational", row["session"], {})
            # Late arrival revives a held session exactly like a waiting
            # one; any waiting session bound to this request resumes,
            # whatever reason it was waiting under.  A paused session is
            # the learner's own choice and is not overridden.
            if current.get("independent_request") == row["id"] and \
                    current.get("state") != "paused" and (
                    current.get("state") == "waiting"
                    or current.get("reason") in (PENDING_REASON, HELD_REASON)):
                current = session.record(store, current, "resumed", status="independent_material_registered")
                session.save(store, current, state="ready", reason=None)
        app.activity_sleep.set()


def accept_supply_notice(store, raw, signer, stem):
    """Record a signed supply-side non-acceptance and hold the request.

    The notice carries only a reason code (plus, for a deterministic
    generation failure, a bounded detail and the forms that would
    pass) -- no material, inputs, or
    answers -- and the request stays pending, so material arriving
    later still revives the session.  Shared by the evaluation inbox
    and the protected training inbox, whose signer is the training
    issuer.  Returns the reason code recorded, or None for a stale
    notice that must not re-hold a now-authorized task.
    """
    envelope = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(envelope, dict) \
            or set(envelope) != {"notice", "signature"}:
        raise ValueError("supply_notice_format")
    notice = envelope["notice"]
    if (not isinstance(notice, dict)
            or notice.get("format") != SUPPLY_NOTICE_FORMAT
            or notice.get("request") != stem
            or notice.get("state") != "held"
            or notice.get("reason") not in NOTICE_REASONS
            or notice.get("identity") != store.identity()["id"]
            or not isinstance(envelope["signature"], str)
            or not re.fullmatch(r"[0-9a-f]{128}", envelope["signature"])
            or set(notice) - {"format", "request", "identity", "state",
                              "reason", "detail", "accepted_forms", "at"}
            or ("detail" in notice and (
                not isinstance(notice["detail"], str)
                or len(notice["detail"]) > 300))
            or ("accepted_forms" in notice and (
                not isinstance(notice["accepted_forms"], list)
                or len(notice["accepted_forms"]) > 16
                or not all(isinstance(form, str) and len(form) <= 80
                           for form in notice["accepted_forms"])))):
        raise ValueError("supply_notice_unbound")
    key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(signer))
    try:
        key.verify(bytes.fromhex(envelope["signature"]),
                   canonical(notice).encode())
    except InvalidSignature:
        raise ValueError("supply_notice_signature_invalid") from None
    wants = store.get("operational", REQUEST + ":" + stem, {})
    if not wants or wants.get("identity") != notice["identity"]:
        raise ValueError("supply_notice_unbound")
    _prior_rejection = wants.get("supply_rejection") or {}
    _notice_newer = bool(
        notice.get("at") and _prior_rejection.get("at")
        and str(notice["at"]) > str(_prior_rejection["at"]))
    if criterion_acceptance(wants.get("task") or {})["status"] \
            == "criterion_triple_authorized" and (
            notice["reason"] == "criterion_triple_outside_approved_references"
            or (_prior_rejection.get("reason")
                == notice["reason"] and not _notice_newer)):
        # A notice for a now-authorized task must not (re-)hold it:
        # acceptance/policy widening postdates the notice, and the
        # supply side withdraws it once it can draft.  Re-holding on
        # every restart sealed supplyable requests forever.  The
        # request stays pending either way, so supply still sees it.
        return None
    hold_request(store, wants, notice["reason"],
                 rejection={"reason": notice["reason"],
                            **({"detail": notice["detail"]}
                               if notice.get("detail") else {}),
                            **({"accepted_forms":
                                notice["accepted_forms"]}
                               if notice.get("accepted_forms") else {}),
                            "at": notice.get("at")})
    return notice["reason"]


class Inbox:
    def __init__(self, directory, signer):
        self.directory = Path(directory).absolute()
        if not re.fullmatch("[a-fA-F0-9]{64}", signer or ""):
            raise ValueError("独立評価の署名公開鍵には32バイトの16進表記を指定してください。")
        self.signer = signer.casefold()
        self.seen = {}

    def _accept_notice(self, app, raw, stem):
        return accept_supply_notice(app.store, raw, self.signer, stem)

    async def poll(self, app, staging):
        policy = file_access.policy(app.store)
        root = policy.local(self.directory, scope="manual")
        file_access.directory(root)
        failures = getattr(self, "failures", None)
        if failures is None:
            failures = self.failures = {}

        def due(path, version):
            if self.seen.get(path) == version:
                return False
            failed = failures.get(path)
            return not failed or failed[0] != version or failed[1] <= time.time()

        def failed(path, version, exc):
            reason = (type(exc).__name__ if isinstance(exc, OSError)
                      else str(exc)[:120])
            app.store.put("operational", "daily-evaluation-ingress", {"at": now(),
                "status": "rejected_or_unavailable", "reason": reason,
                "file": path.name})
            app.store.put("operational",
                "daily-evaluation-ingress:" + path.name.split(".")[0],
                {"at": now(), "status": "rejected_or_unavailable",
                 "reason": reason, "file": path.name, "retry": True})
            # A transient failure must not seal the file for this process:
            # retry after a minute instead of marking it seen.
            failures[path] = (version, time.time() + 60)

        notices = sorted(root.glob("*.supply.json"))
        start = getattr(self, "notice_cursor", 0) % max(1, len(notices))
        self.notice_cursor = start + 32 if start + 32 < len(notices) else 0
        for path in notices[start:start + 32]:
            version = None
            try:
                stamp = path.stat()
                version = (stamp.st_mtime_ns, stamp.st_size)
                if not due(path, version):
                    continue
                raw, witness = file_access.read(path, policy, mode="manual", root=None, limit=32_000)
                await app.perception._recheck_file(witness)
                self._accept_notice(app, raw, path.name.removesuffix(".supply.json"))
            except (ValueError, TypeError, KeyError, AttributeError, OSError, OverflowError) as exc:
                failed(path, version, exc)
                continue
            self.seen[path] = version
            failures.pop(path, None)
        paths = sorted(root.glob("*.evidence.json"))
        start = getattr(self, "cursor", 0) % max(1, len(paths))
        self.cursor = start + 32 if start + 32 < len(paths) else 0
        for path in paths[start:start + 32]:
            version = None
            try:
                stamp = path.stat()
                version = (stamp.st_mtime_ns, stamp.st_size)
                if not due(path, version):
                    continue
                raw, witness = file_access.read(path, policy, mode="manual", root=None, limit=120_000)
                await app.perception._recheck_file(witness)
                await accept(app, raw, self.signer, staging)
            except (ValueError, TypeError, KeyError, AttributeError, OSError, OverflowError) as exc:
                failed(path, version, exc)
                continue
            # A bundle stuck in staging (document incomplete or
            # mismatched) is re-accepted on a retry cycle, which
            # re-imports the affected splits, instead of being marked
            # seen and never revisited.
            try:
                ticket = reserved(app.store, path.name.removesuffix(
                    ".evidence.json"))
            except (AttributeError, TypeError, KeyError, ValueError):
                ticket = {}
            if ticket.get("state") == "staging" and ticket.get(
                    "staging_reason"):
                failures[path] = (version, time.time() + 60)
                app.store.put("operational", "daily-evaluation-ingress",
                              {"at": now(),
                               "status": "rejected_or_unavailable",
                               "reason": ticket["staging_reason"],
                               "file": path.name})
                continue
            self.seen[path] = version
            failures.pop(path, None)
        # A failure record must not outlive the failure: once no file
        # is failing (accepted, fixed, or removed), the global ingress
        # state returns to available instead of showing the old
        # rejection on screen forever.  Per-file records stay for
        # diagnostics.
        present = set(notices) | set(paths)
        for path in list(failures):
            if path not in present:
                failures.pop(path, None)
        if not failures:
            ingress = app.store.get("operational",
                                    "daily-evaluation-ingress", {}) or {}
            if ingress.get("status") == "rejected_or_unavailable":
                app.store.put("operational", "daily-evaluation-ingress",
                              {"at": now(), "status": "available",
                               "reason": None})
