"""Capability certification: provisional skill -> certified capability.

Adoption (independent symbol evaluation) only registers a
*provisional* skill.  It is not counted as a capability, cannot be
used as a part for composite/cumulative claims, and does not raise
the generation.  Certification is the separate judgement the owner
asked for on 2026-12-27, with six gates (the sixth added the
same day after an audit showed certified skills that never used
their named parts):

1. claim_fixed        -- what it does, input/output types and the
                         executable form are fixed on the skill row.
2. non_equivalent     -- the content is not equivalent to something
                         already there: not a single built-in
                         operation, not constant/identity, and no
                         existing skill already reproduced it in the
                         pre-learning check.
3. beyond_prior       -- it was not already within the model alone
                         before learning (model baseline claim).
4. unseen_stable      -- it passed the independent unseen-input
                         evaluation (holdout) at adoption.
5. practical_transfer -- it passed the real-data practical
                         verification (transfer beyond the symbol
                         test).
6. part_contribution  -- it actually calls every certified part
                         named at proposal acceptance, and the
                         reproducibility measurement shows stable
                         reacquisition with those parts and
                         unstable or rare reacquisition without
                         them, over several paired trials (owner,
                         2026-12-27: a capability is reproducibility,
                         not one successful acquisition; principled
                         impossibility without the part would mean
                         the capability could never be born).  The
                         only exception is the first capability
                         (no certified part existed to name).  A
                         skill that did not use its named parts, is
                         reproducible without them, or is not
                         reproducible even with them, stops at
                         provisional: that is not a content
                         rejection.  Unmeasured or borderline
                         reproducibility (including old one-trial
                         records) is undetermined and can be
                         re-judged when the measurement arrives.

Each gate is pass / fail / undetermined.  ``undetermined`` means
only that evidence is insufficient; it is never a pass and never a
rejection of the content.  A gate that fails on evidence (single
built-in operation, already within the model, practical miss)
rejects the capability claim: the skill row stays for execution
and regression, but it is not a capability.  All five passing
certifies it, and only then does the generation rise (once;
skills adopted before this gate existed were already counted at
adoption, so their certification does not count them twice).

Content judgement is by behaviour and recorded evidence, never by
string matching of names.  The independent evaluation criteria are
unchanged; certification adds conditions, it relaxes none.
"""
from __future__ import annotations

import hashlib
import json

from ..kernel import digest, now

CERTIFICATION_VERSION = 4

STATUS_PROVISIONAL = "provisional"
STATUS_CERTIFIED = "certified"
STATUS_REJECTED = "rejected"
STATUS_UNDETERMINED = "undetermined"

GATES = ("claim_fixed", "non_equivalent", "beyond_prior",
         "unseen_stable", "practical_transfer", "part_contribution")


def certification_record(skill):
    record = (skill or {}).get("certification")
    return record if isinstance(record, dict) else None


def certification_status(skill):
    """Missing record reads as provisional (never certified).

    Skills adopted before certification existed have no record:
    they are un-audited, so they do not count as parts or
    capabilities until the sweep re-audits them.
    """
    record = certification_record(skill)
    status = (record or {}).get("status")
    if status in (STATUS_CERTIFIED, STATUS_REJECTED,
                  STATUS_UNDETERMINED, STATUS_PROVISIONAL):
        return status
    return STATUS_PROVISIONAL


def is_certified(skill):
    return certification_status(skill) == STATUS_CERTIFIED


def _gate(status, reason):
    return {"status": status, "reason": reason}


def _ast_operations(node, found):
    if isinstance(node, dict):
        op = node.get("op") or node.get("kind") or node.get("type")
        if isinstance(op, str) and op:
            found.append(op)
        for value in node.values():
            _ast_operations(value, found)
    elif isinstance(node, list):
        for value in node:
            _ast_operations(value, found)
    return found


def assess(skill, evidence=None):
    """Judge the five gates from the skill row plus evidence.

    ``evidence`` carries records gathered by the sweep:
    capability_claim / model_baseline / skill_precheck /
    holdout_score / experiment_passed.  Missing evidence is
    undetermined, never pass and never fail.
    """
    skill = skill or {}
    evidence = evidence or {}
    gates = {}

    # 1. Claim fixed.
    if (skill.get("description") and skill.get("input_type")
            and skill.get("output_type")
            and isinstance(skill.get("executable_representation"),
                           dict)):
        gates["claim_fixed"] = _gate("pass", "claim_on_skill_row")
    else:
        gates["claim_fixed"] = _gate(
            "undetermined", "claim_fields_missing")

    # 2. Not equivalent to what already exists.
    precheck = evidence.get("skill_precheck") or {}
    practical = skill.get("practical_verification") or {}
    stages = practical.get("stages") or []
    if precheck.get("covered_by"):
        gates["non_equivalent"] = _gate(
            "fail", "existing_skill_reproduced_it")
    elif len(stages) == 1:
        gates["non_equivalent"] = _gate(
            "fail", "single_builtin_operation_equivalent")
    elif len(stages) >= 2:
        gates["non_equivalent"] = _gate(
            "pass", "composition_not_single_operation")
    else:
        executable = skill.get("executable_representation") or {}
        operations = _ast_operations(executable.get("ast"), [])
        meaningful = [op for op in operations
                      if op not in ("input", "var", "literal",
                                    "const", "constant")]
        if not operations:
            gates["non_equivalent"] = _gate(
                "undetermined", "executable_form_unreadable")
        elif len(meaningful) <= 1:
            gates["non_equivalent"] = _gate(
                "fail", "single_operation_or_identity_equivalent")
        else:
            gates["non_equivalent"] = _gate(
                "pass", "composed_operations")

    # 3. Not already within the model alone before learning.
    claim = (evidence.get("capability_claim") or {}).get("claim")
    baseline = evidence.get("model_baseline") or {}
    if claim == "new_capability":
        gates["beyond_prior"] = _gate("pass", "new_capability_claim")
    elif claim == "already_within_model":
        gates["beyond_prior"] = _gate(
            "fail", "already_within_model_alone")
    elif baseline.get("classification") == "beyond_model":
        gates["beyond_prior"] = _gate(
            "pass", "baseline_beyond_model")
    elif baseline.get("classification") == "already_capable":
        gates["beyond_prior"] = _gate(
            "fail", "baseline_already_capable")
    else:
        gates["beyond_prior"] = _gate(
            "undetermined", "pre_learning_baseline_missing")

    # 4. Stable on unseen inputs (independent evaluation).
    holdout = evidence.get("holdout_score")
    if evidence.get("experiment_passed"):
        gates["unseen_stable"] = _gate(
            "pass", "independent_evaluation_passed")
    elif isinstance(holdout, (int, float)) and holdout >= 0.8:
        gates["unseen_stable"] = _gate("pass", "holdout_passed")
    elif isinstance(holdout, (int, float)):
        gates["unseen_stable"] = _gate("fail", "holdout_below_gate")
    else:
        gates["unseen_stable"] = _gate(
            "undetermined", "unseen_evidence_missing")

    # 5. Practical transfer on real data.
    practical_status = practical.get("status")
    if practical_status == "verified":
        gates["practical_transfer"] = _gate(
            "pass", "practical_verified")
    elif practical_status == "missed":
        gates["practical_transfer"] = _gate(
            "fail", "practical_missed")
    else:
        gates["practical_transfer"] = _gate(
            "undetermined", "practical_not_verified_yet")

    # 6. Named certified parts actually used, and necessary.
    part_claim = evidence.get("part_claim") or {}
    named = [value for value in part_claim.get("part_skill_ids") or []
             if isinstance(value, str) and value]
    missing = [value for value in
               part_claim.get("missing_part_skill_ids") or []
               if isinstance(value, str) and value]
    contribution = evidence.get("contribution") or {}
    if not named:
        if evidence.get("first_capability"):
            gates["part_contribution"] = _gate(
                "pass", "first_capability_exception")
        else:
            # Single acquisition after certified parts exist (or
            # with no part record at all) is not certifiable and
            # does not raise the generation.  Provisional stop,
            # not a content rejection.
            gates["part_contribution"] = _gate(
                "blocked", "no_named_certified_parts")
    elif missing:
        gates["part_contribution"] = _gate(
            "blocked", "named_parts_not_all_called")
    elif not contribution or contribution.get("status") in (
            None, "unmeasured"):
        gates["part_contribution"] = _gate(
            "undetermined", "contribution_unmeasured")
    else:
        reproducibility = contribution.get("reproducibility") or {}
        verdict = reproducibility.get("verdict")
        if verdict == "pass":
            gates["part_contribution"] = _gate(
                "pass", "reproducibility_gained_with_named_parts")
        elif verdict == "blocked":
            gates["part_contribution"] = _gate(
                "blocked",
                reproducibility.get("reason")
                or "reproducibility_not_gained_with_named_parts")
        else:
            # Missing, borderline, or an old one-trial record:
            # evidence is insufficient under the reproducibility
            # ruler, never a pass and never a rejection.
            gates["part_contribution"] = _gate(
                "undetermined",
                reproducibility.get("reason")
                or "reproducibility_unmeasured")

    statuses = [gates[name]["status"] for name in GATES]
    if "fail" in statuses:
        status = STATUS_REJECTED
    elif all(value == "pass" for value in statuses):
        status = STATUS_CERTIFIED
    elif "blocked" in statuses:
        # Evidence shows the part condition is not met: stop at
        # provisional.  Distinct from undetermined (evidence
        # missing) and from rejected (content itself fails).
        status = STATUS_PROVISIONAL
    else:
        status = STATUS_UNDETERMINED
    return {"status": status, "gates": gates,
            "version": CERTIFICATION_VERSION, "at": now()}


def _contribution_evidence(store, skill):
    """Reproducibility verdict from the growth-attribution record.

    The attribution measurement re-runs acquisition several times
    with the certified parts removed (collectively and one at a
    time) under paired task variations.  Certification needs the
    collective statement: stable reacquisition with the named
    parts, unstable or rare reacquisition without them.  Records
    from before the reproducibility ruler carry no such verdict
    and read as undetermined.
    """
    try:
        rows = store.rows("operational", 64,
                          kind="daily-growth-attribution",
                          new_skill=skill.get("id"))
    except Exception:
        rows = []
    for _key, row in rows or []:
        if not isinstance(row, dict):
            continue
        collective = (row.get("collective_contributions") or {}).get(
            "all_certified_parts") or {}
        necessary = collective.get("necessary_for_acquisition")
        if necessary is None:
            necessary = row.get("necessary_for_acquisition")
        return {
            "status": row.get("status"),
            "reason": row.get("reason"),
            "reproducibility": collective.get("reproducibility"),
            "necessary_for_acquisition": necessary,
            "certified_dependencies":
                row.get("certified_dependencies"),
            "certified_contributions":
                row.get("certified_contributions"),
        }
    return None


def _evidence_for(store, skill):
    evidence = dict(skill.get("certification_evidence") or {})
    # Experiment records named on the skill row.
    for experiment_id in skill.get("evaluation_results") or []:
        experiment = store.get("experiments", experiment_id, {}) or {}
        if experiment.get("passed"):
            evidence["experiment_passed"] = True
            if isinstance(experiment.get("score"), (int, float)):
                evidence.setdefault("holdout_score",
                                    experiment["score"])
            break
    if not (evidence.get("capability_claim")
            and evidence.get("skill_precheck")
            and evidence.get("part_claim")):
        # Fall back to the adopted learning result for this task
        # (records made before evidence was stored on the skill
        # row).  Prefer the row whose part claim matches this
        # skill's actual dependencies.
        try:
            rows = store.rows("learning_results", 400)
        except Exception:
            rows = []
        dependencies = set(skill.get("dependencies") or [])
        adopted = [row for _key, row in rows or []
                   if isinstance(row, dict)
                   and row.get("task") == skill.get("task")
                   and row.get("status") == "adopted"]
        adopted.sort(key=lambda row: 0 if dependencies and
                     dependencies <= set(
                         (row.get("part_claim") or {}).get(
                             "called_part_skill_ids") or [])
                     else 1)
        for row in adopted:
            for field in ("capability_claim", "model_baseline",
                          "skill_precheck", "holdout_score",
                          "part_claim", "part_binding"):
                if field not in evidence and row.get(field) is not None:
                    evidence[field] = row[field]
            break
    if "contribution" not in evidence:
        contribution = _contribution_evidence(store, skill)
        if contribution is not None:
            evidence["contribution"] = contribution
    return evidence

def certification_counts(store):
    counts = {STATUS_CERTIFIED: 0, STATUS_PROVISIONAL: 0,
              STATUS_REJECTED: 0, STATUS_UNDETERMINED: 0}
    genome = store.genome()
    for skill_id in genome.get("inherited_skill_ids") or []:
        skill = store.get("skills", skill_id)
        if isinstance(skill, dict):
            counts[certification_status(skill)] += 1
    return counts


def _certify_transition(store, skill_id, record):
    """Raise the generation once for a newly certified skill.

    Skills adopted before certification existed were already
    counted at adoption (no certification record, or
    generation_counted already true): certifying them records the
    fact without counting them a second time.  A provisional skill
    adopted under this gate carries generation_counted=False and
    its certification is the one generation rise.
    """
    with store.transaction():
        skill = store.get("skills", skill_id) or {}
        previous_record = certification_record(skill) or {}
        counted = previous_record.get("generation_counted")
        if counted is None:
            # No record at adoption: counted under the old rule.
            counted = True
        genome = store.genome()
        generation = genome["generation"]
        certified_generation = generation
        if not counted:
            certified_generation = generation + 1
            child = {**genome, "generation": certified_generation,
                     "created_at": now(),
                     "parent_genome_ids": [genome["genome_id"]]}
            child.pop("genome_id", None)
            target = digest(child)
            store.put("genomes", target,
                      {"genome_id": target, **child})
            if not store.move_genome(genome["genome_id"], target):
                raise RuntimeError("DNAの親世代が更新されています")
            store.put("generation_history", target, {
                "previous": genome["genome_id"],
                "generation": certified_generation,
                "status": "adopted", "transition": "certified",
                "created_at": child["created_at"],
                "skills": [skill_id],
                **({"_local_experience": True}
                   if child.get("_local_experience") else {})})
        record = {**record, "generation_counted": True,
                  "generation_certified": certified_generation,
                  "certified_at": record.get("at") or now()}
        store.put("skills", skill_id,
                  {**skill, "certification": record})
        store.put("operational", f"certification:{skill_id}", {
            **record, "kind": "certification",
            "skill_id": skill_id, "skill_task": skill.get("task")})
        return record


def _reconcile_generation(store, *, previous_generation, demoted):
    """Generation is 1 + certified count, after a re-audit.

    The old counting (adoption counted, then certification counted
    again for some) left the generation higher than the number of
    certified capabilities.  When a version-change re-audit
    demotes skills, the generation is recomputed from the
    certified count and the move is recorded in generation
    history; nothing is deleted.
    """
    certified = certification_counts(store)[STATUS_CERTIFIED]
    target_generation = 1 + certified
    genome = store.genome()
    if genome["generation"] == target_generation:
        return target_generation
    with store.transaction():
        genome = store.genome()
        child = {**genome, "generation": target_generation,
                 "created_at": now(),
                 "parent_genome_ids": [genome["genome_id"]]}
        child.pop("genome_id", None)
        target = digest(child)
        store.put("genomes", target, {"genome_id": target, **child})
        if not store.move_genome(genome["genome_id"], target):
            raise RuntimeError("DNAの親世代が更新されています")
        store.put("generation_history", target, {
            "previous": genome["genome_id"],
            "generation": target_generation,
            "previous_generation": previous_generation,
            "certified_count": certified,
            "demoted_skill_ids": list(demoted),
            "status": "adopted",
            "transition": "certification_reaudit",
            "created_at": child["created_at"],
            "skills": list(demoted),
            **({"_local_experience": True}
               if child.get("_local_experience") else {})})
    return target_generation


def _evidence_digest(skill, evidence):
    """Digest of everything assess() judges from.

    Certified and rejected are terminal only while the evidence
    is unchanged: when the practical result, a gate record, the
    claim fields or the first-capability assignment changes, the
    digest changes and the skill is re-judged under the same
    certification version instead of staying fixed forever.
    Volatile stamps (judgement times) are excluded so an
    unchanged re-verification does not look like new evidence.
    """
    practical = (skill or {}).get("practical_verification") or {}
    payload = {
        "description": (skill or {}).get("description"),
        "input_type": (skill or {}).get("input_type"),
        "output_type": (skill or {}).get("output_type"),
        "executable_representation":
            (skill or {}).get("executable_representation"),
        "practical_verification": {
            field: practical.get(field) for field in (
                "status", "stages", "kind", "judge_version",
                "score", "passed", "cases", "reason",
                "program_digest")},
        "evidence": evidence or {},
    }
    text = json.dumps(payload, sort_keys=True, default=str,
                      ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _certification_error(store, skill_id, exc, phase):
    """Record one skill's failure without touching its judgement.

    The skill's certification record is left as it was, so the
    next sweep retries it; the error is visible in the returned
    record and in an operational row.  Recording the error must
    not itself stop the sweep.
    """
    record = {"status": "error", "skill_id": skill_id,
              "phase": phase, "error_type": type(exc).__name__,
              "error": str(exc)[:300],
              "version": CERTIFICATION_VERSION, "at": now()}
    try:
        store.put("operational", f"certification-error:{skill_id}",
                  {**record, "kind": "certification_error"})
    except Exception:
        pass
    return record



def _judge_one(store, skill_id, skill, evidence,
               first_capability_id):
    """Judge one skill; (verdict, demoted, reaudit).

    Verdict is None when a certified/rejected judgement stands
    on unchanged evidence at the current version.
    """
    record = certification_record(skill)
    evidence = dict(evidence)
    evidence["first_capability"] = (
        skill_id == first_capability_id)
    evidence_digest = _evidence_digest(skill, evidence)
    if record and record.get("version") == CERTIFICATION_VERSION \
            and record.get("status") in (STATUS_CERTIFIED,
                                          STATUS_REJECTED) \
            and record.get("evidence_digest") == evidence_digest:
        # Terminal only while the evidence is unchanged; a
        # changed practical result or gate record re-judges
        # under the same version.
        return None, False, False
    reaudit = bool(record and record.get("version")
                   != CERTIFICATION_VERSION)
    verdict = {**assess(skill, evidence),
               "evidence_digest": evidence_digest}
    if record:
        verdict = {**verdict,
                   "history": [*(record.get("history") or []),
                               {key: record.get(key) for key in
                                ("status", "version", "gates",
                                 "at", "generation_counted",
                                 "generation_certified",
                                 "evidence_digest")
                                if record.get(key) is not None}]}
        with store.transaction():
            store.put(
                "operational",
                f"certification-history:{skill_id}:"
                f"{record.get('version')}:{record.get('at')}",
                {**record, "kind": "certification_history",
                 "skill_id": skill_id,
                 "skill_task": skill.get("task")})
    demoted = bool(record
                   and record.get("status") == STATUS_CERTIFIED
                   and verdict["status"] != STATUS_CERTIFIED)
    if verdict["status"] == STATUS_CERTIFIED:
        if record and record.get("status") == STATUS_CERTIFIED:
            # Re-audit confirms it; generation is reconciled
            # once at the end, not counted again here.
            verdict = {**verdict, "generation_counted": True,
                       "generation_certified":
                           record.get("generation_certified"),
                       "certified_at":
                           record.get("certified_at")
                           or verdict.get("at")}
            with store.transaction():
                current = store.get("skills", skill_id) or skill
                store.put("skills", skill_id,
                          {**current, "certification": verdict})
                store.put("operational",
                          f"certification:{skill_id}", {
                              **verdict, "kind": "certification",
                              "skill_id": skill_id,
                              "skill_task": skill.get("task")})
        else:
            verdict = _certify_transition(store, skill_id, verdict)
    else:
        previous = record or {}
        verdict = {**verdict,
                   "generation_counted":
                       False if previous.get("status")
                       == STATUS_CERTIFIED else
                       previous.get("generation_counted", True)}
        with store.transaction():
            current = store.get("skills", skill_id) or skill
            store.put("skills", skill_id,
                      {**current, "certification": verdict})
            store.put("operational",
                      f"certification:{skill_id}", {
                          **verdict, "kind": "certification",
                          "skill_id": skill_id,
                          "skill_task": skill.get("task")})
    return verdict, demoted, reaudit


def certify_sweep(store, *, limit=None):
    """Re-audit skills; certify passers, demote non-passers.

    Returns {skill_id: record} for skills judged this time.
    Certified and rejected skills are re-judged when the
    certification version changes or when their evidence changes
    (practical result, gate records, claim fields, first-
    capability assignment), preserving the previous record in
    the new record's history and in an operational history row;
    on unchanged evidence they stand.  Undetermined and
    provisional stay open: when missing evidence arrives
    (practical verification, contribution measurement), the next
    sweep judges again.

    The first-capability exception goes to the earliest inherited
    skill that passes every other gate; only that one may certify
    without named parts.

    One skill raising does not stop the sweep: its error is
    recorded (operational certification-error row, status
    ``error`` in the returned record), its judgement is left
    untouched so the next sweep retries it, and the remaining
    skills are still judged.  If the earliest skills error before
    the first capability is found, no exception is assigned this
    sweep rather than handing it to a later skill by accident.
    """
    genome = store.genome()
    skill_ids = list(genome.get("inherited_skill_ids") or [])
    previous_generation = genome["generation"]
    # First pass: who passes the other five gates, in adoption
    # order, so the exception is assigned deterministically.
    first_capability_id = None
    exception_blocked = False
    evidence_by_id = {}
    errors = {}
    for skill_id in skill_ids:
        try:
            skill = store.get("skills", skill_id)
            if not isinstance(skill, dict):
                continue
            evidence = _evidence_for(store, skill)
            evidence_by_id[skill_id] = evidence
            if first_capability_id is None and not exception_blocked:
                probe = assess(skill, {**evidence,
                                       "first_capability": True})
                if probe["status"] == STATUS_CERTIFIED:
                    first_capability_id = skill_id
        except Exception as exc:
            errors[skill_id] = _certification_error(
                store, skill_id, exc, "evidence")
            if first_capability_id is None:
                exception_blocked = True
    judged = {}
    demoted = []
    reaudit = False
    # A reconcile that failed on an earlier sweep is retried even
    # when nothing demotes this time, so the generation cannot
    # stay inconsistent behind a swallowed error.
    try:
        pending = store.get(
            "operational", "certification-reconcile-pending", {})
    except Exception:
        pending = {}
    reconcile_pending = isinstance(pending, dict) and \
        pending.get("status") == "pending"
    for skill_id in skill_ids:
        if skill_id in errors:
            judged[skill_id] = errors[skill_id]
        else:
            try:
                skill = store.get("skills", skill_id)
                if not isinstance(skill, dict):
                    continue
                if exception_blocked:
                    # The first-capability assignment is unknown
                    # this sweep; do not let that alone demote or
                    # re-judge a terminal record.  It is retried
                    # next sweep, when the error may be gone.
                    record = certification_record(skill)
                    if record and record.get("version") == \
                            CERTIFICATION_VERSION and \
                            record.get("status") in (
                                STATUS_CERTIFIED, STATUS_REJECTED):
                        continue
                evidence = evidence_by_id.get(skill_id)
                if evidence is None:
                    evidence = _evidence_for(store, skill)
                verdict, was_demoted, was_reaudit = _judge_one(
                    store, skill_id, skill, evidence,
                    first_capability_id)
            except Exception as exc:
                judged[skill_id] = _certification_error(
                    store, skill_id, exc, "judge")
            else:
                if verdict is None:
                    continue
                judged[skill_id] = verdict
                if was_demoted:
                    demoted.append(skill_id)
                reaudit = reaudit or was_reaudit
        if limit is not None and len(judged) >= limit:
            break
    if reaudit or demoted or reconcile_pending:
        # Generation is 1 + certified count after a re-audit, so a
        # skill recertified after demotion (its generation was
        # already counted once under an older ruler) still lands
        # on the right number instead of sharing the previous
        # generation.  Version 4 is the re-measurement ruler: the
        # gates are unchanged, but undetermined skills can now be
        # judged after replaying their recorded acquisition.
        try:
            _reconcile_generation(
                store, previous_generation=previous_generation,
                demoted=demoted)
        except Exception as exc:
            _certification_error(store, "reconcile", exc,
                                 "reconcile")
            try:
                store.put(
                    "operational",
                    "certification-reconcile-pending",
                    {"kind": "certification_reconcile_pending",
                     "status": "pending",
                     "error_type": type(exc).__name__,
                     "error": str(exc)[:300], "at": now()})
            except Exception:
                pass
        else:
            if reconcile_pending:
                try:
                    store.put(
                        "operational",
                        "certification-reconcile-pending",
                        {"kind": "certification_reconcile_pending",
                         "status": "cleared", "at": now()})
                except Exception:
                    pass
    return judged
