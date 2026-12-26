"""Capability certification: provisional skill -> certified capability.

Adoption (independent symbol evaluation) only registers a
*provisional* skill.  It is not counted as a capability, cannot be
used as a part for composite/cumulative claims, and does not raise
the generation.  Certification is the separate judgement the owner
asked for on 2026-12-27, with five gates:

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

from ..kernel import digest, now

CERTIFICATION_VERSION = 1

STATUS_PROVISIONAL = "provisional"
STATUS_CERTIFIED = "certified"
STATUS_REJECTED = "rejected"
STATUS_UNDETERMINED = "undetermined"

GATES = ("claim_fixed", "non_equivalent", "beyond_prior",
         "unseen_stable", "practical_transfer")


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

    statuses = [gates[name]["status"] for name in GATES]
    if "fail" in statuses:
        status = STATUS_REJECTED
    elif all(value == "pass" for value in statuses):
        status = STATUS_CERTIFIED
    else:
        status = STATUS_UNDETERMINED
    return {"status": status, "gates": gates,
            "version": CERTIFICATION_VERSION, "at": now()}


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
    if evidence.get("capability_claim") and \
            evidence.get("skill_precheck"):
        return evidence
    # Fall back to the adopted learning result for this task
    # (records made before evidence was stored on the skill row).
    try:
        rows = store.rows("learning_results", 400)
    except Exception:
        rows = []
    for _key, row in rows or []:
        if not isinstance(row, dict):
            continue
        if row.get("task") != skill.get("task"):
            continue
        if row.get("status") != "adopted":
            continue
        for field in ("capability_claim", "model_baseline",
                      "skill_precheck", "holdout_score"):
            if field not in evidence and row.get(field) is not None:
                evidence[field] = row[field]
        break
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


def certify_sweep(store, *, limit=None):
    """Re-audit provisional/undetermined skills; certify passers.

    Returns {skill_id: record} for skills judged this time.
    Certified and rejected skills are not re-judged unless the
    certification version changes.  Undetermined stays open: when
    the missing evidence arrives (practical verification, a
    baseline), the next sweep judges again.
    """
    genome = store.genome()
    judged = {}
    for skill_id in list(genome.get("inherited_skill_ids") or []):
        skill = store.get("skills", skill_id)
        if not isinstance(skill, dict):
            continue
        record = certification_record(skill)
        if record and record.get("version") == CERTIFICATION_VERSION \
                and record.get("status") in (STATUS_CERTIFIED,
                                              STATUS_REJECTED):
            continue
        verdict = assess(skill, _evidence_for(store, skill))
        if verdict["status"] == STATUS_CERTIFIED:
            verdict = _certify_transition(store, skill_id, verdict)
        else:
            previous = record or {}
            verdict = {**verdict,
                       "generation_counted":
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
        judged[skill_id] = verdict
        if limit is not None and len(judged) >= limit:
            break
    return judged
