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

Gate validity (version 5): a gate passes only on evidence that is
current and internally consistent, not on a stale label.  The
practical result must be from the current judge version over the
current program (digest) with discriminating cases; the baseline
must name the model it measured and not be mostly format
mismatch; named parts must still be certified at judgement time
(a part demoted by a re-audit demotes the composite built on it
back to provisional, because the cumulative claim no longer
stands); and a reproducibility "pass" is re-derived from its
trial counts and rates instead of trusting the verdict string.
``generation_mark_discrepancies`` enumerates every place the
generation marks disagree (genome vs certified count, duplicate
or missing certified generations, acquired vs certified marks,
history rows naming uncertified skills) instead of letting the
numbers drift silently.
"""
from __future__ import annotations

import hashlib
import json

from ..kernel import digest, now

CERTIFICATION_VERSION = 5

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
    executable = skill.get("executable_representation")
    ast = executable.get("ast") if isinstance(executable, dict) \
        else None
    if (isinstance(skill.get("description"), str)
            and skill["description"].strip()
            and skill.get("input_type") and skill.get("output_type")
            and isinstance(executable, dict)
            and isinstance(ast, dict)
            and isinstance(ast.get("op"), str) and ast["op"]
            and executable.get("input_type") in (
                None, skill.get("input_type"))
            and executable.get("output_type") in (
                None, skill.get("output_type"))):
        gates["claim_fixed"] = _gate("pass", "claim_on_skill_row")
    else:
        gates["claim_fixed"] = _gate(
            "undetermined", "claim_fields_missing_or_inconsistent")

    # 2. Not equivalent to what already exists.
    precheck = evidence.get("skill_precheck") or {}
    practical = skill.get("practical_verification") or {}
    stages = practical.get("stages") or []
    if isinstance(ast, dict) and ast.get("op") in ("const", "input"):
        # A constant / identity program does not become a
        # capability by carrying stage labels in a stale record.
        gates["non_equivalent"] = _gate(
            "fail", "constant_or_identity_equivalent")
    elif precheck.get("covered_by"):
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
    mismatch = baseline.get("format_mismatch_rate")
    if claim == "already_within_model" or \
            baseline.get("classification") == "already_capable":
        gates["beyond_prior"] = _gate(
            "fail", "already_within_model_alone")
    elif baseline.get("classification") == "beyond_model" and \
            baseline.get("model_id") and \
            not (type(mismatch) in (int, float) and mismatch > 0.5) \
            and len(baseline.get("models") or [baseline["model_id"]]) == 1:
        gates["beyond_prior"] = _gate(
            "pass", "baseline_beyond_model")
    elif baseline.get("classification") == "beyond_model":
        # Measured, but by an unnamed/mixed model or through a
        # format wall: which model could not do it is unknown.
        gates["beyond_prior"] = _gate(
            "undetermined", "baseline_model_or_format_unresolved")
    else:
        gates["beyond_prior"] = _gate(
            "undetermined", "pre_learning_baseline_missing")

    # 4. Stable on unseen inputs (independent evaluation).
    holdout = evidence.get("holdout_score")
    holdout_ok = type(holdout) in (int, float) and \
        0.8 <= holdout <= 1.0
    holdout_bad = type(holdout) in (int, float) and \
        0 <= holdout < 0.8
    if evidence.get("experiment_passed") and not holdout_bad:
        gates["unseen_stable"] = _gate(
            "pass", "independent_evaluation_passed")
    elif holdout_ok:
        gates["unseen_stable"] = _gate("pass", "holdout_passed")
    elif holdout_bad and not evidence.get("experiment_passed"):
        gates["unseen_stable"] = _gate("fail", "holdout_below_gate")
    else:
        # Missing, out of range, a boolean, or experiment/holdout
        # contradicting each other: not evidence either way.
        gates["unseen_stable"] = _gate(
            "undetermined", "unseen_evidence_missing_or_inconsistent")

    # 5. Practical transfer on real data.
    practical_status = practical.get("status")
    if evidence.get("practical_current") is False:
        # Judged under an older judge version or over a program
        # that has since changed: neither a pass nor a miss
        # stands until the practical sweep rechecks it.
        gates["practical_transfer"] = _gate(
            "undetermined", "practical_stale_judge_or_program")
    elif practical_status == "verified" and (
            (type(practical.get("cases")) is int
             and type(practical.get("passed")) is int
             and practical["passed"] < practical["cases"])
            or (type(practical.get("distinct_expected")) is int
                and practical["distinct_expected"] < 2)):
        gates["practical_transfer"] = _gate(
            "undetermined", "practical_record_inconsistent")
    elif practical_status == "verified":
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
    called = part_claim.get("called_part_skill_ids")
    if isinstance(called, list):
        missing = sorted(set(missing) | {
            value for value in named if value not in called})
    part_statuses = evidence.get("part_certification") or {}
    uncertified_parts = [value for value in named
                         if part_statuses.get(value) not in (
                             None, STATUS_CERTIFIED)]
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
    elif uncertified_parts:
        # The part was certified when named but a re-audit has
        # since demoted it (or it was never inherited): the
        # composite's cumulative claim does not stand until the
        # part is certified again.  Provisional, not rejected.
        gates["part_contribution"] = _gate(
            "blocked", "named_parts_not_currently_certified")
    elif not contribution or contribution.get("status") in (
            None, "unmeasured"):
        gates["part_contribution"] = _gate(
            "undetermined", "contribution_unmeasured")
    else:
        reproducibility = contribution.get("reproducibility") or {}
        verdict = reproducibility.get("verdict")
        trials = reproducibility.get("trials")
        with_rate = reproducibility.get("with_success_rate")
        without_rate = reproducibility.get("without_success_rate")
        if verdict == "pass" and (
                (type(trials) is int and trials < 3)
                or (type(with_rate) in (int, float)
                    and with_rate < 0.75)
                or (type(without_rate) in (int, float)
                    and without_rate > 0.5)
                or (type(with_rate) in (int, float)
                    and type(without_rate) in (int, float)
                    and with_rate - without_rate < 0.4)):
            # The verdict string contradicts its own numbers
            # under the reproducibility ruler; remeasure.
            gates["part_contribution"] = _gate(
                "undetermined", "reproducibility_record_inconsistent")
        elif verdict == "pass":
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


def _part_certification(store, evidence):
    """Current certification status of every named part."""
    named = [value for value in
             (evidence.get("part_claim") or {}).get(
                 "part_skill_ids") or []
             if isinstance(value, str) and value]
    if not named:
        return {}
    try:
        inherited = set(store.genome().get(
            "inherited_skill_ids") or [])
    except Exception:
        inherited = set()
    statuses = {}
    for part_id in named:
        if part_id not in inherited:
            statuses[part_id] = "not_inherited"
            continue
        part = store.get("skills", part_id)
        statuses[part_id] = certification_status(part) \
            if isinstance(part, dict) else "missing"
    return statuses


def _practical_current(store, skill):
    """Whether the practical record judges the current program
    under the current judge version."""
    practical = skill.get("practical_verification") or {}
    if practical.get("status") not in ("verified", "missed"):
        return None
    try:
        from .practical_verification import (
            JUDGE_VERSION, _program_digest)
        if practical.get("judge_version") != JUDGE_VERSION:
            return False
        genome = store.genome()
        programs = {}
        for skill_id in genome.get("inherited_skill_ids") or []:
            row = store.get("skills", skill_id)
            if isinstance(row, dict) and isinstance(
                    row.get("executable_representation"), dict):
                programs[skill_id] = \
                    row["executable_representation"]
        return practical.get("program_digest") == \
            _program_digest(skill, programs)
    except Exception:
        return False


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
    evidence["practical_current"] = _practical_current(store, skill)
    evidence["part_certification"] = _part_certification(
        store, evidence)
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
                "program_digest", "distinct_expected",
                "sides", "forms")},
        "dependencies": (skill or {}).get("dependencies"),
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
    # A re-audit is re-judging a skill that already carried a
    # judgement under an older ruler.  A provisional skill (never
    # counted, possibly with no version stamp) certifying is the
    # normal one-step rise, not a re-audit that recomputes the
    # generation from the certified count.
    reaudit = bool(record and record.get("version")
                   != CERTIFICATION_VERSION
                   and record.get("status") in (
                       STATUS_CERTIFIED, STATUS_REJECTED,
                       STATUS_UNDETERMINED))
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


def generation_mark_discrepancies(store):
    """Enumerate every disagreement among the generation marks.

    Marks that can drift apart: the genome generation, the
    certified count (generation is 1 + certified after a
    re-audit), each certified skill's ``generation_certified``,
    its older ``generation_acquired`` (adoption-era semantics:
    counted at adoption before certification existed, the
    then-current generation after), ``generation_counted`` on
    non-certified skills, and generation_history rows naming
    skills that are not certified.  Nothing is rewritten here;
    the list is the audit trail a reconcile decision needs.
    """
    genome = store.genome()
    generation = genome.get("generation")
    inherited = list(genome.get("inherited_skill_ids") or [])
    discrepancies = []
    certified = []
    certified_generations = {}
    for skill_id in inherited:
        skill = store.get("skills", skill_id)
        if not isinstance(skill, dict):
            discrepancies.append({
                "kind": "inherited_skill_missing",
                "skill_id": skill_id})
            continue
        record = certification_record(skill) or {}
        status = certification_status(skill)
        if status == STATUS_CERTIFIED:
            certified.append(skill_id)
            mark = record.get("generation_certified")
            if type(mark) is not int:
                discrepancies.append({
                    "kind": "certified_without_generation_mark",
                    "skill_id": skill_id})
            else:
                certified_generations.setdefault(mark, []).append(
                    skill_id)
                if type(generation) is int and mark > generation:
                    discrepancies.append({
                        "kind": "certified_mark_above_genome",
                        "skill_id": skill_id,
                        "generation_certified": mark,
                        "genome_generation": generation})
            acquired = skill.get("generation_acquired")
            if type(acquired) is int and type(mark) is int \
                    and acquired != mark:
                discrepancies.append({
                    "kind": "acquired_mark_differs_from_certified",
                    "skill_id": skill_id,
                    "generation_acquired": acquired,
                    "generation_certified": mark})
        elif record.get("generation_counted") is True:
            discrepancies.append({
                "kind": "non_certified_generation_counted",
                "skill_id": skill_id, "status": status})
    for mark, skill_ids in sorted(certified_generations.items()):
        if len(skill_ids) > 1:
            discrepancies.append({
                "kind": "duplicate_certified_generation",
                "generation_certified": mark,
                "skill_ids": skill_ids})
    expected = 1 + len(certified)
    if type(generation) is int and generation != expected:
        discrepancies.append({
            "kind": "genome_generation_differs_from_certified_count",
            "genome_generation": generation,
            "certified_count": len(certified),
            "expected_generation": expected})
    try:
        history = store.rows("generation_history", 400)
    except Exception:
        history = []
    certified_set = set(certified)
    for _key, row in history or []:
        if not isinstance(row, dict):
            continue
        named = [value for value in row.get("skills") or []
                 if isinstance(value, str)]
        uncertified = [value for value in named
                       if value not in certified_set]
        if uncertified and row.get("transition") in (
                "certified", "certification_reaudit"):
            discrepancies.append({
                "kind": "history_names_uncertified_skill",
                "generation": row.get("generation"),
                "transition": row.get("transition"),
                "skill_ids": uncertified})
    return discrepancies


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
            record = certification_record(skill) or {}
            if first_capability_id is None and \
                    record.get("status") == STATUS_CERTIFIED and \
                    ((record.get("gates") or {}).get(
                        "part_contribution") or {}).get("reason") == \
                    "first_capability_exception":
                # The exception already belongs to this skill; a
                # re-audit must not hand it to an earlier skill
                # whose evidence arrived later.
                first_capability_id = skill_id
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
                else:
                    # Parts judged earlier in this sweep may have
                    # been demoted since the first pass; the
                    # composite is judged against the parts as
                    # they stand now, not as they stood then.
                    evidence = {**evidence,
                                "part_certification":
                                    _part_certification(
                                        store, evidence)}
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
    try:
        discrepancies = generation_mark_discrepancies(store)
        store.put("operational", "generation-mark-discrepancies", {
            "kind": "generation_mark_discrepancies",
            "discrepancies": discrepancies,
            "count": len(discrepancies), "at": now()})
    except Exception:
        pass
    return judged
