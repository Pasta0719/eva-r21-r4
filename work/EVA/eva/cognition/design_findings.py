"""Archive typed self-design hypotheses and route them to verification.

A recorded hypothesis used to end in the archive: nothing tried
it, applied it, or judged it, so EVA could neither learn whether
its growth idea worked nor use it if it did.  Every finding now
registers as a learning-method candidate (the existing trial
route): method selection gives candidates trial slots under
independent evaluation, adoption keeps its existing evidence
thresholds (trials across shapes, measured quality, recorded
no-degradation), and only an adopted method is applied, by being
eligible for selection.  ``verify_pending`` reads the trial
outcome back onto the finding, and ``recent`` returns it, so the
result reaches EVA's next input instead of ending in a record
nobody reads.  Registration is not adoption and no threshold is
relaxed here.
"""
from dataclasses import dataclass
from types import MappingProxyType

from ..kernel import digest
from . import self_structure
from .development_records import _ref
from .parent_result import _uuid

FORMAT = "eva-design-finding/1"
KIND = "development_design_finding"
PREFIX = KIND + ":"


@dataclass(frozen=True)
class Option:
    operation: str
    measure: str
    downside: str


# Hypotheses about an explicitly observed mechanism. These are analysis
# dimensions, not action verbs, executable arguments or settings keys.
OPTIONS = MappingProxyType({
    "research": (
        Option("compare_search_order","relevant_source_coverage","missed_relevant_source"),
        Option("compare_hypothesis_order","reproduced_discrimination","missed_alternative"),
        Option("compare_failure_recall","repeated_failure_rate","distracting_prior_evidence"),
    ),
})


def schema():
    return {
        "type":"object",
        "properties":{"target":{"type":"string","maxLength":200},
                      "contrast":{"type":"string","maxLength":2000},
                      "prediction":{"enum":["improves","worsens","no_change","uncertain"]},
                      "hypothesis":{"type":"string","maxLength":4000},
                      "next_action":{"type":"string","maxLength":2000}},
        "required":["target","contrast","prediction"],
        "additionalProperties":False,
    }


_VERIFICATION_FIELDS = ("verification", "scope", "apply_allowed")


def _same_finding(before, finding):
    """Same archived hypothesis, ignoring verification bookkeeping."""
    if not isinstance(before, dict):
        return False
    strip = lambda row: {k: v for k, v in row.items()
                         if k not in _VERIFICATION_FIELDS}
    return strip(before) == strip(finding)


def _method_declaration(finding):
    parts = [finding.get("hypothesis"), finding.get("next_action"),
             finding.get("counterfactual"), finding.get("target")]
    body = "。".join(str(part).strip() for part in parts
                     if str(part or "").strip())
    # Never a bare built-in method name: the hypothesis itself is
    # the candidate being trialled.
    return "成長仮説の検証: " + body if body else ""


def register_verification(store, key):
    """Register one finding as a method candidate to be trialled.

    Returns the method id, or None when registration is not
    possible; the finding then stays explicitly unverified rather
    than silently applied.  Idempotent per finding.
    """
    finding = store.get("operational", key)
    if not isinstance(finding, dict) or finding.get("kind") != KIND:
        return None
    verification = finding.get("verification") or {}
    if verification.get("method_id"):
        return verification["method_id"]
    declaration = _method_declaration(finding)
    if not declaration:
        return None
    try:
        from ..learning.method_evidence import register_proposed_method
        method_id = register_proposed_method(
            store, declaration, features="design_finding")
    except Exception:
        return None
    if not method_id:
        return None
    try:
        with store.local_experience():
            store.put("operational", key, {
                **finding,
                "scope": "verification_trial_registered_not_applied",
                "apply_allowed": False,
                "verification": {
                    "route": "learning_method_trial",
                    "method_id": method_id,
                    "status": "candidate_trialling",
                    "prediction": finding.get("prediction"),
                    "observable": finding.get("observable"),
                    "adoption_rule":
                        "existing_method_evidence_thresholds",
                }})
    except Exception:
        return None
    return method_id


def verify_pending(store, limit=1000):
    """Register and refresh every finding's verification outcome.

    Backfills findings archived before this route existed, then
    reads each method candidate's recorded trial evidence back:
    adopted (applied through method selection), retired without
    adoption, or still trialling with its evidence so far.  The
    prediction is judged against that outcome, never assumed.
    Returns one summary dict per finding.
    """
    summaries = []
    try:
        rows = store.rows("operational", limit, kind=KIND)
    except Exception:
        return summaries
    for key, finding in rows or []:
        if not isinstance(finding, dict):
            continue
        method_id = register_verification(store, key)
        if not method_id:
            summaries.append({"finding": key,
                              "status": "unregistered"})
            continue
        status = None
        try:
            from ..learning.method_evidence import (
                refresh_method_status)
            status = refresh_method_status(store, method_id)
        except Exception:
            status = None
        method_row = store.get(
            "operational", "proposed_learning_method:" + method_id,
            {}) or {}
        method_status = method_row.get("status") or status
        if method_status == "adopted":
            outcome = "adopted_applied"
        elif method_status == "retired":
            outcome = "retired_not_adopted"
        else:
            outcome = "candidate_trialling"
        current = store.get("operational", key, {}) or {}
        verification = {
            **(current.get("verification") or {}),
            "route": "learning_method_trial",
            "method_id": method_id,
            "status": outcome,
            "evidence_trials": method_row.get("evidence_trials"),
            "evidence_shapes": method_row.get("evidence_shapes"),
            "evidence_quality": method_row.get("evidence_quality"),
            "evidence_preserved_successes": method_row.get(
                "evidence_preserved_successes"),
            "evidence_degraded_successes": method_row.get(
                "evidence_degraded_successes"),
        }
        if outcome != "candidate_trialling":
            # Only an "improves" prediction is judged by this
            # route: adoption supports it, retirement without
            # adoption refutes it.  Retirement does not prove a
            # "worsens" prediction (it may be lifetime/insufficient
            # evidence), and no_change/uncertain are not decided
            # by adoption either way.
            prediction = current.get("prediction")
            verification["prediction_supported"] = (
                outcome == "adopted_applied"
                if prediction == "improves" else
                False if prediction == "worsens"
                and outcome == "adopted_applied" else None)
        updated = {
            **current, "verification": verification,
            "scope": ("adopted_method_applied_by_selection"
                      if outcome == "adopted_applied"
                      else "verification_trial_registered_not_applied"),
            "apply_allowed": outcome == "adopted_applied"}
        if updated != current:
            with store.local_experience():
                store.put("operational", key, updated)
        summaries.append({"finding": key, "method_id": method_id,
                          "status": outcome})
    return summaries


def archive(store, row, proposed, *, verified_outcome, structure_sha256, hypothesis_digest):
    """Accept only a native caller's fresh and already checked outcome.

    The caller must verify the exact outcome against its existing evidence
    boundary. No permission or experiment is granted, even for a valid row.
    """
    if (not store.db.in_transaction or type(row) is not dict or type(proposed) is not dict
            or not {"target","contrast","prediction"} <= set(proposed)
            or set(proposed)-{"target","contrast","prediction","hypothesis","next_action"}
            or not all(type(v) is str for v in proposed.values())
            or proposed["prediction"] not in {"improves","worsens","no_change","uncertain"}
            or not _ref(row.get("id"),"cognition-session:")
            or type(verified_outcome) is not dict or not _ref(hypothesis_digest) or not _ref(structure_sha256)
            or not _uuid(verified_outcome.get("evaluation_id"))):
        return None
    # Existing session outcome machinery is the sole authority to supply
    # verified_outcome. A caller's structured model response never supplies it.
    seed=row.get("seed",{})
    journal=row.get("journal",[])
    if (store.get("operational",row["id"])!=row or row.get("stage")!="reason"
            or not journal or journal[-1].get("kind")!="interpretation"
            or seed.get("table")!="outcome_research" or seed.get("content")!=digest(verified_outcome)
            or seed.get("evaluation_id")!=verified_outcome["evaluation_id"]
            or digest(journal[-1].get("hypothesis"))!=hypothesis_digest):
        return None
    focus=proposed["target"]
    option=next((o for o in OPTIONS.get(focus,()) if o.operation==proposed["contrast"]),None)
    fresh=self_structure.read(store,roles=("research","evaluation"),local=True)
    if fresh is None or digest(fresh)!=structure_sha256:
        return None
    # Free-text targets/contrasts are accepted only as a declared
    # growth hypothesis; a bare unknown option is still invalid.
    if option is None and not (str(proposed.get("hypothesis") or "").strip()
                               or str(proposed.get("next_action") or "").strip()):
        return None
    key=PREFIX+digest([FORMAT,fresh["owner"],row["id"],seed["content"]])
    finding={
        "format":FORMAT,"kind":KIND,"_local_experience":True,
        **{field:fresh[field] for field in ("owner","genome_at_observation","generation_at_observation",
                                           "epoch_at_observation","catalogue_sha256")},
        "layer":"self_design","evidence":"proposed","scope":"archived_not_applied_or_evaluated",
        "session":row["id"],"interpretation_sha256":digest(journal[-1]),
        "outcome_provenance_sha256":seed["content"],"hypothesis_sha256":hypothesis_digest,
        "target":focus,"counterfactual":proposed["contrast"],
        "observable":option.measure if option else "declared_by_eva",
        "failure_impact":option.downside if option else "declared_by_eva",
        "hypothesis":str(proposed.get("hypothesis") or "")[:4000],
        "next_action":str(proposed.get("next_action") or "")[:2000],
        "prediction":proposed["prediction"],"apply_allowed":False,
    }
    before=store.get("operational",key)
    if before is None:
        with store.local_experience():
            store.put("operational",key,finding)
    elif not _same_finding(before,finding):
        return None
    register_verification(store,key)
    return key


def recent(store, limit=5):
    """Latest growth hypotheses with verification state.

    Returns to EVA's next input with the trial outcome so far
    (candidate_trialling / adopted_applied / retired_not_adopted
    plus evidence), so a hypothesis is a live experiment EVA can
    reason about, not an archive entry.
    """
    out=[]
    try:
        for _,row in store.rows("operational",400,kind=KIND):
            if isinstance(row,dict):
                entry={k:row.get(k) for k in
                       ("target","counterfactual","prediction",
                        "hypothesis","next_action")}
                verification=row.get("verification") or {}
                entry["verification_status"]=verification.get(
                    "status","unregistered")
                entry["verification_method_id"]=verification.get(
                    "method_id")
                for field in ("evidence_trials","evidence_shapes",
                              "evidence_quality",
                              "prediction_supported"):
                    if verification.get(field) is not None:
                        entry[field]=verification[field]
                out.append(entry)
            if len(out)>=limit:
                break
    except Exception:
        return []
    return out


def archive_declared(store, row, proposed):
    """Archive a growth hypothesis declared in any session.

    The verified-outcome route above only opens in outcome-research
    sessions, which normal operation may never create, so a declared
    hypothesis had no entrance at all.  This route archives the
    declaration as a hypothesis and registers it for verification
    as a learning-method candidate: evidence stays ``declared``
    until trials under independent evaluation earn adoption by
    the existing thresholds, nothing is applied before that, and
    the finding with its verification state returns in the next
    input (``recent``).  A bare target with no hypothesis or next
    action is not a hypothesis.
    """
    if type(row) is not dict or type(proposed) is not dict:
        return None
    if not {"target", "contrast", "prediction"} <= set(proposed):
        return None
    if set(proposed) - {"target", "contrast", "prediction",
                        "hypothesis", "next_action"}:
        return None
    if not all(type(v) is str for v in proposed.values()):
        return None
    if proposed["prediction"] not in (
            "improves", "worsens", "no_change", "uncertain"):
        return None
    if not (proposed.get("hypothesis", "").strip()
            or proposed.get("next_action", "").strip()):
        return None
    if not _ref(row.get("id"), "cognition-session:"):
        return None
    key = PREFIX + digest([FORMAT, "declared", row["id"],
                           proposed["target"], proposed["contrast"],
                           proposed.get("hypothesis", "")])
    finding = {
        "format": FORMAT, "kind": KIND, "_local_experience": True,
        "layer": "self_design", "evidence": "declared",
        "scope": "archived_not_applied_or_evaluated",
        "session": row["id"],
        "target": proposed["target"][:200],
        "counterfactual": proposed["contrast"][:2000],
        "observable": "declared_by_eva",
        "failure_impact": "declared_by_eva",
        "hypothesis": proposed.get("hypothesis", "")[:4000],
        "next_action": proposed.get("next_action", "")[:2000],
        "prediction": proposed["prediction"], "apply_allowed": False,
    }
    before = store.get("operational", key)
    if before is None:
        with store.local_experience():
            store.put("operational", key, finding)
    elif not _same_finding(before, finding):
        return None
    register_verification(store, key)
    return key
