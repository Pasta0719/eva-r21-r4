"""Archive typed self-design hypotheses without changing evaluator or runtime."""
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
    elif before!=finding:
        return None
    return key


def recent(store, limit=5):
    """Latest growth hypotheses, so they return to EVA's next input."""
    out=[]
    try:
        for _,row in store.rows("operational",400,kind=KIND):
            if isinstance(row,dict):
                out.append({k:row.get(k) for k in
                            ("target","counterfactual","prediction",
                             "hypothesis","next_action")})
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
    declaration as a hypothesis only: evidence stays ``declared``,
    nothing is applied or evaluated, and the finding returns in the
    next input (``recent``) so EVA can revisit it.  A bare target
    with no hypothesis or next action is not a hypothesis.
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
    elif before != finding:
        return None
    return key
