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
        "properties":{"target":{"enum":list(OPTIONS)},
                      "contrast":{"enum":[o.operation for a in OPTIONS.values() for o in a]},
                      "prediction":{"enum":["improves","worsens","no_change","uncertain"]}},
        "required":["target","contrast","prediction"],
        "additionalProperties":False,
    }


def archive(store, row, proposed, *, verified_outcome, structure_sha256, hypothesis_digest):
    """Accept only a native caller's fresh and already checked outcome.

    The caller must verify the exact outcome against its existing evidence
    boundary. No permission or experiment is granted, even for a valid row.
    """
    if (not store.db.in_transaction or type(row) is not dict or type(proposed) is not dict
            or set(proposed)!={"target","contrast","prediction"}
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
    if (option is None or fresh is None or digest(fresh)!=structure_sha256
            or focus not in {item["role"] for item in fresh["roles"]}):
        return None
    key=PREFIX+digest([FORMAT,fresh["owner"],row["id"],seed["content"]])
    finding={
        "format":FORMAT,"kind":KIND,"_local_experience":True,
        **{field:fresh[field] for field in ("owner","genome_at_observation","generation_at_observation",
                                           "epoch_at_observation","catalogue_sha256")},
        "layer":"self_design","evidence":"proposed","scope":"archived_not_applied_or_evaluated",
        "session":row["id"],"interpretation_sha256":digest(journal[-1]),
        "outcome_provenance_sha256":seed["content"],"hypothesis_sha256":hypothesis_digest,
        "target":focus,"counterfactual":option.operation,
        "observable":option.measure,"failure_impact":option.downside,
        "prediction":proposed["prediction"],"apply_allowed":False,
    }
    before=store.get("operational",key)
    if before is None:
        with store.local_experience():
            store.put("operational",key,finding)
    elif before!=finding:
        return None
    return key
