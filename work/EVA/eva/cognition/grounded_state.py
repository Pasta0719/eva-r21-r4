"""Read-only canonical self state; the purpose is not a memory-search result."""
from ..kernel import PRINCIPLE

def current(store, *, local=True):
    # The specified purpose is distinct even when the stored identity is unreadable.
    state=store.self_state()
    result={"root_purpose":{"value":PRINCIPLE,"authority":"protected_spec","not_an_activity_goal":True},
            "identity_status":state["status"]}
    if state["status"]!="ok":
        return {**result,"unavailable_section":state.get("section")}
    ident,dna=state["identity"],state["genome"]
    result["identity_status"]="ok" if ident["principle"]==PRINCIPLE else "principle_mismatch"
    result["generation"]=dna["generation"]
    if local:
        result["identity"]={"eva_id":ident["id"],"dna":dna["genome_id"]}
        ids=dna.get("inherited_skill_ids") or []
        skills=[]
        for key in ids[-4:]:
            row=store.get("skills",key,{})
            if row:
                skills.append({"id":key,"capability":str(row.get("description") or row.get("task") or "")[:80]})
        result["current_capabilities"]={"inherited_count":len(ids),"sample":skills,
                                         "scope":"registered_not_usage_or_outcome"}
        result["growth_state"]=_growth_state(store, ids)
    return result


def _growth_state(store, skill_ids):
    """Certification / method / self-rewrite state, always visible to EVA.

    Without this EVA cannot tell certified from provisional skills, how
    many learning-method candidates exist, or what evidence is missing,
    so it cannot reason about how to grow.  Read-only; any failure
    degrades to an explicit unavailable marker instead of silence.
    """
    growth={}
    try:
        from ..learning.certification import certification_counts, certification_record
        growth["certification"]=certification_counts(store)
        blocked=[]
        for key in skill_ids:
            row=store.get("skills",key,{}) or {}
            record=certification_record(row) or {}
            if record.get("status") in ("provisional","undetermined"):
                gates=record.get("gates") or {}
                missing=[name for name,gate in gates.items()
                         if isinstance(gate,dict) and gate.get("status")!="pass"]
                blocked.append({"id":key,"status":record.get("status"),
                                "capability":str(row.get("description") or row.get("task") or "")[:80],
                                "missing_gates":missing})
        growth["uncertified"]=blocked[-8:]
        growth["uncertified_count"]=len(blocked)
    except Exception as error:
        growth["certification"]={"unavailable":type(error).__name__}
    try:
        from ..learning.method_evidence import proposed_methods
        methods=proposed_methods(store)
        adopted=[(mid,m) for mid,m in methods.items()
                 if m.get("status")=="adopted"]
        # Counts alone do not let EVA reason about its own methods:
        # name each adopted method with the evidence that adopted it.
        growth["learning_methods"]={
            "candidates":len(methods)-len(adopted),
            "adopted":len(adopted),
            "adopted_methods":[
                {"id":mid,
                 "declaration":str(m.get("declaration") or "")[:200],
                 "stages":m.get("stages"),
                 **{field:m[field] for field in (
                     "evidence_trials","evidence_shapes",
                     "evidence_successes","evidence_quality",
                     "evidence_preserved_successes",
                     "evidence_degraded_successes") if field in m}}
                for mid,m in adopted[:8]],
            "note":"adopted methods are eligible for selection; "
                   "candidates need 3 trials, 2 shapes, quality>=0.8, "
                   "no-degradation evidence"}
    except Exception as error:
        growth["learning_methods"]={"unavailable":type(error).__name__}
    try:
        pending=0
        for _,row in store.rows("operational",400):
            if isinstance(row,dict) and str(row.get("id","")).startswith("self_rewrite_proposal:") \
                    and row.get("status") in ("proposed","pending_external_review","held"):
                pending+=1
        growth["self_rewrite_pending"]=pending
    except Exception:
        growth["self_rewrite_pending"]="unavailable"
    try:
        from .design_findings import recent as _recent_findings
        growth["growth_hypotheses"]=_recent_findings(store)
    except Exception:
        growth["growth_hypotheses"]=[]
    try:
        corrections=[]
        for _,row in store.rows("operational",400,kind="owner_correction"):
            if isinstance(row,dict) and row.get("status") in ("active","confirmed"):
                corrections.append(str(row.get("text") or "")[:300])
            if len(corrections)>=5:
                break
        growth["owner_corrections"]=corrections
    except Exception:
        growth["owner_corrections"]=[]
    return growth
