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
    return result
