"""Propose a bounded skill task from an observed capability gap, not from arbitrary code."""
from ..learning import Task

def propose_gap(evolution):
    store=evolution.store
    original="gap:reference-normalizer"
    chained=store.get("operational","learned:"+original,{}).get("status")=="adopted"
    key="gap:normalized-coverage" if chained else original
    if store.get("operational","dataset:"+key):
        return None
    stalled=[]
    for cid,row in store.rows("interests",100):
        if row.get("method_attempts",{}).get("research",0) < 3:
            continue
        evidence=store.rows("knowledge_claims",48,subject_id=cid)
        groups={}
        for _,claim in evidence:
            raw_label=str(claim.get("predicate",""))
            if raw_label.strip():
                groups.setdefault(raw_label.strip().lower(),set()).add(raw_label)
        if any(len(forms)>1 for forms in groups.values()):
            stalled.append(cid)
    if not stalled:
        return None
    # This gap tests applying a representation normalization to unseen references.
    # It is not a claim to understand document contents or infer equivalent claims.
    stems=("Scope","Joint Report","Source Notes","Secondary Review","Field Record","Version Note",
           "Pilot Copy","Reading Log","Draft Evidence","Release Memo","Study Index","Original Text")
    variants=[" \t"+s+"  " for s in stems]
    if chained:
        stored=store.get("operational","gap-source:"+original,{}).get("concept_ids", [])
        if not set(stored)&set(stalled):
            return None
        # New fixtures; the first method previously saw none of these inputs.
        variants=["   "+s+" — excerpt"+"\t " for s in stems]
        pairs=[(x,len(x.strip().lower())) for x in variants]
        task=Task(key,"統一した資料ラベルの文字範囲を計測する","text","num",pairs[:7],pairs[7:])
    else:
        pairs=[(x,x.strip().lower()) for x in variants]
        task=Task(key,"資料ラベルの空白と大文字小文字の違いを統一する","text","text",pairs[:7],pairs[7:])
    evolution.register_task(task)
    store.put("operational","gap-source:"+key,{"concept_ids":stalled[:3],"reason":"repeated_unproductive_research_with_reference_label_variants",
              "target":"normalized_coverage" if chained else "reference_normalization","labels":"synthetic_holdout"})
    return task
