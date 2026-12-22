"""Local provenance for a recipe's prior observations, not its executable authority."""
from ..kernel import digest
from . import input_signature

PREFIX = "recipe-origin:"
SNAPSHOT = "recipe-origin-snapshot:"
SKILL = "skill-origin:"
SKILL_SNAPSHOT = "skill-origin-snapshot:"
VERSION = 2
MAX_EXPOSURE = 4096


def cases(input_type, rows):
    return {digest([input_type,input_signature(x)]) for x,_ in rows}


def _key(input_type, ast):
    return PREFIX+digest([input_type,ast])


def _verify(store, snapshot_id, input_type, recipe_hash):
    snap=store.get("operational",SNAPSHOT+snapshot_id,{})
    if (not isinstance(snap,dict) or digest(snap)!=snapshot_id or snap.get("version")!=VERSION
            or snap.get("input_type")!=input_type or snap.get("recipe_hash")!=recipe_hash):
        return None
    exposed=snap.get("exposed")
    if (not isinstance(exposed,list) or len(exposed)>MAX_EXPOSURE
            or any(not isinstance(x,str) or len(x)!=64 for x in exposed)):
        return None
    return snap


def inspect(store, task, ast):
    """Disjoint means the known inputs differ, not that two real worlds do."""
    head=store.get("operational",_key(task.input_type,ast))
    if head is None:
        return "unverified",None
    if not isinstance(head,dict) or not isinstance(head.get("snapshot"),str):
        return "invalid",None
    snapshot_id=head["snapshot"]
    snap=_verify(store,snapshot_id,task.input_type,digest(ast))
    if not snap:
        return "invalid",None
    if snap.get("capped") or cases(task.input_type,task.holdout).intersection(snap["exposed"]):
        return "overlap",None
    return ("disjoint",snapshot_id) if snap.get("complete") else ("unverified",None)


def verified_split(store, input_type, recipe_hash, snapshot_id, holdout_cases):
    if not isinstance(snapshot_id,str):
        return False
    snap=_verify(store,snapshot_id,input_type,recipe_hash)
    return bool(snap and snap.get("complete") is True and not snap.get("capped")
                and not holdout_cases.intersection(snap["exposed"]))


def _skill_snapshot(store, skill_id, proof_id):
    skill=store.get("skills",skill_id,{})
    snap=store.get("operational",SKILL_SNAPSHOT+proof_id,{})
    if (not isinstance(snap,dict) or not isinstance(skill,dict) or not skill
            or digest(snap)!=proof_id or snap.get("version")!=VERSION
            or snap.get("id")!=skill_id or snap.get("program_hash")!=digest(skill.get("executable_representation"))
            or snap.get("skill_identity_scope")!=skill.get("skill_identity_scope")):
        return None
    exposed=snap.get("exposed")
    if (not isinstance(exposed,list) or len(exposed)>MAX_EXPOSURE
            or any(not isinstance(x,str) or len(x)!=64 for x in exposed)):
        return None
    return snap


def current_skill_origin(store, skill_id):
    current=store.get("operational",SKILL+skill_id,{})
    proof=current.get("snapshot") if isinstance(current,dict) else None
    return (_skill_snapshot(store,skill_id,proof),proof) if isinstance(proof,str) else (None,None)


def skill_disjoint(store, skill_id, snapshot_id, holdout_cases):
    info=_skill_snapshot(store,skill_id,snapshot_id) if isinstance(snapshot_id,str) else None
    return bool(info and info.get("complete") is True and not info.get("capped")
                and not holdout_cases.intersection(info["exposed"]))


def registered_adoption(store, task, ast, candidate, used_recipes):
    """Seal origin only at a committed, locally and exactly evaluated adoption."""
    from ..evolution import dependencies

    evidence=store.get("evolution_candidates",candidate["id"],{})
    experiment,=evidence.get("experiment_ids",()) if evidence else (None,)
    measured=store.get("experiments",experiment,{}) if experiment else {}
    check=store.get("operational","isolated-learning-check:"+experiment,{}) if experiment else {}
    if (evidence.get("status")!="adopted" or evidence.get("target_capability")!=task.key
            or measured.get("passed") is not True or measured.get("all_examples_matched") is not True
            or measured.get("repeatable") is not True or check.get("experiment_hash")!=digest(measured)
            or check.get("program_hash")!=digest(evidence.get("proposed_structure"))):
        return
    executable=evidence["proposed_structure"]
    from .skill_identity import identifier, verified_registration
    scope=evidence.get("skill_identity_scope")
    skill_id=identifier(task.key,executable,scope)
    if skill_id is None or not verified_registration(store.get("skills",skill_id),task.key,skill_id):
        return
    key=_key(task.input_type,ast) if isinstance(ast,dict) else None
    head=store.get("operational",key) if key else None
    own=cases(task.input_type,task.training+task.holdout)
    all_cases=set(own)
    complete=True
    capped=False
    origins=[]
    for recipe in [*([ast] if head is not None else []),*used_recipes]:
        prior=store.get("operational",_key(task.input_type,recipe),{})
        old_id=prior.get("snapshot") if isinstance(prior,dict) else None
        old=_verify(store,old_id,task.input_type,digest(recipe)) if isinstance(old_id,str) else None
        if not old:
            complete=False
            continue
        origins.append(old_id)
        complete &= old.get("complete") is True
        capped |= bool(old.get("capped"))
        all_cases.update(old["exposed"])
    ancestors=[]
    parents=dependencies(executable["ast"])
    if store.get("operational",SKILL+skill_id) is not None:
        parents=[*parents,skill_id]
    for parent in parents:
        lineage,proof=current_skill_origin(store,parent)
        if not lineage:
            complete=False
            continue
        complete &= lineage.get("complete") is True
        capped |= bool(lineage.get("capped"))
        all_cases.update(lineage["exposed"])
        ancestors.append([parent,proof])
    capped |= len(all_cases)>MAX_EXPOSURE
    common={"version":VERSION,"input_type":task.input_type,"output_type":task.output_type,
            "adopted_task":task.key,"experiment":experiment,
            "own_exposure_hash":digest(sorted(own)),"exposed":[] if capped else sorted(all_cases),
            "complete":complete,"capped":capped,"recipe_ancestry":sorted(set(origins)),
            "skill_ancestry":ancestors}
    skill_doc={**common,"id":skill_id,"program_hash":digest(executable),
               **({"skill_identity_scope":scope} if scope else {})}
    skill_snapshot=digest(skill_doc)
    store.put("operational",SKILL_SNAPSHOT+skill_snapshot,skill_doc)
    store.put("operational",SKILL+skill_id,{"snapshot":skill_snapshot})
    if key:
        doc={**common,"recipe_hash":digest(ast),"skill_origin":skill_snapshot}
        snap_id=digest(doc)
        store.put("operational",SNAPSHOT+snap_id,doc)
        store.put("operational",key,{"snapshot":snap_id})
