"""Bounded, data-only planning for an ordinary observed learning continuation."""
from ..dsl import SIGNATURES, node, validate
from ..kernel import digest
from ..learning import input_signature
from . import parent_result
from .experience_learning import task_key


def catalogue(inherited, base, input_type, output_type):
    """Offer a typed substitution of the outer operation, never arbitrary AST."""
    skill = inherited.get(base, {})
    root = skill.get("ast", {})
    args = root.get("args", [])
    if (skill.get("input_type") != input_type or skill.get("output_type") != output_type
            or root.get("op") not in SIGNATURES or len(args) != 1):
        return {}
    inner, = args
    if SIGNATURES[root["op"]] != ((inner["type"],), output_type):
        return {}
    return {op:{"input_type":input_type,"output_type":output_type,"ast":node(op,output_type,inner)}
            for op, sig in SIGNATURES.items() if sig == ((inner["type"],), output_type) and op != root["op"]}


def build_candidate(training, inherited, base, operation):
    options = catalogue(inherited, base, training.input_type, training.output_type)
    if operation not in options:
        return None, {"status":"not_in_current_typed_catalogue"}
    program = options[operation]
    trace = {"strategy":"replace_outer_operation","source_skill":base,"operation":operation,
             "component_sha256":digest(program["ast"]["args"][0]),"candidate_sha256":digest(program)}
    try:
        validate(program, inherited)
    except (TypeError,ValueError,ArithmeticError,LookupError):
        return None, {**trace,"status":"training_execution_failed"}
    return program, {**trace,"status":"candidate_typed"}


def verified_failure(store, row):
    # This is local proof of a completed measurement, not the model's account.
    for entry in reversed(row["journal"]):
        if entry.get("kind") in {"skill_result","inherited_holdout_result"}:
            return None
        if not parent_result.is_learning_entry(entry) or entry["kind"] != "evaluation_failure":
            continue
        try:
            view = parent_result._one(store,row,entry)
        except parent_result.FAILURES:
            continue
        if (view["proof"]=="independent_holdout" and view["adoption"]=="not_adopted"
                and view["passed"] is False):
            return view
    return None


def fresh(app,row,groups,original):
    """Match a newly authorized revision of the same task; never reuse exposed cases."""
    if original not in groups:
        return {}  # We cannot verify disjointness without the old sources.
    old = groups[original]
    is_same_task = lambda group: all(group["spec"][k]==old["spec"][k] for k in
                                       ("context","criterion","input_type","output_type"))
    examined = {}
    for key,group in groups.items():
        if is_same_task(group):
            entries,sources = app.experience_learning._examples(group)
            examined[key] = (task_key(group,entries),entries,sources)

    history = [app.store.get("experience_learning",e["learning_id"],{})
               for e in row["journal"] if e.get("kind")=="evaluation_failure" and "learning_id" in e]
    used = {original}
    for record in history:
        exact = [k for k,(task,_,sources) in examined.items()
                 if task==record.get("task") and sources==record.get("sources")]
        if len(exact)!=1:
            return {}
        used.update(exact)
    old_inputs = {p: {input_signature(pair[0]) for k in used for pair in examined[k][1][p]}
                  for p in ("training","holdout","replay")}
    return {key:groups[key] for key,(task,entries,_) in examined.items()
            if key not in used and not app.store.get("operational","learned:"+task)
            and not any(input_signature(pair[0]) in (old_inputs["holdout"]|old_inputs["replay"])
                        for pairs in entries.values() for pair in pairs)
            and not any(input_signature(pair[0]) in old_inputs["training"]
                        for p in ("holdout","replay") for pair in entries[p])}


def rejected_programs(store,row):
    owners=set()
    for entry in row["journal"]:
        if entry.get("kind")!="evaluation_failure" or not entry.get("learning_id"):
            continue
        owner=parent_result._owner(store,row["id"],entry["learning_id"])
        if owner and owner.get("evaluation_origin")=="own_attempt":
            owners.add(owner["id"])
    excluded=set()
    for cid,candidate in parent_result._recent(store,"evolution_candidates"):
        ids=candidate.get("experiment_ids") or []
        if candidate.get("status")!="rejected" or len(ids)!=1:
            continue
        seal=store.get("operational","isolated-learning-check:"+ids[0],{})
        attempt=seal.get("parent_attempt") or {}
        if attempt.get("owner") not in owners:
            continue
        owner=parent_result._owner(store,row["id"],attempt["owner"])
        loc=parent_result._binding(store,owner,cid,ids[0])
        try:
            view=parent_result._measurement(store,row["id"],owner,loc)
        except parent_result.FAILURES:
            continue
        if view and not view["passed"]:
            excluded.add(seal["program_hash"])
    return tuple(sorted(excluded))
