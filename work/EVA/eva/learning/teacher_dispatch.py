"""Separate normal dispatch provenance from the evidence and execution logic."""
from dataclasses import asdict

from . import Task, input_signature, meta
from ..kernel import digest,now

RECIPE_TASK = "policy:recipe_use"
DATASET_KEY = "dataset:" + RECIPE_TASK
CURRENT_RECEIPT = "recipe_teacher_proposal"


def _parse(row):
    try:
        task=Task(**row["task"])
        task.validate()
        if task.key==RECIPE_TASK and task.input_type=="nums" and task.output_type=="bool":
            return task
    except (KeyError, TypeError, ValueError, AttributeError):
        pass
    return None


def _origin(task, receipt):
    if (not isinstance(receipt,dict) or receipt.get("schema")!=meta.TEACHER_SCHEMA
            or type(receipt.get("version")) is not int or receipt["version"]!=meta.TEACHER_VERSION
            or not isinstance(receipt.get("holdout_family"),str)):
        return None
    payload_hash=digest(asdict(task))
    sealed=digest([meta.TEACHER_SCHEMA,meta.TEACHER_VERSION,receipt["holdout_family"],task.training,task.holdout])
    if receipt.get("dataset_hash")!=payload_hash or receipt.get("signature")!=sealed:
        return None
    classes=lambda pairs: sorted(digest([input_signature(x),y]) for x,y in pairs)
    meaning=digest([meta.TEACHER_SCHEMA,meta.TEACHER_VERSION,
                    classes(task.training),classes(task.holdout)])
    return {**{key:receipt[key] for key in ("schema","version","signature","dataset_hash")},
            "teacher_content":meaning}


def explicit_available(store):
    """Only a known explicit row can run via the generic policy entry."""
    row=store.get("operational",DATASET_KEY)
    return isinstance(row,dict) and row.get("task_origin")=="explicit" and _parse(row) is not None


def matches_explicit(store,task):
    if not explicit_available(store):
        return False
    persisted=_parse(store.get("operational",DATASET_KEY,{}))
    return persisted is not None and digest(asdict(persisted))==digest(asdict(task))


def current_draft(store):
    """Read current qualified evidence; separate from operator/legacy storage."""
    if explicit_available(store):
        return None
    draft=meta.proposal(store)
    if draft is None:
        return None
    task,receipt=draft
    if task.key!=RECIPE_TASK or _parse({"task":asdict(task)}) is None:
        return None
    origin=_origin(task,receipt)
    if origin is None:
        return None
    return task,receipt,origin


def review_key(origin):
    # One run of the same teacher target even if history/order/other metadata
    # changes. A genuinely different teacher partition has a different hash.
    return "recipe_teacher_review:" + origin["teacher_content"]


def failure_key(task,origin):
    return "method_review_failure:" + (origin["teacher_content"] if origin else digest(asdict(task)))


def prepare(store):
    draft=current_draft(store)
    if draft is None or store.get("operational",review_key(draft[2])):
        return None
    task,receipt,origin=draft
    with store.local_experience(),store.transaction():
        if explicit_available(store):
            return None
        store.put("operational",CURRENT_RECEIPT,receipt)
    return task,origin


def reserve(store,task,origin):
    """Seal one admission against the current proof at worker entry.

    A process lost with 'reserved' has unknown outcome and must not duplicate
    the exact attempt on restart. A changed qualified dataset remains eligible.
    """
    with store.local_experience(),store.transaction():
        draft=current_draft(store)
        if (draft is None or draft[2]!=origin or
                digest(asdict(draft[0]))!=digest(asdict(task)) or
                store.get("operational",review_key(origin))):
            return False
        store.put("operational",review_key(origin),{"origin":origin,"status":"reserved","at":now()})
    return True


def finish(store,origin,status):
    with store.local_experience(),store.transaction():
        key=review_key(origin)
        current=store.get("operational",key,{})
        if current.get("origin")==origin and current.get("status")=="reserved":
            store.put("operational",key,{**current,"status":status,"finished_at":now()})


def outcome_key(origin):
    return "recipe_teacher_outcome:"+origin["teacher_content"]


def authorized_to_commit(store,task,origin):
    current=store.get("operational",review_key(origin),{})
    if current.get("status")!="reserved" or current.get("origin")!=origin:
        return False
    draft=current_draft(store)
    return draft is not None and draft[2]==origin and digest(asdict(draft[0]))==digest(asdict(task))
