"""Read back a bounded ordinary setback and enumerate non-authorizing plans."""
from ..kernel import digest
from .method_lifecycle import _hex
from .ordinary_setback import COMPLETED, PREFIX
from .proposal_methods import propose

KIND = "private-ordinary-bounded-method-inventory/1"


def _verified(store, seal_key, approved_documents):
    completed = store.get("operational", seal_key, {})
    if (seal_key != COMPLETED + digest(completed) or
            completed.get("kind") != "private_completed_measured_candidate_set" or
            completed.get("status") != "bounded_search_completed_no_exact_candidate" or
            completed.get("_local_experience") is not True or
            not all(completed.get(field) is False for field in ("adoption_allowed","teacher_evidence"))):
        return None
    task, parent = completed["task"], completed["parent"]
    owner = store.identity()["id"]
    epoch = store.genome_pointer_epoch(owner, parent)
    if (store.genome()["genome_id"] != parent or epoch is None or
            not isinstance(task, str) or not task.startswith("experience:") or
            store.get("operational","learned:"+task,{}).get("status") != "rejected"):
        return None
    item = store.get("experience_learning",completed["attempt_owner"],{})
    attempt = item.get("evaluation_attempt")
    if (type(attempt) is not dict or digest(attempt) != completed["attempt_sha256"] or
            attempt.get("owner") != completed["attempt_owner"] or attempt.get("parent") != item.get("origin_id") or
            item.get("id") != attempt["owner"] or item.get("request_id") != attempt["owner"] or
            item.get("origin_table") != "operational" or
            item.get("evaluation_origin") != "own_attempt" or item.get("state") != "rejected" or item.get("task") != task):
        return None
    session = store.get("operational",attempt["parent"],{})
    if session.get("id") != attempt["parent"] or session.get("kind") != "cognition_session":
        return None
    sources = item.get("sources")
    if type(sources) is not dict or set(sources) != {"training","holdout","replay"}:
        return None
    for split, entries in sources.items():
        if type(entries) is not list or not 1 <= len(entries) <= 4:
            return None
        for entry in entries:
            if type(entry) is not dict or set(entry) != {"document_id","sha256"}:
                return None
            ref, sha = entry["document_id"], entry["sha256"]
            observed = store.get("observed_documents",ref,{})
            if (not _hex(ref) or not _hex(sha) or approved_documents.get(ref) != sha or
                    observed.get("status") != "complete" or observed.get("sha256") != sha):
                return None
    refs = completed["candidate_proofs"]
    if type(refs) is not list or not 1 <= len(refs) <= 32 or len(set(refs)) != len(refs):
        return None
    shape = training = None
    for ref in refs:
        proof = store.get("operational",ref,{})
        if (ref != PREFIX + digest(proof) or proof.get("kind") != "ordinary_bounded_learning_setback"
                or proof.get("version") != 1 or proof.get("_local_experience") is not True
                or not all(proof.get(name) is False for name in ("adoption_allowed","teacher_evidence"))
                or proof.get("status") != "reproduced_inexact_candidate"
                or (proof.get("owner"),proof.get("parent"),proof.get("epoch"),proof.get("task")) != (owner,parent,epoch,task)
                or proof.get("attempt_sha256") != digest(attempt) or proof.get("source_sha256") != digest(sources)):
            return None
        keys = proof["type_shape"], proof["visible_training_sha256"]
        if shape is None:
            shape,training = keys
        if keys != (shape,training) or not _hex(training):
            return None
        run = store.get("experiments", proof["experiment"], {})
        witness = store.get("operational","isolated-learning-check:"+proof["experiment"], {})
        if (witness.get("parent_attempt") != attempt or witness.get("archive_task") != task
                or witness.get("program_hash") != proof["program_sha256"]
                or proof["experiment_sha256"] != digest(run) or witness.get("experiment_hash") != digest(run)
                or run.get("all_examples_matched") is not False or run.get("error") is not None
                or not all(run.get(field) is True for field in ("repeatable","independent_replay","local_examples","_local_experience"))):
            return None
    plans = list(propose(*shape.split(">")))
    return {"kind":KIND, "seal_sha256":digest(completed), "owner":owner,"parent":parent,"epoch":epoch,
            "type_shape":shape, "visible_training_sha256":training, "plans":plans,
            "plan_inventory_sha256":digest(plans), "training_authority":False,
            "teacher_evidence":False, "adoption_allowed":False, "ranked":False}


def verified_inventory(store, seal_key, *, approved_documents):
    """No writes; caller supplies the independently frozen founder catalog."""
    if (not isinstance(seal_key,str) or not seal_key.startswith(COMPLETED) or
            type(approved_documents) is not dict or not approved_documents):
        return None
    try:
        with store.transaction():
            return _verified(store,seal_key,approved_documents)
    except (AttributeError, KeyError, TypeError, ValueError, ArithmeticError):
        return None
