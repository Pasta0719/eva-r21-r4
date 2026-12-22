"""Local counterfactual observation only. No decision authority or DNA writes."""
from ..kernel import PRINCIPLE, canonical, digest, now, uid
from .route_contract import deliver, validate
from .route_trials import MAX_SCENARIOS, _case_fingerprint, compare, propose

STATE = "advisory_route_trial"
HEAD = STATE + ":head"
REVIEW = "advisory_route_review:"
USED = "advisory_route_holdout:"
TRAINED = "advisory_route_training:"
MAX_LEDGER_CASES = 4096
VERSION = 3
TRANSPORT_ONLY_LEGACY = 2


def _passed(verdict, routes):
    if not isinstance(verdict, dict):
        return False
    n = verdict.get("cases")
    after = verdict.get("candidate_exact")
    before = verdict.get("baseline_exact")
    return (verdict.get("passed") is True and verdict.get("repeatable") is True
            and verdict.get("reason") == "validated_improvement"
            and verdict.get("candidate_id") == digest(canonical(routes))
            and type(n) is int and 3 <= n <= MAX_SCENARIOS
            and type(before) is int and type(after) is int and 0 <= before < after == n)


def _revision(store):
    return digest([store.get("operational", STATE), store.get("operational", HEAD)])


def _replace(store, record):
    store.put("operational", STATE, record)
    store.put("operational", HEAD, {"id": record["id"], "record_hash": digest(record)})


async def review(store, baseline, training, holdout, scratch):
    """Compare in isolation; successful reviews can enter shadow mode only.

    The separate head detects accidental replays of stale records, not a
    malicious rewrite of the entire local database. No raw cases are synced.
    """
    if not (2 <= len(training) <= MAX_SCENARIOS and 3 <= len(holdout) <= MAX_SCENARIOS):
        raise ValueError("invalid_route_trial_size")
    if store.identity()["principle"] != PRINCIPLE:
        raise ValueError("invalid_protected_purpose")
    parent = store.genome()["genome_id"]
    identity = store.identity()["id"]
    epoch = store.genome_pointer_epoch(identity, parent)
    if epoch is None:
        return {"status": "review_epoch_unavailable"}
    revision = _revision(store)
    train_ids = {_case_fingerprint(case) for case in training}
    hold_ids = {_case_fingerprint(case) for case in holdout}
    if train_ids & hold_ids:
        raise ValueError("route_trial_training_overlap")
    if len(train_ids) != len(training) or len(hold_ids) != len(holdout):
        raise ValueError("duplicate_route_trial_projection")
    trial_id = uid()
    # Reserve the split before the first await. Even a cancelled, rejected or
    # stale trial must never release seen holdouts for adaptive re-evaluation.
    # The cap is fail-closed; pressure must not silently age out old evidence.
    with store.transaction():
        if any(store.get("operational", USED+key) is not None for key in train_ids | hold_ids):
            return {"status": "holdout_already_used"}
        if any(store.get("operational", TRAINED+key) is not None for key in hold_ids):
            return {"status": "previously_trained_holdout"}
        added = {key for key in train_ids if store.get("operational", TRAINED+key) is None}
        total = store.db.execute("SELECT COUNT(*) FROM operational WHERE id GLOB ? OR id GLOB ?",
                                 (USED+"*",TRAINED+"*")).fetchone()[0]
        if total + len(hold_ids) + len(added) > MAX_LEDGER_CASES:
            return {"status": "trial_ledger_full"}
        for key in added:
            store.put("operational", TRAINED+key, {"id": trial_id})
        proposal = propose(baseline, training)
        if proposal is None:
            return {"status": "no_candidate"}
        for key in hold_ids:
            store.put("operational", USED+key, {"id": trial_id})
    verdict = await compare(proposal, holdout, scratch)
    approved = _passed(verdict, proposal.routes) and verdict["cases"] == len(hold_ids)
    with store.transaction():
        if (store.genome_pointer_epoch(identity, parent) != epoch or _revision(store) != revision
                or store.identity()["principle"] != PRINCIPLE or any(
                    store.get("operational", USED+key) != {"id":trial_id} for key in hold_ids)):
            return {"status": "review_stale"}
        receipt = {
            "id": trial_id, "kind": "advisory_route_review", "version": VERSION,
            "genome_id": parent, "eva_id": identity, "genome_epoch": epoch, "route_hash": digest(proposal.routes),
            "baseline_hash": digest(proposal.baseline), "verdict": verdict, "at": now(),
            "holdouts": sorted(hold_ids), "training_hash": digest(sorted(train_ids)),
        }
        store.put("operational", REVIEW+trial_id, receipt)
        if approved:
            _replace(store, {"id": trial_id, "status": "shadow", "routes": proposal.routes,
                             "baseline": proposal.baseline, "receipt_hash": digest(receipt)})
    return {"id": trial_id, "status": "shadow" if approved else "not_approved", "verdict": verdict}


def retire(store, id):
    """Retirement is explicit and survives restart; never restore an old draft."""
    with store.transaction():
        active = store.get("operational", STATE, {})
        head = store.get("operational", HEAD, {})
        if (not isinstance(id,str) or not isinstance(active,dict) or not isinstance(head,dict)
                or active.get("id") != id or head.get("id") != id or active.get("status") != "shadow"):
            return False
        _replace(store, {"id": uid(), "status": "retired", "previous": id, "at": now()})
    return True


def observe(store, frame, active_links, active_inputs, *, rank_probe=None):
    unavailable = {"status": "shadow_unavailable", "scope": "transport_only"}
    try:
        record = store.get("operational", STATE)
        if record is None or record.get("status") == "retired":
            return None
        trial_id = record.get("id")
        if (record.get("status") != "shadow" or not isinstance(trial_id, str)
                or store.get("operational", HEAD) != {"id": trial_id, "record_hash": digest(record)}):
            return unavailable
        receipt = store.get("operational", REVIEW+trial_id, {})
        routes = validate(record.get("routes"))
        baseline = validate(record.get("baseline"))
        if (receipt.get("version") not in {VERSION, TRANSPORT_ONLY_LEGACY} or receipt.get("id") != trial_id
                or receipt.get("kind") != "advisory_route_review"
                or record.get("receipt_hash") != digest(receipt)
                or not _passed(receipt.get("verdict"), routes)
                or receipt.get("route_hash") != digest(routes)
                or receipt.get("baseline_hash") != digest(baseline)):
            return unavailable
        if receipt.get("genome_id") != store.genome()["genome_id"]:
            return {**unavailable, "status": "shadow_stale_genome"}
        if receipt["version"] == VERSION:
            epoch = receipt.get("genome_epoch")
            if (type(epoch) is not int or epoch < 0
                    or store.genome_pointer_epoch(receipt.get("eva_id"), receipt["genome_id"]) != epoch):
                return {**unavailable, "status": "shadow_stale_genome"}
        if set(baseline) != set(validate(active_links)) or canonical(deliver(baseline, frame)) != canonical(active_inputs):
            return {**unavailable, "status": "shadow_baseline_differs"}
        candidate = deliver(routes, frame)
        if rank_probe is not None and receipt["version"] == VERSION:
            rank_probe.update(id=trial_id, eva_id=receipt["eva_id"], epoch=epoch,
                              genome=receipt["genome_id"], head_hash=digest(record), inputs=candidate)
    except (AttributeError, KeyError, ValueError, TypeError):
        return unavailable
    changed = sorted(role for role in set(candidate) | set(active_inputs)
                     if candidate.get(role,{}) != active_inputs.get(role,{}))
    return {"id": trial_id, "status": "shadow_observed", "changed_receivers": changed,
            "scope": "transport_only"}
