"""Detached proposal: bounded read-only verification of appended typed methods.

The existing single-method startup path is unchanged. This module requires
a separately wired, protected protocol for any append.
"""
from dataclasses import asdict, dataclass
import json
import sqlite3

from eva.kernel import canonical, digest, now
from . import proposal_methods
from .typed_method_inheritance import (
    INSTALL, INVENTORY, METHOD, SLOT, SCOPE, MAX_ANCESTORS, InheritanceDenied,
    PromotionSeal, _InstallLink, _SHA, _atomic, _genome, _live, _recorded_local_transition, _seal,
    Selection,
)


MAX_METHODS = 8


@dataclass(frozen=True)
class Method:
    method_id: str
    seal: PromotionSeal
    plan_json: str


def _deny():
    raise InheritanceDenied("typed_method_inventory_unverified")


def _features(row):
    if SLOT not in row:
        if INVENTORY in row:
            _deny()
        return ()
    tail = row.get(INVENTORY)
    if INVENTORY in row:
        if (type(tail) is not dict or set(tail) != {"version", "methods"}
                or type(tail["version"]) is not int or tail["version"] != 1
                or type(tail["methods"]) is not list
                or not 1 <= len(tail["methods"]) < MAX_METHODS):
            _deny()
        extra = tail["methods"]
    else:
        extra = []
    entries = (row[SLOT], *extra)
    for entry in entries:
        if (type(entry) is not dict or set(entry) != {"method_id", "method_sha256", "scope"}
                or entry["scope"] != SCOPE or any(type(entry[k]) is not str
                or not _SHA.fullmatch(entry[k]) for k in ("method_id", "method_sha256"))):
            _deny()
    if len({entry["method_id"] for entry in entries}) != len(entries):
        _deny()
    return entries


def _read_entry(store, feature, owner):
    key = feature["method_id"]
    method = store.get("operational", METHOD + key)
    install = store.get("operational", INSTALL + key)
    if (type(method) is not dict or digest(method) != feature["method_sha256"]
            or method.get("kind") != "typed_proposal_method"
            or type(method.get("version")) is not int or method["version"] != 1
            or method.get("id") != key or method.get("strategy") != SCOPE
            or method.get("_local_experience") is not True or type(install) is not dict
            or install.get("feature") != feature or install.get("owner") != owner
            or install.get("_local_experience") is not True
            or store.get("improvement_methods", key) is not None):
        _deny()
    seal = _seal(PromotionSeal(**method["promotion"]))
    plan = method["plan"]
    ins, outs, _ = proposal_methods._decode(plan, proposal_methods.STAGE_ROLES)
    if (method["features"] != f"{ins}>{outs}" or digest(plan) != seal.plan_hash
            or key != digest([SCOPE, seal.plan_hash, seal.applicability_sha256])):
        _deny()
    return Method(key, seal, canonical(plan)), install


def carry_validation(store, predecessor, experiments):
    """Retain predecessor method proof references on later skill transitions.

    This copies exact local commitments, never authorizes their use. A later
    dispatch must still re-prove the whole chain with trusted installed proofs.
    """
    carried=[]
    for feature in _features(predecessor):
        method,_=_read_entry(store,feature,predecessor["eva_id"])
        if (method.seal.proof_ref not in predecessor["validation_results"] or
                method.method_id not in predecessor["improvement_method_ids"]):
            _deny()
        carried.append(method.seal.proof_ref)
    return list(dict.fromkeys([*carried,*experiments]))


def _inspect_inventory(store, *, trusted_installed_verifier):
    """Read the exact current state and originally certified methods.

    Verifier must be bootstrapped by host from original protected installation
    records (not injected by cognition or inferred from local database). It must
    be read-only and side-effect-free. The
    callback is responsible for signed historical epoch and cumulative scope
    authority, never the current pointer value for a historical edge.
    """
    if not callable(trusted_installed_verifier):
        _deny()

    def inspect():
        with store.transaction():
            state, head = _live(store)
            owner = state[0]
            feats = _features(head)
            if not feats or head.get("_local_experience") is not True:
                _deny()
            records = tuple(_read_entry(store, feature, owner) for feature in feats)
            methods = tuple(pair[0] for pair in records)
            if (len({item.seal.proof_ref for item in methods}) != len(methods)
                    or len({item.seal.applicability_sha256 for item in methods}) != len(methods)
                    or len({install["ancestor"] for _, install in records}) != len(methods)):
                _deny()
            def carries(row, active):
                return (row.get("_local_experience") is True
                        and _features(row) == feats[:active]
                        and all(item.method_id in row["improvement_method_ids"]
                                and item.seal.proof_ref in row["validation_results"]
                                for item in methods[:active]))
            row = head
            active = len(records)
            walked = []
            for _ in range(MAX_ANCESTORS):
                if not carries(row, active):
                    _deny()
                parents = row["parent_genome_ids"]
                if type(parents) is not list or len(parents) != 1:
                    _deny()
                parent = _genome(store, parents[0], owner)
                if not _recorded_local_transition(store, row, parent):
                    _deny()
                history_id = row["genome_id"]
                walked.append((parent["genome_id"], canonical(parent), history_id,
                               canonical(store.get("generation_history", history_id))))
                item, install = records[active - 1]
                if install["ancestor"] == row["genome_id"]:
                    expected = {**parent, "genome_id": row["genome_id"],
                                "_local_experience": True, "parent_genome_ids": parents,
                                "generation": parent["generation"] + 1,
                                "created_at": row["created_at"],
                                "improvement_method_ids": [*parent["improvement_method_ids"], item.method_id],
                                "validation_results": [*parent["validation_results"], item.seal.proof_ref]}
                    if active == 1:
                        expected[SLOT] = feats[0]
                    else:
                        expected[INVENTORY] = {"version": 1, "methods": list(feats[1:active])}
                    history = store.get("generation_history", row["genome_id"])
                    if (_features(parent) != feats[:active-1] or row != expected
                            or install["evaluated_parent"] != parent["genome_id"]
                            or item.method_id in parent["improvement_method_ids"]
                            or item.seal.proof_ref in parent["validation_results"]
                            or history.get("method") != item.method_id or history.get("skills") != []):
                        _deny()
                    active -= 1
                    if active == 0:
                        for descendant, link in records:
                            if trusted_installed_verifier(
                                    store, descendant.seal, owner, link["evaluated_parent"]) is not True:
                                _deny()
                        if (_live(store) != (state, head) or
                                tuple(_read_entry(store, entry, owner) for entry in feats) != records
                                or any(canonical(_genome(store, gid, owner)) != saved_genome
                                       or canonical(store.get("generation_history", hid)) != saved_history
                                       for gid, saved_genome, hid, saved_history in walked)):
                            _deny()
                        return state, methods
                row = parent
            _deny()

    def checked():
        try:
            return inspect()
        except InheritanceDenied:
            raise
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError, sqlite3.Error) as exc:
            raise InheritanceDenied("typed_method_inventory_invalid") from exc

    return checked()


def bind(store, *, trusted_installed_verifier):
    """Return a revalidating ordinary plan reader, not an adoption capability."""
    def inspect():
        return _inspect_inventory(store, trusted_installed_verifier=trusted_installed_verifier)

    original = inspect()

    def materialize():
        if inspect() != original:
            _deny()
        return [(method.method_id, json.loads(method.plan_json)) for method in original[1]]

    return materialize


def append_seam(*, verify_pending, verify_parent, verify_installed, record_install):
    """Append under the exact live parent; callers must wire protected new-format verifiers.

    Neither this seam nor the inventory reader issues signatures. No callback
    is optional; none is obtained from the model or from a restored database.
    The recorder is a same-Store transactional operation, not an external
    signing or spend side effect.
    """
    if not all(callable(callback) for callback in (
            verify_pending, verify_parent, verify_installed, record_install)):
        _deny()
    pending = None

    def installed(store):
        return _inspect_inventory(store, trusted_installed_verifier=verify_installed)

    def checked(store, selection, outcome):
        if type(selection) is not Selection:
            _deny()
        snapshot = installed(store)
        state, old_methods = snapshot
        matching_state, parent = _live(store)
        if matching_state != state or not 1 <= len(old_methods) < MAX_METHODS:
            _deny()
        plan = selection.materialize(store)
        ins, outs, _ = proposal_methods._decode(plan, proposal_methods.STAGE_ROLES)
        seal = _seal(verify_pending(store, outcome, selection, old_methods))
        if ((seal.intent_hash, seal.plan_hash) != (selection.intent_hash, digest(plan))
                or any(seal.proof_ref == old.seal.proof_ref
                       or seal.applicability_sha256 == old.seal.applicability_sha256
                       for old in old_methods)
                or verify_parent(store, seal, state[0], state[1], old_methods) is not True
                or installed(store) != snapshot or _live(store) != (state, parent)):
            _deny()
        return snapshot, parent, plan, (ins, outs), seal

    def authorize(store, selection, opaque_outcome):
        nonlocal pending
        with store.transaction():
            if pending is not None:
                _deny()
            decision = checked(store, selection, opaque_outcome)
            ticket = object()
            pending = (ticket, store, selection, opaque_outcome, decision)
            return ticket

    def append(store, ticket):
        nonlocal pending
        with _atomic(store):
            if pending is None or pending[0] is not ticket or pending[1] is not store:
                _deny()
            _, _, selection, outcome, before = pending
            pending = None
            ((state, old_methods), parent, plan, (ins, outs), seal) = checked(store, selection, outcome)
            if before != ((state, old_methods), parent, plan, (ins, outs), seal):
                _deny()
            method_id = digest([SCOPE, seal.plan_hash, seal.applicability_sha256])
            if (method_id in parent["improvement_method_ids"] or seal.proof_ref in parent["validation_results"]
                    or store.get("operational", METHOD + method_id) is not None
                    or store.get("operational", INSTALL + method_id) is not None
                    or store.get("improvement_methods", method_id) is not None):
                _deny()
            method = {"id": method_id, "kind": "typed_proposal_method", "version": 1,
                      "features": f"{ins}>{outs}", "strategy": SCOPE, "plan": plan,
                      "promotion": asdict(seal), "_local_experience": True}
            feature = {"method_id": method_id, "method_sha256": digest(method), "scope": SCOPE}
            child = {k: v for k, v in parent.items() if k != "genome_id"}
            child.update({INVENTORY: {"version": 1, "methods": [*_features(parent)[1:], feature]},
                          "parent_genome_ids": [state[1]], "generation": parent["generation"] + 1,
                          "created_at": now(), "improvement_method_ids": [*parent["improvement_method_ids"], method_id],
                          "validation_results": [*parent["validation_results"], seal.proof_ref]})
            key = digest(child)
            if (store.get("genomes", key) is not None
                    or store.get("generation_history", key) is not None):
                _deny()
            store.put("operational", METHOD + method_id, method)
            store.put("genomes", key, {"genome_id": key, **child})
            if not store.move_genome(state[1], key):
                _deny()
            store.put("generation_history", key, {"previous": state[1], "generation": child["generation"],
                      "created_at": child["created_at"], "status": "adopted", "method": method_id,
                      "skills": [], "_local_experience": True})
            store.put("operational", INSTALL + method_id, {"feature": feature, "ancestor": key,
                      "evaluated_parent": state[1], "owner": state[0], "_local_experience": True})
            after = _live(store)[0]
            link = _InstallLink(*state, key, method_id, seal)
            if (after[0] != state[0] or after[1] != key or after[2] != state[2] + 1
                    or after[3] != state[3] or record_install(store, link) is not True
                    or installed(store) != (after, (*old_methods, Method(method_id, seal, canonical(plan))))):
                _deny()
            return {"genome_id": key, "method_id": method_id}

    return authorize, append
