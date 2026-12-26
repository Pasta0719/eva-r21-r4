"""Local CAS inheritance of one independently certified typed method, not a solver."""
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import json
import re
import sqlite3

from eva.kernel import PRINCIPLE, canonical, digest, now, uid
from eva.memory import TYPED_METHOD_LOCAL_CONTROL
from eva.memory.genome_scope import peer_present
from . import proposal_methods
from .method_selection_binding import Selection


SLOT = "typed_candidate_proposal_method"
# A newer inventory must never be interpreted as a legacy single-method chain.
INVENTORY = "typed_candidate_proposal_method_inventory"
CONTROL = TYPED_METHOD_LOCAL_CONTROL
METHOD = "typed-candidate-method:definition/1:"
INSTALL = "typed-candidate-method:installed/1:"
SCOPE = "standalone_local_typed_proposal_method/1"
MAX_ANCESTORS = 48
_SHA = re.compile(r"[a-f0-9]{64}\Z")


class InheritanceDenied(ValueError):
    pass


@dataclass(frozen=True)
class PromotionSeal:
    """Returned by the trusted evaluator verifier, never accepted as a ticket."""
    protocol_ref: str
    proof_ref: str
    evidence_sha256: str
    applicability_sha256: str
    intent_hash: str
    plan_hash: str


def _seal(value):
    if type(value) is not PromotionSeal or not all(
            type(v) is str and _SHA.fullmatch(v) for v in asdict(value).values()):
        raise InheritanceDenied("typed_method_unverified_promotion")
    return value


def configure_local(store, enabled):
    """Trusted host switch; a new epoch invalidates outstanding use/commit leases."""
    if type(enabled) is not bool:
        raise ValueError("typed_method_invalid_control")
    with store.local_experience(), store.transaction():
        store.put("operational", CONTROL, {"enabled": enabled, "epoch": uid(), "_local_experience": True})


def _genome(store, ident, owner):
    if type(ident) is not str or not _SHA.fullmatch(ident):
        raise InheritanceDenied("typed_method_genome_invalid")
    row = store.get("genomes", ident)
    if (type(row) is not dict or row.get("genome_id") != ident or row.get("eva_id") != owner or
            digest({k: v for k,v in row.items() if k != "genome_id"}) != ident):
        raise InheritanceDenied("typed_method_genome_invalid")
    return row


def _recorded_local_transition(store, child, parent):
    """Every post-install edge needs a matching durable local transition."""
    prior, generation = parent.get("generation"), child.get("generation")
    if (type(prior) is not int or prior < 1 or type(generation) is not int
            or generation not in (prior, prior + 1)):
        return False
    created = child.get("created_at")
    history = store.get("generation_history", child["genome_id"])
    # Provisional adoption keeps the generation; certification
    # (and method/graph adoption) raises it by one.  The recorded
    # transition must match the step actually taken.
    if isinstance(history, dict):
        transition = history.get("transition")
        if transition == "provisional" and generation != prior:
            return False
        if transition == "certified" and generation != prior + 1:
            return False
    return (type(created) is str and bool(created)
            and type(history) is dict and history.get("_local_experience") is True
            and history.get("status") == "adopted"
            and history.get("previous") == parent["genome_id"]
            and type(history.get("generation")) is int and history["generation"] == generation
            and history.get("created_at") == created)


def _live(store):
    control = store.get("operational", CONTROL, {})
    if (type(control) is not dict or control.get("enabled") is not True or
            control.get("_local_experience") is not True or not isinstance(control.get("epoch"), str)
            or not control["epoch"] or peer_present(store)):
        raise InheritanceDenied("typed_method_local_control_or_pairing")
    identity = store.identity()
    if identity.get("principle") != PRINCIPLE:
        raise InheritanceDenied("typed_method_protected_identity")
    row = _genome(store, identity["current_genome"], identity["id"])
    epoch = store.genome_pointer_epoch(identity["id"], row["genome_id"])
    if epoch is None:
        raise InheritanceDenied("typed_method_pointer_epoch")
    return (identity["id"], row["genome_id"], epoch, control["epoch"]), row


@contextmanager
def _atomic(store):
    # Roll back our exact writes even if a caller catches a failed CAS while
    # already holding an outer transaction.
    with store.local_experience(), store.transaction():
        store.db.execute("SAVEPOINT eva_typed_proposal_adopt")
        try:
            yield
        except BaseException:
            store.db.execute("ROLLBACK TO eva_typed_proposal_adopt")
            store.db.execute("RELEASE eva_typed_proposal_adopt")
            raise
        else:
            store.db.execute("RELEASE eva_typed_proposal_adopt")


@dataclass(frozen=True)
class _EvaluatorSeam:
    authorize: object
    adopt: object
    bind_descendant: object


@dataclass(frozen=True)
class _Binding:
    plan_hash: str
    applicability_sha256: str
    method_id: str
    # materialize() rechecks current Store authority; not execution permission.
    materialize: object


@dataclass(frozen=True)
class _InstallLink:
    owner: str
    evaluated_parent: str
    parent_epoch: int
    admission_epoch: str
    installed_child: str
    method_id: str
    seal: PromotionSeal


def evaluator_seam(*, verify_pending, verify_installed, record_install=None, verify_parent=None):
    """Wire only from the trusted evaluator/host, not a model-facing caller.

    verify_pending(store, opaque_evaluation, selection) must independently
    verify the candidate/criterion/source under the current transaction and
    return PromotionSeal or None, identically on repeat. verify_installed
    (store, seal, owner, evaluated_parent) must revalidate durable protected
    evidence against that original parent (including declared applicability),
    not just the host summary. No verifier, raw result, or boolean is a
    default authorization. These two callbacks may read; they must not write.
    Optional record_install is a trusted synchronous same-Store writer: only
    save a local protected evidence locator, never sign, contact a service, or
    supply authority here. It must return exact True or the local install is
    rolled back. An external spend is not part of this transaction.
    """
    # Split-mode hosts have distinct verifiers for the current parent and
    # already-installed descendants. The latter must not accept a pending
    # head with no durable install link. Require that link in the same CAS.
    if verify_parent is not None and (not callable(verify_parent) or not callable(record_install)):
        raise TypeError("typed_method_parent_phase_requires_install_recorder")
    verify_preinstall = verify_installed if verify_parent is None else verify_parent
    if not callable(verify_pending) or not callable(verify_installed):
        raise TypeError("typed_method_requires_evaluator_verifiers")
    if record_install is not None and not callable(record_install):
        raise TypeError("typed_method_requires_install_recorder")
    pending = None

    def checked(store, selection, outcome):
        if type(selection) is not Selection:
            raise InheritanceDenied("typed_method_exact_selection_required")
        state, genome = _live(store)
        if SLOT in genome or INVENTORY in genome:
            raise InheritanceDenied("typed_method_replacement_not_supported")
        try:
            plan = selection.materialize(store)
            ins, outs, _ = proposal_methods._decode(plan, proposal_methods.STAGE_ROLES)
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
            raise InheritanceDenied("typed_method_exact_selection_changed") from exc
        seal = _seal(verify_pending(store, outcome, selection))
        if ((seal.intent_hash, seal.plan_hash) != (selection.intent_hash, digest(plan))
                or verify_preinstall(store, seal, state[0], state[1]) is not True
                or _live(store)[0] != state):
            raise InheritanceDenied("typed_method_evaluation_binding_changed")
        return state, genome, plan, ins, outs, seal

    def authorize(store, selection, opaque_evaluation):
        nonlocal pending
        with store.transaction():
            state, _, _, _, _, seal = checked(store, selection, opaque_evaluation)
            ticket = object()
            pending = (ticket, store, state, selection, opaque_evaluation, seal)
            return ticket

    def adopt(store, ticket):
        nonlocal pending
        with _atomic(store):
            data = pending
            if data is None or data[0] is not ticket or data[1] is not store:
                raise InheritanceDenied("typed_method_opaque_ticket_required")
            pending = None  # single attempt, including stale or failed CAS
            _, _, expected, selection, outcome, old_seal = data
            state, parent, plan, ins, outs, seal = checked(store, selection, outcome)
            if state != expected or seal != old_seal:
                raise InheritanceDenied("typed_method_evaluation_binding_changed")
            method_id = digest([SCOPE, seal.plan_hash, seal.applicability_sha256])
            if (method_id in parent["improvement_method_ids"] or store.get("operational", METHOD + method_id) is not None
                    or store.get("operational", INSTALL + method_id) is not None
                    or store.get("improvement_methods", method_id) is not None):
                raise InheritanceDenied("typed_method_install_conflict")
            method = {"id": method_id, "kind": "typed_proposal_method", "version": 1,
                      "features": f"{ins}>{outs}", "strategy": SCOPE, "plan": plan,
                      "promotion": asdict(seal), "_local_experience": True}
            feature = {"method_id": method_id, "method_sha256": digest(method), "scope": SCOPE}
            child = {**parent, SLOT: feature, "_local_experience": True,
                     "parent_genome_ids": [parent["genome_id"]], "generation": parent["generation"]+1,
                     "created_at": now(), "improvement_method_ids": [*parent["improvement_method_ids"], method_id],
                     "validation_results": [*parent["validation_results"], seal.proof_ref]}
            child.pop("genome_id")
            key = digest(child)
            # Typed method bodies must not enter the legacy limited feature
            # queries or unfiltered recent-method model projection.
            store.put("operational", METHOD + method_id, method)
            store.put("genomes", key, {"genome_id": key, **child})
            if not store.move_genome(parent["genome_id"], key):
                raise InheritanceDenied("typed_method_pointer_changed")
            store.put("generation_history", key, {"previous": parent["genome_id"], "generation": child["generation"],
                      "created_at": child["created_at"], "status": "adopted", "method": method_id,
                      "skills": [], "_local_experience": True})
            store.put("operational", INSTALL + method_id, {"feature": feature, "ancestor": key,
                      "evaluated_parent": parent["genome_id"], "owner": state[0], "_local_experience": True})
            if record_install is not None:
                after = _live(store)[0]
                link = _InstallLink(*state,key,method_id,seal)
                if (after[0] != state[0] or after[1] != key or after[3] != state[3]
                        or record_install(store,link) is not True or _live(store)[0] != after):
                    raise InheritanceDenied("typed_method_install_evidence_not_recorded")
            if verify_parent is not None:
                # Validate the actual new lineage and protected locator in
                # installed mode before releasing the local savepoint.
                installed_state, feature_now, seal_now, _ = safe_describe(store)
                if installed_state != after or feature_now != feature or seal_now != seal:
                    raise InheritanceDenied("typed_method_install_evidence_changed")
            return {"genome_id": key, "method_id": method_id}

    def describe(store):
        state, current = _live(store)
        feature = current.get(SLOT)
        if (type(feature) is not dict or set(feature) != {"method_id", "method_sha256", "scope"}
                or feature["scope"] != SCOPE or current.get("_local_experience") is not True):
            raise InheritanceDenied("typed_method_not_installed")
        method_id = feature["method_id"]
        method = store.get("operational", METHOD + method_id, {})
        installed = store.get("operational", INSTALL + method_id, {})
        if (type(method) is not dict or digest(method) != feature["method_sha256"]
                or method.get("kind") != "typed_proposal_method" or method.get("version") != 1
                or method.get("id") != method_id or method.get("strategy") != SCOPE
                or method.get("_local_experience") is not True or type(installed) is not dict
                or installed.get("feature") != feature or installed.get("owner") != state[0]
                or installed.get("_local_experience") is not True
                or store.get("improvement_methods", method_id) is not None):
            raise InheritanceDenied("typed_method_install_evidence_changed")
        seal = _seal(PromotionSeal(**method["promotion"]))
        ins, outs, _ = proposal_methods._decode(method["plan"], proposal_methods.STAGE_ROLES)
        if (digest(method["plan"]) != seal.plan_hash or method["features"] != f"{ins}>{outs}"
                or method_id != digest([SCOPE, seal.plan_hash, seal.applicability_sha256])):
            raise InheritanceDenied("typed_method_plan_changed")
        ancestor_id, parent_id = installed["ancestor"], installed["evaluated_parent"]
        row = current
        for _ in range(MAX_ANCESTORS):
            parents = row.get("parent_genome_ids")
            if (INVENTORY in row or row.get(SLOT) != feature or method_id not in row["improvement_method_ids"]
                    or row.get("_local_experience") is not True or type(parents) is not list or len(parents) != 1):
                break
            if row["genome_id"] == ancestor_id:
                original = _genome(store, parent_id, state[0])
                history = store.get("generation_history", ancestor_id, {})
                expected_child = {**original, "genome_id": ancestor_id, SLOT: feature,
                                  "_local_experience": True, "parent_genome_ids": [parent_id],
                                  "generation": original["generation"] + 1, "created_at": row["created_at"],
                                  "improvement_method_ids": [*original["improvement_method_ids"], method_id],
                                  "validation_results": [*original["validation_results"], seal.proof_ref]}
                if (row != expected_child or parents != [parent_id] or SLOT in original or INVENTORY in original
                        or row["generation"] != original["generation"] + 1
                        or history.get("status") != "adopted" or history.get("method") != method_id
                        or history.get("previous") != parent_id or history.get("_local_experience") is not True
                        or seal.proof_ref not in row["validation_results"]
                        or verify_installed(store, seal, state[0], parent_id) is not True
                        or _live(store)[0] != state):
                    break
                return state, feature, seal, canonical(method["plan"])
            preceding = _genome(store, parents[0], state[0])
            if not _recorded_local_transition(store, row, preceding):
                break
            row = preceding
        raise InheritanceDenied("typed_method_lineage_or_proof_changed")

    def safe_describe(store):
        try:
            return describe(store)
        except InheritanceDenied:
            raise
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError, sqlite3.Error) as exc:
            raise InheritanceDenied("typed_method_invalid_typed_lineage") from exc

    def bind_descendant(store):
        with store.transaction():
            original = safe_describe(store)
        _, feature, seal, plan = original

        def materialize():
            with store.transaction():
                if safe_describe(store) != original:
                    raise InheritanceDenied("typed_method_descendant_lease_changed")
                return json.loads(plan)

        return _Binding(seal.plan_hash, seal.applicability_sha256, feature["method_id"], materialize)

    return _EvaluatorSeam(authorize, adopt, bind_descendant)
