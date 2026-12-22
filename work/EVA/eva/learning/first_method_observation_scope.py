"""Validate the signed first-origin scope before opening evaluator material.

This verifier does not open a cohort, reserve an exposure or authorize adoption.
No fallback to the legacy statement domain is accepted.
"""
from hashlib import sha256
import json
import time

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from ..kernel import canonical, digest
from ..memory import METHOD_CUSTODY_RECOVERY_ERA
from .first_method_choice import _scope, verified_choice
from .local_custodian_trust import current_local_custodian
from .method_lifecycle import _hex
from .qualified_method_admission import _official_recovery_era
from .shadow_admission import AdmissionError

DOMAIN = "eva-first-method-observation/2"
_FIELDS = {"type", "owner", "parent", "epoch", "trust", "recovery", "seal", "choice",
           "catalog", "family", "intent", "plan", "groups_sha256", "sourcepack_sha256",
           "expires", "wall", "seconds"}


def choice_coordinates(store, seal, catalog, family):
    """Rebuild just the authorization coordinates from the exact model choice."""
    with store.transaction():
        chosen = verified_choice(store, seal, catalog, family)
        if chosen is None:
            return None
        key, _ = _scope(store, seal, catalog)
        choice = store.get("operational", key)
        return chosen, digest([key, choice])


def verify(store, statement, signature, groups, *, approved_catalog, verified_family, phase_seconds):
    """Return a checked Selection and exact statement, never a usable grant."""
    if (type(statement) is not str or not 1 <= len(statement.encode("utf-8")) <= 8192
            or type(signature) is not bytes or len(signature) != 64
            or type(groups) is not str or not 1 <= len(groups.encode("utf-8")) <= 65536
            or type(phase_seconds) is not int or not 1 <= phase_seconds <= 720):
        raise AdmissionError("first_observation_invalid_message")
    row = json.loads(statement)
    if (type(row) is not dict or row.keys() != _FIELDS or row["type"] != DOMAIN
            or canonical(row) != statement or row["family"] != verified_family
            or type(row["epoch"]) is not int or row["epoch"] < 0
            or any(not _hex(row[key]) for key in (
                "choice", "catalog", "intent", "plan", "groups_sha256", "sourcepack_sha256"))
            or type(row["expires"]) is not int or not time.time() < row["expires"]
            or type(row["wall"]) is not int or not 1 <= row["wall"] <= 90
            or type(row["seconds"]) is not int or not row["wall"] <= row["seconds"] <= phase_seconds
            or sha256(groups.encode("utf-8")).hexdigest() != row["groups_sha256"]
            or digest(approved_catalog) != row["catalog"]):
        raise AdmissionError("first_observation_invalid_scope")
    with store.transaction():
        authority = current_local_custodian(store)
        owner, parent = store.identity()["id"], store.genome()["genome_id"]
        record = store.get("operational", METHOD_CUSTODY_RECOVERY_ERA)
        recovery = record.get("era") if type(record) is dict else None
        if (authority is None or (record is not None and not _official_recovery_era(recovery))
                or (row["owner"], row["parent"], row["epoch"], row["trust"], row["recovery"]) !=
                   (owner, parent, store.genome_pointer_epoch(owner, parent), authority.revision, recovery)):
            raise AdmissionError("first_observation_scope_changed")
        try:
            Ed25519PublicKey.from_public_bytes(authority.key).verify(signature, statement.encode("utf-8"))
        except InvalidSignature as exc:
            raise AdmissionError("first_observation_untrusted_grant") from exc
        coordinates = choice_coordinates(store, row["seal"], approved_catalog, verified_family)
        if coordinates is None:
            raise AdmissionError("first_observation_choice_unavailable")
        chosen, stamp = coordinates
        if (chosen.intent_hash, chosen.plan_hash, stamp) != (row["intent"], row["plan"], row["choice"]):
            raise AdmissionError("first_observation_choice_changed")
        return chosen, row
