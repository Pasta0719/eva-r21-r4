"""Local owner-controlled trust for the protected qualification evaluator.

Private-to-host interface. Not a model action, device handler, or settings
bootstrap. Registering a public key does not certify a cohort or candidate.
"""
import re

from eva.kernel import uid
from eva.memory import METHOD_CUSTODIAN_TRUST, Store
from .independent_source_custody import Authority, verifier
from .qualified_method_admission import _official_recovery_era

HEX_KEY = re.compile("[0-9a-f]{64}\\Z")


def configure_trusted_local_custodian(store, public_key):
    """Called only from a trusted local owner controller, including revoke(None).

    There is no default controller or public API wrapping this operation.
    A repeated explicit configuration always advances the revision.
    """
    if not isinstance(store, Store) or (public_key is not None and
            (type(public_key) is not bytes or len(public_key) != 32)):
        raise ValueError("invalid_custodian_public_key")
    with store.transaction(), store.local_experience():
        revision = uid()
        store.put("operational", METHOD_CUSTODIAN_TRUST,
                  {"version": 1, "public_key": None if public_key is None else public_key.hex(),
                   "revision": revision, "_local_experience": True})
    return revision


def current_local_custodian(store):
    if not store.db.in_transaction:
        raise RuntimeError("custodian_trust_requires_origin_transaction")
    try:
        row = store.get("operational", METHOD_CUSTODIAN_TRUST)
    except (ValueError, RecursionError):
        return None
    if (type(row) is not dict or set(row) != {"version", "public_key", "revision", "_local_experience"}
            or type(row["version"]) is not int or row["version"] != 1
            or row["_local_experience"] is not True or not _official_recovery_era(row["revision"])
            or type(row["public_key"]) is not str or not HEX_KEY.fullmatch(row["public_key"])):
        return None
    return Authority(bytes.fromhex(row["public_key"]), row["revision"])


def trusted_local_verifier(store):
    """Use the live SQLite capability, never a host-cached permission boolean."""
    return verifier(store, current_authority=lambda: current_local_custodian(store))
