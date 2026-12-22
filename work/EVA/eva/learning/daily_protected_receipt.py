"""Verification only: a Daily assessment receipt is not adoption authority."""
from hashlib import sha256
import re
from uuid import UUID

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from ..kernel import canonical
from .independent_method_outcome_receipt import _decode_wire

DOMAIN = b"eva-daily:protected-ordinary-assessment/1\0"
WINDOW = 600
COORDS = frozenset(("trial", "scope", "owner", "parent", "epoch", "candidate", "baseline", "inventory"))
FIELDS = COORDS | {"format", "experiment", "holdout_passed", "prior_capabilities_preserved", "decision"}


def _hex(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _shape(result, expected):
    if (type(result) is not dict or result.keys() != FIELDS
            or type(expected) is not dict or expected.keys() != COORDS
            or any(type(result[k]) is not type(expected[k]) or result[k] != expected[k] for k in COORDS)
            or result["format"] != "eva-daily-protected-assessment/1"
            or type(result["epoch"]) is not int or not 0 <= result["epoch"] < 2**63
            or not all(_hex(result[k]) for k in ("trial", "scope", "parent", "candidate", "inventory"))
            or result["baseline"] is not None and not _hex(result["baseline"])
            or any(type(result[k]) is not bool for k in ("holdout_passed", "prior_capabilities_preserved"))
            or result["prior_capabilities_preserved"] and not result["holdout_passed"]
            or result["decision"] != ("passed" if result["prior_capabilities_preserved"] else "rejected")):
        return False
    try:
        return all(type(result[k]) is str and len(result[k]) == 36 and str(UUID(result[k])) == result[k]
                   for k in ("owner", "experiment"))
    except ValueError:
        return False


def canonical_receipt(result, expected, *, issued, expires):
    """Prepare a strict message. This helper neither signs nor grants authority."""
    if (not _shape(result, expected) or type(issued) is not int or type(expires) is not int
            or not 0 < issued < expires < 2**63 or expires - issued > WINDOW):
        raise ValueError("daily_protected_receipt_shape")
    return canonical({"issued": issued, "expires": expires, "outcome": result}).encode("utf-8")


def verify(raw, signature, *, expected, pinned_public_key, now):
    """The host must provide the live trust pin and exact pending coordinates.

    No writes; the caller still needs stopped-parent validation and single-use
    atomic adoption. Verification also authenticates a no-adoption result.
    """
    if (type(pinned_public_key) is not bytes or len(pinned_public_key) != 32
            or type(signature) is not bytes or len(signature) != 64 or type(now) is not int):
        raise PermissionError("daily_protected_receipt_refused")
    try:
        body = _decode_wire(raw)
        if (not body or body.keys() != {"issued", "expires", "outcome"}
                or canonical_receipt(body["outcome"], expected, issued=body["issued"], expires=body["expires"]) != raw
                or not body["issued"] <= now < body["expires"]):
            raise ValueError("receipt_mismatch_or_expired")
        Ed25519PublicKey.from_public_bytes(pinned_public_key).verify(signature, DOMAIN + raw)
    except (InvalidSignature, ValueError, KeyError, TypeError) as exc:
        raise PermissionError("daily_protected_receipt_refused") from exc
    return {**body["outcome"], "receipt_sha256": sha256(raw + signature).hexdigest(),
            "expires": body["expires"]}
