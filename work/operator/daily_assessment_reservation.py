"""Verify independent admission of the exact measured Daily assignment.

This operator-side reader does not issue approvals, import a learner DB, or
provide a stopped-profile lease. None of the signed material is a public
verdict or should be copied to the learner profile.
"""
from dataclasses import asdict
from hashlib import sha256
import json

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from eva.kernel import canonical, digest

from daily_protected_assessment import AssessmentBinding, _hex, assess_transfer

DOMAIN = b"eva-daily:independent-assessment-reservation/1\0"
FORMAT = "eva-daily-assessment-reservation/1"
FIELDS = {"format", "request", "binding", "nomination_sha256", "material_sha256",
          "issued", "expires"}
MAX_WINDOW = 86400


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("daily_reservation_duplicate")
    return result


def verify(raw, signature, *, key, verdict_key, binding, task, nomination, now):
    """Signature and exact protected inputs must agree before spending a trial."""
    try:
        if (type(raw) is not bytes or not 0 < len(raw) <= 8192
                or type(signature) is not bytes or len(signature) != 64
                or type(key) is not bytes or len(key) != 32 or key == bytes(32)
                or type(verdict_key) is not bytes or len(verdict_key) != 32
                or key == verdict_key or type(now) is not int
                or type(binding) is not AssessmentBinding or type(nomination) is not bytes):
            raise ValueError("daily_reservation_shape")
        # Authenticate before parsing any purported approval.
        Ed25519PublicKey.from_public_bytes(key).verify(signature, DOMAIN + raw)
        body = json.loads(raw, object_pairs_hook=_unique)
        if (type(body) is not dict or body.keys() != FIELDS
                or canonical(body).encode("utf-8") != raw or body["format"] != FORMAT
                or type(body["issued"]) is not int or type(body["expires"]) is not int
                or not 0 < body["issued"] <= now < body["expires"] < 2**63
                or body["expires"] - body["issued"] > MAX_WINDOW
                or not _hex(body["request"])
                or canonical(body["binding"]) != canonical(asdict(binding))
                or body["nomination_sha256"] != sha256(nomination).hexdigest()
                or body["material_sha256"] != digest(vars(task))):
            raise ValueError("daily_reservation_coordinates")
    except (InvalidSignature, ValueError, TypeError, RecursionError) as exc:
        raise PermissionError("daily_independent_reservation_refused") from exc
    return body["request"], body["issued"], body["expires"]


async def assess_reserved(evolution, binding, task, nomination, *, approval, approval_signature,
                          reviewer_key, closed, clock, pinned_public_key, **operator):
    """Run the actual protected worker, never treating an approval as a lease."""
    request, issued, expires = verify(approval, approval_signature, key=reviewer_key,
        verdict_key=pinned_public_key, binding=binding, task=task, nomination=nomination, now=clock())

    def admissible(scope, material):
        now = clock()
        return (type(now) is int and issued <= now < expires and binding == scope
                and digest(vars(material)) == material_sha256)

    material_sha256 = digest(vars(task))
    return await assess_transfer(evolution, binding, task, nomination, approved_request=request,
        closed=closed, admissible=admissible, clock=clock, pinned_public_key=pinned_public_key, **operator)
