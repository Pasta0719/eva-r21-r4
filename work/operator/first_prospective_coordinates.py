"""Host-only projection for the existing prospective trial preparation.

Never reads a DB, appoints an evaluator, prepares private material or signs.
The pending report must come from the credentialed stopped-profile role.
"""
from hashlib import sha256

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from eva.kernel import canonical, digest
from eva.learning.first_method_alternate import PREFIX
from eva.learning.first_method_observation_scope import DOMAIN, _FIELDS
from eva.learning.method_lifecycle import _hex
from eva.learning.ordinary_setback import COMPLETED
from public_founder_material import admitted_public_family, public_founder_catalog


def verified_first_initial(wrapper, custody_public):
    """Check the original signed measurement binding; not a new permission.

    Observation expiry is enforced at its worker and is not a reason to
    discard the resulting persisted experience. The stopped alternate role
    independently requires that this particular experiment really completed.
    """
    if (type(wrapper) is not dict or wrapper.keys() != {"format", "statement", "signature", "groups"}
            or wrapper["format"] != "eva-preview-first-observation/2"
            or type(wrapper["statement"]) is not dict or wrapper["statement"].keys() != _FIELDS
            or type(wrapper["groups"]) is not dict or type(wrapper["signature"]) is not str
            or len(wrapper["signature"]) != 128 or type(custody_public) is not bytes
            or len(custody_public) != 32):
        raise PermissionError("preview_first_original_envelope_invalid")
    initial = wrapper["statement"]
    if (initial["type"] != DOMAIN
            or not all(_hex(initial[k]) for k in (
                "plan","intent","catalog","choice","sourcepack_sha256","groups_sha256"))
            or type(initial["epoch"]) is not int or initial["epoch"] < 0
            or sha256(canonical(wrapper["groups"]).encode()).hexdigest() != initial["groups_sha256"]):
        raise PermissionError("preview_first_original_binding_invalid")
    try:
        signature = bytes.fromhex(wrapper["signature"])
        if signature.hex() != wrapper["signature"]:
            raise ValueError("noncanonical signature")
        Ed25519PublicKey.from_public_bytes(custody_public).verify(signature, canonical(initial).encode())
    except (InvalidSignature, ValueError) as exc:
        raise PermissionError("preview_first_original_signature_invalid") from exc
    return initial


def first_alternate_selection(report, initial):
    """Give the old comparator coordinates, but do not counterfeit a legacy review."""
    matches = (("owner","owner"),("parent","parent"),("epoch","epoch"),("trust_revision","trust"),
               ("recovery","recovery"),("seal","seal"),("family","family"),("intent_sha256","intent"),
               ("catalog_sha256","catalog"),("choice_sha256","choice"),
               ("initial_sourcepack_sha256","sourcepack_sha256"),("failed_plan_sha256","plan"))
    try:
        if (type(report) is not dict or report.get("format") != "eva-preview-pending-first-alternate/1"
                or any(report[a] != initial[b] for a,b in matches)
                or type(report["epoch"]) is not int or not _hex(report["plan_sha256"])
                or report["plan_sha256"] == report["failed_plan_sha256"]
                or not _hex(report["review_sha256"]) or not report["review_key"].startswith(PREFIX)
                or not _hex(report["review_key"][len(PREFIX):]) or not report["seal"].startswith(COMPLETED)
                or not _hex(report["seal"][len(COMPLETED):])
                or digest(public_founder_catalog(report["owner"])) != report["catalog_sha256"]
                or admitted_public_family(report["owner"],report["visible_training_sha256"]) != report["family"]):
            raise PermissionError("preview_first_alternate_not_from_signed_observation")
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise PermissionError("preview_first_alternate_not_from_signed_observation") from exc
    item = {"intent_key":report["seal"], "intent_sha256":report["intent_sha256"],
            "plan_sha256":report["plan_sha256"], "visible_training_sha256":report["visible_training_sha256"]}
    review = {"review_key":report["review_key"], "review_sha256":report["review_sha256"]}
    return item, review, report["family"]
