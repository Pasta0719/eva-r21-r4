"""One-way transfer: only public protected verdicts cross back into Daily."""
import json
import re

from eva.cognition.daily_training_nomination import KIND
from eva.evolution import Evolution
from eva.kernel import canonical
from eva.learning.daily_protected_adoption import Nomination, apply
from eva.learning.daily_protected_receipt import COORDS, canonical_receipt, verify
from eva.perception.example_manifest import unique

LIMIT = 8192
FORMAT = "eva-daily-verdict-transfer/1"


def _hex(value, size):
    return type(value) is str and re.fullmatch("[0-9a-f]{%d}" % size, value) is not None


def pack(request, raw, signature):
    """Serialize only the public signed outcome. No samples or metrics."""
    if not _hex(request, 64) or type(raw) is not bytes or type(signature) is not bytes or len(signature) != 64:
        raise ValueError("daily_verdict_transfer")
    body = json.loads(raw, object_pairs_hook=unique)
    outcome = body["outcome"]
    if canonical_receipt(outcome, {k: outcome[k] for k in COORDS}, issued=body["issued"],
                         expires=body["expires"]) != raw:
        raise ValueError("daily_verdict_transfer_receipt")
    return canonical({"format": FORMAT, "request": request, "receipt": raw.decode("utf-8"),
                      "signature": signature.hex()}).encode("utf-8")


def consume(store, scratch, wire, *, pinned_key, clock, exclusive):
    """No caller-supplied coordinates can override the persisted nomination."""
    if not callable(exclusive) or exclusive() is not True:
        raise PermissionError("daily_verdict_profile_not_locked")
    try:
        if type(wire) is not bytes or not 0 < len(wire) <= LIMIT or not _hex(pinned_key, 64):
            raise ValueError("size_or_pin")
        envelope = json.loads(wire, object_pairs_hook=unique)
        if (type(envelope) is not dict or envelope.keys() != {"format", "request", "receipt", "signature"}
                or envelope["format"] != FORMAT or not _hex(envelope["request"], 64)
                or not _hex(envelope["signature"], 128) or type(envelope["receipt"]) is not str):
            raise ValueError("shape")
        raw = envelope["receipt"].encode("utf-8")
        outcome = json.loads(raw, object_pairs_hook=unique)["outcome"]
        expected = {key: outcome[key] for key in COORDS}
        # These coordinates are authenticated by the independent signer. The
        # local reservation is the still-pending exact nomination; a different
        # signed scope, generation, candidate or request cannot be substituted.
        signature = bytes.fromhex(envelope["signature"])
        pin = bytes.fromhex(pinned_key)
        verify(raw, signature, expected=expected, pinned_public_key=pin, now=clock())
        request = envelope["request"]
        record = store.get("operational", KIND + ":" + request, {})
        nomination = Nomination(**record["nomination"])
        if store.get("operational", "daily-protected-training-profile", {}).get("format") != (
                "eva-daily-protected-training-profile/1"):
            raise ValueError("profile")
        evolution = Evolution(store, scratch)
    except (ValueError, KeyError, TypeError, RecursionError) as exc:
        raise PermissionError("daily_verdict_transfer_refused") from exc
    return apply(evolution, nomination, expected, raw, signature, pinned_public_key=pin, clock=clock,
                 live=lambda *_: exclusive(), daily_request=request)
