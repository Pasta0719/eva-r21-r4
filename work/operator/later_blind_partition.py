"""Private pre-cold material; never an input to later learner observations.

Generation uses fresh secret entropy plus immutable pre-adoption scope and
does not depend on any cold task result. Derivation is deterministic from that
secret nonce so the later protected reader can corroborate every byte.
"""
import hashlib
import hmac
from secrets import token_hex

from automatic_synthetic_material import _round_base, _target
from eva.kernel import canonical
from eva.learning.method_lifecycle import _hex
from post_cold_attribution import blind_commitment

_DOMAIN = "eva-preview-machine-later-blind/1"
_FOLLOWUP_DOMAIN = "eva-preview-machine-followup-later-blind/1"
_FIELDS = {"format","scope_sha256","blind_commitment","inputs","reference","nonce"}


def _derive(scope_sha256, nonce, *, followup=False, round_number=None):
    if type(followup) is not bool or not all(map(_hex,(scope_sha256,nonce))) or nonce == bytes(32).hex():
        raise ValueError("preview_later_blind_private_scope_invalid")
    domain, start, phase = (_FOLLOWUP_DOMAIN, 28000, "followup-later") if followup else (_DOMAIN, 16000, "later")
    if round_number is not None and not (followup and type(round_number) is int and round_number == 2):
        if not followup:
            raise ValueError("blind continuation round not enabled")
        start = _round_base(round_number) + 9000
    secret = bytes.fromhex(nonce)
    seen = set()
    inputs = []
    for ordinal in range(4):
        raw = hmac.digest(secret,canonical([domain,scope_sha256,ordinal]).encode(),hashlib.sha256)
        anchor = int.from_bytes(raw[:2],"big") % 1000
        # Guarantee four distinct anchors while remaining reproducible.
        while anchor in seen:
            anchor=(anchor+1)%1000
        seen.add(anchor)
        tail=[raw[2+i]*2+i+1 for i in range(4)]
        values=[-tail[0],tail[1],-tail[2],tail[3]]
        values.insert(int(raw[6])%5,(start+anchor)*(-1 if ordinal%2 else 1))
        inputs.append(values)
    reference = _target(phase,0)[0]
    return {"format":domain,"scope_sha256":scope_sha256,
        "blind_commitment":blind_commitment(inputs,reference,nonce=nonce),
        "inputs":inputs,"reference":reference,"nonce":nonce}


def prepare_later_blind(scope_sha256, *, followup=False, round_number=None):
    """Return detached sealed material for the root-only prospective capsule."""
    return _derive(scope_sha256,token_hex(32),followup=followup,round_number=round_number)


def open_later_blind(row, *, scope_sha256, commitment, followup=False, round_number=None):
    """Delay reads until proposals freeze; the trusted signed scope selects the round."""
    if (type(followup) is not bool or type(row) is not dict or set(row)!=_FIELDS
            or row["format"]!=(_FOLLOWUP_DOMAIN if followup else _DOMAIN)
            or not _hex(commitment) or row["scope_sha256"]!=scope_sha256
            or row["blind_commitment"]!=commitment):
        raise PermissionError("preview_later_blind_precommit_changed")
    expected = _derive(scope_sha256,row["nonce"],followup=followup,round_number=round_number)
    if canonical(row) != canonical(expected):
        raise PermissionError("preview_later_blind_material_changed")
    return expected["inputs"],expected["reference"],expected["nonce"]
