"""Load the independently reviewed, input-only projection in the protected host.

Publisher must derive this from the exact A pack and entire presealed B pool.
The receipt is evidence for bounded literal overlap, not general nonexposure.
No candidate, labels, model, environment variables, or CLI paths are accepted.
"""
from hashlib import sha256

from deployment_material import _data_json
from public_founder_material import public_founder_material
from research_exposure_issuer import PROJECTION_PIN
from research_founder_capture import INPUT_PROJECTION, _read
from research_founder_sources import checked_sources
from research_numeric_exposure import construct

_BINDINGS=("cohort_sha256","sources_sha256","blind_pool_sha256")
_FORMAT="eva-preview-founder-protected-inputs/1"
_LIMIT=256*1024


def _checked(raw,seal):
    try:
        if type(raw) is not bytes or not 1<=len(raw)<=_LIMIT or sha256(raw).hexdigest()!=seal[PROJECTION_PIN]:
            raise ValueError()
        doc=_data_json(raw)
        if (set(doc)!={"format","a","b",*_BINDINGS} or doc["format"]!=_FORMAT
                or any(doc[name]!=seal[name] for name in _BINDINGS)
                or type(doc["a"]) is not list or type(doc["b"]) is not list
                or not doc["a"] or not doc["b"]):
            raise ValueError()
        return tuple(doc["a"]+doc["b"])
    except (KeyError,TypeError,ValueError,RecursionError):
        raise PermissionError("preview_founder_projection_unapproved") from None


def load_reviewer(cfg,seal,birth):
    """The preseal must already be authenticated against the exact birth."""
    path=cfg["state"]/INPUT_PROJECTION
    try:
        raw=_read(path,limit=_LIMIT)
    except OSError:
        raise PermissionError("preview_founder_projection_unavailable") from None
    inputs=_checked(raw,seal)
    owner=birth["owner"]
    def sources():
        return checked_sources(cfg["founder_input"],owner=owner,uid=cfg["founder_uid"])
    original=sources()
    check=construct(protected_inputs=inputs,
                    public_sources=tuple(public_founder_material(owner).values()))
    def stable():
        return _read(path,limit=_LIMIT)==raw and sources()==original
    if not stable():
        raise PermissionError("preview_founder_projection_changed")
    def review(method,url,body):
        # Capture's stopped-role guard surrounds this call.
        return stable() and check(method,url,body) and stable()
    return review
