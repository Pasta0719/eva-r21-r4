"""Independent exposure review to the existing native receiver's wire format.

Only the protected supervisor may supply the expected review digests. This
module neither reads the candidate DB nor signs an unauthenticated conclusion.
It produces bytes only; the deployed publisher must hold the real stop lock.
"""
from hashlib import sha256
from time import time

from deployment_material import _data_json
from eva.kernel import canonical, digest
from eva.learning.method_lifecycle import _hex
from research_exposure_join import DOMAIN, verify

_PRESEAL = "eva-preview-v3-exposure-preseal/1"
_REVIEW = "eva-preview-v3-exposure-closed-review/1"
_TRACES = ("visible_sources_sha256", "model_input_history_sha256", "shared_history_sha256")
_PRESEAL_FIELDS = {"format", "cohort_sha256", "sources_sha256", "blind_pool_sha256",
                   "frozen_at", "expires_at"}
PROJECTION_PIN = "input_projection_sha256"


def _reviewed(raw, pin, fields, domain):
    try:
        if (type(raw) is not bytes or not 1 <= len(raw) <= 4096 or not _hex(pin)
                or sha256(raw).hexdigest() != pin):
            raise ValueError()
        row = _data_json(raw)
        if (type(row) is not dict or set(row) != fields or row.get("format") != domain
                or canonical(row).encode() != raw):
            raise ValueError()
        return row
    except (ValueError, TypeError, RecursionError):
        raise PermissionError("preview_exposure_issuer_unpinned_review") from None


def reviewed_preseal(raw,pin):
    """An optional exact input-only projection pin is part of the signed bytes."""
    try:
        if type(raw) is not bytes or not 1 <= len(raw) <= 4096:
            raise ValueError()
        row = _data_json(raw)
        fields = _PRESEAL_FIELDS
        if PROJECTION_PIN in row:
            if not _hex(row[PROJECTION_PIN]) or row[PROJECTION_PIN]=="0"*64:
                raise ValueError()
            fields = fields | {PROJECTION_PIN}
        return _reviewed(raw,pin,fields,_PRESEAL)
    except (ValueError,TypeError,RecursionError):
        raise PermissionError("preview_exposure_issuer_unpinned_preseal") from None


def issue(*, preseal_raw, preseal_pin, exposure_raw, exposure_pin, birth, report,
          stopped_lookup, stock, blind_inventory, authority, sign_custody):
    """Bind independently reviewed preseal/closed exposure and current live facts.

    The preseal covers the original B pool, not the actual scope index which
    can only be narrowed after A's nomination. The protected review is obliged
    to verify that the bound leaves are from that pool, that exposure capture
    is complete, and that novel inputs/labels were not shown. A missing review
    is never reconstructed from an ordinary model's submission.
    """
    lease = stopped_lookup()
    if type(lease) is not dict or not lease:
        raise PermissionError("preview_exposure_issuer_unstopped")
    lease = dict(lease)
    preseal = reviewed_preseal(preseal_raw, preseal_pin)
    review = _reviewed(exposure_raw, exposure_pin,
        {"format", "preseal_sha256", "birth_sha256", "origin_sha256", "lease_sha256",
         "stock_sha256", "reservations_sha256", "capture_started_at", "capture_ended_at",
         "unused_and_nonexposed", *_TRACES}, _REVIEW)
    before = time()
    try:
        if (any(type(value) is not dict for value in (birth, report, stock))
                or not birth.get("owner") or birth["owner"] != report.get("owner")
                or birth.get("revision") != authority.revision
                or report.get("trust_revision") != authority.revision
                or not _hex(birth.get("transfer_sha256"))
                or type(authority.key) is not bytes or len(authority.key) != 32
                or sha256(authority.key).hexdigest()!=birth.get("public_sha256")
                or type(blind_inventory) is not tuple or not blind_inventory):
            raise ValueError()
        if (any(not _hex(preseal[k]) or preseal[k] == "0"*64 for k in
                ("cohort_sha256", "sources_sha256", "blind_pool_sha256"))
                or any(stock.get(k) != preseal[k] for k in ("cohort_sha256", "sources_sha256"))
                or any(not _hex(review[k]) or review[k] == "0"*64 for k in _TRACES)):
            raise ValueError()
        chronology = [preseal["frozen_at"], review["capture_started_at"],
                      review["capture_ended_at"], preseal["expires_at"], stock["expires_at"]]
        if (any(type(x) is not int or x <= 0 for x in chronology)
                or not (chronology[0] <= chronology[1] <= chronology[2]
                        <= before < chronology[4] <= chronology[3])):
            raise ValueError()
        facts = {"preseal_sha256": preseal_pin, "birth_sha256":digest(birth),
                 "origin_sha256":digest(report), "lease_sha256":digest(lease),
                 "stock_sha256":digest(stock), "reservations_sha256":digest(blind_inventory)}
        if (review["unused_and_nonexposed"] is not True
                or any(review[k] != v for k,v in facts.items())):
            raise ValueError()
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        raise PermissionError("preview_exposure_issuer_wrong_scope") from None

    statement = {**facts, **{k:review[k] for k in _TRACES}, "format":DOMAIN,
                 "expires_at":stock["expires_at"]}
    body = canonical(statement).encode()

    def current():
        if (stopped_lookup()!=lease or time()>=statement["expires_at"]
                or any(digest(value)!=facts[k] for k,value in
                       (("birth_sha256",birth),("origin_sha256",report),
                        ("stock_sha256",stock),("reservations_sha256",blind_inventory)))):
            raise PermissionError("preview_exposure_issuer_lost_stop")

    current()
    signature = sign_custody(body)
    if type(signature) is not bytes or len(signature)!=64:
        raise PermissionError("preview_exposure_issuer_signature")
    raw = canonical({"statement":statement,"signature":signature.hex()}).encode()
    verify(raw,public=authority.key,birth=birth,report=report,lease=lease,stock=stock,
           blind_inventory=blind_inventory,now=time())
    current()
    return raw
