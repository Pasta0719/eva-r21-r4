"""Turn independently pinned cohort-pack metadata into native v3 stock bytes.

No file writes, secret-key reads, evaluation labels, or candidate-derived
reference construction. Caller must possess the protected independent input
digest and a real stopped-profile lease, and publish exclusively as root.
"""
from dataclasses import dataclass
from hashlib import sha256
from time import time

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from deployment_material import _data_json
from eva.dsl import validate
from eva.kernel import canonical, digest
from eva.learning.initial_method_observation import _cases
from eva.learning.method_lifecycle import _hex
from prospective_enrollment_coordinates import checked_index
from research_custody_approval import _stock_lease
from research_trial_preparation import _signature

_INPUT = "eva-preview-independent-research-input/1"
_STOCK = "eva-preview-independent-research-stock/1"
_APPROVAL = "eva-preview-v3-independent-stock-precommit/1"


@dataclass(frozen=True)
class StockMaterial:
    stock: bytes
    approval: bytes
    group_description: bytes


def _object(raw, limit, fields, kind):
    if type(raw) is not bytes or not 1 <= len(raw) <= limit:
        raise PermissionError("preview_v3_stock_issuer_input_bounds")
    try:
        data = _data_json(raw)
        if (type(data) is not dict or set(data) != fields or data.get("format") != kind
                or canonical(data).encode() != raw):
            raise ValueError
    except (ValueError, UnicodeError):
        raise PermissionError("preview_v3_stock_issuer_bad_input") from None
    return data


def issue(*, independently_approved_input, expected_input_sha256, packed_manifest,
          index_bytes, stop, stopped_lookup, custody_public, sign_custody):
    """Return inert bytes matching existing stock readers, never a trial grant.

    The independent author freezes the material/reference and prospective
    custody with these hashes before candidate evaluation. Do not source the
    externally expected input digest, references, witness hash, or index from
    an EVA proposal, test result, or from the input's self-asserted digest.
    """
    if (not _hex(expected_input_sha256) or type(independently_approved_input) is not bytes
            or len(independently_approved_input)>8192
            or sha256(independently_approved_input).hexdigest()!=expected_input_sha256
            or type(custody_public) is not bytes or len(custody_public)!=32):
        raise PermissionError("preview_v3_stock_issuer_unpinned")
    lease=stopped_lookup()
    if type(lease) is not dict or not lease or type(stop) is not dict:
        raise PermissionError("preview_v3_stock_issuer_unstopped")
    lease=dict(lease)
    origin=digest(stop)
    inputs=_object(independently_approved_input,8192,
        {"format","pack_sha256","cohort_sha256","sources_sha256","applicability_sha256",
         "owner","plan_sha256","methods","expires_at"},_INPUT)
    if (not all(_hex(inputs[k]) for k in
                ("pack_sha256","cohort_sha256","sources_sha256","applicability_sha256","plan_sha256"))
            or (inputs["owner"],inputs["plan_sha256"])!=(stop.get("owner"),stop.get("plan"))
            or type(inputs["expires_at"]) is not int or not time()<inputs["expires_at"]
            or type(packed_manifest) is not bytes or len(packed_manifest)>65536
            or sha256(packed_manifest).hexdigest()!=inputs["pack_sha256"]):
        raise PermissionError("preview_v3_stock_issuer_material_changed")
    pack=_object(packed_manifest,65536,{"format","cohort_sha256","groups"},
                 "eva-preview-cohort-created/1")
    if pack["cohort_sha256"]!=inputs["cohort_sha256"]:
        raise PermissionError("preview_v3_stock_issuer_cohort_changed")
    pins=_object(index_bytes,16384,{"format","owner","plan","components","entries"},
                 "eva-preview-prospective-scope-index/1")
    pin=inputs["applicability_sha256"]
    checked_index(pins,independently_pinned_sha256=pin,owner=inputs["owner"],
                  plan=inputs["plan_sha256"],retained_components=())
    group_description=canonical({"groups":pack["groups"],"methods":inputs["methods"]})
    groups,_=_cases(group_description)
    used_ids,used_sha=set(),set()
    for group in groups:
        validate(group.reference,{})
        for source in (group.training,group.holdout,group.replay):
            if source.observation in used_ids or source.sha256 in used_sha:
                raise PermissionError("preview_v3_stock_issuer_overlapping_sources")
            used_ids.add(source.observation); used_sha.add(source.sha256)
    stock={"format":_STOCK,
           **{k:inputs[k] for k in ("cohort_sha256","sources_sha256","applicability_sha256","expires_at")}}
    approved=digest(stock)
    _stock_lease({"cohort_sha256":stock["cohort_sha256"],"applicability_sha256":pin},
                 {"sources_sha256":stock["sources_sha256"],"applicability_sha256":pin},stop,stock,approved)
    statement={"format":_APPROVAL,"stock_sha256":approved,"sources_sha256":stock["sources_sha256"],
               "applicability_sha256":pin,"owner":inputs["owner"],"plan_sha256":inputs["plan_sha256"],
               "expires_at":stock["expires_at"]}

    def check():
        if stopped_lookup()!=lease or digest(stop)!=origin or time()>=stock["expires_at"]:
            raise PermissionError("preview_v3_stock_issuer_lease_changed")

    check()
    body=canonical(statement).encode()
    sig=sign_custody(body)
    if type(sig) is not bytes or len(sig)!=64:
        raise PermissionError("preview_v3_stock_issuer_signature_shape")
    sighex=sig.hex()
    try:
        Ed25519PublicKey.from_public_bytes(custody_public).verify(_signature(sighex),body)
    except InvalidSignature:
        raise PermissionError("preview_v3_stock_issuer_wrong_custody_signer") from None
    check()
    return StockMaterial(canonical(stock).encode(),canonical({"statement":statement,"signature":sighex}).encode(),
                         group_description.encode())
