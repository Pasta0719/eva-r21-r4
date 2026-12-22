"""Resolve preapproved v3 material metadata without opening evaluation labels."""
import os
from time import time

from deployment_material import _data_json, _file_bytes
from eva.kernel import canonical
from eva.learning.method_lifecycle import _hex
from prospective_enrollment_coordinates import checked_index
from research_blind_preflight import checked_inventory


def approved_material(cfg, *, request, stop, source_manifest, approved_sha256):
    """Root-only index/frozen stock readback.

    approved_sha256 must be supplied by independent materials custody, never
    by the proposal, draft output, cohort, or the approved file itself.
    """
    from research_custody_approval import _stock_lease
    from types import SimpleNamespace
    from wsl_preview import _trusted_path

    if os.getuid()!=0 or os.geteuid()!=0 or not _hex(approved_sha256) or not _hex(source_manifest):
        raise PermissionError("preview_v3_approved_independent_stock_required")
    if type(request) is not dict or request.get("format")!="eva-preview-research-enrollment-draft/3":
        raise PermissionError("preview_v3_approved_material_wrong_format")
    if (request.get("owner"),request.get("plan_hash"))!=(stop.get("owner"),stop.get("plan")):
        raise PermissionError("preview_v3_approved_material_wrong_origin")
    state=cfg["state"]
    file=state/"research-stock.json"
    idx=cfg["trust"]/"scope-index.json"
    for path in (file,idx):
        _trusted_path(path)
    def read(path, size, private):
        return _file_bytes(path,uid=0,limit=size,private=private)
    stock_raw=read(file,4096,True)
    index_raw=read(idx,16384,False)
    stock,index=map(_data_json,(stock_raw,index_raw))
    if canonical(stock).encode()!=stock_raw or canonical(index).encode()!=index_raw:
        raise PermissionError("preview_v3_approved_material_noncanonical")
    app_pin=request["applicability_sha256"]
    lease=_stock_lease(request,{"sources_sha256":source_manifest,"applicability_sha256":app_pin},
                       stop,stock,approved_sha256)
    if checked_index(index,independently_pinned_sha256=app_pin,owner=stop["owner"],
                     plan=stop["plan"],retained_components=()) != app_pin:
        raise PermissionError("preview_v3_approved_material_wrong_index")
    scope=SimpleNamespace(owner=stop["owner"],plan_sha256=stop["plan"],applicability_sha256=app_pin)
    vault=state/"research-blind"
    inventory=checked_inventory(vault,index_raw,scope)
    if (read(file,4096,True)!=stock_raw or read(idx,16384,False)!=index_raw
            or checked_inventory(vault,index_raw,scope)!=inventory or time()>=lease["expires_at"]):
        raise PermissionError("preview_v3_approved_material_changed")
    return stock, lease, inventory

def approved_material_from_custody(cfg, *, request, stop, stopped_lookup):
    """Read an independently signed stock pin; do not issue or stage it here."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    from research_trial_preparation import _signature
    from wsl_preview import _trusted_path

    if os.getuid()!=0 or os.geteuid()!=0:
        raise PermissionError("preview_v3_approved_independent_stock_required")
    lease = stopped_lookup()
    if type(lease) is not dict or not lease:
        raise PermissionError("preview_v3_stock_custody_missing_stop")
    lease=dict(lease)
    envelope_path=cfg["state"]/"research-stock-approval.json"
    public_path=cfg["trust"]/"custodian.pub"
    for path in (envelope_path,public_path):
        _trusted_path(path)
    def inputs():
        return (_file_bytes(envelope_path,uid=0,limit=4096,private=True),
                _file_bytes(public_path,uid=0,limit=32,private=False))
    raw,key=inputs()
    try:
        row=_data_json(raw)
    except (UnicodeError,ValueError):
        raise PermissionError("preview_v3_stock_custody_shape") from None
    domain="eva-preview-v3-independent-stock-precommit/1"
    keys={"format","stock_sha256","sources_sha256","applicability_sha256","owner",
          "plan_sha256","expires_at"}
    if (type(row) is not dict or set(row)!={"statement","signature"}
            or canonical(row).encode()!=raw or type(row.get("statement")) is not dict):
        raise PermissionError("preview_v3_stock_custody_shape")
    statement=row["statement"]
    if (set(statement)!=keys or statement["format"]!=domain
            or not all(_hex(statement[k]) for k in ("stock_sha256","sources_sha256","applicability_sha256","plan_sha256"))
            or (statement["owner"],statement["plan_sha256"])!=(stop.get("owner"),stop.get("plan"))
            or statement["applicability_sha256"]!=request.get("applicability_sha256")
            or type(statement["expires_at"]) is not int or time()>=statement["expires_at"]):
        raise PermissionError("preview_v3_stock_custody_context")
    try:
        Ed25519PublicKey.from_public_bytes(key).verify(_signature(row["signature"]),
                                                       canonical(statement).encode())
    except (InvalidSignature,ValueError):
        raise PermissionError("preview_v3_stock_custody_signature") from None
    if stopped_lookup()!=lease or inputs()!=(raw,key):
        raise PermissionError("preview_v3_stock_custody_changed")
    stock,binding,inventory=approved_material(cfg,request=request,stop=stop,
        source_manifest=statement["sources_sha256"],approved_sha256=statement["stock_sha256"])
    if (stock["expires_at"]!=statement["expires_at"] or inputs()!=(raw,key)
            or stopped_lookup()!=lease or time()>=statement["expires_at"]):
        raise PermissionError("preview_v3_stock_custody_changed")
    return stock,binding,inventory
