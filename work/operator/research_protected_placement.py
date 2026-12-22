"""Internal placement coordinator for independently approved v3 stock.

No candidate selection, source construction, signing, authority activation or
public CLI. All expected pins come from the protected independent producer.
"""
from hashlib import sha256
import os
from pathlib import Path
from time import time
from types import SimpleNamespace

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from deployment_material import _data_json, _file_bytes
from enrollment_entry import _RESEARCH_V3, _check_research_draft
from eva.kernel import canonical, digest
from eva.learning.independent_source_custody import Authority
from eva.learning.method_lifecycle import _hex
from first_alternate_sequence import _require_existing_lock
from local_custody_bootstrap import _DIR, _publish
from research_birth_report import read_transferred_birth
from research_blind_preflight import checked_exact_inventory
from research_blind_stage import stage_reviewed_blind
from research_cohort_stage import _checked_manifest, stage_reviewed_cohort
from research_custody_approval import _stock_lease
from research_finalize_stage import _put
from research_origin_intake_host import read_stopped_inventory
from research_origin_report import FIELDS, INVENTORY, ITEM
from research_stock_publication import publish
from research_trial_preparation import _signature

FORMAT="eva-preview-reviewed-protected-placement/1"
_FIELDS={"format","request_json","stock_json","index_json","approval_json",
         "expected_pack_sha256","expected_inventory_sha256"}


def _approved(raw,pin):
    if (type(raw) is not bytes or not 1<=len(raw)<=170*1024 or not _hex(pin)
            or sha256(raw).hexdigest()!=pin):
        raise PermissionError("preview_v3_placement_independent_pin_required")
    row=_data_json(raw)
    if (row.keys()!=_FIELDS or row["format"]!=FORMAT
            or not all(_hex(row[k]) for k in ("expected_pack_sha256","expected_inventory_sha256"))):
        raise PermissionError("preview_v3_placement_bad_receipt")
    packets=[]
    for k,limit in (("request_json",131072),("stock_json",4096),("index_json",16384),("approval_json",4096)):
        value=row[k]
        if type(value) is not str or not 1<=len(value)<=limit:
            raise PermissionError("preview_v3_placement_packet_bounds")
        packet=value.encode()
        if not 1<=len(packet)<=limit:
            raise PermissionError("preview_v3_placement_packet_bounds")
        _data_json(packet)
        packets.append(packet)
    return row,tuple(packets)


def _exact_origin(inventory, request, birth):
    """Corroborate independently approved coordinates, never pick an item."""
    if (type(inventory) is not dict or inventory.keys()!=(FIELDS-ITEM)|{"format","request_sha256","items"}
            or inventory["format"]!=INVENTORY or inventory["owner"]!=request["owner"]
            or inventory["owner"]!=birth["owner"] or inventory["trust_revision"]!=birth["revision"]):
        raise PermissionError("preview_v3_placement_wrong_origin")
    target={"submission_key":request["submission_key"],
            "submission_sha256":request["pinned_submission_sha256"],"plan":request["plan_hash"]}
    if type(inventory["items"]) is not list or inventory["items"].count(target)!=1:
        raise PermissionError("preview_v3_placement_no_exact_approved_submission")
    return {**{k:inventory[k] for k in FIELDS-ITEM},**target}


def _verify_stock(request, stock, index, approval, public, stop):
    from prospective_enrollment_coordinates import checked_index

    if (type(approval) is not dict or approval.keys()!={"statement","signature"}
            or type(approval["statement"]) is not dict or len(public)!=32):
        raise PermissionError("preview_v3_placement_bad_stock_signature")
    body=approval["statement"]
    wanted={"format":"eva-preview-v3-independent-stock-precommit/1","stock_sha256":digest(stock),
            "sources_sha256":stock.get("sources_sha256"),
            "applicability_sha256":request["applicability_sha256"],
            "owner":stop["owner"],"plan_sha256":stop["plan"],"expires_at":stock.get("expires_at")}
    if body!=wanted:
        raise PermissionError("preview_v3_placement_bad_stock_scope")
    try:
        Ed25519PublicKey.from_public_bytes(public).verify(_signature(approval["signature"]),canonical(body).encode())
    except (InvalidSignature,ValueError):
        raise PermissionError("preview_v3_placement_bad_stock_signature") from None
    lease=_stock_lease(request,body,stop,stock,wanted["stock_sha256"])
    checked_index(index,independently_pinned_sha256=request["applicability_sha256"],
                  owner=stop["owner"],plan=stop["plan"],retained_components=())
    return lease


def _reviewed_pack(cfg, manifest, request):
    """Recheck independently pinned pack coordinates before signing or moving."""
    from eva.learning.preview_operator_host import _private_path
    uid=cfg["evaluator_uid"]
    packed=cfg["private"]/"drafts"
    _private_path(packed,evaluator=uid,owner=uid)
    pack=_checked_manifest(_file_bytes(packed/"trial.pack.json",uid=uid,limit=65536,private=True),
                           manifest["expected_pack_sha256"],request["cohort_sha256"])
    if (type(request["group_description"]) is not dict
            or request["group_description"].get("groups")!=pack["groups"]):
        raise PermissionError("preview_v3_placement_wrong_packed_groups")
    return pack


def place_reviewed(cfg,warm,*,lock_fd,read_reviewed,independently_pinned_sha256,check_closure=None,provision=None):
    """Under the one existing deployment lock; return placement evidence only.

    Never derive independently_pinned_sha256 from read_reviewed. A failed or
    partial placement cannot retry or overwrite the disposable deployment.
    Exposure closure is a separate prerequisite to ordinary run.
    """
    from eva.perception.file_access import _linux_mounts
    from wsl_preview import _check_warm_pin, _idle, _research_stopped_lease, _role_uids, _trusted_path

    if os.getuid()!=0 or os.geteuid()!=0 or not callable(read_reviewed):
        raise PermissionError("preview_v3_placement_root_required")
    _require_existing_lock(cfg,lock_fd)
    raw=read_reviewed()
    manifest,packets=_approved(raw,independently_pinned_sha256)
    request_raw,stock_raw,index_raw,approval_raw=packets
    request,stock,index,approval=map(_data_json,packets)
    if request.get("format")!=_RESEARCH_V3:
        raise PermissionError("preview_v3_placement_wrong_request")
    _check_research_draft("custody",request)
    warm_pin=_check_warm_pin(cfg)
    native=_research_stopped_lease(cfg,warm_pin)
    lease=native()
    uids=_role_uids(cfg)
    if type(lease) is not dict or not lease or not _idle(*uids):
        raise PermissionError("preview_v3_placement_requires_clean_stop")
    lease=dict(lease)
    def birth():
        return read_transferred_birth(cfg,founder_pin=_check_warm_pin(cfg,founder=True),
                                      warm_pin=warm_pin,include_transfer=True)
    born=birth()
    anchor=cfg["trust"]/"custodian.pub"
    def pub():
        _trusted_path(anchor)
        return _file_bytes(anchor,uid=0,limit=32,private=False)
    public=pub()
    if sha256(public).hexdigest()!=born["public_sha256"]:
        raise PermissionError("preview_v3_placement_custodian_changed")
    inventory=read_stopped_inventory(cfg,warm,lock_fd=lock_fd)
    stop=_exact_origin(inventory,request,born)
    custody=Authority(public,stop["trust_revision"])
    authorized=_verify_stock(request,stock,index,approval,public,stop)
    def current():
        _require_existing_lock(cfg,lock_fd)
        return (lease if _idle(*uids) and native()==lease and birth()==born and pub()==public
                and read_reviewed()==raw and time()<authorized["expires_at"] and native()==lease else None)
    if current() is None:
        raise PermissionError("preview_v3_placement_lost_stop")
    uid,gid=cfg["evaluator_uid"],cfg["evaluator_gid"]
    draft=cfg["state"]/"v3-registration"/"draft"
    source=cfg["state"]/"v3-registration"/"preseal"/"research-blind"
    _reviewed_pack(cfg,manifest,request)
    scope=SimpleNamespace(owner=stop["owner"],plan_sha256=stop["plan"],
                          applicability_sha256=request["applicability_sha256"])
    premove=checked_exact_inventory(source,index_raw,scope)
    if digest(premove)!=manifest["expected_inventory_sha256"]:
        raise PermissionError("preview_v3_placement_wrong_preseal")
    if check_closure is not None:
        check_closure(stop=stop,stock=stock,inventory=premove,stopped=lease)
    for p in (cfg["state"]/"research-blind",cfg["state"]/"research-stock.json",
              cfg["state"]/"research-stock-approval.json",cfg["trust"]/"scope-index.json",
              cfg["state"]/"research-exposure-approval.json"):
        if os.path.lexists(p):
            raise PermissionError("preview_v3_placement_already_attempted")
    if provision is not None:
        if check_closure is None or current() is None:
            raise PermissionError("preview_v3_placement_unproved_provision")
        provision()
    _trusted_path(draft,directory=True)
    draft_mounts=tuple(sorted(_linux_mounts(draft)))
    precommit={"format":"eva-preview-bound-research-precommit/1","index":index,
               "pin":request["applicability_sha256"],"retained_components":[]}
    fd=os.open(draft,_DIR)
    try:
        def pinned_dir():
            return (os.path.samestat(os.fstat(fd),draft.lstat())
                    and tuple(sorted(_linux_mounts(draft)))==draft_mounts)
        if not pinned_dir() or os.listdir(fd) or current() is None:
            raise PermissionError("preview_v3_placement_draft_not_fresh")
        _put(fd,"custody.request.json",request_raw,uid,gid)
        _publish(fd,"research-precommit.json",canonical(precommit).encode(),0o444)
        os.fsync(fd)
        if not pinned_dir() or current() is None:
            raise PermissionError("preview_v3_placement_draft_changed")
        a=stage_reviewed_cohort(cfg,lock_fd=lock_fd,stopped_lookup=current,
                               expected_pack_sha256=manifest["expected_pack_sha256"],
                               expected_cohort_sha256=request["cohort_sha256"])
        b=stage_reviewed_blind(cfg,lock_fd=lock_fd,stopped_lookup=current,index_raw=index_raw,scope=scope,
                              expected_inventory_sha256=manifest["expected_inventory_sha256"],
                              expires_at=authorized["expires_at"])
        from research_finalize_stage import _pinned
        def placed():
            return (current()==lease and pinned_dir()
                    and _pinned(fd,"cohort.sqlite",uid,a,0o400,32*1024*1024)==a
                    and _file_bytes(Path(f"/proc/self/fd/{fd}/custody.request.json"),uid=uid,limit=131072,
                                    private=True)==request_raw
                    and _file_bytes(Path(f"/proc/self/fd/{fd}/research-precommit.json"),uid=0,limit=24576,
                                    private=False)==canonical(precommit).encode()
                    and checked_exact_inventory(cfg["state"]/"research-blind",index_raw,scope)==b)
        if not placed() or b!=premove:
            raise PermissionError("preview_v3_placement_not_retained")
        binding=publish(cfg,lock_fd=lock_fd,stopped_lookup=lambda:lease if placed() else None,
                        request=request,stop=stop,stock_raw=stock_raw,index_raw=index_raw,
                        approval_raw=approval_raw,independently_pinned_approval_sha256=sha256(approval_raw).hexdigest(),
                        pinned_custodian=custody)
        if binding!=authorized or not placed():
            raise PermissionError("preview_v3_placement_publication_changed")
        return {"stop":stop,"cohort_pin":a,"blind_inventory":b,"stock":stock,"binding":binding}
    finally:
        os.close(fd)
