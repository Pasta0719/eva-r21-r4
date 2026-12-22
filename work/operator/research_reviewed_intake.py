"""Native intake for an already independently approved disposable trial.

Consumes a fixed, protected inbox, not CLI paths or candidate data. No private
signing key is opened here. The external review remains the source of truth.
"""
from hashlib import sha256
import os
from pathlib import Path
from time import time

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from deployment_material import _data_json, _file_bytes
from eva.kernel import canonical, digest
from first_alternate_sequence import _require_existing_lock
from local_custody_bootstrap import _DIR
from research_exposure_join import verify
from research_founder_capture import match_review
from research_protected_placement import _approved, place_reviewed
from research_trial_preparation import _signature

INBOX = "v3-registration/preseal/approved-placement"
_DOMAIN = "eva-preview-v3-reviewed-placement-pin/1"
_SLOTS = ("draft", "begin", "rebuild", "finalize")


def _check_packet(receipt, placement, exposure, *, public, birth):
    try:
        row = _data_json(receipt)
        expected = {"format":_DOMAIN, "birth_sha256":digest(birth),
                    "placement_sha256":sha256(placement).hexdigest(),
                    "exposure_sha256":sha256(exposure).hexdigest()}
        if (set(row) != {"statement","signature"} or canonical(row).encode()!=receipt
                or row["statement"] != expected or len(public)!=32
                or sha256(public).hexdigest()!=birth["public_sha256"]):
            raise ValueError()
        Ed25519PublicKey.from_public_bytes(public).verify(
            _signature(row["signature"]),canonical(expected).encode())
        _approved(placement, expected["placement_sha256"])
    except (InvalidSignature, KeyError, TypeError, ValueError, RecursionError):
        raise PermissionError("preview_v3_intake_review_unproved") from None
    return row["statement"]["placement_sha256"]


def _empty_slots(cfg, parent, guard):
    """Provision only fresh exact names. Partial staging is not reused."""
    from eva.learning.preview_operator_host import _private_path
    from eva.perception.file_access import _linux_mounts
    from wsl_preview import _trusted_path
    private = cfg["private"]
    uid,gid = cfg["evaluator_uid"],cfg["evaluator_gid"]
    _private_path(private,evaluator=uid,owner=uid)
    _linux_mounts(private)
    _trusted_path(parent,directory=True)
    _linux_mounts(parent)
    batch=((parent,("draft","approval"),0,0),(private,tuple("v3-reg-"+s+"-out" for s in _SLOTS),uid,gid))
    if any(os.path.lexists(root/name) for root,names,_,_ in batch for name in names):
        raise PermissionError("preview_v3_intake_slot_exists")
    for root,names,owner,group in batch:
        fd=os.open(root,_DIR)
        try:
            if not os.path.samestat(os.fstat(fd),root.lstat()):
                raise PermissionError("preview_v3_intake_root_changed")
            for name in names:
                guard()
                os.mkdir(name,0o700,dir_fd=fd)
                child=os.open(name,_DIR,dir_fd=fd)
                try:
                    if os.listdir(child) or not os.path.samestat(os.fstat(child), (root/name).lstat()):
                        raise PermissionError("preview_v3_intake_slot_changed")
                    os.fchown(child,owner,group)
                    os.fchmod(child,0o700)
                    os.fsync(child)
                finally:
                    os.close(child)
                os.fsync(fd)
        finally:
            os.close(fd)


def stage_if_present(cfg,warm,*,lock_fd):
    """Connect the existing placement and exposure verifier to ordinary run."""
    from research_birth_report import read_transferred_birth
    from wsl_preview import _check_warm_pin, _idle, _research_stopped_lease, _role_uids, _trusted_path
    state=cfg["state"]
    inbox=state/INBOX
    if not os.path.lexists(inbox):
        return
    _require_existing_lock(cfg,lock_fd)
    _trusted_path(inbox,directory=True,private=True)
    if os.getuid()!=0 or os.geteuid()!=0 or not _idle(*_role_uids(cfg)):
        raise PermissionError("preview_v3_intake_not_stopped")
    found, profile = _check_warm_pin(cfg,founder=True), _check_warm_pin(cfg)
    live = _research_stopped_lease(cfg,profile)
    lease = live()
    if type(lease) is not dict or not lease:
        raise PermissionError("preview_v3_intake_not_stopped")
    lease=dict(lease)
    def read_birth():
        return read_transferred_birth(cfg,founder_pin=found,warm_pin=profile,include_transfer=True)
    born = read_birth()

    def read(path,limit,*,private=True):
        _trusted_path(path)
        return _file_bytes(path,uid=0,limit=limit,private=private)

    def packets():
        return (read(inbox/"review-pin.json",2048),read(inbox/"placement.json",170*1024),
                read(inbox/"exposure.json",4096), read(cfg["trust"]/"custodian.pub",32,private=False))
    bundle=packets()
    receipt,placement,exposure,public=bundle
    pin=_check_packet(receipt,placement,exposure,public=public,birth=born)
    statement=_data_json(exposure)["statement"]
    match_review(cfg,statement,born,public)

    def guard():
        _require_existing_lock(cfg,lock_fd)
        if (live()!=lease or not _idle(*_role_uids(cfg)) or read_birth()!=born or packets()!=bundle
                or live()!=lease):
            raise PermissionError("preview_v3_intake_binding_changed")
    def check_closure(*, stop, stock, inventory, stopped):
        guard()
        if stopped!=lease:
            raise PermissionError("preview_v3_intake_changed_stop")
        match_review(cfg,statement,born,public)
        return verify(exposure,public=public,birth=born,report=stop,lease=lease,stock=stock,
                      blind_inventory=inventory,now=time())

    def dossier():
        guard()
        return placement

    target=state/"research-exposure-approval.json"
    if os.path.lexists(target):
        raise PermissionError("preview_v3_intake_already_attempted")
    placed=place_reviewed(cfg,warm,lock_fd=lock_fd,read_reviewed=dossier,
                          independently_pinned_sha256=pin,check_closure=check_closure,
                          provision=lambda:_empty_slots(cfg,state/"v3-registration",guard))
    proof={"stop":placed["stop"],"stock":placed["stock"],"inventory":placed["blind_inventory"],"stopped":lease}
    checked=check_closure(**proof)
    fd=os.open(state,_DIR)
    try:
        if not os.path.samestat(os.fstat(fd),state.lstat()):
            raise PermissionError("preview_v3_intake_state_changed")
        guard()
        output=os.open(target.name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,
                       0o600,dir_fd=fd)
        with os.fdopen(output,"wb") as stream:
            ours=os.fstat(stream.fileno())
            try:
                os.fchmod(stream.fileno(),0o600)
                stream.write(exposure); stream.flush(); os.fsync(stream.fileno()); os.fsync(fd)
                if (_file_bytes(Path(f"/proc/self/fd/{fd}/{target.name}"),uid=0,limit=4096,private=True)!=exposure
                        or check_closure(**proof)!=checked):
                    raise PermissionError("preview_v3_intake_publication_changed")
            except BaseException:
                try:
                    actual=os.stat(target.name,dir_fd=fd,follow_symlinks=False)
                except FileNotFoundError:
                    pass
                else:
                    if os.path.samestat(ours,actual):
                        os.unlink(target.name,dir_fd=fd)
                        os.fsync(fd)
                raise
    finally:
        os.close(fd)
