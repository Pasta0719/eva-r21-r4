"""Publish an externally approved opaque v3 stock set; never issue authority."""
from contextlib import ExitStack
from hashlib import sha256
import os
from time import time
from types import SimpleNamespace

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from deployment_material import _data_json, _file_bytes
from eva.kernel import canonical
from eva.learning.method_lifecycle import _hex
from local_custody_bootstrap import _DIR, _publish
from research_blind_preflight import checked_inventory
from research_custody_approval import _stock_lease
from research_trial_preparation import _signature


def publish(cfg, *, lock_fd, stopped_lookup, request, stop, stock_raw, index_raw, approval_raw,
            independently_pinned_approval_sha256, pinned_custodian):
    """Accept only pre-signed, independently approved stock; no file/content synthesis.

    The role authenticating the input pin must be distinct from EVA. Expected
    blind files and exact draft cohort must already be supplied by independent
    custody; this hook does not open labels, create them, or publish a trial.
    """
    from first_alternate_sequence import _require_existing_lock
    from eva.perception.file_access import _linux_mounts
    from wsl_preview import _idle, _role_uids, _trusted_path

    if os.getuid()!=0 or os.geteuid()!=0:
        raise PermissionError("preview_stock_publish_needs_root")
    _require_existing_lock(cfg,lock_fd)
    lease=stopped_lookup()
    if (type(lease) is not dict or not lease or type(request) is not dict
            or request.get("format")!="eva-preview-research-enrollment-draft/3" or type(stop) is not dict
            or not _hex(independently_pinned_approval_sha256)
            or any(type(raw) is not bytes or not 1<=len(raw)<=limit for raw,limit in
                   ((stock_raw,4096),(index_raw,16384),(approval_raw,4096)))
            or sha256(approval_raw).hexdigest()!=independently_pinned_approval_sha256):
        raise PermissionError("preview_stock_publish_unpinned")
    lease=dict(lease)
    stock,index,packet=map(_data_json,(stock_raw,index_raw,approval_raw))
    if set(packet)!={"statement","signature"} or not isinstance(packet["statement"],dict):
        raise PermissionError("preview_stock_publish_bad_approval")
    statement=packet["statement"]
    if (set(statement)!={"format","stock_sha256","sources_sha256","applicability_sha256","owner",
                         "plan_sha256","expires_at"} or statement["format"]!="eva-preview-v3-independent-stock-precommit/1"
            or (statement["owner"],statement["plan_sha256"])!=(stop["owner"],stop["plan"])
            or (request["owner"],request["plan_hash"])!=(stop["owner"],stop["plan"])
            or statement["applicability_sha256"]!=request["applicability_sha256"]
            or statement["expires_at"]!=stock.get("expires_at")
            or pinned_custodian.revision!=stop["trust_revision"]):
        raise PermissionError("preview_stock_publish_wrong_scope")
    binding=_stock_lease(request,statement,stop,stock,statement["stock_sha256"])
    state,trust=cfg["state"],cfg["trust"]
    public=trust/"custodian.pub"
    for p in (state,trust):
        _trusted_path(p,directory=True)
        _linux_mounts(p)
    _trusted_path(public)
    key=_file_bytes(public,uid=0,limit=32,private=False)
    if key!=pinned_custodian.key:
        raise PermissionError("preview_stock_publish_changed_custodian")
    try:
        Ed25519PublicKey.from_public_bytes(key).verify(_signature(packet["signature"]),canonical(statement).encode())
    except (InvalidSignature,ValueError):
        raise PermissionError("preview_stock_publish_wrong_signature") from None
    scope=SimpleNamespace(owner=stop["owner"],plan_sha256=stop["plan"],
                          applicability_sha256=statement["applicability_sha256"])
    vault=state/"research-blind"
    frozen=checked_inventory(vault,index_raw,scope)  # metadata-only; verifies signed index
    names=("research-stock.json","scope-index.json","research-stock-approval.json")

    with ExitStack() as stack:
        pins={}
        def stamp(s): return s.st_dev,s.st_ino,s.st_uid,s.st_mode
        def opendir(path):
            fd=os.open(path,_DIR); stack.callback(os.close,fd)
            pins[path]=stamp(os.fstat(fd))
            return fd
        sfd,tfd=map(opendir,(state,trust))
        def current():
            _require_existing_lock(cfg,lock_fd)
            if (stopped_lookup()!=lease or not _idle(*_role_uids(cfg)) or time()>=binding["expires_at"]
                    or any(stamp(p.lstat())!=d for p,d in pins.items())
                    or _file_bytes(public,uid=0,limit=32,private=False)!=key
                    or checked_inventory(vault,index_raw,scope)!=frozen):
                raise PermissionError("preview_stock_publish_binding_changed")
        def occupied(fd,name):
            try:
                os.stat(name,dir_fd=fd,follow_symlinks=False)
            except FileNotFoundError:
                return False
            return True
        current()
        if any(occupied(fd,name) for fd,name in zip((sfd,tfd,sfd),names)):
            raise PermissionError("preview_stock_publish_existing_or_partial")
        _publish(sfd,names[0],stock_raw,0o600)
        current()
        _publish(tfd,names[1],index_raw,0o644)
        current()
        # The signed approval is the only commit marker. If the live check
        # fails on return, remove only our own inode; keep partial stock/index
        # for investigation and ensure the next call refuses replacement.
        fd=os.open(names[2],os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o600,dir_fd=sfd)
        with os.fdopen(fd,"wb") as out:
            ours=os.fstat(out.fileno())
            try:
                os.fchmod(out.fileno(),0o600)
                out.write(approval_raw); out.flush(); os.fsync(out.fileno()); os.fsync(sfd)
                current()
            except BaseException:
                if os.path.samestat(ours,os.stat(names[2],dir_fd=sfd,follow_symlinks=False)):
                    os.unlink(names[2],dir_fd=sfd); os.fsync(sfd)
                raise
    return binding
