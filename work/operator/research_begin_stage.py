"""Root-only, no-replace BEGIN staging from independently pinned v3 stock."""
from contextlib import ExitStack
from dataclasses import dataclass
import os
from pathlib import Path
from time import time

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from deployment_material import _data_json, _file_bytes
from eva.kernel import canonical, digest
from eva.learning.method_lifecycle import _hex
from local_custody_bootstrap import _DIR
from research_custody_approval import FORMAT, _bound_statement
from research_finalize_stage import _move, _pinned, _put
from research_registration_entry import _FORMAT
from research_registration_sandbox import _BEGIN
from research_stock_precommit import approved_material_from_custody
from research_trial_preparation import _signature


@dataclass(frozen=True)
class BeginInputs:
    request: dict
    admission: str
    cohort_pin: tuple


def stage_begin(cfg, *, lock_fd, stopped_lookup, stopped_report, pinned_custodian,
                approved_cohort_pin, reservation):
    """Move the exact approved, independently sealed cohort without reading labels.

    Caller authenticated its file identity/hash from protected material packing,
    root custody and original closed profile. reservation was set by the root
    supervisor, not the nominated plan. Only full durable staging returns a
    commitment. A refusal never cleans up or restages a partial directory.
    """
    from first_alternate_sequence import _require_existing_lock
    from eva.perception.file_access import _linux_mounts
    from wsl_preview import _idle, _role_uids, _trusted_path

    if os.getuid()!=0 or os.geteuid()!=0:
        raise PermissionError("preview_v3_begin_stage_requires_root")
    _require_existing_lock(cfg,lock_fd)
    lease=stopped_lookup()
    if (type(lease) is not dict or not lease or type(stopped_report) is not dict
            or type(reservation) is not dict or set(reservation)!={"nonce","deadline","expires_at"}
            or not _hex(reservation["nonce"]) or type(reservation["deadline"]) is not int
            or not 1<=reservation["deadline"]<=720 or type(reservation["expires_at"]) is not int
            or not time()<reservation["expires_at"]<=time()+2*reservation["deadline"]+1200
            or not _idle(*_role_uids(cfg))):
        raise PermissionError("preview_v3_begin_stage_unproved_inputs")
    lease,stop,reserved=map(dict,(lease,stopped_report,reservation))
    uid,gid=cfg["evaluator_uid"],cfg["evaluator_gid"]
    parent=cfg["state"]/"v3-registration"
    private=parent/"draft"
    approval=parent/"approval"
    for p in (parent,private,approval):
        _trusted_path(p,directory=True)
        _linux_mounts(p)
    public=cfg["trust"]/"custodian.pub"
    _trusted_path(public)

    def guard():
        _require_existing_lock(cfg,lock_fd)
        if (stopped_lookup()!=lease or stopped_report!=stop or reservation!=reserved
                or time()>=reserved["expires_at"] or not _idle(*_role_uids(cfg))
                or _file_bytes(public,uid=0,limit=32,private=False)!=pinned_custodian.key):
            raise PermissionError("preview_v3_begin_stage_live_binding_lost")

    with ExitStack() as stack:
        directories={}
        def stamp(s):
            return s.st_dev,s.st_ino,s.st_uid,s.st_gid,s.st_mode
        def open_dir(path):
            fd=os.open(path,_DIR); stack.callback(os.close,fd)
            pin=stamp(os.fstat(fd))
            if stamp(path.lstat())!=pin:
                raise PermissionError("preview_v3_begin_stage_directory_changed")
            directories[path]=pin
            return fd
        pfd,dfd,afd=map(open_dir,(parent,private,approval))
        try:
            os.stat("begin",dir_fd=pfd,follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise FileExistsError("preview_v3_begin_stage_already_attempted")
        if len({v[0] for v in directories.values()})!=1:
            raise PermissionError("preview_v3_begin_stage_cross_filesystem")
        def named(fd,name,who,limit):
            return _file_bytes(Path(f"/proc/self/fd/{fd}/{name}"),uid=who,limit=limit,private=True)
        guard()
        approved_raw=named(afd,"research-custody.json",0,131072)
        request_raw=named(dfd,"custody.request.json",uid,131072)
        packet,request=map(_data_json,(approved_raw,request_raw))
        if (set(packet)!={"format","request","attestation"} or packet["format"]!=FORMAT
                or packet["request"]!=request or stop["trust_revision"]!=pinned_custodian.revision):
            raise PermissionError("preview_v3_begin_stage_approval_changed")
        att=packet["attestation"]
        if type(att) is not dict or set(att)!={"statement","signature"} or type(att["statement"]) is not dict:
            raise PermissionError("preview_v3_begin_stage_approval_changed")
        statement=att["statement"]
        projection={"format":"eva-preview-unsigned-enrollment/1","kind":"custody",
                    "signable_utf8":canonical(statement),
                    "draft":{"statement":statement,"status":"unsigned_research_draft"}}
        _bound_statement(request,projection,stop,request["applicability_sha256"])
        try:
            Ed25519PublicKey.from_public_bytes(pinned_custodian.key).verify(
                _signature(att["signature"]),canonical(statement).encode())
        except (InvalidSignature,ValueError):
            raise PermissionError("preview_v3_begin_stage_approval_signature") from None
        def read_stock():
            return approved_material_from_custody(cfg,request=request,stop=stop,stopped_lookup=stopped_lookup)
        frozen=read_stock()
        stock=frozen[0]
        if stock["sources_sha256"]!=statement["sources_sha256"] or stock["expires_at"]<reserved["expires_at"]:
            raise PermissionError("preview_v3_begin_stage_stock_scope_or_expiry")
        wire={"format":_FORMAT,"stage":_BEGIN,"owner":request["owner"],"cohort_sha256":request["cohort_sha256"],
              "applicability_sha256":request["applicability_sha256"],"approval_sha256":digest(packet),
              "custodian_revision":pinned_custodian.revision,**reserved}

        def current():
            guard()
            if (any(stamp(p.lstat())!=v for p,v in directories.items()) or read_stock()!=frozen
                    or named(afd,"research-custody.json",0,131072)!=approved_raw
                    or named(dfd,"custody.request.json",uid,131072)!=request_raw):
                raise PermissionError("preview_v3_begin_stage_protected_input_changed")

        _pinned(dfd,"cohort.sqlite",uid,approved_cohort_pin,0o400,32*1024*1024)
        current()
        os.mkdir("begin",0o700,dir_fd=pfd)
        bfd=open_dir(parent/"begin")
        for name,body in (("request.json",canonical(wire).encode()),("custody-approval.json",approved_raw),
                          ("custodian.pub",pinned_custodian.key)):
            _put(bfd,name,body,uid,gid)
        current()
        _pinned(dfd,"cohort.sqlite",uid,approved_cohort_pin,0o400,32*1024*1024)
        _move(dfd,bfd,"cohort.sqlite")
        cohort_pin=_pinned(bfd,"cohort.sqlite",uid,approved_cohort_pin,0o400,32*1024*1024,relocated=True)
        for fd in (dfd,bfd,pfd):
            os.fsync(fd)
        current()
        try:
            os.fchmod(bfd,0o711)
            directories[parent/"begin"]=stamp(os.fstat(bfd))
            os.fsync(bfd); os.fsync(pfd)
            current()
        except BaseException:
            os.fchmod(bfd,0o700)
            os.fsync(bfd); os.fsync(pfd)
            raise
        return BeginInputs(wire,digest([_BEGIN,lease,wire,frozen[1]["stock_sha256"],cohort_pin]),cohort_pin)
