"""Stopped root supervisor's one-way staging of exact v3 FINAL inputs."""
from contextlib import ExitStack
import ctypes
import os
from pathlib import Path
import stat
from time import time

from deployment_material import _coordinates, _data_json, _file_bytes
from eva.kernel import canonical, digest
from local_custody_bootstrap import _DIR
from research_begin_publication import read_begin
from research_registration_sandbox import _BEGIN, _FINAL
from research_trial_preparation import authenticate_research_parent


def _stamp(s):
    return s.st_dev,s.st_ino,s.st_mtime_ns,s.st_size,s.st_ctime_ns


def _pinned(fd,name,uid,idx,mode,limit,*,relocated=False):
    s=os.stat(name,dir_fd=fd,follow_symlinks=False)
    pin=_stamp(s)
    if (type(idx) is not tuple or len(idx)!=5 or (pin[:4]!=idx[:4] if relocated else pin!=idx)
            or not stat.S_ISREG(s.st_mode) or s.st_uid!=uid or s.st_nlink!=1
            or stat.S_IMODE(s.st_mode)!=mode or not 1<=s.st_size<=limit):
        raise PermissionError("preview_v3_final_stage_sealed_inode_changed")
    return pin


def _move(src,dst,name):
    """Atomic no-replace move, never prefaced by opening the sensitive file."""
    call=_rename_noreplace()
    if call(src,os.fsencode(name),dst,os.fsencode(name),1)!=0:
        raise PermissionError("preview_v3_final_stage_move_refused")


def _rename_noreplace():
    try:
        call=ctypes.CDLL(None,use_errno=True).renameat2
    except AttributeError:
        raise PermissionError("preview_v3_final_stage_native_rename_unavailable") from None
    call.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint]
    call.restype=ctypes.c_int
    return call


def _put(fd,name,body,uid,gid):
    child=os.open(name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o400,dir_fd=fd)
    with os.fdopen(child,"wb") as f:
        os.fchown(f.fileno(),uid,gid)
        os.fchmod(f.fileno(),0o400)
        f.write(body); f.flush(); os.fsync(f.fileno())


def stage_final(cfg, *, lock_fd, stopped_lookup, begin, rebuilt,
                detached_outer, pinned_custodian, authorize_final):
    """Stage only a separately authorized outer under the same immutable stop.

    authorize_final reauthenticates original frozen stock, reserved coordinates
    and current custody, and returns an unchanged independent commitment. It
    must not authorize by copying from BEGIN or from any partially staged path.
    Returns public binding + final cohort/signer *metadata*, never key bytes.
    """
    from first_alternate_sequence import _require_existing_lock
    from eva.learning.method_lifecycle import _hex
    from eva.learning.preview_operator_host import _private_path
    from eva.perception.file_access import _linux_mounts
    from wsl_preview import _idle, _role_uids, _trusted_path

    from research_begin_stage import BeginInputs
    from research_rebuild_stage import Rebuilt
    if os.getuid()!=0 or os.geteuid()!=0 or type(begin) is not BeginInputs or type(rebuilt) is not Rebuilt:
        raise PermissionError("preview_v3_final_stage_rebuild_required")
    begin_request,begin_admission,approved_cohort_pin=begin.request,begin.admission,rebuilt.cohort_pin
    if begin_request.get("stage")!=_BEGIN:
        raise PermissionError("preview_v3_final_stage_requires_root")
    _require_existing_lock(cfg,lock_fd)
    lease=stopped_lookup()
    def stopped():
        _require_existing_lock(cfg,lock_fd)
        return (type(lease) is dict and bool(lease) and stopped_lookup()==lease
                and _idle(*_role_uids(cfg)) and time()<begin_request["expires_at"])
    if not stopped():
        raise PermissionError("preview_v3_final_stage_unstopped")
    lease=dict(lease)
    parent=cfg["state"]/"v3-registration"
    _trusted_path(parent,directory=True)
    if os.path.lexists(parent/"finalize"):
        raise FileExistsError("preview_v3_final_stage_already_attempted")
    stage,ready,signer_pin=read_begin(cfg,request=begin_request,lock_fd=lock_fd,stopped_lookup=stopped_lookup)
    request,_=_coordinates(stage["spec"])
    outer,_,_,_=authenticate_research_parent({**stage["spec"],"research_scope":detached_outer},
                                               request,pinned_custodian)
    admission=authorize_final(lease,request,detached_outer,ready)
    if (outer!=stage["outer"] or outer!=rebuilt.outer or not _hex(admission) or not stopped()
            or ready["stage_sha256"]!=digest(stage)):
        raise PermissionError("preview_v3_final_stage_detached_approval_mismatch")

    final_request={**begin_request,"stage":_FINAL,"stage_sha256":digest(stage),
                   "outer_sha256":digest(detached_outer)}
    uid,gid=cfg["evaluator_uid"],cfg["evaluator_gid"]
    begin=parent/"begin"
    output=cfg["private"]/"v3-reg-begin-out"
    rebuild=parent/"rebuild"
    rebuild_out=cfg["private"]/"v3-reg-rebuild-out"
    for p in (parent,begin,rebuild):
        _trusted_path(p,directory=True)
    _private_path(output,evaluator=uid,owner=uid)
    _private_path(rebuild_out,evaluator=uid,owner=uid)
    for p in (begin,output,parent,rebuild,rebuild_out):
        _linux_mounts(p)

    def check():
        if not stopped() or authorize_final(lease,request,detached_outer,ready)!=admission:
            raise PermissionError("preview_v3_final_stage_live_binding_lost")

    with ExitStack() as stack:
        dirs={}
        def dir_pin(s):
            return s.st_dev,s.st_ino,s.st_uid,s.st_gid,s.st_mode
        def open_dir(p):
            fd=os.open(p,_DIR)
            stack.callback(os.close,fd)
            meta=dir_pin(os.fstat(fd))
            if dir_pin(p.lstat())!=meta:
                raise PermissionError("preview_v3_final_stage_directory_changed")
            dirs[p]=meta
            return fd
        pfd,bfd,ofd,qfd,rfd=map(open_dir,(parent,begin,output,rebuild,rebuild_out))
        def current():
            check()
            output_stat=os.fstat(rfd)
            output_pin=((output_stat.st_dev,output_stat.st_ino,output_stat.st_mode,output_stat.st_uid,output_stat.st_gid),
                        tuple(sorted(_linux_mounts(rebuild_out))))
            expected={"format":"eva-preview-v3-rebuild-result/1","stage_sha256":digest(stage),
                      "binding_sha256":rebuild_request["rebuild_binding_sha256"],"outer_sha256":digest(outer)}
            if (output_pin!=rebuilt.output_pin or set(os.listdir(rfd))!={"rebuilt.json"}
                    or expected!=rebuilt.proof or source(rfd,"rebuilt.json",8192)!=canonical(expected).encode()
                    or source(qfd,"request.json",8192)!=canonical(rebuild_request).encode()):
                raise PermissionError("preview_v3_final_stage_rebuild_changed")
            if any(dir_pin(p.lstat())!=s for p,s in dirs.items()):
                raise PermissionError("preview_v3_final_stage_directory_changed")
        if len({s[0] for s in dirs.values()})!=1:
            raise PermissionError("preview_v3_final_stage_cross_filesystem")
        def source(fd,name,limit):
            return _file_bytes(Path(f"/proc/self/fd/{fd}/{name}"),uid=uid,limit=limit,private=True)
        from research_registration_sandbox import _REBUILD
        rebuild_request=_data_json(source(qfd,"request.json",8192))
        if (rebuild_request!={**begin_request,"stage":_REBUILD,"stage_sha256":digest(stage),
                             "rebuild_binding_sha256":rebuild_request.get("rebuild_binding_sha256")}
                or not _hex(rebuild_request.get("rebuild_binding_sha256"))
                or rebuilt.admit!=digest([_REBUILD,lease,rebuild_request,approved_cohort_pin,begin_admission])
                or os.path.lexists(begin/"cohort.sqlite")):
            raise PermissionError("preview_v3_final_stage_rebuild_changed")
        approval=source(bfd,"custody-approval.json",131072)
        if (_data_json(source(bfd,"request.json",8192))!=begin_request
                or digest(_data_json(approval))!=begin_request["approval_sha256"]
                or source(bfd,"custodian.pub",32)!=pinned_custodian.key
                or _data_json(source(ofd,"stage.json",131072))!=stage):
            raise PermissionError("preview_v3_final_stage_changed_source")
        _pinned(qfd,"cohort.sqlite",uid,approved_cohort_pin,0o400,32*1024*1024)
        if _pinned(ofd,"reserved-evaluator.ed25519",uid,signer_pin,0o600,32)[3]!=32:
            raise PermissionError("preview_v3_final_stage_bad_signer_size")
        current()
        _rename_noreplace()
        # This directory is intentionally never replaced, cleaned up or
        # auto-retried after refusal; only a complete live stage returns proof.
        os.mkdir("finalize",0o700,dir_fd=pfd)
        ffd=open_dir(parent/"finalize")
        for name,body in (("request.json",canonical(final_request).encode()),("custody-approval.json",approval),
                          ("custodian.pub",pinned_custodian.key),("stage.json",canonical(stage).encode()),
                          ("detached-outer.json",canonical(detached_outer).encode())):
            _put(ffd,name,body,uid,gid)
        current()
        _pinned(qfd,"cohort.sqlite",uid,approved_cohort_pin,0o400,32*1024*1024)
        _move(qfd,ffd,"cohort.sqlite")
        final_cohort_pin=_pinned(ffd,"cohort.sqlite",uid,approved_cohort_pin,0o400,32*1024*1024,relocated=True)
        current()
        _pinned(ofd,"reserved-evaluator.ed25519",uid,signer_pin,0o600,32)
        _move(ofd,ffd,"reserved-evaluator.ed25519")
        _pinned(ffd,"reserved-evaluator.ed25519",uid,signer_pin,0o600,32,relocated=True)
        os.chmod("reserved-evaluator.ed25519",0o400,dir_fd=ffd,follow_symlinks=False)
        final_signer_pin=_pinned(ffd,"reserved-evaluator.ed25519",uid,signer_pin,0o400,32,relocated=True)
        for fd in (qfd,ofd,ffd,pfd):
            os.fsync(fd)
        current()
        # The evaluator enters bwrap as its reserved unprivileged UID. Allow
        # traversal only after a complete stage; listing remains root-only.
        try:
            os.fchmod(ffd,0o711)
            dirs[parent/"finalize"]=dir_pin(os.fstat(ffd))
            os.fsync(ffd)
            os.fsync(pfd)
            current()
        except BaseException:
            os.fchmod(ffd,0o700)
            os.fsync(ffd)
            raise
        return admission, final_cohort_pin, final_signer_pin
