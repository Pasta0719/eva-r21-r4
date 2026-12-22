"""Stopped-root keyless reconstruction of exact authorized v3 BEGIN coordinates."""
from dataclasses import dataclass
from contextlib import ExitStack
import os
from pathlib import Path
from time import time

from deployment_material import _data_json, _file_bytes
from eva.kernel import canonical, digest
from eva.learning.independent_method_outcome_receipt import ROLE, EvaluatorAuthority, _authority_shape
from local_custody_bootstrap import _DIR
from research_begin_publication import read_begin
from research_begin_stage import BeginInputs
from research_finalize_stage import _move, _pinned, _put
from research_registration_sandbox import _BEGIN, _REBUILD, _layout, _supervise_registration
from research_stock_precommit import approved_material_from_custody
from wsl_warm_launch import _trusted_path


@dataclass(frozen=True)
class Rebuilt:
    outer: dict
    proof: dict
    cohort_pin: tuple
    admit: str
    output_pin: tuple


def run_rebuild(cfg, warm, *, lock_fd, stopped_lookup, begin, stopped_report, pinned_custodian):
    from first_alternate_sequence import _require_existing_lock
    from wsl_preview import _idle, _role_uids
    from eva.learning.preview_operator_host import _private_path
    from eva.perception.file_access import _linux_mounts

    if os.getuid()!=0 or os.geteuid()!=0 or type(begin) is not BeginInputs:
        raise PermissionError("preview_v3_rebuild_root_required")
    _require_existing_lock(cfg,lock_fd)
    stop=stopped_lookup()
    uids=_role_uids(cfg)
    uid,gid=cfg["evaluator_uid"],cfg["evaluator_gid"]
    if type(stop) is not dict or not stop or not _idle(*uids):
        raise PermissionError("preview_v3_rebuild_stop_required")
    stop=dict(stop)
    report=_data_json(canonical(stopped_report).encode())
    wire=_data_json(canonical(begin.request).encode())
    stage,ready,key=read_begin(cfg,request=wire,lock_fd=lock_fd,stopped_lookup=stopped_lookup)
    role=EvaluatorAuthority(bytes.fromhex(ready["public_key"]),ready["revision"],ROLE)
    if (not _authority_shape(role) or role.public_key==pinned_custodian.key
            or role.revision==pinned_custodian.revision or wire["custodian_revision"]!=pinned_custodian.revision):
        raise PermissionError("preview_v3_rebuild_roles_unproved")
    src,_,srcout=_layout(cfg,_BEGIN)
    phase,_,output=_layout(cfg,_REBUILD)
    for p in (src,phase.parent):
        _trusted_path(p,directory=True)
    anchors=cfg["trust"]/"custodian.pub"
    _trusted_path(anchors)
    _private_path(srcout,evaluator=uid,owner=uid)
    _trusted_path(cfg["private"],leaf_uid=uid,private=True,directory=True)
    if os.path.lexists(phase) or os.path.lexists(output):
        raise PermissionError("preview_v3_rebuild_already_attempted")

    # Keyless probe precedes creation, movement, or traversal of any stage.
    warm.preflight()
    with ExitStack() as stack:
        dirs={}
        def stamp(s):
            return (s.st_dev,s.st_ino,s.st_mode,s.st_uid,s.st_gid)
        def open_dir(p):
            fd=os.open(p,_DIR)
            stack.callback(os.close,fd)
            frozen=stamp(os.fstat(fd))
            if stamp(p.lstat())!=frozen:
                raise PermissionError("preview_v3_rebuild_directory_changed")
            dirs[p]=(frozen,tuple(sorted(_linux_mounts(p))))
            return fd
        bfd,pfd,ofd,private_fd=map(open_dir,(src,phase.parent,srcout,cfg["private"]))
        from matched_later_dispatch import _new_owned_dir
        if stopped_lookup()!=stop or not _idle(*uids):
            raise PermissionError("preview_v3_rebuild_stop_required")
        new=_new_owned_dir(private_fd,output.name,uid,gid)
        stack.callback(os.close,new)
        output_inode=_private_path(output,evaluator=uid,owner=uid)
        if (os.fstat(new).st_dev,os.fstat(new).st_ino)!=output_inode:
            raise PermissionError("preview_v3_rebuild_output_inode_changed")
        rfd=open_dir(output)
        if len({row[0][0] for row in dirs.values()})!=1:
            raise PermissionError("preview_v3_rebuild_cross_filesystem")
        def read(fd,name,cap):
            return _file_bytes(Path(f"/proc/self/fd/{fd}/{name}"),uid=uid,limit=cap,private=True)
        approval=read(bfd,"custody-approval.json",131072)
        approved=_data_json(approval)
        def material():
            return approved_material_from_custody(cfg,request=approved["request"],stop=report,
                                                 stopped_lookup=stopped_lookup)
        frozen=material()
        stock,binding,_=frozen
        if (wire["stage"]!=_BEGIN or digest(approved)!=wire["approval_sha256"]
                or begin.admission!=digest([_BEGIN,stop,wire,binding["stock_sha256"],begin.cohort_pin])
                or stock["cohort_sha256"]!=wire["cohort_sha256"]
                or stock["applicability_sha256"]!=wire["applicability_sha256"]
                or stock["expires_at"]<wire["expires_at"]):
            raise PermissionError("preview_v3_rebuild_begin_admission_changed")

        def live():
            _require_existing_lock(cfg,lock_fd)
            try:
                return (stopped_lookup()==stop and _idle(cfg["cold_uid"],cfg["founder_uid"])
                        and time()<wire["expires_at"] and begin.request==wire and stopped_report==report
                        and all((stamp(p.lstat()),tuple(sorted(_linux_mounts(p))))==s for p,s in dirs.items())
                        and _data_json(read(bfd,"request.json",8192))==wire
                        and read(bfd,"custody-approval.json",131072)==approval
                        and read(bfd,"custodian.pub",32)==pinned_custodian.key
                        and _file_bytes(anchors,uid=0,limit=32,private=False)==pinned_custodian.key
                        and _data_json(read(ofd,"stage.json",131072))==stage
                        and _data_json(read(ofd,"evaluator-begin-ready.json",4096))==ready
                        and _pinned(ofd,"reserved-evaluator.ed25519",uid,key,0o600,32)==key
                        and material()==frozen)
            except (OSError,ValueError,TypeError,KeyError):
                return False
        _pinned(bfd,"cohort.sqlite",uid,begin.cohort_pin,0o400,32*1024*1024)
        if not live() or not _idle(*uids):
            raise PermissionError("preview_v3_rebuild_begin_no_longer_live")
        rec={"format":"eva-preview-v3-rebuild-binding/1","stop":report,"stock":stock,
             "stock_sha256":binding["stock_sha256"],
             "evaluator":{"public_key":ready["public_key"],"revision":ready["revision"]}}
        request={**wire,"stage":_REBUILD,"stage_sha256":digest(stage),"rebuild_binding_sha256":digest(rec)}
        os.mkdir(phase.name,0o700,dir_fd=pfd)
        qfd=open_dir(phase)
        for name,data in (("request.json",canonical(request).encode()),("custody-approval.json",approval),
                          ("custodian.pub",pinned_custodian.key),("stage.json",canonical(stage).encode()),
                          ("rebuild-binding.json",canonical(rec).encode())):
            _put(qfd,name,data,uid,gid)
        if not live() or not _idle(*uids):
            raise PermissionError("preview_v3_rebuild_stock_changed_before_move")
        _pinned(bfd,"cohort.sqlite",uid,begin.cohort_pin,0o400,32*1024*1024)
        _move(bfd,qfd,"cohort.sqlite")
        cohort_pin=_pinned(qfd,"cohort.sqlite",uid,begin.cohort_pin,0o400,32*1024*1024,relocated=True)
        for fd in (qfd,bfd,pfd):
            os.fsync(fd)
        if not live() or not _idle(*uids):
            raise PermissionError("preview_v3_rebuild_stock_changed_after_move")
        try:
            os.fchmod(qfd,0o711)
            dirs[phase]=(stamp(os.fstat(qfd)),dirs[phase][1])
            os.fsync(qfd)
            os.fsync(pfd)
            admit=digest([_REBUILD,stop,request,cohort_pin,begin.admission])
            expected={"format":"eva-preview-v3-rebuild-result/1","stage_sha256":digest(stage),
                      "binding_sha256":digest(rec),"outer_sha256":digest(stage["outer"])}
            def authorize(mode,lease):
                if (mode!=_REBUILD or lease!=stop or not live()
                        or _pinned(qfd,"cohort.sqlite",uid,cohort_pin,0o400,32*1024*1024)!=cohort_pin):
                    return None
                for name,body in (("request.json",request),("stage.json",stage),("rebuild-binding.json",rec)):
                    if read(qfd,name,131072)!=canonical(body).encode():
                        return None
                if read(qfd,"custody-approval.json",131072)!=approval or read(qfd,"custodian.pub",32)!=pinned_custodian.key:
                    return None
                return admit
            _supervise_registration(cfg,warm,_REBUILD,lock_fd=lock_fd,stopped_lookup=stopped_lookup,
                                    authorize_phase=authorize)
            if (not _idle(*uids) or authorize(_REBUILD,stop)!=admit or set(os.listdir(rfd))!={"rebuilt.json"}
                    or read(rfd,"rebuilt.json",8192)!=canonical(expected).encode()
                    or authorize(_REBUILD,stop)!=admit or not _idle(*uids)):
                raise PermissionError("preview_v3_rebuild_output_unproved")
            return Rebuilt(dict(stage["outer"]),expected,cohort_pin,admit,dirs[output])
        finally:
            os.fchmod(qfd,0o700)
            os.fsync(qfd)
            os.fsync(pfd)
