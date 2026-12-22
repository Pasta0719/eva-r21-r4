"""Move an exact independently reviewed closed pack into protected v3 draft.

Root reads the public pack coordinates, not the SQLite corpus. The existing
isolated custody draft independently hashes the destination before decoding it.
"""
from contextlib import ExitStack
from hashlib import sha256
import os
from pathlib import Path

from deployment_material import _data_json, _file_bytes
from eva.learning.method_lifecycle import _hex
from first_alternate_sequence import _require_existing_lock
from local_custody_bootstrap import _DIR
from research_finalize_stage import _move, _pinned, _stamp

_NAME="cohort.sqlite"
_CAP=32*1024*1024
_DRAFT={"custody.request.json","research-precommit.json"}
_PACK="eva-preview-cohort-created/1"


def _checked_manifest(raw, expected_pack, expected_cohort):
    if (not _hex(expected_pack) or not _hex(expected_cohort)
            or type(raw) is not bytes or not 1<=len(raw)<=65536
            or sha256(raw).hexdigest()!=expected_pack):
        raise PermissionError("preview_v3_cohort_pack_unapproved")
    pack=_data_json(raw)
    if (pack.keys()!={"format","cohort_sha256","groups"} or pack["format"]!=_PACK
            or pack["cohort_sha256"]!=expected_cohort
            or type(pack["groups"]) is not list or not 2<=len(pack["groups"])<=8):
        raise PermissionError("preview_v3_cohort_pack_changed")
    return pack


def stage_reviewed_cohort(cfg, *, lock_fd, stopped_lookup, expected_pack_sha256, expected_cohort_sha256):
    """One-way pack-trial output transfer after independent review and clean stop.

    Only root with the deployment lock can enter. Both expected hashes are held
    independently of the model, candidate and pack's own statements. Refusal,
    including fsync/readback failure, never deletes, restores or retries files.
    The returned metadata is only a stage pin, not a stock or custody approval.
    """
    from eva.learning.preview_operator_host import _private_path
    from eva.perception.file_access import _linux_mounts
    from wsl_preview import _check_warm_pin, _idle, _research_stopped_lease, _role_uids, _trusted_path

    if os.getuid()!=0 or os.geteuid()!=0 or not callable(stopped_lookup):
        raise PermissionError("preview_v3_cohort_stage_root_required")
    _require_existing_lock(cfg,lock_fd)
    native=_research_stopped_lease(cfg,_check_warm_pin(cfg))
    lease=native()
    uids=_role_uids(cfg)
    if type(lease) is not dict or stopped_lookup()!=lease or not _idle(*uids):
        raise PermissionError("preview_v3_cohort_stage_requires_clean_stop")
    lease=dict(lease)
    uid,gid=cfg["evaluator_uid"],cfg["evaluator_gid"]
    source=cfg["private"]/"trial"
    metadata=cfg["private"]/"drafts"
    destination=cfg["state"]/"v3-registration"/"draft"
    source_pin=_private_path(source,evaluator=uid,owner=uid)
    metadata_pin=_private_path(metadata,evaluator=uid,owner=uid)
    _trusted_path(destination,directory=True)

    def stamp(s):
        return s.st_dev,s.st_ino,s.st_mode,s.st_uid,s.st_gid
    with ExitStack() as stack:
        dirs={}
        def opendir(path):
            fd=os.open(path,_DIR)
            stack.callback(os.close,fd)
            pin=stamp(os.fstat(fd))
            if pin!=stamp(path.lstat()):
                raise PermissionError("preview_v3_cohort_stage_directory_changed")
            dirs[path]=(pin,tuple(sorted(_linux_mounts(path))))
            return fd
        sfd,mfd,dfd=map(opendir,(source,metadata,destination))
        if (dirs[source][0][:2]!=source_pin or dirs[metadata][0][:2]!=metadata_pin):
            raise PermissionError("preview_v3_cohort_stage_directory_changed")
        if dirs[source][0][0]!=dirs[destination][0][0]:
            raise PermissionError("preview_v3_cohort_stage_cross_filesystem")
        def read(fd,name,who,limit,private):
            return _file_bytes(Path(f"/proc/self/fd/{fd}/{name}"),uid=who,limit=limit,private=private)
        def guarded():
            _require_existing_lock(cfg,lock_fd)
            if (native()!=lease or stopped_lookup()!=lease or not _idle(*uids)
                    or any((stamp(p.lstat()),tuple(sorted(_linux_mounts(p))))!=s for p,s in dirs.items())):
                raise PermissionError("preview_v3_cohort_stage_binding_changed")
        guarded()
        if set(os.listdir(sfd))!={_NAME} or set(os.listdir(dfd))!=_DRAFT:
            raise PermissionError("preview_v3_cohort_stage_unexpected_inventory")
        manifest=read(mfd,"trial.pack.json",uid,65536,True)
        _checked_manifest(manifest,expected_pack_sha256,expected_cohort_sha256)
        request=read(dfd,"custody.request.json",uid,131072,True)
        index=read(dfd,"research-precommit.json",0,24576,False)
        row=_data_json(request)
        if (row.get("format")!="eva-preview-research-enrollment-draft/3"
                or row.get("cohort_sha256")!=expected_cohort_sha256):
            raise PermissionError("preview_v3_cohort_stage_request_changed")
        before=os.stat(_NAME,dir_fd=sfd,follow_symlinks=False)
        if before.st_gid!=gid:
            raise PermissionError("preview_v3_cohort_stage_scope_changed")
        original=_pinned(sfd,_NAME,uid,_stamp(before),0o400,_CAP)

        def readback():
            guarded()
            if (read(mfd,"trial.pack.json",uid,65536,True)!=manifest
                    or read(dfd,"custody.request.json",uid,131072,True)!=request
                    or read(dfd,"research-precommit.json",0,24576,False)!=index):
                raise PermissionError("preview_v3_cohort_stage_readback_changed")
        readback()
        _pinned(sfd,_NAME,uid,original,0o400,_CAP)
        if set(os.listdir(sfd))!={_NAME} or set(os.listdir(dfd))!=_DRAFT:
            raise PermissionError("preview_v3_cohort_stage_unexpected_inventory")
        _move(sfd,dfd,_NAME)
        placed=_pinned(dfd,_NAME,uid,original,0o400,_CAP,relocated=True)
        for fd in (sfd,dfd):
            os.fsync(fd)
        readback()
        if (os.listdir(sfd) or set(os.listdir(dfd))!=_DRAFT|{_NAME}
                or _pinned(dfd,_NAME,uid,placed,0o400,_CAP)!=placed
                or os.stat(_NAME,dir_fd=dfd,follow_symlinks=False).st_gid!=gid):
            raise PermissionError("preview_v3_cohort_stage_unproved_destination")
        return placed
