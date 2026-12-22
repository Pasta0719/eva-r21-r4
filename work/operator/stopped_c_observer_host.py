"""Root supervisor staging of exact closed B/C SQLite files, without parsing DB."""
from hashlib import sha256
import os
from pathlib import Path
import stat

from cold_operator import _DIR, _consume_closed_db, _private_dir, _sealed_metadata
from deployment_material import _data_json, _file_bytes
from eva.kernel import canonical
from eva.learning.method_lifecycle import _hex
from first_alternate_sequence import _require_existing_lock
from matched_later_dispatch import ClosedResearchComparison, _new_owned_dir, _pair, _put
from stopped_c_observer import FORMAT, RESULT
from stopped_c_witness import _OPERATIONS


def _observed(raw, comparison, capsule_sha, c_sha):
    item=_data_json(raw)
    a=comparison.anchor
    evidence=item.get("witness")
    if (set(item)!={"format","capsule_sha256","c_database_sha256","witness"}
            or (item["format"],item["capsule_sha256"],item["c_database_sha256"])!=(FORMAT,capsule_sha,c_sha)
            or type(evidence) is not dict or set(evidence)!={"request","event","session","intent","action","witness_sha256"}
            or (evidence["request"],evidence["event"])!=(a.request_sha256,a.event)
            or type(evidence["session"]) is not str
            or not evidence["session"].startswith("cognition-session:")
            or not _hex(evidence["session"].removeprefix("cognition-session:"))
            or not all(_hex(evidence[k]) for k in ("intent","witness_sha256"))
            or evidence["action"] not in {action for action,_,_ in _OPERATIONS}):
        raise PermissionError("preview_observe_c_result_unbound")
    return item


def run_stopped_observer(cfg,warm,*,pin,cold_fd,proof_fd,comparison,
                         role,scope,live,lock_fd):
    from contextlib import ExitStack
    from eva.learning.preview_retained_snapshot import _MAX_BYTES
    from research_c_launch import capsule
    from supervise_phase import _supervise_phase
    from wsl_preview import _authority_lookup,_idle,_role_uids

    _require_existing_lock(cfg,lock_fd)
    uids=_role_uids(cfg)
    eu,eg,cu=cfg["evaluator_uid"],cfg["evaluator_gid"],cfg["cold_uid"]
    if (type(comparison) is not ClosedResearchComparison or not _idle(*uids)
            or not callable(live) or live() is not True or comparison.anchor.owner!=pin.owner):
        raise PermissionError("preview_observe_c_missing_stopped_context")
    resolve=_authority_lookup(cfg)
    if resolve(scope)!=role:
        raise PermissionError("preview_observe_c_evaluator_changed")
    cold_before=_sealed_metadata(cold_fd,cu,pin.db_id)
    raw_proof=os.pread(proof_fd,_MAX_BYTES+1,0)
    if not 1<=len(raw_proof)<=_MAX_BYTES or sha256(raw_proof).hexdigest()!=comparison.anchor.original_install_sha256:
        raise PermissionError("preview_observe_c_proof_changed")

    def source_live():
        _require_existing_lock(cfg,lock_fd)
        return (live() is True and resolve(scope)==role and _idle(cfg["founder_uid"],cu)
                and _private_dir(cold_fd,cu)==pin.root_id
                and _sealed_metadata(cold_fd,cu,pin.db_id)==cold_before)

    def path_pin(path):
        meta=path.lstat()
        return (meta.st_dev,meta.st_ino,meta.st_mode,meta.st_size,meta.st_ctime_ns,meta.st_mtime_ns,
                meta.st_uid,meta.st_gid,meta.st_nlink)

    root=cfg["private"]/"observe-research-c"
    b_root=cfg["private"]/"matched-compare"/"after"
    with ExitStack() as stack:
        b_fd=os.open(b_root,_DIR)
        stack.callback(os.close,b_fd)
        b_id=_private_dir(b_fd,eu)
        b_item=os.stat("eva.sqlite",dir_fd=b_fd,follow_symlinks=False)
        b_db=(b_item.st_dev,b_item.st_ino)
        b_sha=_consume_closed_db(b_fd,eu,b_db,lambda _:None)
        if b_sha!=comparison.anchor.after_database_sha256 or not source_live():
            raise PermissionError("preview_observe_c_prior_b_changed")
        private_fd=os.open(cfg["private"],_DIR)
        stack.callback(os.close,private_fd)
        phase=_new_owned_dir(private_fd,root.name,eu,eg)
        stack.callback(os.close,phase)
        out=_new_owned_dir(phase,"out",eu,eg)
        stack.callback(os.close,out)
        output_id=_private_dir(out,eu)
        c=_pair(phase,cold_fd,pin.root_id,pin.db_id,root=root,name="after",cfg=cfg,
                stopped=lambda:source_live() and _idle(*uids))
        c_sha=c["database_sha256"]
        lease={"format":"eva-preview-warm-stopped/1","profile_dev":c["root_id"][0],
               "profile_ino":c["root_id"][1],"database_dev":c["database_id"][0],
               "database_ino":c["database_id"][1]}
        with capsule(cfg,comparison,live=source_live,stopped=lambda:_idle(*uids)) as (path,capsule_sha):
            raw_capsule=_file_bytes(path,uid=0,limit=4096,private=False)
        if sha256(raw_capsule).hexdigest()!=capsule_sha:
            raise PermissionError("preview_observe_c_capsule_changed")
        b={"root_id":list(b_id),"database_id":list(b_db),"database_sha256":b_sha}
        row={"format":FORMAT,"lease":lease,"capsule_sha256":capsule_sha,"b":b,"c":c}
        _put(phase,"request.json",canonical(row).encode(),uid=eu,gid=eg)
        _put(phase,"capsule.json",raw_capsule,uid=eu,gid=eg)
        _put(phase,"retained.json",raw_proof,uid=eu,gid=eg)
        paths=(root,root/"after",root/"request.json",root/"capsule.json",root/"retained.json",
               root/"after"/"eva.sqlite",b_root,b_root/"eva.sqlite")
        stamps={path:path_pin(path) for path in paths}

        def ready():
            return source_live() and all(path_pin(path)==stamp for path,stamp in stamps.items())

        warm.preflight()
        launch=warm.role(mode="observe-research-c")
        if not ready() or not _idle(*uids):
            raise PermissionError("preview_observe_c_phase_not_current")
        status=_supervise_phase(argv=launch.command,role_executable=launch.executable,home=launch.home,
           uid=launch.uid,gid=launch.gid,isolated=True,deadline=min(launch.deadline,30),
           authority_lookup=lambda requested:role if requested==scope and ready() else None,
           stopped_lookup=lambda:lease if ready() else None)
        out_path=(root/"out").lstat()
        if (status is not None or not _idle(*uids) or not ready()
                or _private_dir(out,eu)!=output_id or set(os.listdir(out))!={RESULT}
                or not stat.S_ISDIR(out_path.st_mode)
                or (out_path.st_dev,out_path.st_ino)!=output_id):
            raise PermissionError("preview_observe_c_evaluator_stop_unproved")
        raw_result=_file_bytes(Path(f"/proc/self/fd/{out}/{RESULT}"),uid=eu,limit=4096,private=True)
        result=_observed(raw_result,comparison,capsule_sha,c_sha)
        if not ready() or not _idle(*uids):
            raise PermissionError("preview_observe_c_result_authority_changed")
        return result
