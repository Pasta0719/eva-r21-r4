"""Protected A-to-B handoff for the keyless ordinary-cold launcher.

No acceptance decision is issued here. The only positive stop means B has an
eligible factual capture; an independent comparison and C still have to run.
"""
from dataclasses import dataclass
import os


@dataclass(frozen=True)
class _Preflight:
    command: tuple
    index: bytes


def _index(cfg):
    from deployment_material import _file_bytes
    from wsl_preview import _trusted_path
    path = cfg["trust"]/"scope-index.json"
    _trusted_path(path)
    return _file_bytes(path,uid=0,limit=16384,private=False)


def _launch(cfg):
    return dict(role_executable=str(cfg["python"]),home="/",uid=cfg["cold_uid"],
                gid=cfg["cold_gid"],isolated=True)


def preflight_before_a(cfg,warm,*,scope,live,lock_fd):
    from continuation_limits import valid
    from deployment_material import _data_json
    from first_alternate_sequence import _require_existing_lock
    from prospective_scope_index import resolve
    from supervise_phase import _supervise_phase
    from wsl_preview import _idle, _role_uids, _trusted_path

    _require_existing_lock(cfg,lock_fd)
    uids = _role_uids(cfg)
    if not valid(cfg["cold_seconds"]) or not _idle(*uids) or live() is None:
        raise PermissionError("preview_cold_research_handoff_not_live")
    cmd = list(warm._argv(mode="probe"))
    cmd[-2:] = ["/eva/operator/wsl_cold_entry.py","research-probe"]
    _trusted_path(warm.package_root/"operator"/"wsl_cold_entry.py")
    # No scratch DB, authority capsule, proof, or model relay in keyless probe.
    _supervise_phase(argv=tuple(cmd),deadline=12,**_launch(cfg))
    if not _idle(*uids) or live() is None:
        raise PermissionError("preview_cold_research_probe_did_not_stop")

    raw = _index(cfg)
    value = _data_json(raw)
    try:
        first = value["entries"][0]
        first_leaf = resolve(value,expected_sha256=scope.applicability_sha256,owner=scope.owner,
                             plan=scope.plan_sha256,task_scope=first["task_scope"],
                             training=first["training"],ordered_components=())
        if first_leaf is None:
            # This A capture lane has no inherited sequence for a composition;
            # forbid spending the run under a scope that can never match.
            raise PermissionError("preview_cold_research_initial_scope_requires_single_method")
    except (IndexError,KeyError,TypeError) as exc:
        raise PermissionError("preview_cold_research_index_not_committed") from exc
    return _Preflight(tuple(cmd),raw)


def run_after_closed_a(cfg, *, preflight, initial, warm_fd, cold_fd, live, role, lock_fd,
                       compare_warm=None, signed_window=None):
    from cold_operator import _READ, _copy_to_empty_cold, _sealed_metadata
    from continuation_limits import supervisor_deadline
    from deployment_material import _data_json, _expected_scope
    from eva.kernel import canonical, digest
    from eva.learning.preview_retained_snapshot import _NAME, _load_supervised_retained_file
    from first_alternate_sequence import _require_existing_lock
    from supervise_phase import _supervise_phase
    from wsl_preview import _closed_publication, _idle, _role_uids

    _require_existing_lock(cfg,lock_fd)
    uids = _role_uids(cfg)
    cold_uid, cold_gid = cfg["cold_uid"], cfg["cold_gid"]
    secs = cfg["cold_seconds"]

    def authorized():
        try:
            return live() is not None and _index(cfg) == preflight.index
        except (OSError,ValueError,TypeError):
            return False

    if type(preflight) is not _Preflight or not _idle(*uids) or not authorized():
        raise PermissionError("preview_cold_research_preflight_changed")
    if signed_window is not None:
        signed_window("before-b")
    index_path = cfg["trust"]/"scope-index.json"
    with _closed_publication(cfg,database_id=tuple(initial["db"])) as (retained,closed):
        fd = os.open(_NAME,_READ,dir_fd=retained)
        try:
            proof = _load_supervised_retained_file(fd,closed.retained_sha256,operator_uid=uids[0])
        finally:
            os.close(fd)
        if digest(_data_json(preflight.index)) != proof.expected.applicability_sha256 or not authorized():
            raise PermissionError("preview_cold_research_index_not_committed")
        pin, proof_fd = _copy_to_empty_cold(warm_fd=warm_fd,retained_fd=retained,
            cold_root=cfg["cold"],cold_fd=cold_fd,cold_uid=cold_uid,cold_gid=cold_gid,
            evaluator_uid=uids[0],closed=closed,
            stopped_lease=lambda: authorized() and _idle(*uids))
        try:
            info = os.fstat(proof_fd)
            if info.st_uid != uids[0]:
                raise PermissionError("preview_cold_research_proof_owner_changed")
            data = {"owner":pin.owner, "root_id":list(pin.root_id), "db_id":list(pin.db_id),
                    "proof_id":[info.st_dev,info.st_ino],
                    "operator_uid":uids[0], "evaluator_public_key":role.public_key.hex(),
                    "evaluator_revision":role.revision}
            cmd = [*preflight.command[:-1],"research"]
            before = cmd.index("--setenv")
            command = (*cmd[:before], "--bind",str(pin.root),"/trial",
                       "--ro-bind",str(index_path),"/trusted/scope-index.json",
                       *cmd[before:],canonical(data),closed.retained_sha256,str(secs))
            status = _supervise_phase(argv=command,deadline=supervisor_deadline(secs),
                continuation_model=True,receipt_fd=proof_fd,cold_live=authorized,**_launch(cfg))
            _sealed_metadata(cold_fd,cold_uid,pin.db_id)
            if not _idle(*uids) or not authorized():
                raise PermissionError("preview_cold_research_stop_unproved")
            if status != "matched_acquisition_stopped":
                # A legitimate freely chosen off-scope activity isn't proof of
                # A's contribution and doesn't authorize a different scope.
                return status, None
            if compare_warm is None:
                return status, pin
            if signed_window is not None:
                signed_window("before-comparison")
            from matched_later_dispatch import run_matched_after_cold
            comparison=run_matched_after_cold(cfg,compare_warm,cold_fd=cold_fd,pin=pin,
                proof_fd=proof_fd,proof_sha=closed.retained_sha256,
                research=(preflight.index,authorized),lock_fd=lock_fd)
            if not _idle(*uids) or not authorized():
                raise PermissionError("preview_cold_research_comparison_stop_unproved")
            # C uses the exact stopped B scratch profile in a new process.
            # The independent comparison's immutable B snapshot is not modified.
            from cold_operator import _consume_closed_db
            if signed_window is not None:
                signed_window("before-c")
            from research_c_launch import capsule
            b_sha=_consume_closed_db(cold_fd,cold_uid,pin.db_id,lambda _:None)
            if comparison.anchor.after_database_sha256!=b_sha:
                raise PermissionError("preview_cold_research_c_database_changed")
            stopped=lambda:_idle(*uids)
            with capsule(cfg,comparison,live=authorized,stopped=stopped) as (path,c_sha):
                c_cmd=[*preflight.command[:-1],"research-c"]
                before=c_cmd.index("--setenv")
                c_argv=(*c_cmd[:before],"--bind",str(pin.root),"/trial","--ro-bind",str(path),
                        "/trusted/matched-research.json",*c_cmd[before:],canonical(data),
                        closed.retained_sha256,str(secs),c_sha)
                def c_authorized():
                    return authorized() and _idle(cfg["evaluator_uid"],cfg["founder_uid"])
                c_stop=_supervise_phase(argv=c_argv,deadline=supervisor_deadline(secs),
                    continuation_model=True,receipt_fd=proof_fd,cold_live=c_authorized,**_launch(cfg))
            _sealed_metadata(cold_fd,cold_uid,pin.db_id)
            if not stopped() or not authorized():
                raise PermissionError("preview_cold_research_c_stop_unproved")
            from stopped_c_observer_host import run_stopped_observer
            try:
                observed=run_stopped_observer(cfg,compare_warm,pin=pin,cold_fd=cold_fd,
                    proof_fd=proof_fd,comparison=comparison,role=role,scope=_expected_scope(proof.expected),
                    live=authorized,lock_fd=lock_fd)
            except (OSError,RuntimeError,ValueError):
                # No native output is not a verified C result. Never report
                # even an unverified close if role retirement itself failed.
                if not stopped() or not authorized():
                    raise PermissionError("preview_cold_research_c_observer_stop_unproved")
                return ("matched_comparison_c_closed_unverified",pin,comparison,c_stop)
            return ("matched_comparison_c_action_verified",pin,comparison,c_stop,observed)
        finally:
            os.close(proof_fd)
