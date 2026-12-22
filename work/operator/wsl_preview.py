"""Protected WSL supervisor. No secret inputs are opened before both probes stop."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import pwd
import stat
import sys

_PACKAGE = Path(__file__).absolute().parents[1]

_CONFIG = Path("/etc/eva-preview/launch.json")
_PATHS = {"python_prefix", "python", "dependencies", "private", "warm", "cold", "trust", "state", "founder", "founder_input"}
_FIELDS = _PATHS | {"evaluator_uid", "evaluator_gid", "cold_uid", "cold_gid", "founder_uid", "founder_gid", "warm_seconds", "cold_seconds"}
_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


def _trusted_path(path, *, leaf_uid=0, private=False, directory=False):
    if not path.is_absolute() or ".." in path.parts:
        raise PermissionError("preview_untrusted_bootstrap_path")
    for parent in path.parents:
        s = parent.lstat()
        if not stat.S_ISDIR(s.st_mode) or s.st_uid != 0 or s.st_mode & 0o022:
            raise PermissionError("preview_untrusted_bootstrap_parent")
    s = path.lstat()
    if (not (stat.S_ISDIR if directory else stat.S_ISREG)(s.st_mode)
            or s.st_uid != leaf_uid or s.st_mode & 0o022
            or (private and stat.S_IMODE(s.st_mode) != 0o700)
            or (not directory and s.st_nlink != 1)):
        raise PermissionError("preview_untrusted_bootstrap_leaf")
    return str(path)


def _same_scope(a, b):
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def _bootstrap(cfg):
    # This file itself must already be installed and verified by the owner,
    # never invoked as root from an extracted writable Downloads directory.
    if Path(sys.executable).absolute() != cfg["python"]:
        raise PermissionError("preview_unpinned_supervisor_interpreter")
    _trusted_path(cfg["python"])
    _trusted_path(Path(__file__).absolute())
    for root in (_PACKAGE, cfg["dependencies"]):
        _trusted_path(root, directory=True)
        count = 0
        for base, dirs, files in os.walk(root):
            for name in dirs + files:
                count += 1
                info = (Path(base) / name).lstat()
                if (count > 200000 or info.st_uid != 0 or info.st_mode & 0o022
                        or not (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode))
                        or (stat.S_ISREG(info.st_mode) and info.st_nlink != 1)):
                    raise PermissionError("preview_untrusted_bootstrap_tree")
    sys.path[:0] = [str(_PACKAGE/"operator"), str(_PACKAGE/"EVA"), str(cfg["dependencies"])]


def _config():
    _trusted_path(_CONFIG)
    # Only public paths/UIDs, not the key, grant, workset or evaluation data.
    raw = _CONFIG.read_bytes()
    if not 1 <= len(raw) <= 8192:
        raise ValueError("preview_invalid_launch_config")
    value = json.loads(raw)
    if type(value) is not dict or set(value) != _FIELDS:
        raise ValueError("preview_invalid_launch_config")
    for k in _PATHS:
        if type(value[k]) is not str:
            raise ValueError("preview_invalid_launch_path")
        value[k] = Path(value[k])
        if not value[k].is_absolute() or ".." in value[k].parts:
            raise ValueError("preview_invalid_launch_path")
    public = (_PACKAGE, value["dependencies"], value["python_prefix"], Path("/usr"))
    private = tuple(value[k] for k in ("private", "warm", "cold", "trust", "state", "founder", "founder_input"))
    if (any(_same_scope(a, b) for i, a in enumerate(private) for b in private[i + 1:])
            or any(_same_scope(a, b) for a in private for b in public)):
        raise ValueError("preview_overlapping_phase_paths")
    for role in ("evaluator", "cold", "founder"):
        uid, gid = value[role+"_uid"], value[role+"_gid"]
        if (type(uid) is not int or uid <= 0 or type(gid) is not int or gid <= 0
                or pwd.getpwuid(uid).pw_gid != gid):
            raise PermissionError("preview_unprovisioned_role")
    if any(len({value[role+"_"+field] for role in ("evaluator","cold","founder")}) != 3
           for field in ("uid","gid")):
        raise PermissionError("preview_requires_distinct_roles")
    for k in ("warm_seconds", "cold_seconds"):
        if type(value[k]) is not int or not 1 <= value[k] <= 720:
            raise ValueError("preview_bad_phase_deadline")
    _trusted_path(value["dependencies"], directory=True)
    return value


def _role_uids(cfg):
    return cfg["evaluator_uid"], cfg["cold_uid"], cfg["founder_uid"]


def _idle(*uids):
    """Use reserved local role accounts: no other live process may share them."""
    for path in Path("/proc").iterdir():
        if not path.name.isdecimal():
            continue
        try:
            rows = (path/"status").read_text().splitlines()
        except FileNotFoundError:
            continue
        line = next((x for x in rows if x.startswith("Uid:")), "")
        if not line:
            raise PermissionError("preview_unproved_idle_role")
        if any(int(n) in uids for n in line.split()[1:]):
            return False
    return True


def _bound_cfg(cfg):
    from wsl_warm_launch import _WarmStage
    return _WarmStage(_PACKAGE, cfg["python_prefix"], cfg["python"], cfg["dependencies"],
                      cfg["evaluator_uid"], cfg["evaluator_gid"], cfg["private"], cfg["warm"],
                      cfg["trust"], cfg["warm_seconds"])


def _locked_phase(cfg):
    # Global lock per dedicated preview deployment, root-only, nonblocking.
    _trusted_path(cfg["state"], directory=True)
    if cfg["state"].stat().st_mode & 0o111 != 0o111:
        raise PermissionError("preview_untraversable_state_root")
    path = cfg["state"]/"preview.lock"
    fd = os.open(path, os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_RDWR, 0o600)
    try:
        s = os.fstat(fd)
        if not stat.S_ISREG(s.st_mode) or s.st_uid != 0 or s.st_nlink != 1 or s.st_mode & 0o077:
            raise PermissionError("preview_untrusted_lock")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except BaseException:
        os.close(fd)
        raise


def _cold_cmd(cfg, *args):
    path = _trusted_path(_PACKAGE/"operator"/"wsl_cold_entry.py")
    return (str(cfg["python"]), "-I", "-S", "-B", path, *args)


def _go_cold(cfg, argv, *, proof=None):
    from supervise_phase import _supervise_phase
    _supervise_phase(argv=argv, role_executable=str(cfg["python"]), home="/",
                     uid=cfg["cold_uid"], gid=cfg["cold_gid"], isolated=False,
                     deadline=12 if proof is None else cfg["cold_seconds"], receipt_fd=proof)


def _preflight(cfg, warm):
    uids = _role_uids(cfg)
    if not _idle(*uids):
        raise PermissionError("preview_role_already_active")
    from eva.learning.preview_operator_host import _private_path
    from eva.perception.file_access import _linux_mounts
    warm.verify_directory_permissions()
    _linux_mounts(cfg["founder"])
    _private_path(cfg["founder"], evaluator=0, owner=cfg["founder_uid"])
    _linux_mounts(cfg["founder_input"])
    _private_path(cfg["founder_input"], evaluator=0, owner=cfg["founder_uid"])
    _linux_mounts(cfg["cold"])
    _private_path(cfg["cold"], evaluator=0, owner=cfg["cold_uid"])
    warm.preflight()
    warm.preflight_founder(cfg["founder_uid"], cfg["founder_gid"])
    if not _idle(*uids):
        raise PermissionError("preview_warm_preflight_not_stopped")
    _go_cold(cfg, _cold_cmd(cfg, "probe"))
    if not _idle(*uids):
        raise PermissionError("preview_cold_preflight_not_stopped")


def _initialize(cfg):
    from deployment_material import _file_bytes
    from supervise_phase import _supervise_phase
    from research_birth_report import coordinates
    from research_birth_recovery import WITNESS,complete

    if os.path.lexists(cfg["state"]/WITNESS):
        return complete(cfg)

    if (any(any(cfg[k].iterdir()) for k in ("warm","cold","founder","founder_input"))
            or any(os.path.lexists(cfg["state"]/n)
                   for n in ("profile.json","founder-profile.json","research-birth.json"))):
        raise PermissionError("preview_initialization_requires_empty_profiles")
    public = _file_bytes(cfg["trust"]/"custodian.pub", uid=0,limit=32,private=False)
    if len(public)!=32 or public==bytes(32):
        raise PermissionError("preview_independent_custodian_not_provisioned")
    birth = _supervise_phase(argv=(str(cfg["python"]), "-I", "-S", "-B",
                          _trusted_path(_PACKAGE/"operator"/"initialize_disposable.py"),
                          str(cfg["founder"]), str(cfg["dependencies"]), str(cfg["founder_input"]),
                          public.hex()),
                     role_executable=str(cfg["python"]), home="/",
                     uid=cfg["founder_uid"], gid=cfg["founder_gid"], isolated=False, deadline=12,
                     birth_public=public)
    if not _idle(*_role_uids(cfg)):
        raise PermissionError("preview_initializer_not_stopped")
    pin = coordinates(cfg["founder"], uid=cfg["founder_uid"])
    if (birth["profile"] != pin
            or _file_bytes(cfg["trust"]/"custodian.pub", uid=0,limit=32,private=False) != public):
        raise PermissionError("preview_birth_profile_binding_changed")
    complete(cfg,newborn=birth)


def _write_profile_pin(cfg, name, pin):
    from eva.kernel import canonical
    fd = os.open(cfg["state"]/name,
                 os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as out:
        out.write(canonical(pin).encode("utf-8"))
        out.flush()
        os.fsync(out.fileno())


def _run_founder(cfg, warm, *, relay_trace=None):
    from cold_operator import _copy_to_empty_evaluator_with_digest
    from eva.kernel import canonical, digest
    from research_birth_report import read_birth
    from supervise_phase import _supervise_phase

    uids = _role_uids(cfg)
    if not _idle(*uids) or any(os.path.lexists(cfg["state"]/name)
            for name in ("profile.json","research-birth-transfer.json")):
        raise PermissionError("preview_founder_already_active_or_transferred")
    pin = _check_warm_pin(cfg, founder=True)
    birth = read_birth(cfg, founder_pin=pin)
    # main() holds the deployment lock and has certified the role paths.
    # Detect partial transfer and pending recovery before any resumed model work.
    if any(cfg["warm"].iterdir()):
        raise PermissionError("preview_founder_warm_profile_not_empty")
    if any(os.path.lexists(cfg["founder"]/("eva.sqlite"+suffix))
           for suffix in ("-wal","-shm","-journal",".recovery-required")):
        raise PermissionError("preview_founder_database_not_cleanly_stopped")
    source_pin = None
    if relay_trace is not None:
        from research_founder_sources import checked_sources
        def visible_sources():
            return checked_sources(cfg["founder_input"], owner=birth["owner"], uid=cfg["founder_uid"])
        source_pin = visible_sources()
    role = warm.founder(cfg["founder_input"], cfg["founder"],
                        cfg["founder_uid"], cfg["founder_gid"],
                        **({"relay":True} if relay_trace is not None else {}))
    seconds = role.deadline-20
    if seconds < 10:
        raise PermissionError("preview_founder_phase_too_short")
    options=({"continuation_model":True,"wire_trace":relay_trace}
             if relay_trace is not None else {"local_founder":True})
    status=_supervise_phase(argv=(*role.command, canonical(pin), str(seconds)),
        role_executable=role.executable, home=role.home, uid=role.uid, gid=role.gid,
        isolated=relay_trace is not None, deadline=role.deadline, **options)
    if relay_trace is not None and status!="founder_evidence_ready":
        raise PermissionError("preview_founder_relay_evidence_not_ready")
    closed_relay = None if relay_trace is None else relay_trace.receipt()
    if closed_relay is not None and (closed_relay["terminal"] != status or not relay_trace.completed_chat()):
        raise PermissionError("preview_founder_relay_unclosed")

    def stopped():
        return (_idle(*uids) and _check_warm_pin(cfg, founder=True) == pin
                and read_birth(cfg, founder_pin=pin) == birth)

    if not stopped():
        raise PermissionError("preview_founder_profile_changed_after_stop")
    if source_pin is not None and visible_sources() != source_pin:
        raise PermissionError("preview_founder_public_source_changed")
    source_fd = os.open(cfg["founder"], _DIR)
    try:
        target_fd = os.open(cfg["warm"], _DIR)
        try:
            target_root_id, target_db_id, copied_sha256 = _copy_to_empty_evaluator_with_digest(source_fd=source_fd, source_uid=cfg["founder_uid"],
                source_root_id=tuple(pin["root"]), source_db_id=tuple(pin["db"]),
                evaluator_root=cfg["warm"], evaluator_fd=target_fd,
                evaluator_uid=cfg["evaluator_uid"], evaluator_gid=cfg["evaluator_gid"],
                stopped_lease=stopped)
            if not stopped() or source_pin is not None and visible_sources() != source_pin:
                raise PermissionError("preview_founder_stop_lease_lost")
            destination = {"root":list(target_root_id),"db":list(target_db_id)}
            _write_profile_pin(cfg, "research-birth-transfer.json", {
                "birth_sha256": digest(birth), "warm": destination,
                "copied_sha256": copied_sha256})
            _write_profile_pin(cfg, "profile.json", destination)
            state_fd = os.open(cfg["state"], _DIR)
            try:
                os.fsync(state_fd)
            finally:
                os.close(state_fd)
        finally:
            os.close(target_fd)
    finally:
        os.close(source_fd)
    if source_pin is not None:
        return {"relay": closed_relay, "visible_sources_sha256": source_pin["sources_sha256"]}


def _trial(cfg, warm, *, continuation=None, predecessor_lookup=None, growth_lock=None, registration=None):
    from dataclasses import asdict
    from cold_operator import _copy_to_empty_cold
    from later_precheck import _read_trial_spec, _require_later_before_warm
    from deployment_material import _data_json, _file_bytes
    from eva.kernel import canonical
    from eva.learning.preview_operator_host import _private_path
    from eva.perception.file_access import _linux_mounts
    from supervise_phase import _supervise_phase

    uids = _role_uids(cfg)
    _trusted_path(cfg["trust"], directory=True)
    _linux_mounts(cfg["cold"])
    _private_path(cfg["cold"], evaluator=0, owner=cfg["cold_uid"])
    warm_fd = os.open(cfg["warm"], _DIR)
    cold_fd = os.open(cfg["cold"], _DIR)
    try:
        original = os.stat("eva.sqlite", dir_fd=warm_fd, follow_symlinks=False)
        w = os.fstat(warm_fd)
        initial = _data_json(_file_bytes(cfg["state"]/"profile.json", uid=0, limit=2048, private=True))
        if (initial != {"root":[w.st_dev,w.st_ino], "db":[original.st_dev,original.st_ino]}
                or not stat.S_ISREG(original.st_mode) or original.st_uid != uids[0]
                or original.st_nlink != 1 or original.st_mode & 0o077
                or os.listdir(cold_fd) or not _idle(*uids)):
            raise PermissionError("preview_disposable_layout_required")
        from deployment_material import _trial_format
        spec = _read_trial_spec(cfg)
        if registration is not None and (growth_lock is None or not isinstance(registration,bytes)
                or _file_bytes(cfg["private"]/"trial"/"trial.json",uid=uids[0],
                               limit=131072,private=True)!=registration
                or _data_json(registration) != spec):
            raise PermissionError("preview_growth_registration_bytes_changed")
        if _trial_format(spec) == 3:
            if continuation is not None or predecessor_lookup is not None:
                raise PermissionError("preview_research_incompatible_fixed_task_slot")
            if growth_lock is None:
                return _run_research_parent(cfg, warm, initial=initial, spec=spec, warm_fd=warm_fd)
            from first_alternate_sequence import _require_existing_lock
            _require_existing_lock(cfg, growth_lock)
            return _run_research_parent(cfg,warm,initial=initial,spec=spec,warm_fd=warm_fd,
                                         growth_cold=(growth_lock,cold_fd), registration=registration)
        if growth_lock is not None:
            raise PermissionError("preview_growth_requires_research_parent")
        enclosure=cfg["state"]/"machine-custody" if continuation is None else continuation.custody
        machine_run=os.path.lexists(enclosure)
        token=None
        if machine_run:
            from later_blind_channel import MAX_BLIND_BYTES
            from machine_later_verification import verify_machine_later
            # Check that protected final-reference material exists without
            # reading it before the matched factual and control arms freeze.
            blind=enclosure/"prospective-blind.json"
            _trusted_path(blind)
            sealed_blind=blind.lstat()
            if stat.S_IMODE(sealed_blind.st_mode)!=0o600 or not 1<=sealed_blind.st_size<=MAX_BLIND_BYTES:
                raise PermissionError("preview_machine_blind_capsule_not_sealed")
            spec=_read_trial_spec(cfg)
            from deployment_material import _trial_format
            if continuation is not None:
                pending=canonical(continuation.pending)
            elif _trial_format(spec)==2:
                scope=spec["first_scope"]["statement"]
                from eva.learning.method_lifecycle import _hex
                sourcepack=scope["initial_sourcepack"]
                if not _hex(sourcepack):
                    raise PermissionError("preview_first_trial_initial_pack_invalid")
                pending=_read_stopped_pending(cfg,warm,initial,first_origin=True,first_sourcepack=sourcepack)
            else:
                pending=_read_stopped_pending(cfg,warm,initial)
            # The credentialed pending reader returns canonical JSON text.
            # Reuse its parsed projection for both warm and cold verification.
            pending=_data_json(pending.encode("utf-8"))
            later_options=({"continuation":continuation} if continuation is not None else {})
            token=verify_machine_later(cfg,spec=spec,verified_pending=pending,**later_options)
            warm.preflight()
        else:
            _require_later_before_warm(cfg, initial)
        launch = warm.role(mode="evaluate")
        command,phase_options=_protected_evaluator_options(launch,predecessor_lookup)
        status=_supervise_phase(argv=command, role_executable=launch.executable,
                         home=launch.home, uid=launch.uid, gid=launch.gid, isolated=True,
                         deadline=launch.deadline, authority_lookup=_authority_lookup(cfg),**phase_options)
        if not _idle(*uids):
            raise PermissionError("preview_original_trial_did_not_stop")
        if status=="measured_no_adoption":
            if _check_warm_pin(cfg)!=initial:
                raise PermissionError("preview_measured_terminal_profile_changed")
            return status
        print("EVA_WARM_ADOPTION_RECORDED", flush=True)

        # Root retains the exclusive stopped-profile lease and pins. The
        # publisher sees neither a mount nor a root-owned UID in its userns.
        lease = {"format":"eva-preview-warm-stopped/1","profile_dev":w.st_dev,"profile_ino":w.st_ino,
                 "database_dev":original.st_dev,"database_ino":original.st_ino}
        def stopped_now():
            profile = os.fstat(warm_fd)
            database = os.stat("eva.sqlite", dir_fd=warm_fd, follow_symlinks=False)
            if ((profile.st_dev, profile.st_ino, database.st_dev, database.st_ino) ==
                    (w.st_dev, w.st_ino, original.st_dev, original.st_ino)):
                return lease
            return None

        _supervise_phase(argv=warm._argv(mode="publish"), role_executable=launch.executable,
                         home=launch.home, uid=launch.uid, gid=launch.gid, isolated=True,
                         deadline=16, authority_lookup=_authority_lookup(cfg), stopped_lookup=stopped_now)
        stopped = lambda: stopped_now() == lease and _idle(*uids)
        if not stopped():
            raise PermissionError("preview_publisher_did_not_stop")
        if machine_run:
            if blind.lstat()!=sealed_blind:
                raise PermissionError("preview_machine_blind_capsule_changed_since_warm")
            verify_machine_later(cfg,spec=_read_trial_spec(cfg),verified_pending=pending,expected=token,**later_options)
        with _closed_publication(cfg, database_id=(original.st_dev, original.st_ino)) as (retain_fd, closed):
            pin, proof_fd = _copy_to_empty_cold(warm_fd=warm_fd, retained_fd=retain_fd,
                cold_root=cfg["cold"], cold_fd=cold_fd, cold_uid=uids[1], cold_gid=cfg["cold_gid"],
                evaluator_uid=uids[0], closed=closed, stopped_lease=stopped)
        try:
            if not stopped():
                raise PermissionError("preview_cold_start_lease_lost")
            data = {**asdict(pin), "profile": str(pin.root), "operator_uid": uids[0],
                    "trust": str(cfg["trust"]), "deadline": cfg["cold_seconds"],
                    "matched_capture": machine_run and token is not None}
            data.pop("root")
            _go_cold(cfg, _cold_cmd(cfg, "run", canonical(data), str(cfg["dependencies"]),
                                    closed.retained_sha256), proof=proof_fd)
            if not _idle(*uids):
                raise PermissionError("preview_cold_did_not_stop")
            if machine_run:
                from matched_later_dispatch import run_matched_after_cold
                status=run_matched_after_cold(cfg,warm,cold_fd=cold_fd,pin=pin,proof_fd=proof_fd,
                    proof_sha=closed.retained_sha256,token=token,pending=pending,blind_stamp=sealed_blind,**later_options)
                print("EVA_MATCHED_OUTCOME",status,flush=True)
                if status not in {"validated_acquisition_advantage","matched_blind_accuracy_gain"}:
                    raise RuntimeError("preview_matched_contribution_not_established")
        finally:
            os.close(proof_fd)
    finally:
        os.close(cold_fd)
        os.close(warm_fd)




def _authority_lookup(cfg):
    # Host root verifies this source in its native UID map *on every query*.
    # The evaluator's socket supplies only the exact requested scope.
    from deployment_material import _authority

    def resolve(scope):
        path = cfg["trust"]/"current-evaluator.json"
        _trusted_path(path)
        return _authority(path, scope)
    return resolve

def _check_warm_pin(cfg, *, founder=False):
    from deployment_material import _data_json, _file_bytes

    phase = "founder" if founder else "warm"
    owner = cfg["founder_uid" if founder else "evaluator_uid"]
    file = "founder-profile.json" if founder else "profile.json"
    fd=os.open(cfg[phase], _DIR)
    try:
        root=os.fstat(fd)
        db=os.stat("eva.sqlite",dir_fd=fd,follow_symlinks=False)
        pin=_data_json(_file_bytes(cfg["state"]/file,uid=0,limit=2048,private=True))
        if (pin!={"root":[root.st_dev,root.st_ino],"db":[db.st_dev,db.st_ino]}
                or not stat.S_ISREG(db.st_mode) or db.st_uid!=owner
                or db.st_nlink!=1 or db.st_mode & 0o077):
            raise PermissionError("preview_disposable_layout_required")
        return pin
    finally:
        os.close(fd)


def _read_stopped_pending(cfg,warm,pin,*,first_origin=False,first_sourcepack=None):
    from eva.kernel import canonical
    from supervise_phase import _supervise_phase

    # Root never opens the SQLite engine on the founder-derived bytes in the
    # machine path. The fixed non-networked reader owns that responsibility.
    uids=_role_uids(cfg)
    if not _idle(*uids) or _check_warm_pin(cfg)!=pin:
        raise PermissionError("preview_pending_profile_not_stopped")
    from eva.learning.method_lifecycle import _hex
    if (type(first_origin) is not bool or
         first_sourcepack is not None and (not first_origin or not _hex(first_sourcepack))):
        raise PermissionError("preview_pending_origin_mode")
    mode = "pending-first-alt" if first_sourcepack is not None else "pending-first" if first_origin else "pending"
    launch=warm.role(mode=mode)
    args=(canonical(pin),) if first_sourcepack is None else (canonical(pin),first_sourcepack)
    report=_supervise_phase(argv=(*launch.command,*args),
        role_executable=launch.executable,home=launch.home,uid=launch.uid,gid=launch.gid,
        isolated=True,deadline=15,pending_coordinates=True)
    if not _idle(*uids) or _check_warm_pin(cfg)!=pin:
        raise PermissionError("preview_pending_profile_changed")
    return report


def _read_stopped_followup(cfg,warm,pin,*,first_sourcepack,reserve=False):
    """Return the stopped evaluator's corroborated next selection, not a grant.

    Use only the pinned previous slot's config under the deployment lock, never
    allow old/current paths to be selected by a model or a CLI parameter.
    """
    from eva.kernel import canonical,digest
    from eva.learning.method_lifecycle import _hex
    from deployment_material import _data_json,_file_bytes
    from supervise_phase import _supervise_phase

    if type(reserve) is not bool or not _hex(first_sourcepack):
        raise PermissionError("preview_followup_bad_initial_sourcepack")
    uids=_role_uids(cfg)
    authority=cfg["trust"]/"current-evaluator.json"
    custodian=cfg["trust"]/"custodian.pub"

    def stable():
        if not _idle(*uids) or _check_warm_pin(cfg)!=pin:
            raise PermissionError("preview_followup_profile_not_stopped")
        _trusted_path(authority)
        _trusted_path(custodian)
        return (_file_bytes(authority,uid=0,limit=8192,private=False),
                _file_bytes(custodian,uid=0,limit=32,private=False))

    outer_raw,public=stable()
    row=_data_json(outer_raw)
    if (row.keys()!={"format","scope","revision","public_key","expires_at","eligible"}
            or row["format"]!="eva-preview-current-evaluator/1" or row["eligible"] is not True
            or type(row["scope"]) is not dict or type(row["expires_at"]) is not int
            or not _hex(row["public_key"]) or len(public)!=32):
        raise PermissionError("preview_followup_historical_pin_shape")
    anchor=dict(custodian=public.hex(),public_key=row["public_key"],revision=row["revision"],
                scope_sha256=digest(row["scope"]))
    warm.preflight()
    role=warm.role(mode="reserve-followup" if reserve else "pending-followup")
    raw=_supervise_phase(argv=(*role.command,canonical(pin),first_sourcepack,canonical(anchor)),
        role_executable=role.executable,home=role.home,uid=role.uid,gid=role.gid,
        isolated=True,deadline=15,pending_coordinates=True)
    if stable()!=(outer_raw,public):
        raise PermissionError("preview_followup_protected_pins_changed")
    return _data_json(raw.encode())

def _observe_initial(cfg, warm):
    from eva.kernel import canonical
    from supervise_phase import _supervise_phase
    uids = _role_uids(cfg)
    if not _idle(*uids):
        raise PermissionError("preview_role_already_active")
    pin=_check_warm_pin(cfg)
    scope=cfg["private"]/"initial"
    first=os.path.lexists(scope/"initial-first.json")
    if first and os.path.lexists(scope/"initial.json"):
        raise PermissionError("preview_multiple_initial_grant_formats")
    launch=warm.role(mode="observe-first" if first else "observe")
    command=(*launch.command,canonical(pin),str(min(launch.deadline,720))) if first else launch.command
    _supervise_phase(argv=command, role_executable=launch.executable,
                     home=launch.home, uid=launch.uid, gid=launch.gid, isolated=True,
                     deadline=launch.deadline)
    if not _idle(*uids) or _check_warm_pin(cfg)!=pin:
        raise PermissionError("preview_initial_observation_did_not_stop")
    return first


def _protected_evaluator_options(launch, predecessor_lookup):
    """Add the fixed continuation marker, never a path or a model operand."""
    if predecessor_lookup is None:
        return launch.command, {}
    from authority_channel import _FOLLOWUP_MARKER
    return (*launch.command, _FOLLOWUP_MARKER), {"predecessor_lookup": predecessor_lookup}


def _research_stopped_lease(cfg, pin):
    """Pin the real stopped DB during the independent evaluator's bootstrap."""
    def stamp():
        info=(cfg["warm"]/"eva.sqlite").lstat()
        return info.st_dev,info.st_ino,info.st_size,info.st_ctime_ns,info.st_mtime_ns
    frozen=stamp()
    if list(frozen[:2])!=pin["db"] or _check_warm_pin(cfg)!=pin:
        raise PermissionError("preview_research_stop_lease_pin_changed")
    lease={"format":"eva-preview-warm-stopped/1","profile_dev":pin["root"][0],
           "profile_ino":pin["root"][1],"database_dev":pin["db"][0],"database_ino":pin["db"][1]}

    def current():
        try:
            if _check_warm_pin(cfg)!=pin or frozen!=stamp() or any(
                    os.path.lexists(str(cfg["warm"]/"eva.sqlite")+suffix) for suffix in
                    ("-wal","-shm","-journal",".recovery-required")):
                return None
            return lease
        except (OSError,ValueError,PermissionError):
            return None
    return current


def _publish_research_after_warm(cfg, warm, *, initial, evaluated_spec, approved_public):
    """Supervise stopped publication; do not re-enter evaluation on refusal.

    Called only by a root host retaining its exclusive deployment lock. The
    initially approved public custody identity came from that host, not from
    the candidate or its copied SQLite state.
    """
    from deployment_material import _file_bytes, _trial_format
    from later_precheck import _read_trial_spec
    from supervise_phase import _supervise_phase

    uids = _role_uids(cfg)
    if (_trial_format(evaluated_spec) != 3 or type(approved_public) is not bytes
            or len(approved_public) != 32 or not _idle(*uids)):
        raise PermissionError("preview_research_publication_phase_unproved")
    # Freeze the *post-evaluation* file, not the before-measurement contents.
    stop = _research_stopped_lease(cfg, initial)
    path = cfg["trust"]/"custodian.pub"

    def live():
        if (_file_bytes(path, uid=0, limit=32, private=False) != approved_public
                or _read_trial_spec(cfg) != evaluated_spec):
            return None
        return stop()

    if live() is None:
        raise PermissionError("preview_research_publication_custody_changed")
    warm.preflight()
    if not _idle(*uids) or live() is None:
        raise PermissionError("preview_research_publication_preflight_changed")
    launch = warm.role(mode="publish-research")
    _supervise_phase(argv=(*launch.command,approved_public.hex()), role_executable=launch.executable,
                     home=launch.home,uid=launch.uid,gid=launch.gid,isolated=True,
                     deadline=min(launch.deadline,30),authority_lookup=_authority_lookup(cfg),
                     stopped_lookup=live)
    if not _idle(*uids) or live() is None:
        raise PermissionError("preview_research_publisher_did_not_stop")
    return live


@contextmanager
def _closed_publication(cfg, *, database_id):
    """Read the existing closed-file declaration through its pinned namespace."""
    from cold_operator import _ClosedFiles
    from deployment_material import _data_json, _file_bytes
    from eva.learning.method_lifecycle import _hex

    uid = cfg["evaluator_uid"]
    trial = cfg["private"]/"trial"
    parent = os.open(trial, _DIR)
    try:
        info = os.fstat(parent)
        if info.st_uid != uid or stat.S_IMODE(info.st_mode) != 0o700:
            raise PermissionError("preview_unsafe_evaluator_trial_namespace")
        retained = os.open("retained", _DIR, dir_fd=parent)
    finally:
        os.close(parent)
    try:
        info = os.fstat(retained)
        if info.st_uid != uid or stat.S_IMODE(info.st_mode) != 0o700:
            raise PermissionError("preview_unsafe_evaluator_trial_namespace")
        values = _data_json(_file_bytes(Path(f"/proc/self/fd/{retained}/closed.json"),
                                        uid=uid, limit=4096, private=True))
        if (set(values) != set(_ClosedFiles.__dataclass_fields__)
                or type(values["database_id"]) is not list or len(values["database_id"]) != 2
                or any(type(n) is not int for n in values["database_id"])
                or tuple(values["database_id"]) != database_id
                or not all(_hex(values[k]) for k in ("database_sha256","retained_sha256"))):
            raise PermissionError("preview_unproved_closed_files")
        yield retained, _ClosedFiles(database_id,values["database_sha256"],values["retained_sha256"])
    finally:
        os.close(retained)


def _run_research_parent(cfg, warm, *, initial, spec, warm_fd, growth_cold=None, registration=None):
    """Run A under the existing lock; only an opt-in protected host may start B."""
    from hashlib import sha256
    from time import time
    from cold_operator import _READ, _consume_closed_db
    from deployment_material import _coordinates, _expected_scope, _file_bytes
    from later_precheck import _read_trial_spec
    from eva.learning.independent_source_custody import Authority
    from eva.learning.independent_method_outcome_receipt import _verify_signed_statement
    from eva.learning.preview_retained_snapshot import _NAME, _load_supervised_retained_file
    from research_trial_preparation import authenticate_research_parent
    from supervise_phase import _supervise_phase

    uids = _role_uids(cfg)
    request, coords = _coordinates(spec)
    custody_path = cfg["trust"]/"custodian.pub"
    _trusted_path(custody_path)
    public = _file_bytes(custody_path,uid=0,limit=32,private=False)
    custodian = Authority(public,request.scope.custodian_revision)
    authenticate_research_parent(spec,request,custodian)
    resolve = _authority_lookup(cfg)
    role = resolve(request.scope)
    if (role is None or role.revision != request.evaluator_revision
            or sha256(role.public_key).hexdigest() != coords[3]
            or not _idle(*uids)
            or os.path.lexists(cfg["private"]/"trial"/"retained")):
        raise PermissionError("preview_research_evaluator_unavailable_or_slot_closed")
    stop = _research_stopped_lease(cfg,initial)

    def unchanged():
        return (_read_trial_spec(cfg) == spec
                and (registration is None or _file_bytes(cfg["private"]/"trial"/"trial.json",
                     uid=uids[0],limit=131072,private=True)==registration)
                and _file_bytes(custody_path,uid=0,limit=32,private=False) == public)

    def live_parent():
        return stop() if unchanged() and resolve(request.scope) == role else None

    if live_parent() is None:
        raise PermissionError("preview_research_parent_not_stopped")
    if growth_cold is not None:
        from research_cold_handoff import preflight_before_a
        lock_fd,cold_fd = growth_cold
        cold_preflight = preflight_before_a(cfg,warm,scope=request.scope,
                                           live=live_parent,lock_fd=lock_fd)
    launch = warm.role(mode="evaluate")
    status = _supervise_phase(argv=launch.command,role_executable=launch.executable,
        home=launch.home,uid=launch.uid,gid=launch.gid,isolated=True,deadline=launch.deadline,
        authority_lookup=resolve,stopped_lookup=live_parent)
    if (not _idle(*uids) or _check_warm_pin(cfg) != initial or not unchanged()
            or resolve(request.scope) != role):
        raise PermissionError("preview_research_evaluation_state_changed")
    if status == "measured_no_adoption":
        return status
    if status is not None:
        raise PermissionError("preview_research_unknown_evaluator_result")
    live = _publish_research_after_warm(cfg,warm,initial=initial,evaluated_spec=spec,approved_public=public)
    db_id = tuple(initial["db"])
    with _closed_publication(cfg,database_id=db_id) as (retained,closed):
        fd = os.open(_NAME,_READ,dir_fd=retained)
        try:
            receipt = _load_supervised_retained_file(fd,closed.retained_sha256,operator_uid=uids[0])
            statement = json.loads(receipt.raw)
            issued, expires = statement["issued_at"], statement["expires_at"]
            if (_expected_scope(receipt.expected) != request.scope
                    or receipt.expected.intent_hash != spec["research_scope"]["statement"]["submission_sha256"]
                    or receipt.expected.comparison_evidence_manifest_sha256 != coords[2]
                    or not _verify_signed_statement(receipt.raw,receipt.signature,receipt.expected,role,issued,expires)
                    or not issued <= time() < expires
                    or _consume_closed_db(warm_fd,uids[0],db_id,lambda _:None) != closed.database_sha256
                    or live() is None or not _idle(*uids) or resolve(request.scope) != role
                    or not issued <= time() < expires):
                raise PermissionError("preview_research_publication_readback_changed")
        finally:
            os.close(fd)
    if growth_cold is not None:
        from research_cold_handoff import run_after_closed_a
        def live_adoption():
            until = min(expires,spec["research_scope"]["statement"]["expires_at"])
            return (live() if issued <= time() < until
                    and resolve(request.scope) == role else None)

        def signed_window(phase):
            from research_growth_window import check
            check(cfg,phase=phase,a_seconds=spec["deadline"],
                  outer_expiry=spec["research_scope"]["statement"]["expires_at"],
                  a_receipt_expiry=expires)
        return run_after_closed_a(cfg,preflight=cold_preflight,initial=initial,warm_fd=warm_fd,
                                  cold_fd=cold_fd,live=live_adoption,role=role,lock_fd=lock_fd,
                                  compare_warm=warm,
                                  **({"signed_window":signed_window} if registration is not None else {}))
    return "research_adoption_retained"


def _prepare_trial(cfg, warm, *, predecessor_lookup=None):
    """Real evaluator command; keep the common supervisor lock through exit."""
    from supervise_phase import _supervise_phase

    uids = _role_uids(cfg)
    if not _idle(*uids):
        raise PermissionError("preview_role_already_active")
    stop_lease=_research_stopped_lease(cfg,_check_warm_pin(cfg))
    launch = warm.role(mode="prepare")
    command, options = _protected_evaluator_options(launch, predecessor_lookup)
    _supervise_phase(argv=command, role_executable=launch.executable,
                     home=launch.home, uid=launch.uid, gid=launch.gid, isolated=True,
                     deadline=min(launch.deadline, 30), authority_lookup=_authority_lookup(cfg),
                     stopped_lookup=stop_lease, **options)
    if not _idle(*uids):
        raise PermissionError("preview_preparation_did_not_stop")


def _draft_enrollment(cfg, warm, action, *, predecessor_lookup=None):
    from supervise_phase import _supervise_phase

    uids = (cfg["evaluator_uid"],cfg["cold_uid"])
    if not _idle(*uids):
        raise PermissionError("preview_role_already_active")
    pin = _check_warm_pin(cfg)
    launch = warm.role(mode=action)
    command, options = _protected_evaluator_options(launch, predecessor_lookup)
    lease = {"format":"eva-preview-warm-stopped/1","profile_dev":pin["root"][0],
             "profile_ino":pin["root"][1],"database_dev":pin["db"][0],"database_ino":pin["db"][1]}
    _supervise_phase(argv=command, role_executable=launch.executable, home=launch.home,
                     uid=launch.uid,gid=launch.gid,isolated=True,deadline=min(launch.deadline,60),
                     authority_lookup=lambda scope:None,
                     stopped_lookup=lambda:lease if _check_warm_pin(cfg)==pin else None, **options)
    if not _idle(*uids) or _check_warm_pin(cfg)!=pin:
        raise PermissionError("preview_draft_reader_did_not_stop_or_profile_changed")

def _followup_phase(cfg, lock, action):
    """Opt in only from a protected existing deployment; callers supply no round."""
    from continuation_predecessor import slot_binding
    from deployment_material import _data_json, _file_bytes
    from first_prospective_coordinates import verified_first_initial
    from followup_slot_layout import Continuation, predecessor_from, scoped, slots

    chain=slots(cfg,lock)
    if not chain and (action!="authorize-local-prospective"
                      or not (cfg["state"]/"machine-custody"/"prospective.json").exists()):
        return cfg, None, None
    initial=cfg["private"]/"initial"
    initial_file=initial/"initial-first.json"
    if not initial_file.exists() and not chain:
        return cfg, None, None
    uid=cfg["evaluator_uid"]
    public=_file_bytes(cfg["trust"]/"custodian.pub",uid=0,limit=32,private=False)
    origin_raw=_file_bytes(initial_file,uid=uid,limit=131072,private=True)
    origin=verified_first_initial(_data_json(origin_raw),public)
    pack=origin["sourcepack_sha256"]
    pin=_check_warm_pin(cfg)
    allocate=action=="authorize-local-prospective"
    if allocate and cfg["state"].stat().st_mode & 0o111!=0o111:
        raise PermissionError("preview_followup_state_not_traversable")
    # A completely empty committed slot may be reopened by the exact same
    # ledger reservation if the previous phase stopped before any work.
    retry=allocate and bool(chain) and not any(
        any((chain[-1][0]/d).iterdir()) for d in ("custody","private/trial","private/drafts"))
    prior=(chain[-1] if chain else None) if allocate and not retry else (
        chain[-2] if len(chain)>1 else None)
    previous_cfg=cfg if prior is None else scoped(cfg,prior)
    pending=_read_stopped_followup(previous_cfg,_bound_cfg(previous_cfg),pin,
                                   first_sourcepack=pack,reserve=allocate)
    predecessor=predecessor_from(pending)
    packet=slot_binding(pending,predecessor)
    if allocate and not retry:
        chain=slots(cfg,lock,reserve=(predecessor,pending),public=public)
    root,row=chain[-1]
    if (row["round"]!=predecessor.round_number or row["packet"]!=packet
            or _file_bytes(initial_file,uid=uid,limit=131072,private=True)!=origin_raw):
        raise PermissionError("preview_followup_new_slot_binding_changed")

    def predecessor_lookup():
        # The prior evaluator already stopped. Current workers can only see
        # the new sub-scope, never the predecessor ledger or the root slot.
        current=slots(cfg,lock)
        if (not current or current[-1]!=(root,row) or _check_warm_pin(cfg)!=pin
                or _file_bytes(initial_file,uid=uid,limit=131072,private=True)!=origin_raw):
            raise PermissionError("preview_followup_pinned_predecessor_changed")
        return predecessor

    return scoped(cfg,chain[-1]), Continuation(initial,root/"custody",pending,predecessor), predecessor_lookup


def _report_trial_disposition(disposition):
    if disposition == "measured_no_adoption":
        print("EVA_MEASURED_NO_ADOPTION_RECORDED",flush=True)
        return 3
    if disposition == "research_adoption_retained":
        print("EVA_RESEARCH_ADOPTION_RETAINED_COLD_REUSE_NOT_RUN",flush=True)
        return 0
    # Only the closed legacy trial returns None on success.
    if disposition is not None:
        raise PermissionError("preview_unknown_trial_disposition")
    print("EVA_ORIGINAL_ADOPTION_AND_LATER_REUSE_OBSERVED",flush=True)
    return 0


def _report_native_growth(outcome):
    """Report safe stages; an observed C alone is not a growth pass."""
    if outcome == "measured_no_adoption":
        return _report_trial_disposition(outcome)
    if type(outcome) is not tuple or not outcome:
        raise PermissionError("preview_unknown_v3_trial_disposition")
    if outcome[0]=="matched_comparison_c_action_verified" and len(outcome)==5:
        from matched_later_dispatch import ClosedResearchComparison
        from matched_research_projection import STATUSES
        comparison=outcome[2]
        if type(comparison) is not ClosedResearchComparison or comparison.status not in STATUSES:
            raise PermissionError("preview_unknown_v3_comparison_disposition")
        print("EVA_PREVIEW_NATIVE_C_ACTION_VERIFIED",comparison.status,flush=True)
        # Execution verification alone does not establish positive contribution.
        return 0 if comparison.status in {"validated_acquisition_advantage","matched_blind_accuracy_gain"} else 3
    print("EVA_PREVIEW_NATIVE_GROWTH_UNVERIFIED",flush=True)
    return 3

def _main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "daily-evaluator-check", "daily-evaluator-assess", "provision-local-custody", "ensure-preseal-custody", "init", "founder", "pending", "authorize-local-initial",
                                           "observe", "continue", "reconsider", "authorize-local-prospective", "register-local-evaluator", "prepare", "run",
                                           "draft-initial", "draft-custody", "draft-trial", "validate-founder-policy", "install-founder-policy", "prepare-founder-material", "review-founder-material", "seal-founder-material", "verify-presealed-founder-material", "publish-reviewed-founder-placement",
                                           "pack-initial", "pack-trial", "pack-automatic-initial", "pack-automatic-trial"))
    parser.add_argument("--import-name",help="UTF-8 reading material on stdin; continue only")
    parser.add_argument("--duration-seconds",type=int,help="Bounded keyless cognition window; continue only")
    arg = parser.parse_args(argv)
    if arg.duration_seconds is not None:
        from continuation_limits import valid
        if arg.action!="continue" or not valid(arg.duration_seconds):
            parser.error("--duration-seconds requires continue and a bounded window (10–3660 seconds)")
    if arg.import_name is not None and arg.action!="continue":
        parser.error("--import-name requires continue")
    if arg.action in {"daily-evaluator-check", "daily-evaluator-assess"}:
        # No Founder/Test01 configuration or data paths are opened.
        try:
            if os.getuid() != 0 or os.geteuid() != 0:
                raise PermissionError("daily_native_root_required")
            _trusted_path(Path(__file__).absolute())
            _trusted_path(_PACKAGE/"operator"/"daily_native_check.py")
            _trusted_path(_PACKAGE/"operator"/"daily_native_operator.py")
        except OSError:
            print("EVA_DAILY_NATIVE_REFUSED HOST root_and_verified_package_required",flush=True)
            return 2
        sys.path.insert(0,str(_PACKAGE/"operator"))
        if arg.action == "daily-evaluator-assess":
            from daily_native_operator import main
            return main()
        from daily_native_check import check
        return check()
    phase = "PUBLIC_BOOTSTRAP"
    try:
        if os.getuid() != 0 or os.geteuid() != 0:
            raise PermissionError("preview_supervisor_requires_root")
        cfg = _config()
        _bootstrap(cfg)
        from eva.learning.preview_operator_host import _native_users
        if not _native_users():
            raise PermissionError("preview_supervisor_requires_native_wsl2")
        lock = _locked_phase(cfg)
        try:
            phase = "PRECHECK"
            warm = _bound_cfg(cfg)
            _preflight(cfg, warm)
            print("EVA_WSL_PROTECTED_PREFLIGHT_PASS", flush=True)
            from research_founder_capture import armed as captured_founder
            protected_capture = captured_founder(cfg)
            if protected_capture and arg.action in {"observe","continue","reconsider","authorize-local-initial",
                    "authorize-local-prospective","register-local-evaluator","prepare","draft-initial","draft-custody",
                    "draft-trial","pack-automatic-initial","pack-automatic-trial"}:
                phase="FOUNDER_CAPTURE"
                raise PermissionError("preview_founder_unwitnessed_route_blocked")
            if arg.action == "provision-local-custody":
                phase = "LOCAL_CUSTODY_BOOTSTRAP"
                from local_custody_bootstrap import provision_local_custody
                if (any(any(cfg[k].iterdir()) for k in ("warm", "cold", "founder"))
                        or any((cfg["state"]/n).exists() for n in ("profile.json", "founder-profile.json"))
                        or not _idle(*_role_uids(cfg))):
                    raise PermissionError("preview_custody_requires_fresh_disposable_deployment")
                provision_local_custody(cfg["state"], cfg["trust"])
                print("EVA_PREVIEW_MACHINE_CUSTODY_ANCHOR_CREATED", flush=True)
            if arg.action == "ensure-preseal-custody":
                phase = "LOCAL_CUSTODY_BOOTSTRAP"
                from local_custody_bootstrap import _ensure_preseal_custody,_verify_local_custody
                from research_birth_recovery import WITNESS
                from research_founder_capture import BASELINE, CLOSED, PRESEAL, START, UNTRACED, WIRE_REVIEW
                from research_formal_prepare import validate_policy_approval
                validate_policy_approval(sys.stdin.buffer.read(66))
                state=cfg["state"]
                if (os.environ.get("WSL_DISTRO_NAME")!="EVA-R21-Disposable-Test01"
                        or not _idle(*_role_uids(cfg))
                        or any(any(cfg[k].iterdir()) for k in ("warm","cold"))
                        or any(os.path.lexists(state/n) for n in (
                            START,CLOSED,PRESEAL,UNTRACED,WIRE_REVIEW,
                            "profile.json","research-birth-transfer.json"))):
                    raise PermissionError("preview_custody_requires_fresh_disposable_deployment")
                if os.path.lexists(state/WITNESS):
                    # A born identity may only use the exact complete existing pair.
                    # The following init phase must independently replay/check the witness.
                    _verify_local_custody(state,cfg["trust"])
                else:
                    if (any(any(cfg[k].iterdir()) for k in ("founder","founder_input"))
                            or any(os.path.lexists(state/n) for n in (
                                BASELINE,"founder-profile.json","research-birth.json"))):
                        raise PermissionError("preview_custody_requires_fresh_disposable_deployment")
                    _ensure_preseal_custody(state,cfg["trust"])
                print("EVA_PREVIEW_PRESEAL_CUSTODY_VERIFIED",flush=True)
            if arg.action == "init":
                phase = "INIT"
                _initialize(cfg)
                print("EVA_DISPOSABLE_PROFILE_CREATED", flush=True)
            if arg.action == "validate-founder-policy":
                phase = "FOUNDER_MATERIAL_POLICY"
                from research_formal_prepare import validate_policy_approval
                validate_policy_approval(sys.stdin.buffer.read(66))
                print("EVA_PREVIEW_FOUNDER_MATERIAL_POLICY_MATCHED",flush=True)
            if arg.action == "install-founder-policy":
                phase = "FOUNDER_MATERIAL_POLICY"
                from research_formal_prepare import install_approved_policy
                install_approved_policy(cfg,sys.stdin.buffer.read(66),lock_fd=lock)
                print("EVA_PREVIEW_FOUNDER_MATERIAL_POLICY_PIN_INSTALLED",flush=True)
            if arg.action == "prepare-founder-material":
                phase = "FOUNDER_MATERIAL_PREPARATION"
                from research_formal_prepare import prepare_ab
                counts,b_cases=prepare_ab(cfg,warm,lock_fd=lock)
                print("EVA_PREVIEW_FOUNDER_MATERIAL_PROPOSAL_PREPARED",
                      *(f"{key}={counts[key]}" for key in ("training","holdout","replay")),
                      f"blind={b_cases}",flush=True)
            if arg.action == "review-founder-material":
                phase = "FOUNDER_MATERIAL_REVIEW"
                from research_formal_preseal_review import approve
                counts,b_cases=approve(cfg,warm,lock_fd=lock)
                print("EVA_PREVIEW_FOUNDER_MATERIAL_REVIEW_APPROVED",
                      *(f"{key}={counts[key]}" for key in ("training","holdout","replay")),
                      f"blind={b_cases}",flush=True)
            if arg.action == "seal-founder-material":
                phase = "FOUNDER_MATERIAL_PRESEAL"
                from research_formal_signature_publish import publish_reviewed_founder
                publish_reviewed_founder(cfg,lock_fd=lock)
                print("EVA_PREVIEW_FOUNDER_MATERIAL_PRESEALED",flush=True)
            if arg.action == "verify-presealed-founder-material":
                phase = "FOUNDER_MATERIAL_PRESEAL_VERIFY"
                from research_formal_signature_publish import _read,publish_reviewed_founder
                from research_formal_prepare import validate_policy_approval
                from research_founder_capture import A_POLICY_PIN
                policy=validate_policy_approval(sys.stdin.buffer.read(66))
                if (_read(cfg["state"]/A_POLICY_PIN,64,private=True)!=policy):
                    raise PermissionError("preview_formal_policy_pin_changed")
                publish_reviewed_founder(cfg,lock_fd=lock,verify_only=True)
                if (_read(cfg["state"]/A_POLICY_PIN,64,private=True)!=policy):
                    raise PermissionError("preview_formal_policy_pin_changed")
                print("EVA_PREVIEW_FOUNDER_EXISTING_PRESEAL_VERIFIED",flush=True)
            if arg.action == "publish-reviewed-founder-placement":
                phase = "FOUNDER_MATERIAL_CLOSED_APPROVAL"
                from research_formal_signature_publish import publish_reviewed_placement
                publish_reviewed_placement(cfg,warm,lock_fd=lock)
                print("EVA_PREVIEW_FOUNDER_REVIEWED_PLACEMENT_PUBLISHED",flush=True)
            if arg.action == "founder":
                phase = "FOUNDER"
                if protected_capture:
                    from research_founder_capture import run as capture
                    from research_founder_projection import load_reviewer
                    from research_formal_material import pinned_files
                    capture(cfg, warm, lock_fd=lock,
                            review_factory=lambda seal,birth:load_reviewer(cfg,seal,birth),
                            check_material=lambda seal:pinned_files(cfg,seal))
                else:
                    from research_founder_capture import note_untraced_start
                    note_untraced_start(cfg, lock_fd=lock)
                    _run_founder(cfg, warm)
                print("EVA_PREVIEW_FOUNDER_EVIDENCE_TRANSFERRED",flush=True)
            if arg.action == "pending":
                phase = "PENDING"
                if protected_capture:
                    from research_origin_intake_host import read_stopped_inventory
                    result=read_stopped_inventory(cfg,warm,lock_fd=lock)
                    print("EVA_PREVIEW_PROTECTED_ORIGIN_COUNT",len(result["items"]),flush=True)
                    return 0
                from supervise_phase import _supervise_phase
                from eva.kernel import canonical
                pin = _check_warm_pin(cfg)
                launch = warm.role(mode="pending")
                coordinates = _supervise_phase(argv=(*launch.command,canonical(pin)),
                    role_executable=launch.executable, home=launch.home,
                    uid=launch.uid, gid=launch.gid, isolated=True, deadline=15,
                    pending_coordinates=True)
                if not _idle(*_role_uids(cfg)):
                    raise PermissionError("preview_pending_reader_did_not_stop")
                print(coordinates, flush=True)
            if arg.action in {"pack-initial","pack-trial","pack-automatic-initial","pack-automatic-trial"}:
                phase = "COHORT_OBSERVATION_PACK"
                from supervise_phase import _supervise_phase
                launch = warm.role(mode=arg.action)
                _supervise_phase(argv=launch.command,role_executable=launch.executable,home=launch.home,
                    uid=launch.uid,gid=launch.gid,isolated=True,deadline=min(launch.deadline,60))
                if not _idle(*_role_uids(cfg)):
                    raise PermissionError("preview_cohort_packer_did_not_stop")
                print("EVA_PROTECTED_COHORT_OBSERVED_AND_SEALED",flush=True)
            if arg.action in {"draft-initial","draft-custody","draft-trial"}:
                phase = "UNSIGNED_ENROLLMENT_DRAFT"
                _draft_enrollment(cfg, warm, arg.action)
                print("EVA_UNSIGNED_ENROLLMENT_DRAFT_WRITTEN",flush=True)
            if arg.action == "authorize-local-initial":
                phase = "LOCAL_INITIAL_OBSERVATION_GRANT"
                from local_initial_authorization import authorize_local_initial
                authorize_local_initial(cfg,warm)
                print("EVA_PREVIEW_LOCAL_INITIAL_OBSERVATION_GRANTED",flush=True)
            if arg.action == "observe":
                phase = "INITIAL_OBSERVATION"
                from first_alternate_sequence import run_initial_first_alternate
                from first_alternate_protected_launch import commit_choice, prepare_offer

                status=run_initial_first_alternate(cfg,warm,lock_fd=lock,
                    prepare_offer=prepare_offer,commit_choice=commit_choice,timeout=60,resume_initial=True)
                if status == "not_first_origin":
                    if _observe_initial(cfg,warm) is not False:
                        raise PermissionError("preview_initial_mode_changed")
                    print("EVA_INITIAL_RECONSIDERATION_RECORDED",flush=True)
                elif status == "selected":
                    print("EVA_FIRST_ALTERNATE_READY_FOR_INDEPENDENT_REVIEW",flush=True)
                else:
                    print("EVA_FIRST_ALTERNATE_NOT_SELECTED",status,flush=True)
                    return 2
            if arg.action=="continue":
                phase="CONTINUE_COGNITION"
                from eva.kernel import canonical
                from first_alternate_protected_launch import _phase
                from protected_first_alternate_role import PROJECT, Phase
                from supervise_phase import _supervise_phase
                pin=_check_warm_pin(cfg)
                if _phase(cfg,warm,pin,PROJECT,Phase(project=True))!="experience_ready":
                    print("EVA_PREVIEW_CONTINUATION_NO_TERMINAL_OBSERVATION",flush=True)
                    return 2
                warm.preflight()
                if not _idle(*_role_uids(cfg)) or _check_warm_pin(cfg)!=pin:
                    raise PermissionError("preview_continuation_binding_changed")
                launch=warm.role(mode="continue-cognition")
                from continuation_limits import SHUTDOWN_SECONDS, supervisor_deadline, valid
                seconds=arg.duration_seconds if arg.duration_seconds is not None else launch.deadline-SHUTDOWN_SECONDS
                if not valid(seconds):
                    raise PermissionError("preview_continuation_phase_too_short")
                deadline=supervisor_deadline(seconds)
                from continuation_sources import stage
                with stage(cfg["state"],arg.import_name,sys.stdin.buffer,uid=launch.uid,gid=launch.gid) as intake:
                    command=launch.command
                    if intake is not None:
                        from eva.perception.file_access import _linux_mounts
                        _trusted_path(intake,directory=True,leaf_uid=launch.uid)
                        _linux_mounts(intake)
                        command=(*command[:1],"--ro-bind",str(intake),"/continuation-source",*command[1:])
                    if _check_warm_pin(cfg)!=pin or not _idle(*_role_uids(cfg)):
                        raise PermissionError("preview_continuation_binding_changed")
                    print("EVA_PREVIEW_CONTINUATION_STARTED",flush=True)
                    disposition=_supervise_phase(argv=(*command,canonical(pin),str(seconds)),
                        role_executable=launch.executable,home=launch.home,uid=launch.uid,gid=launch.gid,
                        isolated=True,deadline=deadline,continuation_model=True)
                if (not _idle(*_role_uids(cfg)) or _check_warm_pin(cfg)!=pin or
                        any(os.path.lexists(cfg["warm"]/("eva.sqlite"+s)) for s in
                            ("-wal","-shm","-journal",".recovery-required"))):
                    raise PermissionError("preview_continuation_stop_unproved")
                print("EVA_PREVIEW_CONTINUATION_SAVED_AND_STOPPED",disposition,flush=True)
                if disposition in {"model_unavailable","technical_recovery","resource_wait","background_disabled"}:
                    return 2
            if arg.action == "reconsider":
                phase = "AFTER_MEASURED_NONADOPTION"
                from functools import partial
                from first_alternate_sequence import run_initial_first_alternate
                from first_alternate_protected_launch import commit_choice, prepare_offer

                status=run_initial_first_alternate(cfg,warm,lock_fd=lock,timeout=60,followup=True,
                    prepare_offer=partial(prepare_offer,followup=True),
                    commit_choice=partial(commit_choice,followup=True))
                from protected_first_alternate_role import PREPARE_DISPOSITIONS
                if status not in PREPARE_DISPOSITIONS | {"exhausted"}:
                    raise PermissionError("preview_followup_missing_protected_origin")
                print("EVA_MEASURED_FOLLOWUP_PLAN_ONLY",status,flush=True)
            if arg.action in {"authorize-local-prospective","register-local-evaluator","prepare","run"}:
                phase={"authorize-local-prospective":"LOCAL_PROSPECTIVE_PROTECTION",
                       "register-local-evaluator":"LOCAL_EVALUATOR_REGISTRATION",
                       "prepare":"PREPARE","run":"TRIAL"}[arg.action]
                if arg.action=="run" and (protected_capture or any(os.path.lexists(cfg["state"]/name) for name in (
                        "v3-registration", "research-stock-approval.json", "research-stock.json", "research-blind",
                        "research-exposure-approval.json"))):
                    phase="TRIAL"
                    from research_native_launch import run_approved
                    return _report_native_growth(run_approved(cfg,warm,lock_fd=lock))
                scoped_cfg,continuation,lookup=_followup_phase(cfg,lock,arg.action)
                if continuation is not None:
                    scoped_warm=_bound_cfg(scoped_cfg)
                    scoped_warm.preflight()
                    options={"continuation":continuation,"predecessor_lookup":lookup}
                else:
                    scoped_warm=warm
                    options={}
                if arg.action=="authorize-local-prospective":
                    from local_prospective_authorization import authorize_local_prospective
                    authorize_local_prospective(scoped_cfg,scoped_warm,**options)
                    print("EVA_PREVIEW_LOCAL_PROSPECTIVE_CUSTODY_SEALED",flush=True)
                elif arg.action=="register-local-evaluator":
                    from local_evaluator_publication import register_local_evaluator
                    register_local_evaluator(scoped_cfg,scoped_warm,**options)
                    print("EVA_PREVIEW_LOCAL_EVALUATOR_REGISTERED",flush=True)
                elif arg.action=="prepare":
                    _prepare_trial(scoped_cfg,scoped_warm,
                                   **({"predecessor_lookup":lookup} if continuation is not None else {}))
                    print("EVA_OPERATOR_TRIAL_RESERVED",flush=True)
                else:
                    disposition = _trial(scoped_cfg,scoped_warm,**options)
                    return _report_trial_disposition(disposition)
        finally:
            os.close(lock)
    except Exception as exc:
        if phase=="CONTINUE_COGNITION":
            from continuation_lamq import ContinuationChannelError
            if isinstance(exc,ContinuationChannelError):
                print("EVA_PREVIEW_CONTINUATION_CHANNEL_REFUSED",str(exc),file=sys.stderr,flush=True)
        if isinstance(exc, PermissionError):
            # A failed diagnostic must not replace the original refusal or
            # change its return code. Retain the existing final line.
            try:
                from preview_refusal_detail import permission_detail
                detail = permission_detail(phase, exc)
                if detail is not None:
                    print("EVA_PREVIEW_REFUSAL_DETAIL", detail, file=sys.stderr, flush=True)
            except (ImportError, OSError, TypeError, ValueError):
                pass
        # Do not print evaluator input or arbitrary exception text. Nonzero,
        # with a coarse stage. In particular PRECHECK means no real trial.
        print("EVA_PREVIEW_REFUSED", phase, type(exc).__name__, file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
