"""Dedicated WSL Daily evaluator preflight. Does not open or issue approvals."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import pwd
import stat
import subprocess

CONFIG = Path("/etc/eva-daily-evaluator/launch.json")
ROOT = Path("/var/lib/eva-daily-evaluator")
ROLES = ("evaluator_uid", "evaluator_gid", "learner_uid", "learner_gid")
PATHS = ("python", "python_prefix", "dependencies")
PROTECTED = ("reserved", "assessment", "retention")
FIELDS = {"format", *PATHS, *ROLES}
REASON = {
    "HOST": "native_WSL2_required",
    "CONFIG": "dedicated_configuration_or_roles_invalid",
    "RUNTIME": "installed_runtime_not_pinned",
    "STORAGE": "custody_paths_not_private_local_or_distinct",
    "LOCK": "supervisor_lock_not_available",
    "ROLE": "evaluator_start_or_confinement_not_verified",
}


def _read_config():
    from wsl_preview import _trusted_path

    _trusted_path(CONFIG)
    with CONFIG.open("rb") as stream:
        raw = stream.read(8193)
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("daily_native_duplicate_config")
        return result
    if not 0 < len(raw) <= 8192:
        raise ValueError("daily_native_config_size")
    value = json.loads(raw, object_pairs_hook=unique)
    if type(value) is not dict or value.keys() != FIELDS or value["format"] != "eva-daily-evaluator-launch/1":
        raise ValueError("daily_native_config_shape")
    if (any(type(value[k]) is not int or not 0 < value[k] < 2**32-1 for k in ROLES)
            or value["evaluator_uid"] == value["learner_uid"]
            or value["evaluator_gid"] == value["learner_gid"]):
        raise PermissionError("daily_native_distinct_roles")
    for role in ("evaluator", "learner"):
        if pwd.getpwuid(value[role + "_uid"]).pw_gid != value[role + "_gid"]:
            raise PermissionError("daily_native_role_not_provisioned")
    for k in PATHS:
        if type(value[k]) is not str:
            raise ValueError("daily_native_config_path")
        value[k] = Path(value[k])
        if not value[k].is_absolute() or ".." in value[k].parts or value[k] == Path("/"):
            raise PermissionError("daily_native_config_path")
    return value


def _storage(cfg):
    from eva.perception.file_access import _linux_mounts
    from wsl_preview import _trusted_path

    roots = (ROOT, *(ROOT / name for name in PROTECTED), ROOT / "trust")
    ids = set()
    for path in roots:
        _linux_mounts(path)
        owner = cfg["evaluator_uid"] if path.name in {"assessment", "retention"} else 0
        _trusted_path(path, leaf_uid=owner, private=path != ROOT, directory=True)
        info = path.lstat()
        ids.add((info.st_dev, info.st_ino))
    if len(ids) != len(roots) or stat.S_IMODE(ROOT.lstat().st_mode) != 0o711:
        raise PermissionError("daily_native_aliased_or_untraversable")
    return tuple((path, path.lstat().st_dev, path.lstat().st_ino) for path in roots)


@contextmanager
def _lock():
    fd = os.open(ROOT / "daily.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or info.st_nlink != 1 or info.st_mode & 0o077:
            raise PermissionError("daily_native_lock_permissions")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def _probe(cfg):
    from wsl_preview import _PACKAGE, _idle
    from wsl_warm_launch import _WarmStage

    uids = (cfg["learner_uid"], cfg["evaluator_uid"])
    if not _idle(*uids):
        raise PermissionError("daily_native_reserved_role_busy")
    warm = _WarmStage(_PACKAGE, cfg["python_prefix"], cfg["python"], cfg["dependencies"],
                      cfg["evaluator_uid"], cfg["evaluator_gid"], ROOT / "reserved",
                      ROOT / "assessment", ROOT / "trust", 24)
    # Existing bwrap interpreter probe has no private mounts and runs the
    # actual nested worker confinement check before the supervisor returns.
    warm.preflight()
    if not _idle(*uids):
        raise PermissionError("daily_native_role_not_stopped")
    return warm


def check(*, emit=print):
    from wsl_preview import _bootstrap

    phase = "HOST"
    try:
        kernel = os.uname().release.lower()
        if os.getuid() != 0 or os.geteuid() != 0 or "microsoft" not in kernel or "wsl2" not in kernel:
            raise PermissionError("daily_native_requires_wsl")
        phase = "CONFIG"
        cfg = _read_config()
        phase = "RUNTIME"
        _bootstrap(cfg)
        from eva.learning.preview_operator_host import _native_users
        phase = "HOST"
        if not _native_users():
            raise PermissionError("daily_native_unmapped_wsl_required")
        phase = "STORAGE"
        before = _storage(cfg)
        phase = "LOCK"
        with _lock():
            phase = "ROLE"
            _probe(cfg)
            phase = "STORAGE"
            if _storage(cfg) != before:
                raise PermissionError("daily_native_storage_changed")
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError):
        emit("EVA_DAILY_NATIVE_REFUSED " + phase + " " + REASON[phase])
        return 2
    emit("EVA_DAILY_NATIVE_ROLE_READY keys_opened=0 material_opened=0")
    return 0


def launch_assessment(warm, phase, *, input_slot, retention, deadline):
    """Trusted-host only: preflight + independently staged slot + live stop lease.

    No transfer or CLI argument can select these directories. A separate host
    service must prove and hold the stopped-profile lease around this call.
    """
    from daily_assessment_channel import ENTRY, MODE, Phase
    from eva.perception.file_access import _linux_mounts
    from wsl_preview import _trusted_path, _idle, _PACKAGE
    from wsl_warm_launch import _WarmStage, _same_scope
    from supervise_phase import _supervise_phase

    if (type(warm) is not _WarmStage or warm.package_root != _PACKAGE
            or not warm._passed or type(phase) is not Phase or not phase.live()
            or warm.trial_root != ROOT / "assessment" or input_slot != ROOT / "dispatch"
            or retention != ROOT / "retention" or not _idle(warm.evaluator_uid)):
        raise PermissionError("daily_assessment_native_not_ready")
    _trusted_path(_PACKAGE / "operator" / Path(ENTRY).name)
    if any(_same_scope(private, public) for private in (input_slot, retention, warm.trial_root)
           for public in (_PACKAGE, warm.python_prefix, warm.dependency_root, Path("/usr"))):
        raise PermissionError("daily_assessment_native_slot_overlap")
    for path in (input_slot, retention, warm.trial_root):
        _linux_mounts(path)
    _trusted_path(input_slot, directory=True)
    if stat.S_IMODE(input_slot.lstat().st_mode) != 0o710 or input_slot.lstat().st_gid != warm.evaluator_gid:
        raise PermissionError("daily_assessment_native_slot_permissions")
    for name in ("assignment.json", "nomination.json", "approval.json", "approval.bin",
                 "reviewer-public.bin", "verdict-public.bin", "signer.bin"):
        # The trusted path helper pins root ownership and rejects symbolic links.
        path = input_slot / name
        _trusted_path(path)
        info = path.lstat()
        if info.st_gid != warm.evaluator_gid or stat.S_IMODE(info.st_mode) != 0o440:
            raise PermissionError("daily_assessment_native_file_permissions")
    for path in (retention, warm.trial_root):
        _trusted_path(path, directory=True, private=True, leaf_uid=warm.evaluator_uid)
    cmd = list(warm._argv(mode="probe"))
    cmd[-2:] = [ENTRY, MODE]
    index = cmd.index("--setenv")
    cmd[index:index] = ["--ro-bind", str(input_slot), "/daily-input",
                        "--bind", str(warm.trial_root), "/daily-state",
                        "--bind", str(retention), "/daily-retention"]
    object.__setattr__(warm, "_passed", False)
    return _supervise_phase(argv=tuple(cmd), role_executable=str(warm.python_executable),
        home="/", uid=warm.evaluator_uid, gid=warm.evaluator_gid, isolated=True,
        deadline=deadline, daily_assessment=phase)
