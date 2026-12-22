"""Run the existing V3 custody draft in a scoped stopped evaluator role."""
import os
from hashlib import sha256
import stat

from deployment_material import _file_bytes
from supervise_phase import _supervise_phase
from wsl_warm_launch import _trusted_path


def run_custody_draft(cfg, role, *, lock_fd, stopped_lookup, authorized_pins):
    """Requires fixed files staged by independent custody and fresh preflight.

    No legacy trial/drafts folders and no signing material are mounted. The
    caller supplies a live independent binding under the same root phase lock.
    """
    from eva.learning.preview_operator_host import _private_path
    from eva.perception.file_access import _linux_mounts
    from first_alternate_sequence import _require_existing_lock
    from wsl_preview import _idle, _role_uids, _research_stopped_lease, _check_warm_pin

    if os.getuid() != 0 or os.geteuid() != 0 or not role._passed:
        raise PermissionError("preview_v3_draft_needs_protected_preflight")
    _require_existing_lock(cfg, lock_fd)
    object.__setattr__(role, "_passed", False)
    role.verify_directory_permissions()
    uid = cfg["evaluator_uid"]
    if (role.evaluator_uid != uid or role.evaluator_gid != cfg["evaluator_gid"]
            or role.trial_root != cfg["warm"] or not _idle(*_role_uids(cfg))):
        raise PermissionError("preview_v3_draft_roles_not_stopped")
    stopped_db = _research_stopped_lease(cfg, _check_warm_pin(cfg))
    lease = stopped_db()
    if type(lease) is not dict or stopped_lookup() != lease:
        raise PermissionError("preview_v3_draft_stopped_binding_lost")
    lease = dict(lease)

    phase = cfg["state"] / "v3-registration" / "draft"
    output = cfg["private"] / "v3-reg-draft-out"
    source = {"custody.request.json": (uid, 0o400, "/drafts/custody.request.json"),
              "research-precommit.json": (0, 0o444, "/trusted/research-precommit.json"),
              "cohort.sqlite": (uid, 0o400, "/draft-cohort/cohort.sqlite")}

    def stamp(info):
        return (info.st_dev, info.st_ino, info.st_uid, info.st_gid, info.st_nlink,
                info.st_mode, info.st_size, info.st_ctime_ns, info.st_mtime_ns)

    def pin_inputs():
        _trusted_path(phase, directory=True)
        if set(os.listdir(phase)) != set(source):
            raise PermissionError("preview_v3_draft_wrong_inventory")
        stamps = [stamp(phase.lstat()), tuple(sorted(_linux_mounts(phase)))]
        for name, (owner, mode, _) in source.items():
            path = phase / name
            _trusted_path(path, leaf_uid=owner)
            st = path.lstat()
            if stat.S_IMODE(st.st_mode) != mode:
                raise PermissionError("preview_v3_draft_wrong_input_permissions")
            stamps.append((stamp(st), tuple(sorted(_linux_mounts(path)))))
        return tuple(stamps)

    def hashes():
        return {
            "request_sha256": sha256(_file_bytes(phase / "custody.request.json", uid=uid, limit=131072, private=True)).hexdigest(),
            "precommit_sha256": sha256(_file_bytes(phase / "research-precommit.json", uid=0, limit=24576, private=False)).hexdigest(),
        }

    frozen = pin_inputs()
    output_pin = _private_path(output, evaluator=uid, owner=uid)
    output_mounts = tuple(sorted(_linux_mounts(output)))
    actual = hashes()
    if any(output.iterdir()) or authorized_pins(dict(lease)) != actual:
        raise PermissionError("preview_v3_draft_unapproved_inputs")

    def live():
        _require_existing_lock(cfg, lock_fd)
        try:
            return (stopped_db() == lease and stopped_lookup() == lease
                    and pin_inputs() == frozen and hashes() == actual
                    and authorized_pins(dict(lease)) == actual
                    and _private_path(output, evaluator=uid, owner=uid) == output_pin
                    and tuple(sorted(_linux_mounts(output))) == output_mounts)
        except (OSError, ValueError):
            return False

    cmd = list(role._argv(mode="probe"))
    cmd[-1] = "draft-custody"
    start = cmd.index("--setenv")
    mounts = ["--ro-bind", str(role.trial_root), "/trial", "--dir", "/draft-cohort",
              "--bind", str(output), "/drafts"]
    for name, (_, _, target) in source.items():
        mounts.extend(("--ro-bind", str(phase / name), target))
    cmd[start:start] = mounts
    if not live():
        raise PermissionError("preview_v3_draft_stopped_binding_lost")
    _supervise_phase(argv=tuple(cmd), role_executable=str(role.python_executable), home="/",
                     uid=uid, gid=role.evaluator_gid, isolated=True, deadline=min(role.deadline, 60),
                     authority_lookup=lambda _scope: None, stopped_lookup=lambda: dict(lease) if live() else None)
    if not _idle(*_role_uids(cfg)) or not live() or set(os.listdir(output)) != {"custody.draft.json"}:
        raise PermissionError("preview_v3_draft_output_unproved")
    raw = _file_bytes(output / "custody.draft.json", uid=uid, limit=131072, private=True)
    if not live() or set(os.listdir(output)) != {"custody.draft.json"}:
        raise PermissionError("preview_v3_draft_output_unproved")
    return raw
