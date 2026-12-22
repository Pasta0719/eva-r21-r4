"""Root-only sandbox launch for v3 registration. No public activation."""
from pathlib import Path
import os
import stat

from supervise_phase import _supervise_phase
from wsl_warm_launch import _same_scope, _trusted_path

_BEGIN = "research-register-begin"
_REBUILD = "research-register-rebuild"
_FINAL = "research-register-finalize"
_MODES = frozenset((_BEGIN,_REBUILD,_FINAL))
_COMMON = ("request.json","custody-approval.json","cohort.sqlite","custodian.pub")
_REBUILD_INPUT = ("stage.json","rebuild-binding.json")
_FINAL_INPUT = ("stage.json","detached-outer.json","reserved-evaluator.ed25519")
_DEST = {k:"/registration-input/"+k for k in (*_COMMON,*_REBUILD_INPUT,*_FINAL_INPUT)}
_DEST["cohort.sqlite"]="/draft-cohort/cohort.sqlite"


def _layout(cfg, mode):
    if mode not in _MODES:
        raise PermissionError("preview_v3_registration_unknown_mode")
    name,extra={_BEGIN:("begin",()),_REBUILD:("rebuild",_REBUILD_INPUT),
                _FINAL:("finalize",_FINAL_INPUT)}[mode]
    return (cfg["state"]/"v3-registration"/name, (*_COMMON,*extra),
            cfg["private"]/f"v3-reg-{name}-out")


def _checked_phase(cfg, role, mode):
    if mode not in _MODES:
        raise PermissionError("preview_v3_registration_unknown_mode")
    # Stock files are staged by root in separate immutable phase directories,
    # not writable previous-role output or the legacy trial/drafts scope.
    root,files,output=_layout(cfg,mode)
    _trusted_path(root,directory=True)
    from eva.perception.file_access import _linux_mounts
    _linux_mounts(root)
    _linux_mounts(output)
    if {p.name for p in root.iterdir()}!=set(files):
        raise PermissionError("preview_v3_registration_unexpected_input")
    # All inputs belong to immutable, root-controlled parents. Role-owned
    # files are exposed RO and are not writable through any alias in the child.
    for name in files:
        path=root/name
        # The single-UID user namespace maps the evaluator, not host root.
        # Root-owned parent controls every name; the child only sees RO binds.
        _trusted_path(path,leaf_uid=role.evaluator_uid)
        st=path.lstat()
        if stat.S_IMODE(st.st_mode)!=0o400:
            raise PermissionError("preview_v3_registration_unexpected_input_permissions")
    from eva.learning.preview_operator_host import _private_path
    _private_path(output,evaluator=role.evaluator_uid,owner=role.evaluator_uid)
    if any(output.iterdir()) or _same_scope(output,root):
        raise PermissionError("preview_v3_registration_nonempty_output")
    return root,files,output


def _build(cfg, role, mode):
    root,files,output=_checked_phase(cfg,role,mode)
    cmd=list(role._argv(mode="probe"))
    cmd[-1]=mode
    before=cmd.index("--setenv")
    bindings=["--dir","/registration-input","--dir","/draft-cohort",
              "--ro-bind",str(role.trial_root),"/trial",
              "--bind",str(output),"/registration-output"]
    for name in files:
        bindings.extend(("--ro-bind",str(root/name),_DEST[name]))
    cmd[before:before]=bindings
    return tuple(cmd)


def _phase_pin(cfg, role, mode):
    """Bind exact mounted input names and output inode across role execution."""
    from eva.perception.file_access import _linux_mounts
    root,names,output=_layout(cfg,mode)
    if set(os.listdir(root)) != set(names):
        raise PermissionError("preview_v3_registration_unexpected_input")

    def directory(path):
        info=path.lstat()
        stamp=(info.st_dev,info.st_ino,info.st_mode,info.st_uid,info.st_gid)
        return stamp,tuple(sorted(_linux_mounts(path)))

    def file(path):
        info=path.lstat()
        return (info.st_dev,info.st_ino,info.st_mode,info.st_uid,info.st_gid,
                info.st_nlink,info.st_size,info.st_ctime_ns,info.st_mtime_ns,
                tuple(sorted(_linux_mounts(path))))

    return directory(root),directory(output),tuple(file(root/name) for name in names)


def _supervise_registration(cfg, role, mode, *, lock_fd, stopped_lookup, authorize_phase):
    """Only under the existing root supervisor lock and stopped profile lease."""
    from first_alternate_sequence import _require_existing_lock
    from wsl_preview import _idle

    if mode not in _MODES or os.getuid()!=0 or os.geteuid()!=0 or not role._passed:
        raise PermissionError("preview_v3_registration_protected_preflight_required")
    _require_existing_lock(cfg,lock_fd)
    # Existing one-shot preflight is consumed before any private mount.
    object.__setattr__(role,"_passed",False)
    role.verify_directory_permissions()
    uids=(cfg["evaluator_uid"],cfg["cold_uid"],cfg["founder_uid"])
    if (role.evaluator_uid!=uids[0] or role.evaluator_gid!=cfg["evaluator_gid"]
            or role.trial_root!=cfg["warm"] or not _idle(*uids)):
        raise PermissionError("preview_v3_registration_role_not_stopped")
    lease=stopped_lookup()
    if lease is None:
        raise PermissionError("preview_v3_registration_no_stopped_lease")
    # Root must bind the exact current stock, and finalize additionally the
    # authentic detached custody before a signer mount can even be formed.
    admission=authorize_phase(mode, lease)
    from eva.learning.method_lifecycle import _hex
    if not _hex(admission):
        raise PermissionError("preview_v3_registration_phase_not_authorized")
    frozen=_phase_pin(cfg,role,mode)
    command=_build(cfg,role,mode)

    def live_stop():
        _require_existing_lock(cfg,lock_fd)
        try:
            return lease if (stopped_lookup()==lease and authorize_phase(mode,lease)==admission
                             and _phase_pin(cfg,role,mode)==frozen) else None
        except (OSError,ValueError,PermissionError):
            return None

    if live_stop() is None:
        raise PermissionError("preview_v3_registration_lease_changed")
    _supervise_phase(argv=command,role_executable=str(role.python_executable),home="/",
                     uid=role.evaluator_uid,gid=role.evaluator_gid,isolated=True,
                     deadline=min(role.deadline,60),authority_lookup=lambda _scope:None,
                     stopped_lookup=live_stop)
    if not _idle(*uids) or live_stop() is None:
        raise PermissionError("preview_v3_registration_stop_unproved")
