"""Read-only WSL host checks, not authentication, provisioning or transport."""

from dataclasses import dataclass
import os
from pathlib import Path
import stat
import sys

from eva.perception.file_access import _linux_mounts

_UNMAPPED = ["0", "0", "4294967295"]


@dataclass(frozen=True)
class _OperatorHostCheck:
    operator_uid: int
    candidate_uid: int
    scratch_id: tuple[int, int]
    operator_dir_id: tuple[int, int]
    operator_netns: tuple[int, int]


def _native_users():
    if sys.platform != "linux":
        return False
    release = os.uname().release.lower()
    return ("microsoft" in release and "wsl2" in release
            and Path("/proc/self/uid_map").read_text().split() == _UNMAPPED
            and Path("/proc/self/gid_map").read_text().split() == _UNMAPPED)


def _trusted_parent(parent, evaluator):
    if parent.st_uid not in {0, evaluator}:
        return False
    if not parent.st_mode & 0o022:
        return True
    # A sticky-bit directory (the standard /tmp, mode 1777) is writable
    # by everyone yet only a child's owner, the directory owner, or
    # root may rename or delete that child, so a candidate cannot
    # substitute the private leaf this check is pinning.  Rejecting it
    # made every private path under /tmp unusable; a non-sticky
    # group/other-writable parent remains untrusted.
    return bool(parent.st_mode & stat.S_ISVTX)


def _private_path(path, *, evaluator, owner):
    """Stat a private leaf via non-symlink parents not writable by candidates."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW
    fd = os.open("/", flags)
    try:
        for part in path.parts[1:-1]:
            parent = os.fstat(fd)
            if not _trusted_parent(parent, evaluator):
                raise ValueError("preview_untrusted_parent_directory")
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        parent = os.fstat(fd)
        if not _trusted_parent(parent, evaluator):
            raise ValueError("preview_untrusted_parent_directory")
        leaf = os.stat(path.name, dir_fd=fd, follow_symlinks=False)
        if not stat.S_ISDIR(leaf.st_mode) or leaf.st_uid != owner or stat.S_IMODE(leaf.st_mode)!=0o700:
            raise ValueError("preview_private_directory_required")
        return leaf.st_dev,leaf.st_ino
    finally:
        os.close(fd)


def _check_operator_host(*, operator_uid, candidate_uid, scratch, operator_private):
    """Trusted evaluator launcher calls before opening any evaluation file.

    Distinct unprivileged native Linux UID and private paths are necessary,
    not sufficient. The launcher separately configures network/IPC and proves
    the actual peer's credentials; this function never opens worker data,
    authenticates a process, or takes the place of an OS access boundary.
    """
    if (type(operator_uid) is not int or type(candidate_uid) is not int
            or not 0 < min(operator_uid,candidate_uid) <= max(operator_uid,candidate_uid) < 2**32-1 or operator_uid == candidate_uid
            or not all(isinstance(p, Path) and p.anchor == "/" and p.name
                       and ".." not in p.parts for p in (scratch,operator_private))
            or scratch.is_relative_to(operator_private) or operator_private.is_relative_to(scratch)):
        raise ValueError("preview_distinct_host_scope_required")
    try:
        if not _native_users() or os.getuid() != operator_uid or os.geteuid() != operator_uid:
            raise ValueError("preview_unverified_operator_account")
        import pwd
        if pwd.getpwuid(operator_uid).pw_uid != operator_uid or pwd.getpwuid(candidate_uid).pw_uid != candidate_uid:
            raise ValueError("preview_unverified_operator_account")
        _linux_mounts(scratch)
        _linux_mounts(operator_private)
        sid = _private_path(scratch,evaluator=operator_uid,owner=candidate_uid)
        oid = _private_path(operator_private,evaluator=operator_uid,owner=operator_uid)
        if sid == oid:
            raise ValueError("preview_aliased_operator_scope")
        net = os.stat("/proc/self/ns/net")
        return _OperatorHostCheck(operator_uid,candidate_uid,sid,oid,(net.st_dev,net.st_ino))
    except (KeyError,OSError) as exc:
        raise ValueError("preview_operator_host_unavailable") from exc
