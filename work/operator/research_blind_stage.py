"""Relocate an exact presealed B pool without opening its evaluation material."""
from contextlib import ExitStack
import os
from time import time

from eva.kernel import digest
from eva.learning.method_lifecycle import _hex
from first_alternate_sequence import _require_existing_lock
from local_custody_bootstrap import _DIR
from research_blind_preflight import checked_exact_inventory
from research_finalize_stage import _move

_NAME = "research-blind"


def stage_reviewed_blind(cfg, *, lock_fd, stopped_lookup, index_raw, scope,
                         expected_inventory_sha256, expires_at):
    """Caller supplies independent preseal pins, never candidate-derived pins."""
    from eva.perception.file_access import _linux_mounts
    from wsl_preview import _check_warm_pin, _idle, _research_stopped_lease, _role_uids, _trusted_path

    if (os.getuid() != 0 or os.geteuid() != 0 or not callable(stopped_lookup)
            or not _hex(expected_inventory_sha256) or type(expires_at) is not int or time() >= expires_at
            or type(index_raw) is not bytes or not 1 <= len(index_raw) <= 16384):
        raise PermissionError("preview_blind_stage_unpinned")
    _require_existing_lock(cfg, lock_fd)
    native = _research_stopped_lease(cfg, _check_warm_pin(cfg))
    lease = native()
    uids = _role_uids(cfg)
    if not isinstance(lease, dict) or not lease or stopped_lookup() != lease or not _idle(*uids):
        raise PermissionError("preview_blind_stage_requires_clean_stop")
    lease = dict(lease)
    dest = cfg["state"]
    source = dest / "v3-registration" / "preseal"
    _trusted_path(dest, directory=True)
    if dest.stat().st_mode & 0o111 != 0o111:
        raise PermissionError("preview_blind_stage_untraversable_state")
    for path in (source, source / _NAME):
        _trusted_path(path, directory=True, private=True)

    def stamp(st):
        return st.st_dev, st.st_ino, st.st_mode, st.st_uid, st.st_gid

    with ExitStack() as stack:
        pins = {}
        def opendir(path):
            fd = os.open(path, _DIR)
            stack.callback(os.close, fd)
            pins[path] = stamp(os.fstat(fd)), tuple(sorted(_linux_mounts(path)))
            return fd

        sfd, dfd = map(opendir, (source, dest))
        if pins[source][0][0] != pins[dest][0][0]:
            raise PermissionError("preview_blind_stage_cross_filesystem")

        def guard():
            _require_existing_lock(cfg, lock_fd)
            if (time() >= expires_at or native() != lease or stopped_lookup() != lease or not _idle(*uids)
                    or any((stamp(path.lstat()), tuple(sorted(_linux_mounts(path)))) != pin
                           for path, pin in pins.items())):
                raise PermissionError("preview_blind_stage_binding_changed")

        def read(path):
            return checked_exact_inventory(path,index_raw,scope)

        guard()
        if os.path.lexists(dest / _NAME):
            raise PermissionError("preview_blind_stage_occupied")
        frozen = read(source / _NAME)
        if digest(frozen) != expected_inventory_sha256:
            raise PermissionError("preview_blind_stage_wrong_preseal")
        guard()
        if read(source / _NAME) != frozen:
            raise PermissionError("preview_blind_stage_changed")
        _move(sfd, dfd, _NAME)
        for fd in (sfd, dfd):
            os.fsync(fd)
        guard()
        if os.path.lexists(source / _NAME) or read(dest / _NAME) != frozen:
            raise PermissionError("preview_blind_stage_unproved_destination")
        guard()
        return frozen
