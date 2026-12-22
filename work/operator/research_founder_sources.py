"""Verify actual founder-visible files in the fresh-disposable public input mount.

This covers the initializer's public input files only, not prefilling,
external data, relay inputs or shared model-side state.
"""
from hashlib import sha256
import os
from pathlib import Path
import stat

from deployment_material import _file_bytes
from eva.kernel import digest
from public_founder_material import public_founder_material
from wsl_preview import _DIR


def checked_sources(root, *, owner, uid):
    from eva.perception.file_access import _linux_mounts, _mount_fd
    from wsl_preview import _trusted_path

    expected = public_founder_material(owner)
    _trusted_path(root, leaf_uid=uid, private=True, directory=True)
    allow = _linux_mounts(root)
    fd = os.open(root, _DIR)
    try:
        def stamp(s):
            return (s.st_dev, s.st_ino, s.st_uid, s.st_mode, s.st_mtime_ns, s.st_ctime_ns)
        here = stamp(os.fstat(fd))
        def stable():
            _mount_fd(fd, allow)
            if (stamp(root.lstat()) != here or _linux_mounts(root) != allow
                    or set(os.listdir(fd)) != expected.keys()):
                raise PermissionError("preview_founder_public_source_inventory_changed")
        stable()
        actual = []
        pinned = {}
        directory = Path(f"/proc/self/fd/{fd}")
        for name, wanted in sorted(expected.items()):
            entry = directory / name
            meta = entry.lstat()
            if (not stat.S_ISREG(meta.st_mode) or meta.st_uid != uid or meta.st_nlink != 1
                    or stat.S_IMODE(meta.st_mode) != 0o600 or _linux_mounts(root / name) != allow):
                raise PermissionError("preview_founder_public_source_changed")
            data = _file_bytes(entry, uid=uid, limit=65536, private=True)
            if data != wanted or stamp(entry.lstat()) != stamp(meta):
                raise PermissionError("preview_founder_public_source_changed")
            pinned[name] = stamp(meta)
            actual.append((name, sha256(data).hexdigest()))
        stable()
        if any(stamp((directory / name).lstat()) != pin for name, pin in pinned.items()):
            raise PermissionError("preview_founder_public_source_changed")
        return {"sources_sha256":digest(["eva-preview-founder-mounted-sources/1", owner, actual]),
                "file_count":len(actual), "mount_dev":here[0], "mount_ino":here[1],
                "file_stamps":pinned}
    finally:
        os.close(fd)
