"""Root publication of a verified v3 registration, before normal prepare."""
import os
import stat
from contextlib import ExitStack
from hashlib import sha256

from deployment_material import _data_json, _file_bytes
from eva.kernel import digest
from local_custody_bootstrap import _DIR
from research_registration_publication import verified_ready


def activate(cfg, *, lock_fd, stopped_lookup, pins, cohort_pin, signer_pin):
    """Run only after independent inventory approval and isolated finalization.

    The pins refer to already supervised inputs. This supervisor does not read
    the private key or the blind SQLite data. Activation is last, never a retry.
    """
    from first_alternate_sequence import _require_existing_lock
    from eva.learning.preview_operator_host import _private_path
    from eva.perception.file_access import _linux_mounts
    from wsl_preview import _check_warm_pin, _idle, _role_uids, _trusted_path

    if os.getuid() != 0 or os.geteuid() != 0:
        raise PermissionError("preview_v3_activation_requires_root")
    _require_existing_lock(cfg, lock_fd)
    uid = cfg["evaluator_uid"]
    observed = stopped_lookup()
    pin = _check_warm_pin(cfg)
    lease = {"format":"eva-preview-warm-stopped/1", "profile_dev":pin["root"][0],
             "profile_ino":pin["root"][1], "database_dev":pin["db"][0],
             "database_ino":pin["db"][1]}
    if observed != lease or pins["check_live"]() is not True:
        raise PermissionError("preview_v3_activation_unproved_lease")
    trial = cfg["private"]/"trial"
    final = cfg["private"]/"v3-reg-finalize-out"
    inputs = cfg["state"]/"v3-registration"/"finalize"
    trust = cfg["trust"]
    for p in (trial, final):
        _private_path(p, evaluator=uid, owner=uid)
        _linux_mounts(p)
    for p in (inputs, trust):
        _trusted_path(p, directory=True)
        _linux_mounts(p)

    def live():
        _require_existing_lock(cfg, lock_fd)
        return stopped_lookup() == lease and pins["check_live"]() is True and _idle(*_role_uids(cfg))

    def checked_pin(fd, name, expected, size_limit, *, relocated=False):
        s = os.stat(name, dir_fd=fd, follow_symlinks=False)
        actual = (s.st_dev, s.st_ino, s.st_mtime_ns, s.st_size, s.st_ctime_ns)
        if (type(expected) is not tuple or len(expected) != 5
                or (actual[:4] != expected[:4] if relocated else actual != expected)
                or not stat.S_ISREG(s.st_mode) or s.st_uid != uid
                or stat.S_IMODE(s.st_mode) != 0o400 or s.st_nlink != 1
                or not 1 <= s.st_size <= size_limit):
            raise PermissionError("preview_v3_activation_protected_inode_changed")
        return actual

    with ExitStack() as opened:
        directories = {}
        def opendir(path):
            fd = os.open(path, _DIR)
            opened.callback(os.close, fd)
            before = path.lstat()
            after = os.fstat(fd)
            if directory_pin(before) != directory_pin(after):
                raise PermissionError("preview_v3_activation_directory_changed")
            directories[path] = directory_pin(after)
            return fd

        def directory_pin(s):
            return s.st_dev, s.st_ino, s.st_mode, s.st_uid, s.st_gid

        def exact_live():
            return live() and all(directory_pin(p.lstat()) == d for p,d in directories.items())

        tfd, ffd, ifd, pfd = map(opendir, (trust, final, inputs, trial))
        if len({directories[p][0] for p in (final,inputs,trial)}) != 1:
            raise PermissionError("preview_v3_activation_requires_same_filesystem")
        if (not exact_live() or set(os.listdir(tfd)) != {"custodian.pub", "scope-index.json"}
                or set(os.listdir(ffd)) != {"incoming.json", "evaluator-ready.json"}
                or os.listdir(pfd)):
            raise PermissionError("preview_v3_activation_existing_or_incomplete_custody")

        def read(fd, name, limit, *, user=uid, private=True):
            from pathlib import Path
            return _file_bytes(Path(f"/proc/self/fd/{fd}/{name}"), uid=user, limit=limit, private=private)
        incoming = read(ffd, "incoming.json", 131072)
        def trust_verified():
            index = read(tfd, "scope-index.json", 16384, user=0, private=False)
            return (read(tfd, "custodian.pub", 32, user=0, private=False) == pins["pinned_custodian"].key
                    and sha256(index).hexdigest() == pins["index_encoded_sha256"]
                    and digest(_data_json(index)) ==
                        _data_json(incoming)["request"]["scope"]["applicability_sha256"])
        if not trust_verified():
            raise PermissionError("preview_v3_activation_public_trust_changed")

        authority = read(ffd, "evaluator-ready.json", 16384)
        stage = read(ifd, "stage.json", 131072)
        check = {k:v for k,v in pins.items() if k not in {"check_live","index_encoded_sha256"}}
        verified_ready(incoming, authority, stage, check_live=exact_live, **check)
        checked_pin(ifd, "cohort.sqlite", cohort_pin, 32 * 1024 * 1024)
        if checked_pin(ifd, "reserved-evaluator.ed25519", signer_pin, 32)[3] != 32:
            raise PermissionError("preview_v3_activation_unexpected_key_size")
        if not exact_live() or not trust_verified():
            raise PermissionError("preview_v3_activation_binding_lost")

        # A crash before the last file leaves no authority: normal prepare
        # refuses. No overwrite or deletion of old material is attempted.
        for src, dst, pin, cap in (
            ("cohort.sqlite", "cohort.sqlite", cohort_pin, 32 * 1024 * 1024),
            ("reserved-evaluator.ed25519", "signer.ed25519", signer_pin, 32),
        ):
            checked_pin(ifd, src, pin, cap)
            os.link(src, dst, src_dir_fd=ifd, dst_dir_fd=pfd, follow_symlinks=False)
            os.unlink(src, dir_fd=ifd)
            checked_pin(pfd, dst, pin, cap, relocated=True)
        # Transfer the validated bytes without changing evaluator ownership or
        # allowing two live aliases at the time authority becomes available.
        os.link("incoming.json", "incoming.json", src_dir_fd=ffd, dst_dir_fd=pfd, follow_symlinks=False)
        os.unlink("incoming.json", dir_fd=ffd)
        for fd in (pfd, ifd, ffd):
            os.fsync(fd)
        if (read(pfd, "incoming.json", 131072) != incoming or not exact_live()
                or not trust_verified() or set(os.listdir(tfd)) != {"custodian.pub", "scope-index.json"}):
            raise PermissionError("preview_v3_activation_publication_changed")
        name = "current-evaluator.json"
        active = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW |
                         os.O_CLOEXEC, 0o644, dir_fd=tfd)
        with os.fdopen(active, "wb") as stream:
            owned = os.fstat(stream.fileno())
            try:
                os.fchmod(stream.fileno(), 0o644)
                stream.write(authority)
                stream.flush()
                os.fsync(stream.fileno())
                os.fsync(tfd)
                if not exact_live() or not trust_verified():
                    raise PermissionError("preview_v3_activation_lease_lost_at_commit")
            except BaseException:
                named = os.stat(name,dir_fd=tfd,follow_symlinks=False)
                if (named.st_dev,named.st_ino) == (owned.st_dev,owned.st_ino):
                    os.unlink(name,dir_fd=tfd)
                    os.fsync(tfd)
                raise
        return incoming
