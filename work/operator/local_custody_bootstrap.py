"""Create a local pilot trust anchor, never sign arbitrary enrollment drafts.

The supervisor invokes this only after keyless protected-role preflight. The
root-held key is distinct from the evaluator key and never mounted into EVA.
"""
import os
import stat

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

_DIR = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_DIRECTORY


def _publish(directory, name, body, mode):
    fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW |
                 os.O_CLOEXEC, mode, dir_fd=directory)
    with os.fdopen(fd, "wb") as stream:
        os.fchmod(stream.fileno(), mode)
        stream.write(body)
        stream.flush()
        os.fsync(stream.fileno())
    os.fsync(directory)


def provision_local_custody(state, trust):
    """First-use only; partial provisioning or any preexisting anchor refuses."""
    if os.getuid() != 0 or os.geteuid() != 0:
        raise PermissionError("preview_custody_root_supervisor_required")
    _provision_local_custody(state, trust)


def _provision_local_custody(state, trust):
    owner = os.geteuid()
    statefd = os.open(state, _DIR)
    try:
        trustfd = os.open(trust, _DIR)
        try:
            for descriptor in (statefd, trustfd):
                info = os.fstat(descriptor)
                if info.st_uid != owner or info.st_mode & 0o022:
                    raise PermissionError("preview_custody_untrusted_directory")
            if ("machine-custody" in os.listdir(statefd)
                    or "custodian.pub" in os.listdir(trustfd)):
                raise PermissionError("preview_custody_already_provisioned")
            os.mkdir("machine-custody", 0o700, dir_fd=statefd)
            private = os.open("machine-custody", _DIR, dir_fd=statefd)
            try:
                p = os.fstat(private)
                if p.st_uid != owner or stat.S_IMODE(p.st_mode) != 0o700:
                    raise PermissionError("preview_custody_untrusted_directory")
                key = Ed25519PrivateKey.generate()
                _publish(private, "custodian.ed25519", key.private_bytes_raw(), 0o600)
                os.fsync(statefd)
                _publish(trustfd, "custodian.pub", key.public_key().public_bytes_raw(), 0o644)
            finally:
                os.close(private)
        finally:
            os.close(trustfd)
    finally:
        os.close(statefd)



def _checked_seed_file(directory, name, mode, owner):
    fd=os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK,dir_fd=directory)
    try:
        info=os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid!=owner or info.st_nlink!=1
                or stat.S_IMODE(info.st_mode)!=mode or info.st_size!=32):
            raise PermissionError("preview_custody_invalid_persisted_key")
        raw=os.pread(fd,33,0)
        end=os.fstat(fd)
        if len(raw)!=32 or (info.st_ctime_ns,info.st_mtime_ns)!=(end.st_ctime_ns,end.st_mtime_ns):
            raise PermissionError("preview_custody_persisted_key_changed")
        return raw
    finally:
        os.close(fd)


def _verify_local_custody(state, trust):
    """Read-only assurance for an already complete pair; never repair a legacy partial."""
    owner=os.geteuid()
    statefd=os.open(state,_DIR)
    try:
        trustfd=os.open(trust,_DIR)
        try:
            for fd in (statefd,trustfd):
                info=os.fstat(fd)
                if info.st_uid!=owner or info.st_mode&0o022:
                    raise PermissionError("preview_custody_untrusted_directory")
            private=os.open("machine-custody",_DIR,dir_fd=statefd)
            try:
                info=os.fstat(private)
                names=set(os.listdir(private))
                marker="preseal-bootstrap-v2.pub"
                if (info.st_uid!=owner or stat.S_IMODE(info.st_mode)!=0o700
                        or names not in ({"custodian.ed25519"},{"custodian.ed25519",marker})
                        or "machine-custody-preseal-pending-v2" in os.listdir(statefd)):
                    raise PermissionError("preview_custody_untrusted_directory")
                seed=_checked_seed_file(private,"custodian.ed25519",0o600,owner)
                public=_checked_seed_file(trustfd,"custodian.pub",0o644,owner)
                if (Ed25519PrivateKey.from_private_bytes(seed).public_key().public_bytes_raw()!=public
                        or marker in names and _checked_seed_file(private,marker,0o600,owner)!=public):
                    raise PermissionError("preview_custody_persisted_key_mismatch")
            finally:
                os.close(private)
        finally:
            os.close(trustfd)
    finally:
        os.close(statefd)


def _link_complete_inode(fd,directory,name):
    """Link an already prepared anonymous inode without replacing a name."""
    import ctypes
    link=ctypes.CDLL(None,use_errno=True).linkat
    link.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_int]
    link.restype=ctypes.c_int
    path=os.fsencode(f"/proc/self/fd/{fd}")
    if link(-100,path,directory,os.fsencode(name),0x400):
        raise OSError(ctypes.get_errno(),"preview_custody_atomic_noreplace")


def _publish_complete_key(directory,name,body,mode):
    """Only publish a durable complete inode; a crash cannot expose a partial seed."""
    fd=os.open(".",os.O_WRONLY|os.O_TMPFILE|os.O_CLOEXEC,mode,dir_fd=directory)
    try:
        os.fchmod(fd,mode)
        if os.write(fd,body)!=len(body):
            raise OSError("preview_custody_short_write")
        os.fsync(fd)
        _link_complete_inode(fd,directory,name)
        os.fsync(directory)
    finally:
        os.close(fd)


def _ensure_preseal_custody(state,trust):
    """Recover only this bootstrap's durable, protected transaction."""
    owner=os.geteuid()
    marker="preseal-bootstrap-v2.pub"
    keyname="custodian.ed25519"
    pub="custodian.pub"
    pending="machine-custody-preseal-pending-v2"
    final="machine-custody"
    root=os.open(state,_DIR)
    try:
        tf=os.open(trust,_DIR)
        try:
            for fd in (root,tf):
                info=os.fstat(fd)
                if info.st_uid!=owner or info.st_mode&0o022:
                    raise PermissionError("preview_custody_untrusted_directory")
            names=set(os.listdir(root))
            if final in names and pending in names:
                raise PermissionError("preview_custody_ambiguous_transaction")
            if final not in names:
                if pub in os.listdir(tf):
                    raise PermissionError("preview_custody_orphan_public_key")
                if pending not in names:
                    os.mkdir(pending,0o700,dir_fd=root)
                    os.fsync(root)
            home=os.open(final if final in names else pending,_DIR,dir_fd=root)
            try:
                info=os.fstat(home)
                files=set(os.listdir(home))
                if (info.st_uid!=owner or stat.S_IMODE(info.st_mode)!=0o700
                        or not files<={keyname,marker} or marker in files and keyname not in files):
                    raise PermissionError("preview_custody_ambiguous_transaction")
                if final in names and marker not in files:
                    # Old complete installs are only verified, never repaired.
                    return _verify_local_custody(state,trust)
                if keyname not in files:
                    _publish_complete_key(home,keyname,Ed25519PrivateKey.generate().private_bytes_raw(),0o600)
                seed=_checked_seed_file(home,keyname,0o600,owner)
                expected=Ed25519PrivateKey.from_private_bytes(seed).public_key().public_bytes_raw()
                if marker not in files:
                    _publish_complete_key(home,marker,expected,0o600)
                if _checked_seed_file(home,marker,0o600,owner)!=expected:
                    raise PermissionError("preview_custody_transaction_changed")
                if final not in names:
                    import ctypes
                    move=ctypes.CDLL(None,use_errno=True).renameat2
                    move.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint]
                    move.restype=ctypes.c_int
                    if move(root,os.fsencode(pending),root,os.fsencode(final),1):
                        raise OSError(ctypes.get_errno(),"preview_custody_atomic_noreplace")
                    os.fsync(root)
                if not os.path.samestat(info,os.stat(final,dir_fd=root,follow_symlinks=False)):
                    raise PermissionError("preview_custody_transaction_changed")
                if pub not in os.listdir(tf):
                    _publish_complete_key(tf,pub,expected,0o644)
                if _checked_seed_file(tf,pub,0o644,owner)!=expected:
                    raise PermissionError("preview_custody_persisted_key_mismatch")
            finally:
                os.close(home)
        finally:
            os.close(tf)
    finally:
        os.close(root)
