"""Restart-only A material custody. A pre-existing unproved partial is never cleared."""
from hashlib import sha256
import os
from pathlib import Path
import re
import stat

from deployment_material import _data_json, _file_bytes
from eva.kernel import canonical, digest
from local_custody_bootstrap import _link_complete_inode

CHECKPOINT = "research-founder-a-sources-checkpoint.json"
LIMIT = 1024 * 1024
_A_NAME = re.compile(r"[A-Za-z0-9_-]{1,95}\.(?:json|csv)")


def _check_files(files):
    if (type(files) is not dict or "sources.json" not in files or len(files) != 7
            or any(type(k) is not str or not _A_NAME.fullmatch(k) or type(v) is not bytes
                   or not 1 <= len(v) <= (65536 if k == "sources.json" else 32000)
                   for k,v in files.items())):
        raise PermissionError("preview_formal_a_checkpoint_inventory_invalid")
    return files


def checkpoint(birth, policy, public_sha, files):
    return canonical({"format":"eva-preview-formal-a-source-checkpoint/1",
        "birth":digest(birth),"policy":sha256(policy).hexdigest(),"public":public_sha,
        "files":{k:v.decode("ascii") for k,v in _check_files(files).items()}}).encode()


def restored(raw,birth,policy,public_sha):
    try:
        row=_data_json(raw)
        if (row.keys()!={"format","birth","policy","public","files"}
                or row["format"]!="eva-preview-formal-a-source-checkpoint/1"
                or canonical(row).encode()!=raw
                or (row["birth"],row["policy"],row["public"])!=(
                    digest(birth),sha256(policy).hexdigest(),public_sha)):
            raise ValueError()
        files={k:v.encode("ascii") for k,v in row["files"].items()}
        return _check_files(files)
    except (ValueError,TypeError,AttributeError,UnicodeError,KeyError) as _:
        raise PermissionError("preview_formal_a_checkpoint_binding_changed") from None


def exact(fd,name,body,uid,gid,mode):
    leaf=Path(f"/proc/self/fd/{fd}/{name}")
    if not os.path.lexists(leaf):
        return False
    s=leaf.lstat()
    if (s.st_uid!=uid or s.st_gid!=gid or stat.S_IMODE(s.st_mode)!=mode
            or _file_bytes(leaf,uid=uid,limit=len(body),private=True)!=body
            or not os.path.samestat(s,leaf.lstat())):
        raise PermissionError("preview_formal_a_existing_bytes_changed")
    return True


def publish(fd,name,body,uid,gid,mode,guard):
    """Anonymous temp in the destination mount; make no visible partial member."""
    if guard() is not True:
        raise PermissionError("preview_formal_a_publication_lease_lost")
    if exact(fd,name,body,uid,gid,mode):
        os.fsync(fd)
        return
    out=os.open(".",os.O_TMPFILE|os.O_WRONLY|os.O_CLOEXEC,mode,dir_fd=fd)
    try:
        before=os.fstat(out)
        if (before.st_uid,before.st_gid)!=(uid,gid):
            os.fchown(out,uid,gid)
        os.fchmod(out,mode)
        with os.fdopen(os.dup(out),"wb") as stream:
            stream.write(body); stream.flush(); os.fsync(stream.fileno())
        if guard() is not True:
            raise PermissionError("preview_formal_a_publication_lease_lost")
        _link_complete_inode(out,fd,name)
        os.fsync(fd)
        if not exact(fd,name,body,uid,gid,mode) or guard() is not True:
            raise PermissionError("preview_formal_a_publication_changed")
    finally:
        os.close(out)


def finish_sources(fd,files,uid,gid,guard):
    if set(os.listdir(fd))-files.keys():
        raise PermissionError("preview_formal_a_checkpoint_unexpected_source")
    # Validate all present files before publishing any missing file.
    for name in set(os.listdir(fd)):
        exact(fd,name,files[name],uid,gid,0o600)
    if "sources.json" in os.listdir(fd) and set(os.listdir(fd))!=files.keys():
        raise PermissionError("preview_formal_a_partial_committed_manifest")
    for name in (*sorted(files.keys()-{"sources.json"}),"sources.json"):
        publish(fd,name,files[name],uid,gid,0o600,guard)
    if set(os.listdir(fd))!=files.keys():
        raise PermissionError("preview_formal_a_checkpoint_inventory_changed")
