"""Supervisor-only capsule for the exact protected B comparison, without labels."""
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
import os
from pathlib import Path
import tempfile

WIRE = "eva-preview-native-matched-research/1"


def _payload(closed, view):
    from eva.kernel import canonical
    from matched_later_dispatch import ClosedResearchComparison
    from matched_research_projection import valid_result

    if (type(closed) is not ClosedResearchComparison or type(view) is not dict
            or view.get("kind") != "matched_research_comparison"
            or view.get("status") != closed.status
            or not valid_result({k:v for k,v in view.items() if k!="kind"})):
        raise PermissionError("preview_cold_research_invalid_c_capsule")
    closed.anchor.check()
    raw=canonical({"format":WIRE,"anchor":asdict(closed.anchor),"view":dict(view)}).encode()
    if len(raw)>4096:
        raise PermissionError("preview_cold_research_invalid_c_capsule")
    return raw,sha256(raw).hexdigest()


@contextmanager
def capsule(cfg, closed, *, live, stopped):
    """Prepare a fixed read-only mount for one role while holding the deployment lock.

    Only verified summary data is staged. The start and final role checks
    remain with the caller; capsule creation is not C success.
    """
    from deployment_material import _file_bytes
    from matched_later_dispatch import ClosedResearchComparison
    from matched_research_retention import read_research_result
    from wsl_preview import _trusted_path

    if (os.geteuid()!=0 or os.getuid()!=0 or type(closed) is not ClosedResearchComparison
            or live() is not True or stopped() is not True):
        raise PermissionError("preview_cold_research_requires_stopped_b")
    root=cfg["trust"]
    _trusted_path(root,directory=True)
    view=read_research_result(cfg["state"],expected=closed.anchor,
                              authenticated_sha256=closed.authenticated_sha256,
                              live=lambda a:a==closed.anchor and live() is True and stopped() is True)
    raw,expected=_payload(closed,view)
    with tempfile.TemporaryDirectory(prefix=".matched-c-",dir=root) as tmp:
        directory=Path(tmp)
        gid=cfg["cold_gid"]
        if type(gid) is not int or gid<=0:
            raise PermissionError("preview_cold_research_invalid_c_gid")
        os.chown(directory,0,gid)
        directory.chmod(0o750)
        path=directory/"matched-research.json"
        fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o600)
        with os.fdopen(fd,"wb") as f:
            f.write(raw)
            f.flush()
            os.fchown(f.fileno(),0,gid)
            os.fchmod(f.fileno(),0o440)
        _trusted_path(path)
        if (_file_bytes(path,uid=0,limit=4096,private=False)!=raw
                or live() is not True or stopped() is not True):
            raise PermissionError("preview_cold_research_c_capsule_changed")
        yield path,expected
