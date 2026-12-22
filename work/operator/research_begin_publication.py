"""Read the verifier's stopped BEGIN publication without opening its secret."""

import os
from pathlib import Path
import stat
from time import time
from uuid import UUID

from deployment_material import _data_json, _file_bytes
from eva.kernel import canonical, digest
from eva.learning.method_lifecycle import _hex
from local_custody_bootstrap import _DIR
from research_registration_sandbox import _BEGIN


def read_begin(cfg, *, request, lock_fd, stopped_lookup):
    """Freeze facts for independent outer review; this does not authorize FINAL."""
    from first_alternate_sequence import _require_existing_lock
    from eva.learning.preview_operator_host import _private_path
    from eva.perception.file_access import _linux_mounts
    from wsl_preview import _idle, _role_uids

    if os.getuid()!=0 or os.geteuid()!=0:
        raise PermissionError("preview_v3_begin_requires_root")
    _require_existing_lock(cfg,lock_fd)
    lease=stopped_lookup()
    if (type(lease) is not dict or not lease or type(request) is not dict or request.get("stage")!=_BEGIN
            or type(request.get("expires_at")) is not int or time()>=request["expires_at"]
            or type(request.get("deadline")) is not int or not 1<=request["deadline"]<=720
            or not all(_hex(request.get(k)) for k in ("nonce","approval_sha256","cohort_sha256"))):
        raise PermissionError("preview_v3_begin_publication_unbound")
    lease=dict(lease)
    output=cfg["private"]/"v3-reg-begin-out"
    uid=cfg["evaluator_uid"]
    expected=_private_path(output,evaluator=uid,owner=uid)
    _linux_mounts(output)
    fd=os.open(output,_DIR)
    try:
        def live():
            _require_existing_lock(cfg,lock_fd)
            return (stopped_lookup()==lease and _idle(*_role_uids(cfg))
                    and time()<request["expires_at"]
                    and _private_path(output,evaluator=uid,owner=uid)==expected)
        def signer_pin():
            # Never open key bytes here. The later role binds the reserved
            # public key independently before it can evaluate.
            info=os.stat("reserved-evaluator.ed25519",dir_fd=fd,follow_symlinks=False)
            if (not stat.S_ISREG(info.st_mode) or info.st_uid!=uid or info.st_nlink!=1
                    or stat.S_IMODE(info.st_mode)!=0o600 or info.st_size!=32):
                raise PermissionError("preview_v3_begin_signer_not_sealed")
            return (info.st_dev,info.st_ino,info.st_mtime_ns,info.st_size,info.st_ctime_ns)
        def names():
            return set(os.listdir(fd))=={"reserved-evaluator.ed25519","stage.json","evaluator-begin-ready.json"}
        opened=os.fstat(fd)
        if (opened.st_dev,opened.st_ino)!=expected or not names() or not live():
            raise PermissionError("preview_v3_begin_publication_changed")
        pin=signer_pin()
        def read(name,limit):
            return _file_bytes(Path(f"/proc/self/fd/{fd}/{name}"),uid=uid,limit=limit,private=True)
        stage_raw=read("stage.json",131072)
        ready_raw=read("evaluator-begin-ready.json",4096)
        try:
            stage,ready=map(_data_json,(stage_raw,ready_raw))
            if any(canonical(row).encode()!=raw for row,raw in ((stage,stage_raw),(ready,ready_raw))):
                raise ValueError("noncanonical")
        except (TypeError,ValueError):
            raise PermissionError("preview_v3_begin_publication_fields_changed") from None
        outer,spec=stage.get("outer"),stage.get("spec")
        if (not _hex(stage.get("public_key")) or type(outer) is not dict or type(spec) is not dict
                or type(spec.get("request")) is not dict
                or stage.get("stock_approval_sha256")!=request.get("approval_sha256")
                or outer.get("cohort_sha256")!=request.get("cohort_sha256")
                or outer.get("expires_at")!=request["expires_at"] or outer.get("nonce")!=request.get("nonce")
                or spec.get("deadline")!=request.get("deadline")
                or ready!={"format":"eva-preview-v3-begin-ready/1","stage_sha256":digest(stage),
                           "nonce":request.get("nonce"),"public_key":stage["public_key"],
                           "revision":spec["request"].get("evaluator_revision")}):
            raise PermissionError("preview_v3_begin_publication_fields_changed")
        revision=ready["revision"]
        try:
            uuid=UUID(revision)
            if uuid.version!=4 or str(uuid)!=revision:
                raise ValueError("unexpected revision")
        except (AttributeError,TypeError,ValueError):
            raise PermissionError("preview_v3_begin_publication_fields_changed") from None
        if (not names() or signer_pin()!=pin or read("stage.json",131072)!=stage_raw
                or read("evaluator-begin-ready.json",4096)!=ready_raw or not live()):
            raise PermissionError("preview_v3_begin_publication_changed")
        return stage, ready, pin
    finally:
        os.close(fd)
