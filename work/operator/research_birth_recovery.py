"""Resume the exact initializer result only from a durable supervisor report."""
from hashlib import sha256
import os

from deployment_material import _data_json,_file_bytes
from eva.kernel import canonical,digest
from local_custody_bootstrap import _DIR,_publish_complete_key
from research_birth_report import checked_birth,coordinates
from research_founder_capture import BASELINE,START,CLOSED,PRESEAL,UNTRACED,WIRE_REVIEW
from research_founder_sources import checked_sources

WITNESS="research-birth-initializer-witness.json"
FORMAT="eva-preview-stopped-initializer/1"


def _guard(cfg):
    from wsl_preview import _idle,_role_uids,_trusted_path
    _trusted_path(cfg["state"],directory=True)
    if (not _idle(*_role_uids(cfg))
            or any(os.path.lexists(cfg["state"]/n) for n in
                   (START,CLOSED,PRESEAL,UNTRACED,WIRE_REVIEW,"profile.json","research-birth-transfer.json"))
            or any(any(cfg[k].iterdir()) for k in ("warm","cold"))):
        raise PermissionError("preview_birth_recovery_not_stopped_fresh")


def _snapshot(cfg,birth):
    _guard(cfg)
    public=_file_bytes(cfg["trust"]/"custodian.pub",uid=0,limit=32,private=False)
    checked_birth(canonical(birth).encode(),public)
    uid=cfg["founder_uid"]
    profile=cfg["founder"]
    db=profile/"eva.sqlite"
    def stamp(p):
        st=p.lstat()
        return st.st_dev,st.st_ino,st.st_size,st.st_ctime_ns,st.st_mtime_ns
    pin=coordinates(profile,uid=uid)
    source=checked_sources(cfg["founder_input"],owner=birth["owner"],uid=uid)
    before=stamp(db)
    db_digest=sha256(_file_bytes(db,uid=uid,limit=32*1024*1024,private=True)).hexdigest()
    _guard(cfg)
    if (stamp(db)!=before or coordinates(profile,uid=uid)!=pin or birth["profile"]!=pin
            or checked_sources(cfg["founder_input"],owner=birth["owner"],uid=uid)!=source
            or _file_bytes(cfg["trust"]/"custodian.pub",uid=0,limit=32,private=False)!=public):
        raise PermissionError("preview_birth_recovery_changed")
    return {"format":FORMAT,"birth":birth,"database_sha256":db_digest,
            "sources_sha256":source["sources_sha256"]}


def _no_replace(cfg,fd,name,value):
    target=cfg["state"]/name
    raw=canonical(value).encode()
    if not os.path.samestat(os.fstat(fd),cfg["state"].lstat()):
        raise PermissionError("preview_birth_recovery_state_changed")
    if not os.path.lexists(target):
        _publish_complete_key(fd,name,raw,0o600)
    if _file_bytes(target,uid=0,limit=2048,private=True)!=raw:
        raise PermissionError("preview_birth_recovery_record_conflict")


def complete(cfg, *, newborn=None):
    """Newborn is supplied only by the supervised, fully stopped initializer."""
    _guard(cfg)
    state=cfg["state"]
    path=state/WITNESS
    fd=os.open(state,_DIR)
    try:
        if newborn is None:
            recorded=_data_json(_file_bytes(path,uid=0,limit=2048,private=True))
            if set(recorded)!={"format","birth","database_sha256","sources_sha256"} or recorded["format"]!=FORMAT:
                raise PermissionError("preview_birth_recovery_witness_shape")
        else:
            if os.path.lexists(path):
                raise PermissionError("preview_birth_recovery_conflicting_witness")
            recorded=_snapshot(cfg,newborn)
            _no_replace(cfg,fd,WITNESS,recorded)
        birth=recorded["birth"]
        def verify():
            if (_snapshot(cfg,birth)!=recorded
                    or _file_bytes(path,uid=0,limit=2048,private=True)!=canonical(recorded).encode()):
                raise PermissionError("preview_birth_recovery_inputs_changed")
        records=(("research-birth.json",birth),("founder-profile.json",birth["profile"]),
                 (BASELINE,{"birth_sha256":digest(birth),"database_sha256":recorded["database_sha256"]}))
        # Check all existing receipts before filling any missing receipt.
        verify()
        for name,value in records:
            target=state/name
            if os.path.lexists(target) and _file_bytes(target,uid=0,limit=2048,private=True)!=canonical(value).encode():
                raise PermissionError("preview_birth_recovery_record_conflict")
        for name,value in records:
            verify()
            _no_replace(cfg,fd,name,value)
        verify()
    finally:
        os.close(fd)
