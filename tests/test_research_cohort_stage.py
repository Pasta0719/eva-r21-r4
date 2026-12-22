"""Use disposable bytes; the real isolated draft checks the SQLite corpus digest."""
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from eva.kernel import canonical
import research_cohort_stage as staging


def _setup(tmp_path,monkeypatch):
    import wsl_preview
    import eva.learning.preview_operator_host as host
    import eva.perception.file_access as files

    # Mock only native role/lock boundaries. Real no-replace rename, fstat,
    # canonical parser and ext4 directory fsync are exercised.
    actual=os.getuid()
    stage_os=SimpleNamespace(getuid=lambda:0,geteuid=lambda:0)
    for name in ("open","close","listdir","stat","fstat","fsync"):
        setattr(stage_os,name,getattr(os,name))
    monkeypatch.setattr(staging,"os",stage_os)
    monkeypatch.setattr(staging,"_require_existing_lock",lambda cfg,fd:None)
    monkeypatch.setattr(wsl_preview,"_check_warm_pin",lambda cfg:{})
    lease={"format":"eva-preview-warm-stopped/1","profile_dev":0,"profile_ino":1,
           "database_dev":0,"database_ino":2}
    live={"lease":lease}
    monkeypatch.setattr(wsl_preview,"_research_stopped_lease",lambda *a:lambda:live["lease"])
    monkeypatch.setattr(wsl_preview,"_idle",lambda *a:True)
    monkeypatch.setattr(wsl_preview,"_role_uids",lambda cfg:(actual,actual+1,actual+2))
    monkeypatch.setattr(wsl_preview,"_trusted_path",lambda *a,**kw:None)
    monkeypatch.setattr(files,"_linux_mounts",lambda p:())
    monkeypatch.setattr(host,"_private_path",lambda p,**kw:(p.stat().st_dev,p.stat().st_ino))
    cfg={"private":tmp_path/"private","state":tmp_path/"state","evaluator_uid":actual,
         "evaluator_gid":os.getgid()}
    source=cfg["private"]/"trial"
    metadata=cfg["private"]/"drafts"
    dest=cfg["state"]/"v3-registration"/"draft"
    for p in (source,metadata,dest):
        p.mkdir(parents=True)
    body=b"disposable exact cohort bytes"
    h=hashlib.sha256(body).hexdigest()
    raw=canonical({"format":"eva-preview-cohort-created/1","cohort_sha256":h,"groups":[{},{}]}).encode()
    def put(path,data,mode):
        path.write_bytes(data)
        path.chmod(mode)
    put(source/"cohort.sqlite",body,0o400)
    put(metadata/"trial.pack.json",raw,0o600)
    put(dest/"custody.request.json",canonical({"format":"eva-preview-research-enrollment-draft/3",
                                              "cohort_sha256":h}).encode(),0o400)
    put(dest/"research-precommit.json",b"{}",0o444)
    original_read=staging._file_bytes
    opened=[]
    def read(path,*,uid,limit,private):
        opened.append(path.name)
        # The root-only index leaf is represented by this process's UID.
        if path.name=="research-precommit.json":
            uid=actual
        return original_read(path,uid=uid,limit=limit,private=private)
    monkeypatch.setattr(staging,"_file_bytes",read)
    return cfg,source,dest,opened,live,{"lock_fd":8,"stopped_lookup":lambda:lease,
        "expected_pack_sha256":hashlib.sha256(raw).hexdigest(),"expected_cohort_sha256":h}


def test_move_exact_inode_without_reading_sqlite(tmp_path,monkeypatch):
    cfg,source,dest,opened,_,kwargs=_setup(tmp_path,monkeypatch)
    before=(source/"cohort.sqlite").stat()
    pin=staging.stage_reviewed_cohort(cfg,**kwargs)
    assert not (source/"cohort.sqlite").exists()
    assert (dest/"cohort.sqlite").read_bytes()==b"disposable exact cohort bytes"
    assert pin[:2]==(before.st_dev,before.st_ino)
    assert "cohort.sqlite" not in opened


@pytest.mark.parametrize("invalid",("pack","cohort","occupied","stopped","sidecar"))
def test_refusal_before_move(tmp_path,monkeypatch,invalid):
    cfg,source,dest,opened,live,kwargs=_setup(tmp_path,monkeypatch)
    if invalid in {"pack","cohort"}:
        kwargs[f"expected_{invalid}_sha256"]="0"*64
    if invalid=="occupied":
        (dest/"cohort.sqlite").write_bytes(b"already present")
    if invalid=="stopped":
        live["lease"]=None
    if invalid=="sidecar":
        (source/"cohort.sqlite-wal").write_bytes(b"not stopped")
    with pytest.raises(PermissionError):
        staging.stage_reviewed_cohort(cfg,**kwargs)
    assert (source/"cohort.sqlite").exists()
    assert "cohort.sqlite" not in opened
    if invalid=="occupied":
        assert (dest/"cohort.sqlite").read_bytes()==b"already present"
    else:
        assert not (dest/"cohort.sqlite").exists()
