"""Exercise atomic root-born receipt recovery without using native user accounts."""
import os

import pytest

from research_birth_recovery import BASELINE,WITNESS,complete
import research_birth_recovery as mod
import deployment_material


@pytest.mark.parametrize("name",[WITNESS,"research-birth.json","founder-profile.json",BASELINE])
def test_resumes_unchanged_authenticated_birth_after_each_publish(tmp_path,monkeypatch,name):
    state=tmp_path/"state"
    state.mkdir(mode=0o711)
    cfg={"state":state}
    birth={"owner":"fixture","profile":{"root":[1,2],"db":[1,3]}}
    dbhash=["1"*64]
    monkeypatch.setattr(mod,"_guard",lambda c:None)
    monkeypatch.setattr(mod,"_file_bytes",lambda p,*,uid,**kw:deployment_material._file_bytes(p,uid=os.getuid(),**kw))
    def snapshot(c,b):
        assert b==birth
        return {"format":mod.FORMAT,"birth":b,"database_sha256":dbhash[0],"sources_sha256":"2"*64}
    monkeypatch.setattr(mod,"_snapshot",snapshot)
    original=mod._no_replace
    def crash(c,fd,path,value):
        original(c,fd,path,value)
        if path==name:
            raise InterruptedError
    with monkeypatch.context() as patch:
        patch.setattr(mod,"_no_replace",crash)
        with pytest.raises(InterruptedError):
            complete(cfg,newborn=birth)
    before={p.name:(p.stat().st_ino,p.read_bytes()) for p in state.iterdir()}
    dbhash[0]="9"*64
    with pytest.raises(PermissionError,match="inputs_changed"):
        complete(cfg)
    assert set(before)=={p.name for p in state.iterdir()}
    dbhash[0]="1"*64
    complete(cfg)
    assert set(p.name for p in state.iterdir())=={WITNESS,"research-birth.json","founder-profile.json",BASELINE}
    for n,(inode,raw) in before.items():
        assert (state/n).stat().st_ino==inode and (state/n).read_bytes()==raw
