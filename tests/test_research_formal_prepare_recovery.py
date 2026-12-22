from hashlib import sha256
import os

import pytest

from eva.kernel import canonical
from research_exposure_issuer import PROJECTION_PIN, _PRESEAL
from research_formal_prepare_recovery import PENDING, VAULT, finish_vault, snapshot, validated
from research_founder_projection import _FORMAT


def test_checkpoint_preserves_expiry_and_exact_birth(monkeypatch):
    key="a"*64
    files={key+".sources.json":b"fixture source",key+".json":b"fixture capsule"}
    hashes=[sha256(files[key+s]).hexdigest() for s in (".sources.json",".json")]
    pins={"cohort_sha256":"b"*64,"sources_sha256":"c"*64,
          "blind_pool_sha256":sha256(canonical([[key,*hashes]]).encode()).hexdigest()}
    projection=canonical({"format":_FORMAT, **pins,"a":[[1,2],[2,3],[3,4]],"b":[[4,5]]}).encode()
    seal={"format":_PRESEAL,**pins,"frozen_at":100,"expires_at":7300,
          PROJECTION_PIN:sha256(projection).hexdigest()}
    birth={"owner":"fixture"}
    witness=canonical(pins).encode()
    policy=b"fixture"
    row=snapshot(birth,witness,policy,seal=seal,projection=projection,blobs=files,
                 counts={"training":1,"holdout":1,"replay":1},b_count=1,vault_pin=(1,2))
    raw=canonical(row).encode()
    monkeypatch.setattr("research_formal_prepare_recovery.time",lambda:123)
    assert validated(raw,birth,witness,policy)["seal"]==seal
    with pytest.raises(PermissionError,match="checkpoint_unproved"):
        validated(raw,{"owner":"other"},witness,policy)
    with pytest.raises(PermissionError,match="checkpoint_unproved"):
        validated(raw,birth,witness,b"changed")
    with pytest.raises(PermissionError,match="checkpoint_unproved"):
        validated(canonical({**row,"files":{**row["files"],key+".json":"d"*64}}).encode(),
                  birth,witness,policy)
    from research_formal_prepare_recovery import intent_bytes,read_intent
    base={**row,"vault_pin":[0,0]}
    intent=intent_bytes(base,files)
    assert read_intent(intent,birth,witness,policy)==(base,files)
    with pytest.raises(PermissionError,match="intent_unproved"):
        read_intent(intent_bytes(base,{**files,key+".json":b"changed"}),birth,witness,policy)
    with pytest.raises(PermissionError,match="intent_unproved"):
        read_intent(intent_bytes(row,files),birth,witness,policy)
    monkeypatch.setattr("research_formal_prepare_recovery.time",lambda:7300)
    with pytest.raises(PermissionError,match="checkpoint_unproved"):
        validated(raw,birth,witness,policy)


@pytest.mark.parametrize("fault",[None,"change","extra","both","replaced","no_lease"])
def test_existing_vault_is_moved_once_without_redrawing(tmp_path,monkeypatch,fault):
    import research_formal_prepare_recovery as recovery
    parent=tmp_path
    pending=parent/PENDING
    pending.mkdir(0o700)
    leaf=pending/"bytes.json"
    leaf.write_bytes(b"immutable")
    leaf.chmod(0o600)
    directory=pending.stat()
    pin=(directory.st_dev,directory.st_ino)
    expected={"bytes.json":sha256(b"immutable").hexdigest()}
    inode=leaf.stat().st_ino
    monkeypatch.setattr("wsl_preview._trusted_path",lambda *a,**k: None)
    file_bytes=recovery._file_bytes
    monkeypatch.setattr(recovery,"_file_bytes",
                        lambda p,**kw:file_bytes(p,**{**kw,"uid":os.getuid()}))
    if fault=="change":
        leaf.write_bytes(b"different")
    elif fault=="extra":
        (pending/"another").touch()
    elif fault=="both":
        (parent/VAULT).mkdir(0o700)
    elif fault=="replaced":
        pending.rename(parent/"previous")
        pending.mkdir(0o700)
        (pending/leaf.name).write_bytes(b"immutable")
        (pending/leaf.name).chmod(0o600)
    live=lambda:fault!="no_lease"
    if fault:
        with pytest.raises(PermissionError):
            finish_vault(parent,expected,pin,live=live)
        assert pending.exists()
    else:
        assert finish_vault(parent,expected,pin,live=live)==pin
        assert finish_vault(parent,expected,pin,live=live)==pin
        assert (parent/VAULT/leaf.name).stat().st_ino==inode
        assert not pending.exists()



@pytest.mark.parametrize("altered",[False,True])
def test_intent_recovers_first_leaf_cut_with_exact_bytes_only(tmp_path,monkeypatch,altered):
    import research_formal_prepare_recovery as recovery
    import research_finalize_stage as final
    from research_formal_prepare_recovery import materialize_pending

    file_bytes=recovery._file_bytes
    monkeypatch.setattr(recovery,"_file_bytes",
                        lambda p,**kw:file_bytes(p,**{**kw,"uid":os.getuid()}))
    monkeypatch.setattr("wsl_preview._trusted_path",lambda *args,**kw:None)
    key="a"*64
    files={key+".sources.json":b"input-descriptor",key+".json":b"bounded corpus"}
    move=final._move
    calls=[]
    with monkeypatch.context() as context:
        def cut(a,b,name):
            calls.append(name)
            if len(calls)>1:
                raise InterruptedError("before publishing second leaf")
            return move(a,b,name)
        context.setattr(final,"_move",cut)
        with pytest.raises(InterruptedError):
            materialize_pending(tmp_path,files,live=lambda:True)
    pending=tmp_path/PENDING
    saved=pending/calls[0]
    before=saved.stat()
    assert {p.name for p in pending.iterdir()}=={saved.name}
    if altered:
        saved.write_bytes(b"unexpected bytes")
        with pytest.raises(PermissionError,match="member_changed"):
            materialize_pending(tmp_path,files,live=lambda:True)
        assert set(p.name for p in pending.iterdir())=={saved.name}
        return
    materialize_pending(tmp_path,files,live=lambda:True)
    assert {p.name:p.read_bytes() for p in pending.iterdir()}==files
    assert os.path.samestat(before,saved.stat())
