import os

import pytest

from local_custody_bootstrap import _provision_local_custody, _verify_local_custody


def test_existing_pair_verified_without_regeneration(tmp_path,monkeypatch):
    import local_custody_bootstrap as mod
    state=tmp_path/"state"; trust=tmp_path/"trust"
    state.mkdir(mode=0o700); trust.mkdir(mode=0o700)
    _provision_local_custody(state,trust)
    paths=(state/"machine-custody"/"custodian.ed25519",trust/"custodian.pub")
    before=tuple((p.stat().st_ino,p.read_bytes()) for p in paths)
    real=mod.Ed25519PrivateKey
    class VerifyOnly:
        from_private_bytes=real.from_private_bytes
    monkeypatch.setattr(mod,"Ed25519PrivateKey",VerifyOnly)
    _verify_local_custody(state,trust)
    assert tuple((p.stat().st_ino,p.read_bytes()) for p in paths)==before
    paths[1].write_bytes(bytes(32))
    with pytest.raises(PermissionError,match="persisted_key_mismatch"):
        _verify_local_custody(state,trust)
    paths[1].unlink()
    with pytest.raises(FileNotFoundError):
        _verify_local_custody(state,trust)
    assert (paths[0].stat().st_ino,paths[0].read_bytes())==before[0]


@pytest.mark.parametrize("target",["custodian.ed25519","preseal-bootstrap-v2.pub","custodian.pub"])
@pytest.mark.parametrize("point",["before","after"])
def test_custody_recovery_after_each_atomic_publication(tmp_path,monkeypatch,target,point):
    import local_custody_bootstrap as mod
    state=tmp_path/"state"; trust=tmp_path/"trust"
    state.mkdir(mode=0o700); trust.mkdir(mode=0o700)
    original=mod._publish_complete_key
    def cut(fd,name,raw,mode):
        if name==target and point=="before":
            raise InterruptedError
        original(fd,name,raw,mode)
        if name==target and point=="after":
            raise InterruptedError
    with monkeypatch.context() as patch:
        patch.setattr(mod,"_publish_complete_key",cut)
        with pytest.raises(InterruptedError):
            mod._ensure_preseal_custody(state,trust)
    before=list(state.glob("*/custodian.ed25519"))
    pin=(before[0].stat().st_ino,before[0].read_bytes()) if before else None
    mod._ensure_preseal_custody(state,trust)
    key=state/"machine-custody"/"custodian.ed25519"
    live=(key.stat().st_ino,key.read_bytes())
    assert pin is None or pin==live
    mod._ensure_preseal_custody(state,trust)
    assert (key.stat().st_ino,key.read_bytes())==live
    assert not (state/"machine-custody-preseal-pending-v2").exists()


def test_preseal_custody_cli_validates_independent_input_and_exact_distro_before_keys(tmp_path,monkeypatch,capsys):
    import io
    from types import SimpleNamespace
    from hashlib import sha256
    from eva.learning import preview_operator_host
    from research_formal_a_author import _POLICY
    import wsl_preview as cli
    import local_custody_bootstrap as bootstrap

    cfg={key:tmp_path/key for key in ("state","trust","founder","founder_input","warm","cold")}
    for p in cfg.values():
        p.mkdir()
    env={"WSL_DISTRO_NAME":"Ubuntu"}
    monkeypatch.setattr(cli,"os",SimpleNamespace(getuid=lambda:0,geteuid=lambda:0,
                        close=os.close,path=os.path,environ=env))
    monkeypatch.setattr(cli,"_config",lambda:cfg)
    monkeypatch.setattr(cli,"_bootstrap",lambda *a:None)
    monkeypatch.setattr(cli,"_bound_cfg",lambda *a:None)
    monkeypatch.setattr(cli,"_preflight",lambda *a:None)
    monkeypatch.setattr(cli,"_locked_phase",lambda *a:os.open("/dev/null",os.O_RDONLY))
    monkeypatch.setattr(cli,"_idle",lambda *a:True)
    monkeypatch.setattr(cli,"_role_uids",lambda *a:())
    monkeypatch.setattr(preview_operator_host,"_native_users",lambda:True)
    monkeypatch.setattr(cli,"preview_refusal_detail",None,raising=False)
    import preview_refusal_detail
    monkeypatch.setattr(preview_refusal_detail,"permission_detail",lambda *_:None)
    stdin=SimpleNamespace(buffer=io.BytesIO())
    import sys
    monkeypatch.setattr(sys,"stdin",stdin)
    seen=[]
    monkeypatch.setattr(bootstrap,"_ensure_preseal_custody",lambda s,t:seen.append((s,t)))
    valid=sha256(_POLICY).hexdigest().encode()+b"\n"
    stdin.buffer=io.BytesIO(valid)
    assert cli._main(["ensure-preseal-custody"])==2
    assert not seen
    env["WSL_DISTRO_NAME"]="EVA-R21-Disposable-Test01"
    stdin.buffer=io.BytesIO(b"0"*64+b"\n")
    assert cli._main(["ensure-preseal-custody"])==2
    assert not seen
    stdin.buffer=io.BytesIO(valid)
    assert cli._main(["ensure-preseal-custody"])==0
    assert seen==[(cfg["state"],cfg["trust"])]
    assert "EVA_PREVIEW_PRESEAL_CUSTODY_VERIFIED" in capsys.readouterr().out
    from research_birth_recovery import WITNESS
    (cfg["state"]/WITNESS).touch()
    (cfg["founder"]/"eva.sqlite").touch()
    verified=[]
    monkeypatch.setattr(bootstrap,"_verify_local_custody",lambda s,t:verified.append((s,t)))
    stdin.buffer=io.BytesIO(valid)
    assert cli._main(["ensure-preseal-custody"])==0
    assert seen==verified==[(cfg["state"],cfg["trust"])]


def test_ensure_can_verify_new_custody_without_repair(tmp_path):
    import local_custody_bootstrap as mod
    state=tmp_path/"state"; trust=tmp_path/"trust"
    state.mkdir(mode=0o700); trust.mkdir(mode=0o700)
    mod._ensure_preseal_custody(state,trust)
    paths=[state/"machine-custody"/n for n in ("preseal-bootstrap-v2.pub","custodian.ed25519")]
    paths.append(trust/"custodian.pub")
    snapshot=lambda:[(p.read_bytes(),p.stat().st_ino,p.stat().st_mtime_ns) for p in paths]
    before=snapshot()
    mod._verify_local_custody(state,trust)
    assert before==snapshot()
    paths[0].write_bytes(b"x"*32)
    with pytest.raises(PermissionError,match="persisted_key_mismatch"):
        mod._verify_local_custody(state,trust)
    paths[0].unlink()
    paths[2].unlink()
    with pytest.raises(FileNotFoundError):
        mod._verify_local_custody(state,trust)
    assert not paths[2].exists()
