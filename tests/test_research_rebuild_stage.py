from pathlib import Path
from types import ModuleType, SimpleNamespace
from time import time
import os
import stat

import pytest

from eva.kernel import canonical, digest, uid
from research_begin_stage import BeginInputs
from research_finalize_stage import _stamp
from research_registration_sandbox import _BEGIN, _REBUILD
import research_rebuild_stage as rebuild


@pytest.mark.parametrize("bad", [None, "proof", "preflight"])
def test_root_rebuild_only_returns_exact_stopped_proof(tmp_path, monkeypatch, bad):
    # Use real owned files and rename/fsync; substitute only host authority,
    # BEGIN corroboration and the native sandbox boundary.
    fake = ModuleType("mock_root")
    fake.__dict__.update(os.__dict__)
    fake.getuid = fake.geteuid = lambda: 0
    monkeypatch.setattr(rebuild, "os", fake)
    cfg = {k: tmp_path / k for k in ("state", "trust", "private")}
    cfg.update(evaluator_uid=os.getuid(), evaluator_gid=os.getgid(), cold_uid=2, founder_uid=3)
    stage_root = cfg["state"] / "v3-registration"
    src, phase = stage_root / "begin", stage_root / "rebuild"
    begin_out = cfg["private"] / "v3-reg-begin-out"
    output = cfg["private"] / "v3-reg-rebuild-out"
    for directory in (src, begin_out, cfg["trust"]):
        directory.mkdir(parents=True, mode=0o700)

    def put(directory, name, raw, mode=0o400):
        dest = directory / name
        dest.write_bytes(raw)
        dest.chmod(mode)
        return _stamp(dest.stat())

    custodian = SimpleNamespace(key=b"k"*32, revision=uid())
    put(cfg["trust"], "custodian.pub", custodian.key, 0o644)
    put(src, "custodian.pub", custodian.key)
    cohort = put(src, "cohort.sqlite", b"sealed fixture")
    key = put(begin_out, "reserved-evaluator.ed25519", b"s"*32, 0o600)
    lease, report = {"db": 123}, {"owner": uid()}
    approval = {"request": {"format": "fixture"}}
    put(src, "custody-approval.json", canonical(approval).encode())
    stock = {"expires_at": int(time())+180, "cohort_sha256": digest("cohort"),
             "applicability_sha256": digest("app")}
    binding = {"stock_sha256": digest(stock)}
    stage = {"outer": {"scope": "fixture"}}
    ready = {"public_key": (b"e"*32).hex(), "revision": uid()}
    put(begin_out, "stage.json", canonical(stage).encode())
    put(begin_out, "evaluator-begin-ready.json", canonical(ready).encode())
    wire = {"stage": _BEGIN, "approval_sha256": digest(approval),
            "custodian_revision": custodian.revision, "expires_at": int(time())+90,
            "cohort_sha256": stock["cohort_sha256"],
            "applicability_sha256": stock["applicability_sha256"]}
    put(src, "request.json", canonical(wire).encode())
    begin = BeginInputs(wire, digest([_BEGIN,lease,wire,binding["stock_sha256"],cohort]),cohort)
    monkeypatch.setattr("first_alternate_sequence._require_existing_lock",lambda *_:None)
    monkeypatch.setattr("wsl_preview._idle",lambda *_:True)
    monkeypatch.setattr("wsl_preview._role_uids",lambda c:(c["evaluator_uid"],c["cold_uid"],c["founder_uid"]))
    monkeypatch.setattr("eva.perception.file_access._linux_mounts",lambda _:{"fixture-mount"})
    monkeypatch.setattr(rebuild,"_trusted_path",lambda *a,**k:None)
    monkeypatch.setattr(rebuild,"read_begin",lambda *a,**k:(stage,ready,key))
    monkeypatch.setattr(rebuild,"approved_material_from_custody",lambda *a,**k:(stock,binding,()))
    original=rebuild._file_bytes
    def read(path,**kw):
        assert path.name not in {"cohort.sqlite","reserved-evaluator.ed25519"}
        return original(path,**{**kw,"uid":os.getuid()})
    monkeypatch.setattr(rebuild,"_file_bytes",read)

    def preflight():
        assert not phase.exists() and not output.exists()
        if bad=="preflight":
            raise PermissionError("fixture preflight refused")

    def supervise(conf,warm,mode,*,lock_fd,stopped_lookup,authorize_phase):
        assert mode==_REBUILD
        assert stat.S_IMODE(phase.stat().st_mode)==0o711
        assert not (src/"cohort.sqlite").exists()
        assert not (phase/"reserved-evaluator.ed25519").exists()
        assert authorize_phase(mode,lease)
        request=rebuild._data_json((phase/"request.json").read_bytes())
        result={"format":"eva-preview-v3-rebuild-result/1",
                "stage_sha256": digest(stage),
                "binding_sha256": request["rebuild_binding_sha256"],
                "outer_sha256": digest(stage["outer"])}
        if bad=="proof":
            result["outer_sha256"]=digest("incorrect")
        put(output,"rebuilt.json",canonical(result).encode())
    monkeypatch.setattr(rebuild,"_supervise_registration",supervise)

    def run():
        return rebuild.run_rebuild(cfg,SimpleNamespace(preflight=preflight),lock_fd=9,
                   stopped_lookup=lambda:lease,begin=begin,stopped_report=report,pinned_custodian=custodian)
    if bad=="preflight":
        with pytest.raises(PermissionError,match="fixture preflight refused"):
            run()
        assert not phase.exists() and _stamp((src/"cohort.sqlite").stat())==cohort
        return
    if bad=="proof":
        with pytest.raises(PermissionError,match="output_unproved"):
            run()
    else:
        evidence=run()
        assert evidence.outer==stage["outer"]
        assert evidence.cohort_pin[:4]==cohort[:4]
    assert stat.S_IMODE(phase.stat().st_mode)==0o700
    assert not (src/"cohort.sqlite").exists()
    assert _stamp((begin_out/"reserved-evaluator.ed25519").stat())==key
