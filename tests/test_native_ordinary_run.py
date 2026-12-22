"""Ordinary CLI branch and disposition; no claims about native isolation."""
from types import SimpleNamespace
import os

import pytest

import research_native_launch as native
import wsl_preview as host
from matched_later_dispatch import ClosedResearchComparison


@pytest.mark.parametrize("marker,refuse", [
    (None,False), ("research-stock-approval.json",False), ("v3-registration",True),
    ("research-exposure-approval.json",True)])
def test_ordinary_run_binds_v3_to_same_lock_never_legacy_fallback(tmp_path,monkeypatch,capsys,marker,refuse):
    fd=os.open(tmp_path,os.O_RDONLY)
    cfg={"state":tmp_path}
    role=object()
    calls=[]
    if marker:
        (tmp_path/marker).touch()
    fake=SimpleNamespace(getuid=lambda:0,geteuid=lambda:0,path=os.path,close=os.close)
    monkeypatch.setattr(host,"os",fake)
    monkeypatch.setattr(host,"_config",lambda:cfg)
    monkeypatch.setattr(host,"_bootstrap",lambda c:None)
    monkeypatch.setattr(host,"_locked_phase",lambda c:fd)
    monkeypatch.setattr(host,"_bound_cfg",lambda c:role)
    monkeypatch.setattr(host,"_preflight",lambda c,w:calls.append(("preflight",c,w)))
    monkeypatch.setattr("eva.learning.preview_operator_host._native_users",lambda:True)
    monkeypatch.setattr(host,"_followup_phase",lambda c,lock,action:(c,None,None))
    def legacy(c,w):
        calls.append(("legacy",c,w))
        return None
    monkeypatch.setattr(host,"_trial",legacy)
    def v3(c,w,*,lock_fd):
        assert lock_fd==fd and os.fstat(lock_fd)
        calls.append(("native",c,w))
        if refuse:
            raise PermissionError("unapproved simulated partial state")
        return "measured_no_adoption"
    monkeypatch.setattr(native,"run_approved",v3)
    assert host._main(["run"])==(2 if refuse else 3 if marker else 0)
    assert calls==[("preflight",cfg,role),("native" if marker else "legacy",cfg,role)]
    if refuse:
        assert "REFUSED TRIAL PermissionError" in capsys.readouterr().err


@pytest.mark.parametrize("status,exit_code",[
    ("matched_blind_accuracy_gain",0),("matched_blind_accuracy_loss",3),
    ("matched_blind_tie",3),("matched_blind_partial_accuracy_gain",3)])
def test_native_growth_does_not_count_c_execution_or_partial_gain_as_success(status,exit_code):
    comparison=ClosedResearchComparison(None,"",status)
    assert host._report_native_growth(("matched_comparison_c_action_verified",None,comparison,None,None))==exit_code


@pytest.mark.parametrize("fault", [None,"rebuild","exposure","exposure_changed"])
def test_native_root_coordinator_never_signs_before_rebuild(tmp_path,monkeypatch,fault):
    from types import ModuleType
    from time import time
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from eva.kernel import canonical,digest,uid
    from research_registration_sandbox import _BEGIN,_FINAL
    from research_begin_stage import BeginInputs
    from research_native_approval import ApprovedStoppedCandidate
    from research_rebuild_stage import Rebuilt
    from eva.learning.independent_source_custody import Authority
    from research_finalize_stage import _stamp

    view=ModuleType("root_view")
    view.__dict__.update(os.__dict__)
    view.getuid=view.geteuid=lambda:0
    monkeypatch.setattr(native,"os",view)
    key=Ed25519PrivateKey.generate()
    cap=Authority(key.public_key().public_bytes_raw(),uid())
    cfg={k:tmp_path/k for k in ("state","trust","private")}
    cfg.update(evaluator_uid=os.getuid(),warm_seconds=180)
    state=cfg["state"]
    root=state/"v3-registration"
    approval={"request":{"shape":"fixture"}}
    lease,report={"db":9},{"owner":uid()}
    for d in (root/"draft",root/"approval",state/"machine-custody",cfg["trust"]):
        d.mkdir(parents=True)
    for d in ("draft","begin","finalize"):
        (cfg["private"]/("v3-reg-"+d+"-out")).mkdir(parents=True)
    raw=canonical(approval).encode()
    (root/"approval"/"research-custody.json").write_bytes(raw)
    cohort=root/"draft"/"cohort.sqlite"
    cohort.write_bytes(b"closed sized fixture")
    cohort.chmod(0o400)
    index={"owner":report["owner"]}
    (cfg["trust"]/"scope-index.json").write_bytes(canonical(index).encode())
    stock={"expires_at":int(time())+1500,"applicability_sha256":digest(index)}
    key_leaf=state/"machine-custody"/"custodian.ed25519"
    key_leaf.write_bytes(key.private_bytes_raw())
    key_leaf.chmod(0o400)
    monkeypatch.setattr(native,"_require_existing_lock",lambda *_:None)
    monkeypatch.setattr(host,"_trusted_path",lambda *a,**kw:None)
    monkeypatch.setattr(host,"_idle",lambda *_:True)
    monkeypatch.setattr(host,"_role_uids",lambda *_:(1,2,3))
    monkeypatch.setattr("eva.learning.preview_operator_host._private_path",lambda *a,**kw:None)
    monkeypatch.setattr("research_growth_window.check",lambda *a,**kw:None)
    monkeypatch.setattr(native,"approved_material_from_custody",lambda *a,**kw:(stock,{"stock_sha256":digest(stock)},()))
    monkeypatch.setattr(native,"approve_transferred_candidate",lambda *a,**kw:
                        ApprovedStoppedCandidate(raw,lambda:lease,lambda:report,cap,
                                                 lambda:{"owner":report["owner"]},digest("bound")))
    def exposure(*a,**kw):
        if fault=="exposure":
            raise PermissionError("exposure missing")
        return digest("other" if fault=="exposure_changed" and "rebuild" in events else "bound")
    monkeypatch.setattr(native,"checked_exposure",exposure)
    events=[]
    def preflight():
        events.append("preflight")
    def file_bytes(p,**kw):
        if p==key_leaf:
            events.append("read_key")
        return p.read_bytes()
    monkeypatch.setattr(native,"_file_bytes",file_bytes)
    outer={"request_sha256":digest("exact request")}
    stage={"outer":outer}
    ready={"public_key":(b"e"*32).hex(),"revision":uid()}
    def begin(*a,**kw):
        assert kw["approved_cohort_pin"]==_stamp(cohort.stat())
        (root/"begin").mkdir(mode=0o711)
        events.append("begin")
        return BeginInputs({**kw["reservation"],"cohort_sha256":digest("cohort"),"approval_sha256":digest(approval)},
                           digest("begin"),_stamp(cohort.stat()))
    monkeypatch.setattr(native,"stage_begin",begin)
    def rebuild(*a,**kw):
        assert (root/"begin").stat().st_mode&0o777==0o700
        events.append("rebuild")
        if fault=="rebuild":
            raise PermissionError("root rebuild refused")
        return Rebuilt(outer,{"stage_sha256":digest(stage)},_stamp(cohort.stat()),digest("rebuild"),())
    monkeypatch.setattr(native,"run_rebuild",rebuild)
    monkeypatch.setattr(native,"read_begin",lambda *a,**kw:(stage,ready,()))
    def final(*a,authorize_final,detached_outer,**kw):
        assert detached_outer["statement"]==outer
        key.public_key().verify(bytes.fromhex(detached_outer["signature"]),canonical(outer).encode())
        token=authorize_final(lease,SimpleNamespace(**outer),detached_outer,ready)
        assert token and not authorize_final(lease,SimpleNamespace(request_sha256="wrong"),detached_outer,ready)
        (root/"finalize").mkdir(mode=0o711)
        events.append("final")
        return token,(),()
    monkeypatch.setattr(native,"stage_final",final)
    def register(*a,authorize_phase,stage_finalize,pinned_activation,**kw):
        assert authorize_phase(_BEGIN,lease)==digest("begin")
        token=stage_finalize(lease)
        assert authorize_phase(_FINAL,lease)==token
        active=pinned_activation(token,lease)
        assert active["pins"]["check_live"]() is True
        assert (root/"finalize").stat().st_mode&0o777==0o700
        return "measured_no_adoption"
    monkeypatch.setattr(native,"register_and_run",register)
    if fault is None:
        assert native.run_approved(cfg,SimpleNamespace(preflight=preflight),lock_fd=7)=="measured_no_adoption"
        assert events==["preflight","begin","rebuild","preflight","read_key","final"]
    elif fault=="exposure":
        with pytest.raises(PermissionError,match="exposure missing"):
            native.run_approved(cfg,SimpleNamespace(preflight=preflight),lock_fd=7)
        assert events==[] and not (root/"begin").exists()
        return
    elif fault=="exposure_changed":
        with pytest.raises(PermissionError):
            native.run_approved(cfg,SimpleNamespace(preflight=preflight),lock_fd=7)
        assert "read_key" not in events
    else:
        with pytest.raises(PermissionError,match="root rebuild refused"):
            native.run_approved(cfg,SimpleNamespace(preflight=preflight),lock_fd=7)
        assert events==["preflight","begin","rebuild"]
    assert (root/"begin").stat().st_mode&0o777==0o700
