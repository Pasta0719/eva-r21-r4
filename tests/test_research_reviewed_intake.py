from hashlib import sha256
import os
from time import time
from types import SimpleNamespace

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import pytest

from eva.kernel import canonical,digest
import research_reviewed_intake as intake


def _wire(row):
    return canonical(row).encode()


@pytest.mark.parametrize("fault", [None,"packet","birth","reservation","changed_stop","postwrite"])
def test_native_reviewed_intake_joins_signed_material_before_exposure_publication(tmp_path,monkeypatch,fault):
    import wsl_preview as host
    key=Ed25519PrivateKey.generate()
    pub=key.public_key().public_bytes_raw()
    state,trust,private=(tmp_path/name for name in ("state","trust","private"))
    inbox=state/intake.INBOX
    inbox.mkdir(parents=True,mode=0o700)
    trust.mkdir()
    private.mkdir(mode=0o700)
    cfg={"state":state,"trust":trust,"private":private,
         "evaluator_uid":os.getuid(),"evaluator_gid":os.getgid()}
    (trust/"custodian.pub").write_bytes(pub)
    birth={"owner":"disposable","transfer_sha256":"1"*64,"public_sha256":sha256(pub).hexdigest()}
    lease={"db":"stopped"}
    stock={"expires_at":int(time())+60}
    stop={"owner":"disposable"}
    inventory=({"reserved":"blind"},)
    statement={"format":"eva-preview-v3-disposable-exposure/1","birth_sha256":digest(birth),
               "origin_sha256":digest(stop),"lease_sha256":digest(lease),"stock_sha256":digest(stock),
               "reservations_sha256":digest(inventory),"expires_at":stock["expires_at"],
               **{k:"2"*64 for k in ("preseal_sha256","visible_sources_sha256",
                                     "model_input_history_sha256","shared_history_sha256")}}
    exposure=_wire({"statement":statement,"signature":key.sign(_wire(statement)).hex()})
    p=_wire({"format":"eva-preview-reviewed-protected-placement/1","request_json":"{}","stock_json":"{}",
             "index_json":"{}","approval_json":"{}","expected_pack_sha256":"3"*64,"expected_inventory_sha256":"4"*64})
    pin={"format":intake._DOMAIN,"birth_sha256":digest(birth),"placement_sha256":sha256(p).hexdigest(),
         "exposure_sha256":sha256(exposure).hexdigest()}
    files=(("review-pin.json",_wire({"statement":pin,"signature":key.sign(_wire(pin)).hex()})),
           ("placement.json",p+(b" " if fault=="packet" else b"")),("exposure.json",exposure))
    for name,raw in files:
        (inbox/name).write_bytes(raw)
        (inbox/name).chmod(0o600)
    root_view=SimpleNamespace(**os.__dict__)
    root_view.getuid=root_view.geteuid=lambda:0
    root_view.fchown=lambda fd,who,group: None
    monkeypatch.setattr(intake,"os",root_view)
    native_bytes=intake._file_bytes
    monkeypatch.setattr(intake,"_file_bytes",lambda path,**kw:native_bytes(path,**{**kw,"uid":os.getuid()}))
    monkeypatch.setattr(host,"_trusted_path",lambda *a,**k:None)
    monkeypatch.setattr(host,"_check_warm_pin",lambda *a,**k:{})
    monkeypatch.setattr(host,"_research_stopped_lease",lambda *a:lambda:lease)
    monkeypatch.setattr(host,"_idle",lambda *a:True)
    monkeypatch.setattr(host,"_role_uids",lambda *a:())
    monkeypatch.setattr("research_birth_report.read_transferred_birth",lambda *a,**k:
                        {**birth,"owner":"other"} if fault=="birth" else birth)
    monkeypatch.setattr(intake,"_require_existing_lock",lambda c,fd:os.fstat(fd))
    def match_review(c,s,b,pub):
        if fault=="postwrite" and (state/"research-exposure-approval.json").exists():
            raise PermissionError("fixture postwrite binding lost")
    monkeypatch.setattr(intake,"match_review",match_review)
    monkeypatch.setattr("eva.learning.preview_operator_host._private_path",lambda *a,**k:None)
    monkeypatch.setattr("eva.perception.file_access._linux_mounts",lambda *a:())
    seen=[]
    def placed(c,w,*,lock_fd,read_reviewed,independently_pinned_sha256,check_closure,provision):
        assert read_reviewed()==p
        assert independently_pinned_sha256==pin["placement_sha256"]
        assert not (state/"research-exposure-approval.json").exists()
        assert not list(private.iterdir())
        rows=() if fault=="reservation" else inventory
        check_closure(stop=stop,stock=stock,inventory=rows,stopped=lease)
        provision()
        assert {d.name for d in private.iterdir()}=={"v3-reg-"+x+"-out" for x in intake._SLOTS}
        seen.append("placed")
        if fault=="changed_stop":
            lease["db"]="changed"
        return {"stop":stop,"stock":stock,"blind_inventory":rows}
    monkeypatch.setattr(intake,"place_reviewed",placed)
    fd=os.open(state,os.O_RDONLY)
    try:
        if fault:
            with pytest.raises(PermissionError):
                intake.stage_if_present(cfg,object(),lock_fd=fd)
            assert not (state/"research-exposure-approval.json").exists()
            if fault in {"birth","packet","reservation"}:
                assert not list(private.iterdir())
        else:
            intake.stage_if_present(cfg,object(),lock_fd=fd)
            assert seen==["placed"]
            assert (state/"research-exposure-approval.json").read_bytes()==exposure
            with pytest.raises(PermissionError,match="already_attempted"):
                intake.stage_if_present(cfg,object(),lock_fd=fd)
    finally:
        os.close(fd)
