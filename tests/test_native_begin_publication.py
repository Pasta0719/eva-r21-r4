import os
from types import SimpleNamespace

import pytest

from eva.kernel import canonical,digest
import research_begin_publication as target
from research_registration_sandbox import _BEGIN


@pytest.mark.parametrize("case",["ok","extra","wrong_approval","wrong_ready","wrong_revision","noncanonical","revoked","bad_signer"])
def test_native_begin_reads_only_bound_metadata(monkeypatch,tmp_path,case):
    uid=os.geteuid()
    root=tmp_path/"v3-reg-begin-out"
    root.mkdir(mode=0o700)
    pin=root.stat().st_dev,root.stat().st_ino
    expiry=203
    request={"stage":_BEGIN,"nonce":digest("nonce"),"deadline":71,"expires_at":expiry,
             "approval_sha256":digest("approval"),"cohort_sha256":digest("cohort")}
    revision = "not-a-revision" if case=="wrong_revision" else "d17a2304-7ffd-4729-a781-3846dbed49aa"
    stage={"spec":{"deadline":71,"request":{"evaluator_revision":revision}},
           "outer":{"cohort_sha256":request["cohort_sha256"],"nonce":request["nonce"],"expires_at":expiry},
           "stock_approval_sha256":request["approval_sha256"],"public_key":digest("public")}
    if case=="wrong_approval":
        stage["stock_approval_sha256"]=digest("other approval")
    ready={"format":"eva-preview-v3-begin-ready/1","stage_sha256":digest(stage),"nonce":request["nonce"],
           "public_key":stage["public_key"],"revision":revision}
    if case=="wrong_ready":
        ready["public_key"]=digest("other public")
    files={"stage.json":canonical(stage).encode(),"evaluator-begin-ready.json":canonical(ready).encode(),
           "reserved-evaluator.ed25519":bytes(32)}
    if case=="noncanonical":
        files["stage.json"] += b"\n"
    if case=="extra":
        files["extra"]=b"unused"
    for name,data in files.items():
        path=root/name
        path.write_bytes(data)
        path.chmod(0o600 if case!="bad_signer" or not name.endswith("ed25519") else 0o644)
    fake=SimpleNamespace(**{n:getattr(os,n) for n in ("open","stat","fstat","listdir","close")})
    fake.getuid=fake.geteuid=lambda:0
    monkeypatch.setattr(target,"os",fake)
    monkeypatch.setattr(target,"time",lambda:101)
    monkeypatch.setattr("first_alternate_sequence._require_existing_lock",lambda cfg,fd:None)
    monkeypatch.setattr("eva.learning.preview_operator_host._private_path",lambda *a,**kw:pin)
    monkeypatch.setattr("eva.perception.file_access._linux_mounts",lambda *a:None)
    monkeypatch.setattr("wsl_preview._idle",lambda *_:True)
    calls=[]
    actual_read=target._file_bytes
    def read(path,**kwargs):
        assert path.name in {"stage.json","evaluator-begin-ready.json"}
        calls.append(path.name)
        return actual_read(path,**kwargs)
    monkeypatch.setattr(target,"_file_bytes",read)
    stopped=lambda:None if case=="revoked" and calls else {"db":2}
    readout=lambda:target.read_begin({"private":tmp_path,"evaluator_uid":uid,"founder_uid":2,"cold_uid":3},
                                    request=request,lock_fd=7,stopped_lookup=stopped)
    if case=="ok":
        assert readout()[:2]==(stage,ready)
        assert len(calls)==4
    else:
        with pytest.raises(PermissionError):
            readout()
        if case in {"extra","bad_signer"}:
            assert not calls
