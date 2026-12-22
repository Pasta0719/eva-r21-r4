import os
from time import time
from types import ModuleType
import pytest

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from eva.kernel import canonical,digest,uid
from eva.learning.independent_source_custody import Authority,DECLARATION,DOMAIN
from eva.learning.research_submission import PREFIX
from research_registration_sandbox import _BEGIN
import research_begin_stage as b
from research_finalize_stage import _stamp


@pytest.fixture
def material(tmp_path,monkeypatch):
    ev_uid,ev_gid=os.getuid(),os.getgid()
    fake=ModuleType("mock_root")
    fake.__dict__.update(os.__dict__)
    fake.getuid=fake.geteuid=lambda:0
    monkeypatch.setattr(b,"os",fake)
    cfg={k:tmp_path/k for k in ("state","trust")}
    cfg.update(evaluator_uid=ev_uid,evaluator_gid=ev_gid)
    root=cfg["state"]/"v3-registration"; draft=root/"draft"; approved=root/"approval"
    draft.mkdir(parents=True); approved.mkdir(); cfg["trust"].mkdir()
    owner=uid()
    key=Ed25519PrivateKey.generate()
    role=Authority(key.public_key().public_bytes_raw(),uid())
    request={"format":"eva-preview-research-enrollment-draft/3","owner":owner,
             "cohort_sha256":digest("sealed cohort"),"submission_key":PREFIX+digest("record"),
             "pinned_submission_sha256":digest("stopped"),"plan_hash":digest("proposal"),
             "group_description":{},"applicability_sha256":digest("index")}
    stmt={"type":DOMAIN,"assertion":DECLARATION,"owner":owner,"incumbent_genome":digest("parent"),
          "incumbent_epoch":1,"trust_revision":role.revision,"custody_recovery_era":None,
          "study_protocol_id":digest("study"),"sources_sha256":digest("independent material"),
          "applicability_sha256":request["applicability_sha256"]}
    stop={"owner":owner,"parent":stmt["incumbent_genome"],"epoch":1,"trust_revision":role.revision,
          "recovery_era":None,"submission_key":request["submission_key"],
          "submission_sha256":request["pinned_submission_sha256"],"plan":request["plan_hash"]}
    from research_custody_approval import FORMAT
    packet={"format":FORMAT,"request":request,"attestation":{
        "statement":stmt,"signature":key.sign(canonical(stmt).encode()).hex()}}
    approval_path=approved/"research-custody.json"
    cohort=draft/"cohort.sqlite"
    for p,raw,mode in ((cfg["trust"]/"custodian.pub",role.key,0o644),
                       (approval_path,canonical(packet).encode(),0o600),
                       (cohort,b"private data must remain unopened",0o400),
                       (draft/"custody.request.json",canonical(request).encode(),0o400)):
        p.write_bytes(raw); p.chmod(mode)
    def read(path,*,uid,limit,private):
        assert path.name!="cohort.sqlite", "cohort content read by root"
        return original_read(path,uid=ev_uid,limit=limit,private=private)
    original_read=b._file_bytes
    monkeypatch.setattr(b,"_file_bytes",read)
    monkeypatch.setattr("first_alternate_sequence._require_existing_lock",lambda *_:None)
    monkeypatch.setattr("wsl_preview._idle",lambda *_:True)
    monkeypatch.setattr("wsl_preview._role_uids",lambda *_:())
    monkeypatch.setattr("wsl_preview._trusted_path",lambda *a,**kw:None)
    monkeypatch.setattr("eva.perception.file_access._linux_mounts",lambda _:None)
    stock={"sources_sha256":stmt["sources_sha256"],"expires_at":int(time())+120}
    monkeypatch.setattr(b,"approved_material_from_custody",
        lambda *a,**k:(stock,{"stock_sha256":digest("independent stock")},()))
    kwargs=dict(lock_fd=9,stopped_lookup=lambda:{"db":2},stopped_report=stop,pinned_custodian=role,
                approved_cohort_pin=_stamp(cohort.stat()),
                reservation={"nonce":digest("reserved"),"deadline":60,"expires_at":int(time())+60})
    return cfg,kwargs,root,cohort,packet,approval_path,stock


def test_approved_begin_preserves_sealed_inode_and_has_no_signer_mount(material):
    cfg,kwargs,root,cohort,packet,_,_=material
    result=b.stage_begin(cfg,**kwargs)
    launch=root/"begin"
    assert set(os.listdir(launch))=={"request.json","custody-approval.json","custodian.pub","cohort.sqlite"}
    assert launch.stat().st_mode&0o777==0o711
    assert result.cohort_pin[:4]==kwargs["approved_cohort_pin"][:4]
    assert not cohort.exists()
    assert result.request["stage"]==_BEGIN and result.request["approval_sha256"]==digest(packet)


def test_before_mkdir_refuses_unapproved_lifetime_signature_or_existing_path(material):
    cfg,kwargs,root,cohort,packet,approval_path,stock=material
    bad={**kwargs,"reservation":{**kwargs["reservation"],"expires_at":stock["expires_at"]+1}}
    with pytest.raises(PermissionError,match="stock_scope_or_expiry"):
        b.stage_begin(cfg,**bad)
    packet["attestation"]["signature"]="0"*128
    valid=approval_path.read_bytes()
    approval_path.write_bytes(canonical(packet).encode())
    with pytest.raises(PermissionError,match="approval_signature"):
        b.stage_begin(cfg,**kwargs)
    assert not (root/"begin").exists()
    approval_path.write_bytes(valid)
    (root/"begin").mkdir()
    with pytest.raises(FileExistsError):
        b.stage_begin(cfg,**kwargs)
    assert _stamp(cohort.stat())==kwargs["approved_cohort_pin"]


def test_begin_post_grant_fsync_failure_reseals_without_retry(material, monkeypatch):
    cfg,kwargs,root,cohort,_,_,_=material
    launch=root/"begin"
    calls=[]
    def sync(fd):
        if launch.exists() and launch.stat().st_mode&0o777==0o711:
            calls.append("grant")
            raise OSError("durability failure after grant")
        os.fsync(fd)
    monkeypatch.setattr(b.os,"fsync",sync)
    with pytest.raises(OSError,match="durability failure"):
        b.stage_begin(cfg,**kwargs)
    assert calls==["grant"]
    assert launch.stat().st_mode&0o777==0o700
    assert not cohort.exists() and (launch/"cohort.sqlite").exists()
    with pytest.raises(FileExistsError):
        b.stage_begin(cfg,**kwargs)
