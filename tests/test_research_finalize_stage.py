import os
from dataclasses import asdict
from time import time
from types import ModuleType,SimpleNamespace

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from eva.kernel import canonical,digest,uid
from eva.learning.external_outcome_request import PreparedRequest,scoped_research_manifest
from eva.learning.independent_source_custody import Authority,DECLARATION,DOMAIN
from eva.learning.protected_outcome_inspection import EvaluatorScope
from eva.learning.research_submission import PREFIX
from research_trial_preparation import FORMAT,OUTER
from research_registration_sandbox import _BEGIN,_FINAL
import research_finalize_stage as f
from research_begin_stage import BeginInputs
from research_rebuild_stage import Rebuilt
from research_registration_sandbox import _REBUILD


@pytest.fixture
def state(tmp_path,monkeypatch):
    current_uid,current_gid=os.getuid(),os.getgid()
    fake=ModuleType("simulated_root")
    fake.__dict__.update(os.__dict__)
    fake.getuid=fake.geteuid=lambda:0
    monkeypatch.setattr(f,"os",fake)
    for name in ("state","private"):
        (tmp_path/name).mkdir()
    cfg={k:tmp_path/k for k in ("state","private")}
    cfg.update(evaluator_uid=current_uid,evaluator_gid=current_gid)
    begin=cfg["state"]/"v3-registration"/"begin"; begin.mkdir(parents=True)
    begin_out=cfg["private"]/"v3-reg-begin-out"; begin_out.mkdir()
    def write(root,name,data,mode):
        target=root/name; target.write_bytes(data); target.chmod(mode)
        return f._stamp(target.stat())
    rebuild=begin.parent/"rebuild"; rebuild.mkdir(mode=0o700)
    rebuild_out=cfg["private"]/"v3-reg-rebuild-out"; rebuild_out.mkdir(mode=0o700)
    cohort=write(rebuild,"cohort.sqlite",b"never-read cohort",0o400)
    signer=write(begin_out,"reserved-evaluator.ed25519",b"k"*32,0o600)
    approval={"format":"test-custody-approval"}
    begin_request={"stage":_BEGIN,"expires_at":int(time())+60,"approval_sha256":digest(approval)}
    key=Ed25519PrivateKey.generate()
    custodian=Authority(key.public_key().public_bytes_raw(),uid())
    owner=uid()
    fields={"type":DOMAIN,"assertion":DECLARATION,"owner":owner,
            "incumbent_genome":digest("prev"),"incumbent_epoch":0,
            "trust_revision":custodian.revision,"custody_recovery_era":None,
            "study_protocol_id":digest("study"),"sources_sha256":digest("sources"),
            "applicability_sha256":digest("index")}
    custody_sig=key.sign(canonical(fields).encode()).hex()
    ref=digest([fields,custodian.key.hex(),custody_sig])
    scope=EvaluatorScope(owner,fields["incumbent_genome"],0,None,custodian.revision,fields["study_protocol_id"],
                        digest("precommit"),digest("policy"),digest("plan"),fields["applicability_sha256"],ref)
    revision=uid()
    key_pin=digest("test independent evaluator public")
    request=PreparedRequest(scope,key_pin,revision,
        digest(["external-typed-outcome-request/1",asdict(scope),key_pin,revision]))
    outer={"format":OUTER,"request_sha256":request.request_sha256,"submission_key":PREFIX+digest("selected"),
           "submission_sha256":digest("selected proposal coordinates"),"base_comparison_sha256":digest("base"),
           "cohort_sha256":digest("private cohort data"),"expires_at":begin_request["expires_at"],
           "nonce":digest("reserved nonce")}
    candidate={"format":FORMAT,"request":asdict(request),"nonce":outer["nonce"],
               "cohort_sha256":outer["cohort_sha256"],
               "comparison_manifest_sha256":scoped_research_manifest(request,
                   pinned_submission_sha256=outer["submission_sha256"],comparison_manifest_sha256=outer["base_comparison_sha256"]),
               "grant":{"statement_json":canonical(fields),"signature":custody_sig,"groups_json":"{}"}}
    detached={"statement":outer,"signature":key.sign(canonical(outer).encode()).hex()}
    write(begin,"request.json",canonical(begin_request).encode(),0o400)
    write(begin,"custody-approval.json",canonical(approval).encode(),0o400)
    write(begin,"custodian.pub",custodian.key,0o400)
    stage={"spec":candidate,"outer":outer}
    ready={"stage_sha256":digest(stage)}
    write(begin_out,"stage.json",canonical(stage).encode(),0o600)
    original=f._file_bytes
    def read(path,**kw):
        assert path.name not in {"cohort.sqlite","reserved-evaluator.ed25519"}, "read private FD"
        return original(path,**kw)
    monkeypatch.setattr(f,"_file_bytes",read)
    monkeypatch.setattr(f,"read_begin",lambda *a,**kw:(stage,ready,signer))
    monkeypatch.setattr("first_alternate_sequence._require_existing_lock",lambda *_:None)
    monkeypatch.setattr("wsl_preview._role_uids",lambda *_:())
    monkeypatch.setattr("wsl_preview._idle",lambda *_:True)
    monkeypatch.setattr("wsl_preview._trusted_path",lambda *a,**kw:None)
    monkeypatch.setattr("eva.learning.preview_operator_host._private_path",lambda *a,**kw:None)
    monkeypatch.setattr("eva.perception.file_access._linux_mounts",lambda *_:{"fake-mount"})
    lease={"db_inode":1}
    binding=digest("rebuild scope")
    request_rebuild={**begin_request,"stage":_REBUILD,"stage_sha256":digest(stage),
                     "rebuild_binding_sha256":binding}
    write(rebuild,"request.json",canonical(request_rebuild).encode(),0o400)
    proof={"format":"eva-preview-v3-rebuild-result/1","stage_sha256":digest(stage),
           "binding_sha256":binding,"outer_sha256":digest(outer)}
    write(rebuild_out,"rebuilt.json",canonical(proof).encode(),0o400)
    st=rebuild_out.stat()
    output_pin=((st.st_dev,st.st_ino,st.st_mode,st.st_uid,st.st_gid),("fake-mount",))
    begin_admission=digest("begin scope")
    rebuilt=Rebuilt(outer,proof,cohort,digest([_REBUILD,lease,request_rebuild,cohort,begin_admission]),output_pin)
    kwargs=dict(lock_fd=9,stopped_lookup=lambda:lease,
                begin=BeginInputs(begin_request,begin_admission,cohort),rebuilt=rebuilt,detached_outer=detached,
                pinned_custodian=custodian,authorize_final=lambda *_:digest("trusted independent scope"))
    return cfg,kwargs,cohort,signer,begin,begin_out


def test_moves_intact_sealed_inodes_only_after_authorization(state):
    cfg,kwargs,cohort,signer,begin,begin_out=state
    pin,new_cohort,new_signer=f.stage_final(cfg,**kwargs)
    final=begin.parent/"finalize"
    assert set(os.listdir(final))=={"request.json","custody-approval.json","custodian.pub","stage.json",
                                   "detached-outer.json","cohort.sqlite","reserved-evaluator.ed25519"}
    assert new_cohort[:4]==cohort[:4] and new_signer[:4]==signer[:4]
    assert not (begin.parent/"rebuild"/"cohort.sqlite").exists() and not (begin_out/"reserved-evaluator.ed25519").exists()
    assert final.stat().st_mode & 0o777==0o711
    assert f._data_json((final/"request.json").read_bytes())["stage"]==_FINAL
    assert pin==digest("trusted independent scope")


def test_unsigned_outer_and_existing_final_refuse_before_moving(state):
    cfg,kwargs,cohort,signer,begin,begin_out=state
    with pytest.raises(PermissionError,match="custody_signature"):
        f.stage_final(cfg,**{**kwargs,"detached_outer":{**kwargs["detached_outer"],"signature":"0"*128}})
    final=begin.parent/"finalize"; assert not final.exists()
    final.mkdir()
    with pytest.raises(FileExistsError):
        f.stage_final(cfg,**kwargs)
    assert f._stamp((begin.parent/"rebuild"/"cohort.sqlite").stat())==cohort
    assert f._stamp((begin_out/"reserved-evaluator.ed25519").stat())==signer


def test_final_reverts_traversal_if_publish_fsync_fails(state, monkeypatch):
    cfg,kwargs,cohort,signer,begin,begin_out=state
    real_fsync=f.os.fsync
    final=begin.parent/"finalize"
    raised=False

    def fail_once(fd):
        nonlocal raised
        if not raised and final.exists() and (final.stat().st_mode & 0o777)==0o711:
            raised=True
            raise OSError("simulated sync failure")
        return real_fsync(fd)

    monkeypatch.setattr(f.os,"fsync",fail_once)
    with pytest.raises(OSError, match="simulated sync failure"):
        f.stage_final(cfg,**kwargs)
    assert raised and final.stat().st_mode & 0o777==0o700
    with pytest.raises(FileExistsError):
        f.stage_final(cfg,**kwargs)


def test_wrong_rebuild_artifact_refuses_before_key_move(state):
    cfg,kwargs,cohort,signer,begin,begin_out=state
    result=cfg["private"]/"v3-reg-rebuild-out"/"rebuilt.json"
    result.chmod(0o600); result.write_bytes(b"{}"); result.chmod(0o400)
    with pytest.raises(PermissionError,match="rebuild_changed"):
        f.stage_final(cfg,**kwargs)
    assert not (begin.parent/"finalize").exists()
    assert f._stamp((begin_out/"reserved-evaluator.ed25519").stat())==signer
