"""Same-tree preparation, independent readback and pre-start signature.

The cloud does not supply Test01 identities/mounts: replace those host seams
only. The actual role is launched and isolated separately on native WSL2.
"""
import asyncio
import os
from hashlib import sha256
from types import SimpleNamespace
from uuid import uuid4

import pytest

import cohort_pack
import deployment_material
import prospective_comparison_host as comparison
import research_birth_report as births
import research_formal_prepare as prepare
import research_formal_prepare_recovery as recovery
import research_formal_signature_publish as publisher
import research_founder_capture as capture
import supervise_phase
import wsl_preview as cli
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from eva.kernel import canonical
from eva.learning import preview_operator_host as host
from public_founder_material import public_founder_material
from research_formal_a_author import _POLICY
import research_formal_preseal_review as material_review
from research_formal_preseal_review import approve


@pytest.mark.parametrize("cut",[None,"a-source","cohort.sqlite","trial.pack.json","formal-founder-a.witness.json",
                                  recovery.VAULT,prepare.INPUT_PROJECTION,prepare.PROPOSAL])
def test_same_tree_prepares_reviews_and_seals_without_start(tmp_path, monkeypatch, cut):
    def inode(s):
        return s.st_dev,s.st_ino

    def put(path, body):
        path.write_bytes(body)
        path.chmod(0o600)

    uid,gid=os.getuid(),os.getgid()
    cfg={name:tmp_path/name for name in ("state","private","trust","founder_input")}
    cfg.update(evaluator_uid=uid,evaluator_gid=gid,founder_uid=uid)
    for name in ("state/machine-custody","private/trial","private/trial-inputs",
                 "private/drafts","trust","founder_input"):
        (tmp_path/name).mkdir(mode=0o700,parents=True,exist_ok=True)
    for name,path in (("_INPUT",cfg["private"]/"trial-inputs"),
                      ("_OUTPUT",cfg["private"]/"trial"),("_DRAFTS",cfg["private"]/"drafts")):
        monkeypatch.setattr(cohort_pack,name,path)
    key=Ed25519PrivateKey.generate()
    public=key.public_key().public_bytes_raw()
    birth={"owner":str(uuid4()),"public_sha256":sha256(public).hexdigest()}
    for file,raw in public_founder_material(birth["owner"]).items():
        put(cfg["founder_input"]/file,raw)
    pin={"fixture":"fresh"}
    stamp=lambda c,b,p:{"owner":b["owner"],"profile":p}
    monkeypatch.setattr(prepare,"birth_snapshot",stamp)
    monkeypatch.setattr(publisher,"birth_snapshot",stamp)
    put(cfg["state"]/capture.BASELINE,canonical(stamp(cfg,birth,pin)).encode())
    for module in (births,publisher):
        monkeypatch.setattr(module,"read_birth",lambda *a,**k:birth)
    monkeypatch.setattr(cli,"_check_warm_pin",lambda *a,**k:pin)
    monkeypatch.setattr(cli,"_trusted_path",lambda *a,**k:None)
    monkeypatch.setattr(cli,"_idle",lambda *a:True)
    monkeypatch.setattr(cli,"_role_uids",lambda c:(uid,))
    monkeypatch.setattr(publisher,"_root",lambda c,fd:None)
    monkeypatch.setattr(host,"_private_path",lambda p,**k:inode(p.lstat()))
    monkeypatch.setattr(comparison,"_root_id",inode)
    monkeypatch.setattr(comparison,"_file_stamp",lambda p,l:comparison._stamp(p.lstat()))
    def local_bytes(path, *, uid, **kw):
        return deployment_material._file_bytes(path,uid=os.getuid(),**kw)
    for module in (publisher,capture,recovery):
        monkeypatch.setattr(module,"_file_bytes",local_bytes)
    import research_formal_material
    monkeypatch.setattr(research_formal_material,"_file_bytes",local_bytes)
    put(cfg["trust"]/"custodian.pub",public)
    (cfg["trust"]/"custodian.pub").chmod(0o644)
    put(cfg["state"]/"machine-custody"/"custodian.ed25519",key.private_bytes_raw())
    stages=[]
    def dispatch(*,argv,isolated,**kwargs):
        assert isolated is True
        mode,=argv
        stages.append(mode)
        if mode=="pack-formal-founder-a":
            asyncio.run(cohort_pack._pack_cohort(mode))
        else:
            assert mode=="review-formal-founder-a"
            cohort_pack._review_formal_pack()
    monkeypatch.setattr(supervise_phase,"_supervise_phase",dispatch)
    warm=SimpleNamespace(role=lambda *,mode:SimpleNamespace(command=(mode,),executable=None,
                           home=tmp_path,uid=uid,gid=gid,deadline=60))
    kwargs={"lock_fd":42}
    prepare.install_approved_policy(cfg,sha256(_POLICY).hexdigest().encode()+b"\n",**kwargs)
    counts={"training":16,"holdout":16,"replay":8}
    if cut=="a-source":
        import research_formal_a_recovery as a_recovery
        original=a_recovery.publish
        with monkeypatch.context() as patch:
            def interrupt(fd,name,*args):
                original(fd,name,*args)
                raise InterruptedError("fixture crash after a source publication")
            patch.setattr(a_recovery,"publish",interrupt)
            with pytest.raises(InterruptedError):
                prepare.prepare_ab(cfg,warm,**kwargs)
        root=cfg["private"]/"trial-inputs"
        before={p.name:(p.stat().st_ino,p.read_bytes()) for p in root.iterdir()}
        assert len(before)==1 and "sources.json" not in before
        with monkeypatch.context() as patch:
            patch.setattr(prepare,"assemble",lambda **k:pytest.fail("must not draw A again"))
            assert prepare.prepare_ab(cfg,warm,**kwargs)==(counts,8)
        assert all(((root/n).stat().st_ino,(root/n).read_bytes())==stamp for n,stamp in before.items())
    elif cut in ("cohort.sqlite","trial.pack.json","formal-founder-a.witness.json"):
        import research_formal_a_pack_recovery as a_pack
        from research_formal_a_recovery import publish
        with monkeypatch.context() as patch:
            def interrupt(fd,name,*args):
                if name==cut:
                    raise InterruptedError("fixture crash after pack checkpoint")
                publish(fd,name,*args)
            patch.setattr(a_pack,"publish",interrupt)
            with pytest.raises(InterruptedError):
                prepare.prepare_ab(cfg,warm,**kwargs)
        capsule=cfg["private"]/"drafts"/a_pack.PACK
        first=(capsule.stat().st_ino,sha256(capsule.read_bytes()).hexdigest())
        with monkeypatch.context() as patch:
            patch.setattr(a_pack,"body",lambda *a,**k:pytest.fail("must not repack A"))
            patch.setattr(prepare,"assemble",lambda **k:pytest.fail("must not draw A again"))
            assert prepare.prepare_ab(cfg,warm,**kwargs)==(counts,8)
        assert first==(capsule.stat().st_ino,sha256(capsule.read_bytes()).hexdigest())
    elif cut:
        commit=material_review._commit_review_record
        with monkeypatch.context() as patch:
            def interrupt(fd,root,name,body,live):
                if name==cut:
                    raise InterruptedError("fixture crash after immutable B checkpoint")
                return commit(fd,root,name,body,live)
            patch.setattr(material_review,"_commit_review_record",interrupt)
            if cut==recovery.VAULT:
                def interrupt_move(*args,**options):
                    raise InterruptedError("fixture crash before no-replace rename")
                patch.setattr(recovery,"finish_vault",interrupt_move)
            with pytest.raises(InterruptedError):
                prepare.prepare_ab(cfg,warm,**kwargs)
        checkpoint=(cfg["state"]/recovery.CHECKPOINT).read_bytes()
        preexpiry=deployment_material._data_json(checkpoint)["seal"]["expires_at"]
        vault=cfg["state"]/"v3-registration"/"preseal"/recovery.VAULT
        available=vault if vault.exists() else vault.parent/recovery.PENDING
        stamps={p.name:(inode(p.stat()),sha256(p.read_bytes()).hexdigest()) for p in available.iterdir()}
        with monkeypatch.context() as patch:
            def no_generation(*args,**options):
                pytest.fail("recovery must not regenerate A or B")
            patch.setattr(prepare,"prepare_a",no_generation)
            patch.setattr("research_formal_b_author.assemble_public_b",no_generation)
            assert prepare.prepare_ab(cfg,warm,**kwargs)==(counts,8)
        assert (cfg["state"]/recovery.CHECKPOINT).read_bytes()==checkpoint
        assert deployment_material._data_json((cfg["state"]/prepare.PROPOSAL).read_bytes())["expires_at"]==preexpiry
        assert {p.name:(inode(p.stat()),sha256(p.read_bytes()).hexdigest()) for p in vault.iterdir()}==stamps
    else:
        assert prepare.prepare_ab(cfg,warm,**kwargs)==(counts,8)
    assert not (cfg["state"]/capture.PRESEAL_REVIEW_PIN).exists()
    assert approve(cfg,warm,**kwargs)==(counts,8)
    assert not (cfg["state"]/capture.PRESEAL).exists()
    with pytest.raises(PermissionError,match="existing_preseal_required"):
        publisher.publish_reviewed_founder(cfg,verify_only=True,**kwargs)
    assert not (cfg["state"]/capture.PRESEAL).exists()
    publisher.publish_reviewed_founder(cfg,**kwargs)
    assert (cfg["state"]/capture.PRESEAL).stat().st_size>0
    assert not (cfg["state"]/capture.START).exists()
    assert stages==(["pack-formal-founder-a"] if cut in
                   ("cohort.sqlite","trial.pack.json","formal-founder-a.witness.json") else []
                  )+["pack-formal-founder-a","review-formal-founder-a"]
    sealed=cfg["state"]/capture.PRESEAL
    before=(sealed.stat().st_ino,sealed.read_bytes())
    with monkeypatch.context() as patch:
        def no_resign(*args): raise AssertionError("must not re-sign")
        patch.setattr(publisher,"_sign_checked",no_resign)
        publisher.publish_reviewed_founder(cfg,verify_only=True,**kwargs)
        publisher.publish_reviewed_founder(cfg,**kwargs)
    assert (sealed.stat().st_ino,sealed.read_bytes())==before
