import asyncio
from hashlib import sha256
import os
from uuid import uuid4

import pytest

import cohort_pack
from eva.kernel import canonical
from research_formal_a_author import _POLICY, assemble
from research_formal_b_author import assemble_public_b, review_public_b
from research_formal_preseal_review import _verify_projection
from research_founder_projection import _BINDINGS, _FORMAT


def test_a_protected_readback_recomputes_native_witness(tmp_path,monkeypatch):
    from deployment_material import _data_json
    for name in ("INPUT","OUTPUT","DRAFTS"):
        path=tmp_path/name
        path.mkdir(mode=0o700)
        monkeypatch.setattr(cohort_pack,"_"+name,path)
    source=tmp_path/"INPUT"
    for name,blob in assemble(policy=_POLICY,approved_policy_sha256=sha256(_POLICY).hexdigest(),
                              excluded_inputs=(),still_independent=lambda:True).items():
        (source/name).write_bytes(blob)
        (source/name).chmod(0o600)
    asyncio.run(cohort_pack._pack_cohort("pack-formal-founder-a"))
    cohort_pack._review_formal_pack()
    witness=tmp_path/"DRAFTS"/"formal-founder-a.witness.json"
    row=_data_json(witness.read_bytes())
    row["sources_sha256"]="b"*64
    witness.write_bytes(canonical(row).encode())
    with pytest.raises(PermissionError,match="a_witness_mismatch"):
        cohort_pack._review_formal_pack()


def test_b_reviewer_uses_existing_rows_and_rejects_modified_scope():
    from deployment_material import _data_json
    owner=str(uuid4())
    original=assemble_public_b(owner,reviewed_a=(),still_independent=lambda:True)
    assert review_public_b(owner,reviewed_a=(),read_existing=lambda:original,
                           still_independent=lambda:True)==original
    changed=dict(original)
    first=next(n for n in changed if not n.endswith(".sources.json"))
    row=_data_json(changed[first])
    row["task_scope"]="a"*64
    changed[first]=canonical(row).encode()
    with pytest.raises(PermissionError,match="review_policy_mismatch"):
        review_public_b(owner,reviewed_a=(),read_existing=lambda:changed,
                        still_independent=lambda:True)


def test_projection_rejects_rehashed_omitted_row():
    a=((1,2),(3,4))
    b={"x.json":b'{"inputs":[[6,7]]}'}
    seal={key:"a"*64 for key in _BINDINGS}
    base={"format":_FORMAT,**seal,"a":a,"b":[[6,7]]}
    exact=canonical(base).encode()
    seal["input_projection_sha256"]=sha256(exact).hexdigest()
    assert _verify_projection(exact,seal,a,b)==1
    changed=canonical({**base,"a":a[:1]}).encode()
    seal["input_projection_sha256"]=sha256(changed).hexdigest()
    with pytest.raises(PermissionError,match="input_projection_mismatch"):
        _verify_projection(changed,seal,a,b)


def test_preflight_role_uses_real_trial_paths_and_readonly_review(tmp_path,monkeypatch):
    from pathlib import Path
    from wsl_warm_launch import _WarmStage
    operator=tmp_path/"private"
    operator.mkdir()
    for name in ("trial","trial-inputs","drafts"):
        (operator/name).mkdir(mode=0o700)
    warm=_WarmStage(tmp_path,Path("/usr"),Path("/usr/bin/python3"),
                    tmp_path,os.getuid(),os.getgid(),operator,tmp_path,tmp_path,60)
    monkeypatch.setattr(_WarmStage,"verify_directory_permissions",lambda self:None)
    monkeypatch.setattr("eva.perception.file_access._linux_mounts",lambda p:())
    object.__setattr__(warm,"_passed",True)
    pack=warm.role(mode="pack-formal-founder-a").command
    assert "/pack-input" in pack and str(operator/"trial-inputs") in pack
    (operator/"trial"/"cohort.sqlite").touch()
    object.__setattr__(warm,"_passed",True)
    review=warm.role(mode="review-formal-founder-a").command
    i=review.index("/pack-output")
    assert review[i-2:i+1]==("--ro-bind",str(operator/"trial"),"/pack-output")


def test_review_retry_between_record_and_pin_keeps_original_inode(tmp_path, monkeypatch):
    import research_formal_preseal_review as mod
    from pathlib import Path
    monkeypatch.setattr(mod,"_read",lambda p,*a,**kw:p.read_bytes())
    original=mod._commit_review_record
    def cut(fd, root, name, body, live):
        if name==mod.PRESEAL_REVIEW_PIN:
            raise InterruptedError
        original(fd,root,name,body,live)
    raw=b'checked proof'
    pin=sha256(raw).hexdigest().encode()
    with monkeypatch.context() as patch:
        patch.setattr(mod,"_commit_review_record",cut)
        with pytest.raises(InterruptedError):
            mod._publish_review_pair(tmp_path,raw,pin,lambda:True)
    review=tmp_path/mod.PRESEAL_REVIEW
    identity=review.stat().st_ino
    assert not (tmp_path/mod.PRESEAL_REVIEW_PIN).exists()
    mod._publish_review_pair(tmp_path,raw,pin,lambda:True)
    assert review.stat().st_ino==identity
    assert (tmp_path/mod.PRESEAL_REVIEW_PIN).read_bytes()==pin
    with pytest.raises(PermissionError,match="record_conflict"):
        mod._publish_review_pair(tmp_path,b'other',sha256(b'other').hexdigest().encode(),lambda:True)
    assert review.stat().st_ino==identity


def test_review_pin_only_is_not_repaired(tmp_path,monkeypatch):
    import research_formal_preseal_review as mod
    monkeypatch.setattr(mod,"_read",lambda p,*a,**kw:p.read_bytes())
    raw=b'checked proof'
    pin=sha256(raw).hexdigest().encode()
    (tmp_path/mod.PRESEAL_REVIEW_PIN).write_bytes(pin)
    with pytest.raises(PermissionError,match="pin_without_review"):
        mod._publish_review_pair(tmp_path,raw,pin,lambda:True)
    assert not (tmp_path/mod.PRESEAL_REVIEW).exists()
