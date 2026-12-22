from hashlib import sha256
import os
from time import time
from types import ModuleType

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from eva.kernel import canonical,digest,uid
from eva.learning.independent_source_custody import Authority
from prospective_scope_index import DOMAIN, resolve
import research_stock_publication as p


@pytest.fixture
def case(tmp_path,monkeypatch):
    cfg={k:tmp_path/k for k in ("state","trust")}
    for path in cfg.values(): path.mkdir()
    (cfg["state"]/"research-blind").mkdir()
    key=Ed25519PrivateKey.generate()
    auth=Authority(key.public_key().public_bytes_raw(),uid())
    (cfg["trust"]/"custodian.pub").write_bytes(auth.key)
    stop={"owner":uid(),"plan":digest("nominated"),"trust_revision":auth.revision}
    entry={k:digest(k) for k in ("task_scope","training","blind","reservation")}
    index={"format":DOMAIN,"owner":stop["owner"],"plan":stop["plan"],"components":[],"entries":[entry]}
    stock={"format":"eva-preview-independent-research-stock/1","sources_sha256":digest("independent"),
           "applicability_sha256":digest(index),"cohort_sha256":digest("sealed"),"expires_at":int(time())+60}
    statement={"format":"eva-preview-v3-independent-stock-precommit/1","stock_sha256":digest(stock),
               "sources_sha256":stock["sources_sha256"],"applicability_sha256":stock["applicability_sha256"],
               "owner":stop["owner"],"plan_sha256":stop["plan"],"expires_at":stock["expires_at"]}
    approval={"statement":statement,"signature":key.sign(canonical(statement).encode()).hex()}
    request={"format":"eva-preview-research-enrollment-draft/3","owner":stop["owner"],"plan_hash":stop["plan"],
             **{k:stock[k] for k in ("applicability_sha256","cohort_sha256")}}
    fake=ModuleType("fixture root")
    fake.__dict__.update(os.__dict__)
    fake.getuid=fake.geteuid=lambda:0
    monkeypatch.setattr(p,"os",fake)
    monkeypatch.setattr("first_alternate_sequence._require_existing_lock",lambda *_:None)
    monkeypatch.setattr("wsl_preview._idle",lambda *_:True)
    monkeypatch.setattr("wsl_preview._role_uids",lambda *_:())
    monkeypatch.setattr("wsl_preview._trusted_path",lambda *a,**kw:None)
    monkeypatch.setattr("eva.perception.file_access._linux_mounts",lambda _:None)
    actual_read=p._file_bytes
    def read(path,**kwargs):
        assert path.name=="custodian.pub"
        return actual_read(path,**{**kwargs,"uid":os.getuid()})
    monkeypatch.setattr(p,"_file_bytes",read)
    def inventory(vault,raw,scope):
        assert vault==cfg["state"]/"research-blind"
        index=p._data_json(raw)
        assert resolve(index,expected_sha256=scope.applicability_sha256,owner=scope.owner,
                       plan=scope.plan_sha256,task_scope=entry["task_scope"],training=entry["training"],
                       ordered_components=()) is not None
        return "fixture protected inventory pin"
    monkeypatch.setattr(p,"checked_inventory",inventory)
    raw=canonical(approval).encode()
    return cfg,dict(lock_fd=9,stopped_lookup=lambda:{"inode":22},request=request,stop=stop,
        stock_raw=canonical(stock).encode(),index_raw=canonical(index).encode(),approval_raw=raw,
        independently_pinned_approval_sha256=sha256(raw).hexdigest(),pinned_custodian=auth)


def test_exact_presigned_stock_and_commit_marker_no_overwrite(case):
    cfg,opts=case
    out=p.publish(cfg,**opts)
    marker=cfg["state"]/"research-stock-approval.json"
    assert out["stop_sha256"]==digest(opts["stop"])
    assert marker.read_bytes()==opts["approval_raw"] and marker.stat().st_mode&0o777==0o600
    previous=marker.stat()
    with pytest.raises(PermissionError,match="existing_or_partial"):
        p.publish(cfg,**opts)
    assert marker.stat().st_ino==previous.st_ino and marker.read_bytes()==opts["approval_raw"]


def test_lost_lease_revokes_only_commit_marker(case,monkeypatch):
    cfg,opts=case
    marker=cfg["state"]/"research-stock-approval.json"
    opts["stopped_lookup"]=lambda:None if marker.exists() else {"inode":22}
    with pytest.raises(PermissionError,match="binding_changed"):
        p.publish(cfg,**opts)
    assert not marker.exists()
    assert (cfg["state"]/"research-stock.json").exists()
    assert (cfg["trust"]/"scope-index.json").exists()


def test_wrong_custody_signature_denied_before_publication(case):
    cfg,opts=case
    bad=p._data_json(opts["approval_raw"])
    bad["signature"]="0"*128
    raw=canonical(bad).encode()
    with pytest.raises(PermissionError,match="wrong_signature"):
        p.publish(cfg,**{**opts,"approval_raw":raw,"independently_pinned_approval_sha256":sha256(raw).hexdigest()})
    assert not (cfg["state"]/"research-stock.json").exists()
