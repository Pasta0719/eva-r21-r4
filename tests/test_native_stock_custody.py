import json
from types import SimpleNamespace

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from eva.kernel import canonical, digest
import research_stock_precommit as target


@pytest.mark.parametrize("case", [
    "ok","wrong_signer","wrong_source","wrong_scope","wrong_owner",
    "expired","wrong_stock_expiry","live_change","stop_changed","noncanonical"
])
def test_actual_signature_proves_protected_stock_metadata(monkeypatch,tmp_path,case):
    monkeypatch.setattr(target, "time", lambda:100)
    monkeypatch.setattr(target,"os",SimpleNamespace(getuid=lambda:0,geteuid=lambda:0))
    monkeypatch.setattr("wsl_preview._trusted_path",lambda *a,**k:None)
    cfg={"state":tmp_path/"state","trust":tmp_path/"trust"}
    request={"applicability_sha256":digest("scope")}
    stop={"owner":"profile one","plan":digest("plan")}
    key=Ed25519PrivateKey.generate()
    other=Ed25519PrivateKey.generate()
    stock={"expires_at":102 if case=="wrong_stock_expiry" else 200}
    statement={"format":"eva-preview-v3-independent-stock-precommit/1",
       "stock_sha256":digest(stock),"sources_sha256":digest("source"),
       "applicability_sha256":request["applicability_sha256"],
       "plan_sha256":stop["plan"],"owner":stop["owner"],"expires_at":200}
    if case=="wrong_scope":
        statement["applicability_sha256"]=digest("different scope")
    elif case=="wrong_owner":
        statement["owner"]="profile two"
    elif case=="expired":
        statement["expires_at"]=100
    signed={"statement":dict(statement),"signature":
        (other if case=="wrong_signer" else key).sign(canonical(statement).encode()).hex()}
    if case=="wrong_source":
        signed["statement"]["sources_sha256"]=digest("changed after signature")
    row=(json.dumps(signed) if case=="noncanonical" else canonical(signed)).encode()
    calls=[]
    observed_stop={"root":1}
    def from_disk(path,**kwargs):
        if path.name=="custodian.pub":
            return key.public_key().public_bytes_raw()
        assert path.name=="research-stock-approval.json"
        if case=="live_change" and "inventory" in calls:
            return b"replacement"
        return row
    monkeypatch.setattr(target,"_file_bytes",from_disk)
    def check_stock(cfg,**kwargs):
        calls.append("inventory")
        if case=="stop_changed":
            observed_stop.clear()
            observed_stop["root"]=2
        assert kwargs["approved_sha256"]==digest(stock) and kwargs["source_manifest"]==digest("source")
        return stock,"binding","protected inventory"
    monkeypatch.setattr(target,"approved_material",check_stock)
    view=lambda:dict(observed_stop)
    if case=="ok":
        assert target.approved_material_from_custody(cfg,request=request,stop=stop,stopped_lookup=view)==(
            stock,"binding","protected inventory")
    else:
        with pytest.raises(PermissionError):
            target.approved_material_from_custody(cfg,request=request,stop=stop,stopped_lookup=view)
        assert bool(calls)==(case in {"wrong_stock_expiry","live_change","stop_changed"})
