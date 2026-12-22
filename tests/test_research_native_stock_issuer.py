from copy import deepcopy
from time import time

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from eva.dsl import node
from eva.kernel import canonical,digest,uid
from prospective_scope_index import DOMAIN
from research_native_stock_issuer import issue


def material():
    owner,plan=uid(),digest("nominated plan coordinate")
    stop={"owner":owner,"plan":plan}
    index={"format":DOMAIN,"owner":owner,"plan":plan,"components":[],
           "entries":[{k:digest(("scope",k)) for k in ("task_scope","training","blind","reservation")}]}
    groups=[{"sources":[[digest(("id",i,j)),digest(("body",i,j))] for j in range(3)],
             "reference":{"input_type":"nums","output_type":"num","ast":node(op,"num",node("input","nums"))}}
            for i,op in enumerate(("sum","median"))]
    pack={"format":"eva-preview-cohort-created/1","cohort_sha256":digest("private cohort"),"groups":groups}
    expected={"format":"eva-preview-independent-research-input/1","pack_sha256":digest(pack),
              "cohort_sha256":pack["cohort_sha256"],"sources_sha256":digest("independent origin-witness pin"),
              "applicability_sha256":digest(index),"owner":owner,"plan_sha256":plan,"expires_at":int(time())+120,
              "methods":[]}
    return expected,pack,index,stop


def run(expected,pack,index,stop,*, key, lookup=lambda:{"profile_dev":42}, expected_sha=None,
        signer=None):
    return issue(independently_approved_input=canonical(expected).encode(),
                 expected_input_sha256=expected_sha or digest(expected),
                 packed_manifest=canonical(pack).encode(),index_bytes=canonical(index).encode(),stop=stop,
                 stopped_lookup=lookup,custody_public=key.public_key().public_bytes_raw(),
                 sign_custody=signer or key.sign)


def test_real_signature_and_exact_native_wire():
    import json
    from research_custody_approval import _stock_lease
    key=Ed25519PrivateKey.generate()
    expected,pack,index,stop=material()
    result=run(expected,pack,index,stop,key=key)
    stock,outer,groups=map(json.loads,(result.stock,result.approval,result.group_description))
    assert groups=={"groups":pack["groups"],"methods":[]}
    statement=outer["statement"]
    key.public_key().verify(bytes.fromhex(outer["signature"]),canonical(statement).encode())
    request={k:expected[k] for k in ("cohort_sha256","applicability_sha256")}
    assert _stock_lease(request,statement,stop,stock,statement["stock_sha256"])["stop_sha256"]==digest(stop)
    assert statement["format"]=="eva-preview-v3-independent-stock-precommit/1"


def test_reject_tampered_unbound_and_overlapping_before_signing():
    key=Ed25519PrivateKey.generate()
    expected,pack,index,stop=material()
    other=deepcopy(pack)
    other["groups"].reverse()
    sign=lambda _:pytest.fail("signing before independent pins verified")
    with pytest.raises(PermissionError,match="material_changed"):
        run(expected,other,index,stop,key=key,signer=sign)
    with pytest.raises(PermissionError,match="unpinned"):
        run(expected,pack,index,stop,key=key,expected_sha=digest("external mismatch"),signer=sign)
    with pytest.raises(PermissionError,match="not_committed"):
        changed_index=deepcopy(index)
        changed_index["entries"][0]["blind"]=digest("changed blind")
        run(expected,pack,changed_index,stop,key=key,signer=sign)
    other["groups"][0]["sources"][0]=other["groups"][1]["sources"][0]
    with pytest.raises(PermissionError,match="overlapping_sources"):
        run({**expected,"pack_sha256":digest(other)},other,index,stop,key=key,signer=sign)
    with pytest.raises(PermissionError,match="material_changed"):
        run({**expected,"expires_at":int(time())-1},pack,index,stop,key=key,signer=sign)


def test_lost_stop_after_signing_never_returns_approval():
    key=Ed25519PrivateKey.generate()
    expected,pack,index,stop=material()
    lease={"profile_ino":1}
    def sign(body):
        lease["profile_ino"]=2
        return key.sign(body)
    with pytest.raises(PermissionError,match="lease_changed"):
        run(expected,pack,index,stop,key=key,lookup=lambda:lease,signer=sign)

def test_evaluator_key_cannot_replace_custodian():
    key,other=Ed25519PrivateKey.generate(),Ed25519PrivateKey.generate()
    expected,pack,index,stop=material()
    with pytest.raises(PermissionError,match="wrong_custody_signer"):
        run(expected,pack,index,stop,key=key,signer=other.sign)
