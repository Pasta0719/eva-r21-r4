from hashlib import sha256

import pytest

from eva.kernel import canonical
from research_origin_report import INVENTORY
from research_protected_placement import FORMAT, _approved, _exact_origin, _verify_stock


def _receipt():
    return {"format":FORMAT,"request_json":"{}","stock_json":"{}","index_json":"{}",
            "approval_json":"{}","expected_pack_sha256":"a"*64,"expected_inventory_sha256":"b"*64}


def test_receipt_needs_separate_exact_pin():
    raw=canonical(_receipt()).encode()
    decoded,packets=_approved(raw,sha256(raw).hexdigest())
    assert decoded==_receipt() and packets==(b"{}",)*4  # Only syntax, no approval.
    with pytest.raises(PermissionError,match="independent_pin"):
        _approved(raw,"c"*64)
    with pytest.raises(PermissionError,match="independent_pin"):
        _approved(raw+b" ",sha256(raw).hexdigest())


def _origin():
    item={"submission_key":"key-1","submission_sha256":"c"*64,"plan":"d"*64}
    inventory={"format":INVENTORY,"owner":"owner","parent":"genome","epoch":3,"trust_revision":"rev",
               "recovery_era":None,"request_sha256":"e"*64,"items":[item,{"submission_key":"other"}]}
    request={"owner":"owner","submission_key":"key-1","pinned_submission_sha256":"c"*64,"plan_hash":"d"*64}
    return inventory,request,{"owner":"owner","revision":"rev"},item


def test_exact_target_only_never_first_or_fallback():
    seen,request,birth,item=_origin()
    seen["items"].reverse()
    assert _exact_origin(seen,request,birth)["submission_key"]==item["submission_key"]
    with pytest.raises(PermissionError,match="no_exact_approved_submission"):
        _exact_origin(seen,{**request,"pinned_submission_sha256":"0"*64},birth)
    with pytest.raises(PermissionError,match="no_exact_approved_submission"):
        _exact_origin({**seen,"items":[item,item]},request,birth)
    with pytest.raises(PermissionError,match="wrong_origin"):
        _exact_origin(seen,request,{**birth,"revision":"not current"})


def test_bad_stock_signature_rejected_before_any_write():
    from eva.kernel import digest
    stock={"sources_sha256":"a"*64,"expires_at":2**40}
    request={"applicability_sha256":"b"*64}
    stop={"owner":"owner","plan":"d"*64}
    approval={"statement":{"format":"eva-preview-v3-independent-stock-precommit/1","stock_sha256":digest(stock),
              "sources_sha256":stock["sources_sha256"],"applicability_sha256":request["applicability_sha256"],
              "owner":stop["owner"],"plan_sha256":stop["plan"],"expires_at":stock["expires_at"]},
              "signature":"00"*64}
    with pytest.raises(PermissionError,match="bad_stock_signature"):
        _verify_stock(request,stock,{},approval,b"\xff"*32,stop)
