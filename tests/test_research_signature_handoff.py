from hashlib import sha256

import pytest

from deployment_material import _data_json
from eva.kernel import canonical,digest
from research_exposure_issuer import _PRESEAL
from research_founder_capture import _SIGNED
from research_protected_placement import FORMAT
from research_signature_handoff import founder_envelope,founder_signable,placement_signable

PUBLIC=b"\xf0"*32
BIRTH={"public_sha256":sha256(PUBLIC).hexdigest(),"owner":"dummy-coordinates-only"}

def _preseal():
    row={"format":_PRESEAL,"cohort_sha256":"1"*64,"sources_sha256":"2"*64,
         "blind_pool_sha256":"3"*64,"frozen_at":100,"expires_at":200}
    raw=canonical(row).encode()
    return row,raw,{"independently_pinned_sha256":sha256(raw).hexdigest(),
                   "public":PUBLIC,"birth":BIRTH,"now":150}


def test_founder_exact_canonical_native_signable_bytes():
    row,raw,kwargs=_preseal()
    assert _data_json(founder_signable(raw,**kwargs))=={
        "format":_SIGNED,"birth_sha256":digest(BIRTH),"preseal":row}


def test_founder_refuses_changed_pin_changed_birth_expiry_and_fake_signature():
    _,raw,kwargs=_preseal()
    for change in ({"independently_pinned_sha256":"0"*64},{"public":b"z"*32},{"now":200}):
        with pytest.raises(PermissionError):
            founder_signable(raw,**{**kwargs,**change})
    with pytest.raises(PermissionError,match="preseal_unproved"):
        founder_envelope(raw,"00"*64,**kwargs)


def test_review_never_replaces_existing_exposure_verifier_with_callback():
    raw=canonical({"format":FORMAT,"request_json":"{}","stock_json":"{}",
          "index_json":"{}","approval_json":"{}","expected_pack_sha256":"a"*64,
          "expected_inventory_sha256":digest(())}).encode()
    passed=[]
    with pytest.raises(PermissionError,match="exposure_join_unproved"):
        placement_signable(raw,b"{}",independently_pinned_placement_sha256=sha256(raw).hexdigest(),
            public=PUBLIC,birth=BIRTH,report={},stopped_lease={},stock={},blind_inventory=(),now=150,
            check_capture=lambda *args:passed.append(args) or True)
    assert passed==[]

