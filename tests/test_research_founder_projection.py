from hashlib import sha256

import pytest

from eva.kernel import canonical
from research_founder_capture import INPUT_PROJECTION
import research_founder_projection as p


def test_projection_requires_the_exact_pinned_partitions_and_checks_real_overlap(tmp_path,monkeypatch):
    raw_object={"format":p._FORMAT,"cohort_sha256":"1"*64,"sources_sha256":"2"*64,
                "blind_pool_sha256":"3"*64,"a":[[409,23,-15]],"b":[[911,-7,67]]}
    raw=canonical(raw_object).encode()
    seal={k:raw_object[k] for k in p._BINDINGS}
    seal[p.PROJECTION_PIN]=sha256(raw).hexdigest()
    cfg={"state":tmp_path,"founder_input":tmp_path,"founder_uid":123}
    path=tmp_path/INPUT_PROJECTION
    path.write_bytes(raw)
    monkeypatch.setattr(p,"_read",lambda f,**k:f.read_bytes())
    monkeypatch.setattr(p,"checked_sources",lambda *a,**k:{"stable":True})
    monkeypatch.setattr(p,"public_founder_material",lambda who:{"public.json":b"ordinary public material"})
    with pytest.raises(PermissionError,match="projection_unapproved"):
        p.load_reviewer(cfg,{k:seal[k] for k in p._BINDINGS},{"owner":"disposable"})
    check=p.load_reviewer(cfg,seal,{"owner":"disposable"})
    call=("POST","/v1/chat/completions")
    assert check(*call,b'{"input":[4,8,9]}') is True
    assert check(*call,b'{"input":[-15,409,23]}') is False
    assert check(*call,b'{"input":[67,911,-7]}') is False
    path.write_bytes(canonical({**raw_object,"b":[[123,456,789]]}).encode())
    assert check(*call,b'{"input":[4,8,9]}') is False
    with pytest.raises(PermissionError,match="projection_unapproved"):
        p.load_reviewer(cfg,seal,{"owner":"disposable"})
