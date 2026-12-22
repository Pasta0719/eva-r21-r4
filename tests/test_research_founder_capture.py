from hashlib import sha256
import os
import time
from types import SimpleNamespace

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import pytest

from eva.kernel import canonical, digest
import research_founder_capture as capture
import wsl_preview as host


@pytest.fixture
def setup(tmp_path,monkeypatch):
    key=Ed25519PrivateKey.generate()
    pub=key.public_key().public_bytes_raw()
    state=tmp_path/"state"; state.mkdir()
    trust=tmp_path/"trust"; trust.mkdir()
    (trust/"custodian.pub").write_bytes(pub)
    cfg={"state":state,"trust":trust,"warm_seconds":120}
    born={"owner":"fixture", "public_sha256":sha256(pub).hexdigest()}
    moved={**born,"transfer_sha256":digest("fixture transfer")}
    p={"format":capture._PRESEAL, "cohort_sha256":digest("cohort"), "sources_sha256":digest("src"),
       "blind_pool_sha256":digest("pool"), "frozen_at":int(time.time())-1, "expires_at":int(time.time())+60}
    statement={"format":capture._SIGNED,"birth_sha256":digest(born),"preseal":p}
    body=lambda row: canonical(row).encode()
    pre=state/capture.PRESEAL
    pre.write_bytes(body({"statement":statement,"signature":key.sign(body(statement)).hex()}))
    base={"birth_sha256":digest(born),"database_sha256":digest("empty birth fixture")}
    (state/capture.BASELINE).write_bytes(body(base))
    calls=[]
    monkeypatch.setattr(capture,"_read",lambda path,**kw:path.read_bytes())
    monkeypatch.setattr(capture,"_require_existing_lock",lambda cfg,fd:None)
    monkeypatch.setattr(capture,"birth_snapshot",lambda *a:base)
    monkeypatch.setattr(host,"_check_warm_pin",lambda cfg,**kw:{})
    monkeypatch.setattr(host,"_role_uids",lambda cfg:(1,2,3))
    monkeypatch.setattr(host,"_idle",lambda *a:True)
    monkeypatch.setattr("research_birth_report.read_birth",lambda *a,**kw:born)
    monkeypatch.setattr("research_birth_report.read_transferred_birth",lambda *a,**kw:moved)
    def worker(c,w,*,relay_trace):
        assert pre.exists() and (state/capture.START).exists()
        relay_trace.opened("POST","/v1/chat/completions",b"public fixture bytes")
        relay_trace.ended("completed")
        relay_trace.terminal("founder_evidence_ready")
        calls.append("relay")
        return {"relay":relay_trace.receipt(),"visible_sources_sha256":digest("public sources")}
    monkeypatch.setattr(host,"_run_founder",worker)
    return SimpleNamespace(**locals())


def test_start_precedes_launch_and_review_joins_exact_stop(setup,monkeypatch):
    s=setup
    lease={"stop":1}
    monkeypatch.setattr(host,"_research_stopped_lease",lambda *a:lambda:lease)
    capture.run(s.cfg,object(),lock_fd=3,review_visible=lambda *a:True)
    assert s.calls==["relay"]
    row=capture._data_json((s.state/capture.CLOSED).read_bytes())
    statement={"preseal_sha256":sha256(s.body(s.p)).hexdigest(),
               "lease_sha256":digest(lease),
               "visible_sources_sha256":row["visible_sources_sha256"],
               "model_input_history_sha256":row["relay"]["relay_sha256"]}
    capture.match_review(s.cfg,statement,s.moved,s.pub)
    for key in ("model_input_history_sha256","lease_sha256","visible_sources_sha256"):
        with pytest.raises(PermissionError,match="capture_review_mismatch"):
            capture.match_review(s.cfg,{**statement,key:digest("other")},s.moved,s.pub)
    (s.state/capture.WIRE_REVIEW).unlink()
    with pytest.raises(PermissionError,match="capture_review_mismatch"):
        capture.match_review(s.cfg,statement,s.moved,s.pub)
    with pytest.raises(PermissionError):
        capture.run(s.cfg,object(),lock_fd=3,review_visible=lambda *a:True)


@pytest.mark.parametrize("fault", ["unsigned", "changed_birth", "interrupted", "expired"])
def test_no_model_without_verified_untouched_preseal(setup,monkeypatch,fault):
    s=setup
    if fault=="unsigned":
        s.pre.write_bytes(s.body({"statement":s.statement,"signature":bytes(64).hex()}))
    elif fault=="interrupted":
        (s.state/capture.START).write_bytes(b"partial")
    elif fault=="expired":
        monkeypatch.setattr(capture,"time",lambda:s.p["expires_at"])
    else:
        monkeypatch.setattr(capture,"birth_snapshot",lambda *a:{})
    with pytest.raises(PermissionError):
        capture.run(s.cfg,object(),lock_fd=3,review_visible=lambda *a:True)
    assert not s.calls
    assert not (s.state/capture.CLOSED).exists()


def test_untraced_start_disqualifies_capture_even_when_birth_database_is_unchanged(setup):
    s=setup
    s.pre.unlink()
    capture.note_untraced_start(s.cfg,lock_fd=3)
    saved=(s.state/capture.UNTRACED).read_bytes()
    assert not capture.armed(s.cfg)
    capture.note_untraced_start(s.cfg,lock_fd=3)
    assert (s.state/capture.UNTRACED).read_bytes()==saved
    s.pre.write_bytes(s.body({"statement":s.statement,"signature":s.key.sign(s.body(s.statement)).hex()}))
    with pytest.raises(PermissionError,match="already_started"):
        capture.run(s.cfg,object(),lock_fd=3,review_visible=lambda *a:True)
    assert not s.calls


@pytest.mark.parametrize("reject",[False,True])
def test_protected_review_at_stop_only_and_never_keeps_request_body(setup,monkeypatch,reject):
    s=setup
    monkeypatch.setattr(host,"_research_stopped_lease",lambda *a:lambda:{"stop":1})
    seen=[]
    def compare(*frame):
        assert s.calls==["relay"] and not (s.state/capture.CLOSED).exists()
        seen.append(frame)
        return not reject
    if reject:
        with pytest.raises(PermissionError,match="wire_review_unproved"):
            capture.run(s.cfg,object(),lock_fd=3,review_visible=compare)
        assert not (s.state/capture.CLOSED).exists()
        assert not (s.state/capture.WIRE_REVIEW).exists()
    else:
        capture.run(s.cfg,object(),lock_fd=3,review_visible=compare)
        assert (s.state/capture.CLOSED).exists()
        assert b"public fixture bytes" not in (s.state/capture.WIRE_REVIEW).read_bytes()
    assert seen==[("POST","/v1/chat/completions",b"public fixture bytes")]


def test_absent_protected_reviewer_cannot_consume_founder_birth(setup):
    s=setup
    with pytest.raises(PermissionError,match="reviewer_unavailable"):
        capture.run(s.cfg,object(),lock_fd=3)
    assert not s.calls
    assert not (s.state/capture.START).exists()
    assert not (s.state/capture.CLOSED).exists()


def test_last_guard_blocks_founder_after_material_change(setup):
    s=setup
    def check(seal):
        assert seal==s.p
        return ("material_identity", (s.state/capture.START).exists())
    with pytest.raises(PermissionError,match="preseal_material_changed"):
        capture.run(s.cfg,object(),lock_fd=3,review_visible=lambda *a:True,check_material=check)
    assert not s.calls
    assert not (s.state/capture.CLOSED).exists()
