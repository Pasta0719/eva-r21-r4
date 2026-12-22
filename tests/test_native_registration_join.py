"""Pre-join supervisor contract; boundary doubles, not the release growth gate."""
from hashlib import sha256
import json

import pytest

import first_alternate_sequence as locking
import research_registration_supervisor as supervisor
import research_registered_launch as launch
import wsl_preview as host


@pytest.mark.parametrize("failure,last",[
    (None,"ordinary_trial"),
    ("begin_lost_stop","begin"),
    ("missing_outer","independent_rebuild"),
    ("wrong_final_admission","final_preflight"),
    ("inactive_publication","final_approved"),
    ("lost_post_activation_stop","activate"),
])
def test_registration_join_never_downgrades_or_reuses_a_partial_phase(monkeypatch,tmp_path,failure,last):
    cfg={"warm":tmp_path}
    stages=[]
    _lock=object()
    pin={"root":(1,2),"db":(1,3)}
    lease={"format":"eva-preview-warm-stopped/1","profile_dev":1,"profile_ino":2,
           "database_dev":1,"database_ino":3}
    stopped=lease
    binding=sha256(b"independent-admission-contract").hexdigest()
    approved={"pins":{"phase":"fixture"},"cohort_pin":(1,4),"signer_pin":(1,5)}
    registered=b"boundary-double-not-a-release-receipt"
    monkeypatch.setattr(locking,"_require_existing_lock",lambda c,f: None if (c,f)==(cfg,_lock)
                        else pytest.fail("wrong supervisor lock"))
    monkeypatch.setattr(host,"_check_warm_pin",lambda c:pin)
    monkeypatch.setattr(host,"_idle",lambda *_:True)
    monkeypatch.setattr(host,"_role_uids",lambda c:(1,2,3))
    monkeypatch.setattr(host,"_research_stopped_lease",lambda c,p:lambda:stopped)

    def phase(c,w,mode,*,lock_fd,stopped_lookup,authorize_phase):
        nonlocal stopped
        assert c==cfg and lock_fd is _lock and stopped_lookup()==lease
        assert authorize_phase(mode,lease) is not None
        assert authorize_phase(mode,{}) is None
        if mode==supervisor._BEGIN:
            stages.append("begin")
            if failure=="begin_lost_stop":
                stopped=None
        else:
            assert mode==supervisor._FINAL
            stages.append("final_approved")

    def authorize(mode,value):
        assert value==lease
        if mode==supervisor._FINAL and failure=="wrong_final_admission":
            return None
        return binding

    def stage_finalize(value):
        assert value==lease
        stages.append("independent_rebuild")
        return None if failure=="missing_outer" else binding

    def get_activation(final_binding,value):
        assert (final_binding,value)==(binding,lease)
        return None if failure=="inactive_publication" else approved

    def activate(c,*,lock_fd,stopped_lookup,**pins):
        nonlocal stopped
        assert c==cfg and lock_fd is _lock and stopped_lookup()==lease and pins==approved
        stages.append("activate")
        if failure=="lost_post_activation_stop":
            stopped=None
        return registered

    def run_registered(c,w,*,lock_fd,registered_bytes):
        assert c==cfg and lock_fd is _lock and registered_bytes is registered
        stages.append("ordinary_trial")
        return 0

    from types import SimpleNamespace
    warm=SimpleNamespace(preflight=lambda:stages.append("final_preflight"))
    monkeypatch.setattr(supervisor,"_supervise_registration",phase)
    monkeypatch.setattr(supervisor,"activate",activate)
    monkeypatch.setattr(launch,"run_registered",run_registered)

    def run():
        return supervisor.register_and_run(cfg,warm,lock_fd=_lock,authorize_phase=authorize,
            stage_finalize=stage_finalize,pinned_activation=get_activation)
    try:
        if failure is None:
            assert run()==0
            assert stages==["begin","independent_rebuild","final_preflight","final_approved","activate","ordinary_trial"]
        else:
            with pytest.raises(PermissionError,match="preview_v3_registration_"):
                run()
            assert "ordinary_trial" not in stages
        assert stages[-1]==last
    finally:
        # Fixed stage names only, no raw exception/input/path/key/signature.
        print("R21_JOIN_CONTRACT "+json.dumps({"lane":"boundary-double","branch":failure or "forward",
                                             "last_stage":stages[-1] if stages else "before_begin",
                                             "stages":stages},sort_keys=True))
