import hashlib
import os
from types import SimpleNamespace

import pytest

import research_v3_draft_launch as unit


@pytest.mark.parametrize("case", ["ok", "unapproved", "legacy_file", "wrong_mode", "revoked", "mutated", "extra_output"])
def test_v3_native_custody_reuses_only_frozen_draft_inputs(monkeypatch, tmp_path, case):
    uid = os.getuid()
    phase = tmp_path / "state/v3-registration/draft"
    phase.mkdir(parents=True)
    output = tmp_path / "private/v3-reg-draft-out"
    output.mkdir(parents=True, mode=0o700)
    contents = {"custody.request.json": b"request", "research-precommit.json": b"precommit", "cohort.sqlite": b"unused"}
    for name, data in contents.items():
        p = phase / name
        p.write_bytes(data)
        p.chmod(0o444 if name == "research-precommit.json" else 0o400)
    if case == "legacy_file":
        (phase / "signer.ed25519").touch()
    if case == "wrong_mode":
        (phase / "cohort.sqlite").chmod(0o600)
    lease = {"identity": 1}
    role = SimpleNamespace(_passed=True, evaluator_uid=uid, evaluator_gid=os.getgid(),
                           trial_root=tmp_path / "profile", python_executable="/usr/bin/python3",
                           deadline=720, verify_directory_permissions=lambda: None,
                           _argv=lambda *, mode: ("bwrap", "--unshare-net", "--setenv", "LANG", "C", "/usr/bin/python3", mode))
    state = {"valid": True}
    fake = SimpleNamespace(getuid=lambda: 0, geteuid=lambda: 0, listdir=os.listdir)
    monkeypatch.setattr(unit, "os", fake)
    monkeypatch.setattr(unit, "_trusted_path", lambda *a, **kw: None)
    monkeypatch.setattr(unit, "_file_bytes", lambda p, **kw: p.read_bytes())
    monkeypatch.setattr("first_alternate_sequence._require_existing_lock", lambda *a: None)
    monkeypatch.setattr("eva.learning.preview_operator_host._private_path", lambda p, **kw: (p.stat().st_dev,p.stat().st_ino))
    monkeypatch.setattr("eva.perception.file_access._linux_mounts", lambda *a: ())
    monkeypatch.setattr("wsl_preview._idle", lambda *_: True)
    monkeypatch.setattr("wsl_preview._check_warm_pin", lambda _: {"db": [0,1]})
    monkeypatch.setattr("wsl_preview._research_stopped_lease", lambda *_: lambda: lease)
    launched = []
    def launch(**kwargs):
        launched.append(kwargs["argv"])
        assert kwargs["stopped_lookup"]() == lease
        assert kwargs["isolated"]
        assert kwargs["deadline"] == 60
        (output / "custody.draft.json").write_bytes(b"draft")
        if case == "revoked":
            state["valid"] = False
        if case == "mutated":
            (phase / "cohort.sqlite").chmod(0o600)
        if case == "extra_output":
            (output / "unexpected").touch()
    monkeypatch.setattr(unit, "_supervise_phase", launch)

    pins = {k: hashlib.sha256(contents[f]).hexdigest() for k, f in (
        ("request_sha256","custody.request.json"),("precommit_sha256","research-precommit.json"))}
    def run():
        return unit.run_custody_draft(
            {"state":tmp_path/"state","private":tmp_path/"private","warm":role.trial_root,
             "evaluator_uid":uid,"evaluator_gid":os.getgid(),"cold_uid":40,"founder_uid":41},
            role, lock_fd=7, stopped_lookup=lambda: lease if state["valid"] else None,
            authorized_pins=lambda _: None if case=="unapproved" else pins)
    if case=="ok":
        assert run()==b"draft"
        argv, = launched
        assert argv[-1]=="draft-custody"
        assert argv.count("--ro-bind")==4
        assert argv.count("--bind")==1
        assert "/trusted/research-precommit.json" in argv
        assert not any("signer" in arg or "operator.sqlite" in arg for arg in argv)
    else:
        with pytest.raises(PermissionError):
            run()
        assert bool(launched) == (case in {"revoked","mutated","extra_output"})
    assert not role._passed
