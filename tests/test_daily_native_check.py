import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

import daily_native_check as daily
import wsl_preview as cli
import wsl_warm_launch as warm


def test_daily_cli_is_distinct_from_founder(monkeypatch, capsys):
    def refused():
        raise AssertionError("the Founder config was touched")
    monkeypatch.setattr(cli, "_config", refused)
    monkeypatch.setattr(cli.os, "getuid", lambda: 1000)
    assert cli._main(["daily-evaluator-check"]) == 2
    assert "root_and_verified_package_required" in capsys.readouterr().out


@pytest.mark.parametrize("invalid", ["uid", "gid", "account", "extra", "duplicate", None])
def test_native_requires_exact_config_and_distinct_existing_roles(monkeypatch, tmp_path, invalid):
    config = tmp_path / "launch.json"
    monkeypatch.setattr(daily, "CONFIG", config)
    monkeypatch.setattr(cli, "_trusted_path", lambda p, **k: p)
    monkeypatch.setattr(daily.pwd, "getpwuid", lambda uid: SimpleNamespace(pw_gid={
        112: 212, 113: 213, 114: 999}[uid]))
    data = dict(format="eva-daily-evaluator-launch/1", python="/opt/private/bin/python",
                python_prefix="/opt/private", dependencies="/opt/deps",
                evaluator_uid=112, evaluator_gid=212, learner_uid=113, learner_gid=213)
    if invalid == "uid":
        data["learner_uid"] = 112
    if invalid == "gid":
        data["learner_gid"] = 212
    if invalid == "account":
        data["learner_uid"] = 114
    if invalid == "extra":
        data["key_path"] = "/not-permitted"
    wire = json.dumps(data)
    if invalid == "duplicate":
        wire = wire[:-1] + ', "learner_uid":113}'
    config.write_text(wire)
    if invalid is None:
        assert daily._read_config()["dependencies"] == Path("/opt/deps")
    else:
        with pytest.raises((ValueError, PermissionError)):
            daily._read_config()


@pytest.mark.parametrize("bad", ["mount", "overlap", "active", "late_active", "timeout", None])
def test_launch_checks_roles_namespace_shape_and_never_mounts_custody(monkeypatch, bad):
    import subprocess
    from eva.learning import preview_operator_host

    phases = []
    output = []
    config = dict(python=Path("/opt/rt/bin/python"),
                  python_prefix=Path("/opt/rt"), dependencies=Path("/opt/daily-deps"),
                  evaluator_uid=112, evaluator_gid=212, learner_uid=113, learner_gid=213)
    monkeypatch.setattr(daily, "_read_config", lambda: config)
    monkeypatch.setattr(cli.os, "getuid", lambda: 0)
    monkeypatch.setattr(cli.os, "geteuid", lambda: 0)
    monkeypatch.setattr(cli.os, "uname", lambda: SimpleNamespace(release="WSL2-Microsoft"))
    monkeypatch.setattr(preview_operator_host, "_native_users", lambda: True)
    monkeypatch.setattr(cli, "_bootstrap", lambda _: phases.append("bootstrap"))
    def storage(_):
        phases.append("storage")
        if bad == "mount":
            raise PermissionError("must not print a secret")
        if bad == "overlap" and phases.count("storage") == 2:
            return (2,)
        return (1,)
    monkeypatch.setattr(daily, "_storage", storage)
    @contextmanager
    def lease():
        phases.append("lock")
        yield
        phases.append("unlock")
    monkeypatch.setattr(daily, "_lock", lease)
    monkeypatch.setattr(warm._WarmStage, "_verify_public_paths", lambda self: None)
    role_checks = 0
    def idle(*uids):
        nonlocal role_checks
        role_checks += 1
        assert uids == (113, 112)
        return not (bad == "active" or bad == "late_active" and role_checks == 2)
    monkeypatch.setattr(cli, "_idle", idle)
    def supervise(**kw):
        assert kw["isolated"] is True and kw["uid"] == 112 and kw["gid"] == 212
        argv = kw["argv"]
        assert {"--unshare-net", "--unshare-pid", "--cap-drop", "--die-with-parent"} <= set(argv)
        assert argv[-2:] == ("/eva/operator/wsl_evaluator_entry.py", "probe")
        assert all(not x.startswith(str(daily.ROOT)) for x in argv)
        assert "--bind" not in argv
        phases.append("supervise")
        if bad == "timeout":
            raise subprocess.TimeoutExpired("sensitive details", 24)
    monkeypatch.setattr(warm, "_supervise_phase", supervise)
    assert daily.check(emit=output.append) == (0 if bad is None else 2)
    assert len(output) == 1
    assert "sensitive details" not in output[0] and "secret" not in output[0]
    if bad is None:
        assert output == ["EVA_DAILY_NATIVE_ROLE_READY keys_opened=0 material_opened=0"]
        assert phases == ["bootstrap", "storage", "lock", "supervise", "storage", "unlock"]
    elif bad in {"mount", "active"}:
        assert "supervise" not in phases


def test_assessment_mounts_only_fixed_custody_after_preflight(monkeypatch, tmp_path):
    import os
    import supervise_phase
    from daily_assessment_channel import ENTRY, MODE, Phase
    from eva.perception import file_access

    monkeypatch.setattr(daily, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "_trusted_path", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_idle", lambda *a: True)
    monkeypatch.setattr(file_access, "_linux_mounts", lambda _: None)
    gid = os.getgid()
    slot, state, vault = (tmp_path / name for name in ("dispatch", "assessment", "retention"))
    slot.mkdir(mode=0o710)
    state.mkdir(mode=0o700)
    vault.mkdir(mode=0o700)
    names = ("assignment.json", "nomination.json", "approval.json", "approval.bin",
             "reviewer-public.bin", "verdict-public.bin", "signer.bin")
    for name in names:
        (slot / name).touch(mode=0o440)
    stage = warm._WarmStage(cli._PACKAGE, Path("/opt/rt"), Path("/opt/rt/bin/python"),
        Path("/opt/deps"), 112, gid, tmp_path / "reserved", state, tmp_path / "trust", 24)
    phase = Phase("", {}, bytes(32), lambda: True, lambda: 1)

    def launched(**kw):
        argv = kw["argv"]
        assert argv[-2:] == (ENTRY, MODE)
        assert kw["daily_assessment"] is phase and kw["isolated"] is True
        native_mounts = {tuple(argv[i:i+3]) for i in range(len(argv)-2)
                         if argv[i] in ("--ro-bind", "--bind") and argv[i+1].startswith(str(tmp_path))}
        assert native_mounts == {("--ro-bind", str(slot), "/daily-input"),
                                 ("--bind", str(state), "/daily-state"),
                                 ("--bind", str(vault), "/daily-retention")}
        assert "--unshare-net" in argv and not stage._passed
        return b"fixture"
    monkeypatch.setattr(supervise_phase, "_supervise_phase", launched)
    args = {"input_slot": slot, "retention": vault, "deadline": 24}
    with pytest.raises(PermissionError, match="not_ready"):
        daily.launch_assessment(stage, phase, **args)
    object.__setattr__(stage, "_passed", True)
    (slot / "signer.bin").chmod(0o444)
    with pytest.raises(PermissionError, match="file_permissions"):
        daily.launch_assessment(stage, phase, **args)
    (slot / "signer.bin").chmod(0o440)
    assert daily.launch_assessment(stage, phase, **args) == b"fixture"
    with pytest.raises(PermissionError, match="not_ready"):
        daily.launch_assessment(stage, phase, **args)
