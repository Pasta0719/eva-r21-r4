from pathlib import Path
from types import SimpleNamespace

import pytest

import research_registration_sandbox as sandbox


def test_rebuild_mounts_fixed_readonly_material_without_either_signer(monkeypatch, tmp_path):
    cfg = {"state": tmp_path / "state", "private": tmp_path / "private"}
    layout = sandbox._layout(cfg, sandbox._REBUILD)
    monkeypatch.setattr(sandbox, "_checked_phase", lambda c, r, m: sandbox._layout(c, m))
    role = SimpleNamespace(trial_root=tmp_path / "warm", _argv=lambda **_: ("bwrap", "--setenv", "E", "1", "probe"))
    argv = sandbox._build(cfg, role, sandbox._REBUILD)
    assert argv[-1] == sandbox._REBUILD
    root, names, output = layout
    assert set(names) == {"request.json", "custody-approval.json", "cohort.sqlite", "custodian.pub",
                          "stage.json", "rebuild-binding.json"}
    assert tuple(a for a in argv if a == "--bind") == ("--bind",)
    assert str(output) in argv
    for name in names:
        index = argv.index(str(root / name))
        assert argv[index - 1] == "--ro-bind"
        assert argv[index + 1] == sandbox._DEST[name]
    assert not any(Path(value).name in {"reserved-evaluator.ed25519", "custodian.ed25519", "detached-outer.json"}
                   for value in argv)


def test_registration_layout_rejects_implicit_fallback(tmp_path):
    with pytest.raises(PermissionError, match="unknown_mode"):
        sandbox._layout({"state": tmp_path, "private": tmp_path}, "publish")
