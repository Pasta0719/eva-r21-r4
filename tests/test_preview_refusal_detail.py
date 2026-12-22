import errno
import json
from types import SimpleNamespace

import wsl_preview as host
from preview_refusal_detail import permission_detail


def test_unknown_permission_error_does_not_disclose_payload_or_file(tmp_path):
    confidential = str(tmp_path / "private.key")
    try:
        raise PermissionError(errno.EACCES, "nonpublic trial payload", confidential)
    except PermissionError as exc:
        detail = permission_detail("TRIAL", exc)
    assert "payload" not in detail and confidential not in detail
    assert json.loads(detail) == {"stage":"TRIAL","kind":"permission_denied",
                                  "reason":"native_permission_denied","errno":errno.EACCES,
                                  "module":None,"line":None}


def test_foreign_error_does_not_emit_controlled_reason():
    try:
        raise PermissionError("preview_research_parent_not_stopped")
    except PermissionError as exc:
        assert json.loads(permission_detail("TRIAL", exc))["reason"] == "unclassified"
        assert permission_detail("CONTINUE_COGNITION", exc) is None


def test_ordinary_cli_preserves_refusal_and_records_approved_reason(monkeypatch, capsys, tmp_path):
    cfg = {"trust":tmp_path, "cold":tmp_path, "warm":tmp_path, "cold_uid":1234,
           "evaluator_uid":1234,"founder_uid":1235,"state":tmp_path}
    monkeypatch.setattr("eva.learning.preview_operator_host._native_users", lambda: True)
    monkeypatch.setattr(host, "_config", lambda: cfg)
    monkeypatch.setattr(host, "_bootstrap", lambda _: None)
    import os
    fake = SimpleNamespace(getuid=lambda:0,geteuid=lambda:0,close=os.close,open=os.open,stat=os.stat,
                           fstat=os.fstat,listdir=os.listdir,path=os.path)
    monkeypatch.setattr(host, "os", fake)
    monkeypatch.setattr(host, "_locked_phase", lambda cfg: os.open(tmp_path, os.O_DIRECTORY))
    monkeypatch.setattr(host, "_bound_cfg", lambda cfg: object())
    monkeypatch.setattr(host, "_preflight", lambda *a: None)
    monkeypatch.setattr(host, "_followup_phase", lambda *a:(cfg,None,None))
    monkeypatch.setattr(host, "_check_warm_pin", lambda *_: {})
    monkeypatch.setattr("eva.perception.file_access._linux_mounts", lambda _: None)
    monkeypatch.setattr("eva.learning.preview_operator_host._private_path", lambda *a,**k: None)
    monkeypatch.setattr(host, "_trusted_path", lambda *a,**k: None)
    # Deliberately disagree with the legitimate inode, so the genuine early
    # `_trial` layout guard refuses before it can open any assessment data.
    (tmp_path/"eva.sqlite").write_bytes(b"unused")
    monkeypatch.setattr("deployment_material._file_bytes",lambda *a,**k:b"{}")
    assert host._main(["run"]) == 2
    err = capsys.readouterr().err.splitlines()
    assert err[-1] == "EVA_PREVIEW_REFUSED TRIAL PermissionError"
    label, data = err[0].split(" ", 1)
    assert label == "EVA_PREVIEW_REFUSAL_DETAIL"
    detail = json.loads(data)
    assert detail["module"] == "wsl_preview" and detail["line"] > 0
    assert detail["reason"] == "preview_disposable_layout_required"
    assert str(tmp_path) not in data
