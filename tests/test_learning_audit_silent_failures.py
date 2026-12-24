"""Silent-failure audit fixes: resident cycle errors and writeback.

A bad self-rewrite cycle must not kill the resident, and a failed
writeback must leave its reason in the operator log instead of
silence in EVA's next packet.
"""
import json

import self_rewrite_operator as operator
from eva.cognition.signal_adapter import classify_entry


def test_watch_survives_cycle_error(tmp_path, monkeypatch):
    root = tmp_path / "rewrite"
    profile = tmp_path / "profile"
    source = tmp_path / "source"
    for path in (root, profile, source):
        path.mkdir()
    monkeypatch.setattr(operator, "_check_root",
                        lambda r, p, s: root)
    calls = []

    def flaky(r, p, s, *, timeout=60):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return {"status": "ok", "results": []}

    monkeypatch.setattr(operator, "auto_cycle", flaky)
    lines = []
    result = operator.watch(root, profile, source, interval=0,
                            max_cycles=2, sleep=lambda s: None,
                            out=lines.append)
    assert result == {"cycles": 2}
    first = json.loads(lines[0])
    assert first["status"] == "cycle_error"
    assert "boom" in first["reason"]
    assert json.loads(lines[1])["status"] == "ok"


def test_writeback_failure_is_logged(tmp_path, capsys):
    profile = tmp_path / "profile"
    profile.mkdir()
    # A corrupt eva.db makes the sqlite query fail.
    (profile / "eva.db").write_text("not a database", encoding="utf8")
    record = {"id": "a" * 32, "status": "held", "reason": "x"}
    assert operator._writeback(profile, record) is False
    out = capsys.readouterr().out
    assert "writeback_failed" in out


def test_successful_retrieval_is_not_a_failure_signal():
    # Production recall success is records_retrieved_unassessed; the
    # signal adapter used to count every one as a failure.
    entry = {"kind": "retrieval",
             "status": "records_retrieved_unassessed"}
    assert classify_entry(entry) == "success"
    assert classify_entry(
        {"kind": "retrieval", "status": "no_local_match"}) == "failure"
