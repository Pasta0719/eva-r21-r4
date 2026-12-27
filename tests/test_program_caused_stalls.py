"""Program-caused stalls: EVA doing the ordinary thing must not get stuck.

Each test pins one wiring break found by auditing the whole path
(proposal -> supply -> review -> issue -> ingest -> learn -> adopt ->
reuse, plus PC approval, self-rewrite, signals and diagnostics).
The bar: only EVA doing something beyond imagination may catch;
anything the program can foresee is fixed and recorded with a reason.
"""
import json
import sqlite3

from eva.cognition.criterion_general import general_from_wording, taste_only
from eva.cognition.criterion_research import research_from_wording
from eva.cognition.daily_wire_exposure import WireExposure
from eva.cognition.session_prompt import criterion_acceptance


def test_taste_words_do_not_swallow_checkable_tasks():
    # 物質/質量/性質 contain 質 but are checkable subject matter.
    assert not taste_only("物質の質量を資料から抽出する", "条件値を列挙する")
    # Without a declaration the wording is held as undeclared,
    # not refused as taste and not silently converted.
    ref, status = general_from_wording(
        "物質の質量と性質を資料から抽出する", "条件値を列挙する",
        "texts", "texts")
    assert (ref, status) == (None, "undeclared")
    ref, status = research_from_wording(
        "資料ごとに物質の質量を抽出し一致・分岐を列挙", "条件を抽出する",
        "texts", "texts")
    assert (ref, status) == (None, "undeclared")
    # Declaring the method maps the same checkable wording.
    ref, _status = general_from_wording(
        "物質の質量と性質を資料から抽出する",
        "条件値を列挙する plan/1:claims", "texts", "texts")
    assert ref is not None
    ref, _status = research_from_wording(
        "資料ごとに物質の質量を抽出し一致・分岐を列挙",
        "条件を抽出する plan/1:compare", "texts", "texts")
    assert ref is not None
    # Genuine taste still stays out.
    assert taste_only("論述の質を評価する", "良い文章かどうか判断する")


def test_unmapped_reason_is_not_called_taste():
    result = criterion_acceptance({
        "criterion": "x", "operation": "y", "dataset": "d",
        "input_type": "num", "output_type": "graph",
        "collection": "c"})
    if result["status"] != "criterion_triple_authorized":
        assert "感性・好みで決まるため対象外" not in result.get("reason", "")


def test_wire_rejects_typed_inputs(tmp_path):
    wire = WireExposure(tmp_path / "wire.sqlite", "identity-1", fresh=True)
    wire.db.execute("UPDATE coverage SET calls=1")
    wire.db.commit()
    assert wire.typed_snapshot([], set())["typed_capture"] == "bounded-atoms/1"
    # Non-text inputs are checked, not refused as out of scope.
    assert wire.rejects([12345, [12345, 23456], {"root": ["abc", "def"]}]) is False
    wire.close()


def test_diagnostics_sees_stuck_states(tmp_path):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "diagnostics", Path(__file__).parents[1] / "Analyse-Diagnostics.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    db = tmp_path / "eva.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE operational (id TEXT PRIMARY KEY, body TEXT)")
    rows = [
        ("s1", {"kind": "cognition_session", "state": "waiting",
                "reason": "pc_operation_approval_pending",
                "journal": [{"kind": "pc_operation",
                             "status": "awaiting_owner_approval",
                             "at": "2026-12-23T00:00:00+00:00"},
                            {"kind": "self_rewrite_proposal",
                             "status": "refused", "reason": "snippet_not_unique",
                             "at": "2026-12-23T00:00:00+00:00"}]}),
        ("pc_operation_pending_approval:x",
         {"status": "pending", "id": "x"}),
        ("self_rewrite_proposal:y",
         {"status": "refused", "reason": "target_not_found"}),
        ("c1", {"kind": "signal_candidate", "state": "pending"}),
        ("r1", {"kind": "daily-evaluation-request",
                "status": "pending_independent_material",
                "supply_state": "held",
                "held_reason": "supply_authorization_missing_general"}),
        ("daily-evaluation-ingress:z", {"reason": "evaluation_expired"}),
    ]
    con.executemany("INSERT INTO operational VALUES (?, ?)",
                    [(k, json.dumps(v)) for k, v in rows])
    con.commit()
    con.close()
    out = module.aggregate_db(str(db))
    assert out["session_state_reason"][
        "waiting/pc_operation_approval_pending"] == 1
    assert out["pc_operation_status"]["pending"] == 1
    assert out["self_rewrite_status"]["refused/target_not_found"] == 1
    assert out["signal_candidate_state"]["pending"] == 1
    assert any("supply_authorization_missing_general" in key
               for key in out["evaluation_request_state"])
    assert out["ingress_reason"]["evaluation_expired"] == 1


def test_signal_scan_resumes_after_a_day():
    from datetime import datetime, timedelta, timezone
    from eva.cognition import signal_adapter
    moment = datetime(2026, 12, 23, tzinfo=timezone.utc)
    state = {"last_scan_at": (moment - timedelta(days=2)).isoformat(),
             "journal_entries_seen": 5000}
    # Windowed journal total stopped growing; scan must still resume.
    assert signal_adapter.should_scan(state, 4990, moment)


def test_supply_authorization_reason_names_missing_grant():
    from daily_evaluation_supply import supply_reason
    row = {"task": {"criterion": "general/1:summarize",
                    "criterion_original": "資料を要約する",
                    "operation": "要約する plan/1:summarize",
                    "input_type": "texts", "output_type": "texts"},
           "sources": ["a" * 64]}
    assert supply_reason(row, policies=[{"references": []}]) == \
        "supply_authorization_missing_general"
