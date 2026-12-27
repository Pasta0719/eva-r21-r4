"""Work ledger: no work bypasses it, audit always concludes."""
from datetime import datetime, timedelta, timezone

from eva.memory import TABLES, Store
from eva.work_ledger import (
    GENERIC_TABLES, audit, audit_with_self_test, classify, self_test,
)


def test_generic_tables_match_store_tables():
    assert GENERIC_TABLES == TABLES


def test_self_test_canary_passes():
    result = self_test()
    assert result["ok"], result["failures"]


def test_new_name_normal_is_not_abnormal_and_stagnant_is():
    assert classify("operational", {"kind": "foo", "state": "frobnicking"})[1] == "unknown"
    assert classify("operational", {"kind": "foo", "state": "judged"})[1] == "closed"
    assert classify("operational", {"kind": "cognition_stall_receipt",
                                    "status": "blocked"})[1] == "record"
    assert classify("goals", {"status": "hold"})[1] == "parked"


def test_store_put_delete_pass_through_ledger(tmp_path):
    store = Store(tmp_path / "eva.db")
    store.put("operational", "cand:1",
              {"kind": "signal_candidate", "state": "pending",
               "created_at": datetime.now(timezone.utc).isoformat()})
    result = audit(tmp_path / "eva.db")
    assert result["conclusion"] == "動いている", result
    assert result["hash_mismatch_count"] == 0
    assert result["missing_ledger_count"] == 0
    assert result["conservation_ok"]

    store.put("operational", "cand:1",
              {"kind": "signal_candidate", "state": "finished",
               "created_at": datetime.now(timezone.utc).isoformat()})
    store.delete("operational", "cand:1")
    result = audit(tmp_path / "eva.db")
    assert result["phantom_count"] == 0, result
    store.close()


def test_direct_write_is_detected(tmp_path):
    store = Store(tmp_path / "eva.db")
    store.put("operational", "x", {"kind": "public_intent", "state": "queued",
                                   "at": datetime.now(timezone.utc).isoformat()})
    store.db.execute(
        "UPDATE operational SET body=? WHERE id='x'",
        ('{"kind":"public_intent","state":"filled"}',))
    result = audit(tmp_path / "eva.db")
    assert result["conclusion"] == "記録が壊れている"
    assert result["hash_mismatch_count"] == 1
    store.close()


def test_overdue_open_work_concludes_stopped(tmp_path):
    store = Store(tmp_path / "eva.db")
    old = (datetime.now(timezone.utc) - timedelta(days=4)).isoformat()
    store.put("operational", "cand:old",
              {"kind": "signal_candidate", "state": "pending", "created_at": old})
    result = audit_with_self_test(tmp_path / "eva.db")
    assert result["self_test"]["ok"]
    assert result["conclusion"] == "止まっている"
    assert result["overdue_by_circuit"]["signal_candidate"] == 1
    store.close()


def test_no_direct_writes_to_generic_tables_outside_store():
    """台帳を通らない書き込み経路がコードに残っていないこと。

    ae_experiment は実験用コピーを組み立てるもので台帳を落として
    再基準化する。memory/__init__ の復旧処理も同様。それ以外で
    汎用テーブルへ直接書くコードが増えたらここで落ちる。
    """
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "work" / "EVA" / "eva"
    allowed = {"memory/__init__.py", "ae_experiment.py", "work_ledger.py"}
    pattern = re.compile(
        r"(INSERT\s+(OR\s+\w+\s+)?INTO|UPDATE|DELETE\s+FROM)\s+\"?("
        + "|".join(sorted(GENERIC_TABLES)) + r")\b", re.IGNORECASE)
    offenders = []
    for path in root.rglob("*.py"):
        rel = path.relative_to(root).as_posix()
        if rel in allowed:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if pattern.search(line):
                offenders.append(f"{rel}:{number}: {line.strip()}")
    assert offenders == []


def test_backfill_covers_preexisting_rows(tmp_path):
    store = Store(tmp_path / "eva.db")
    store.put("operational", "a", {"kind": "public_intent", "state": "filled",
                                   "at": datetime.now(timezone.utc).isoformat()})
    store.db.execute("DROP TABLE work_ledger")
    store.close()
    reopened = Store(tmp_path / "eva.db")
    result = audit(tmp_path / "eva.db")
    assert result["missing_ledger_count"] == 0, result
    assert result["hash_mismatch_count"] == 0, result
    reopened.close()
