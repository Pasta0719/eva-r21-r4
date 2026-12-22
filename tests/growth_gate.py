"""Acceptance diagnostics for disposable cloud data only."""
from contextlib import closing
import json
import sqlite3

import pytest

from eva.kernel import digest
from eva.learning.protected_outcome_inspection import _stored_content
from eva.learning.qualified_method_admission import QUALIFICATION


def measured_rejection(ledger, coords, warm):
    """Report aggregate metrics only, bound to this run's exact ledger entry."""
    rejection = ledger.read_nonadoption(coords)
    assert rejection is not None, "exit 3 without exclusive nonadoption evidence"
    path = warm / "eva.sqlite"
    assert not any(path.with_name(path.name + suffix).exists() for suffix in ("-wal", "-shm"))
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        from types import SimpleNamespace
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        store = SimpleNamespace(db=db)
        keys = db.execute("SELECT id FROM operational WHERE id LIKE ? LIMIT 65",
                          (QUALIFICATION + "%",)).fetchall()
        assert len(keys) <= 64, "disposable profile qualification inventory unexpectedly large"
        [key] = [key for (key,) in keys if digest(key) == rejection[0]]
        entry = _stored_content(store, key, QUALIFICATION, "private_protected_method_qualification")
        assert entry and digest(entry["observation_ref"]) == rejection[1]
        report = entry["measurement"]
        assert digest(report) == entry["measurement_sha256"]
        return {
            "finding": entry["finding"],
            "groups": [
                {
                    "holdout": [g["incumbent"]["exact_matches"], g["selected"]["exact_matches"], g["holdout_cases"]],
                    "replay": [g["replay"]["incumbent"]["exact_matches"], g["replay"]["selected"]["exact_matches"],
                               g["replay"]["cases"]],
                    "preservation": [g["incumbent"]["preservation"]["status"],
                                     g["selected"]["preservation"]["status"]],
                }
                for g in report["groups"]
            ],
        }


def require_a_adoption(code, ledger, coords, warm, cold):
    if code == 3:
        assert ledger.read_native_current(coords) is None and not tuple(cold.iterdir())
        metrics = measured_rejection(ledger, coords, warm)
        print("GROWTH_GATE_A_MEASURED " + json.dumps(metrics, sort_keys=True))
        pytest.fail("GROWTH_GATE A: independently measured nonadoption; B/C not executed", pytrace=False)
    if code != 0:
        pytest.fail(f"GROWTH_GATE A: launcher refused (exit={code}); B/C not executed", pytrace=False)
    assert ledger.read_native_current(coords) is not None, "success without protected A adoption evidence"
    pytest.fail("GROWTH_GATE B: normal cold restart from positive A is not implemented; C not executed",
                pytrace=False)
