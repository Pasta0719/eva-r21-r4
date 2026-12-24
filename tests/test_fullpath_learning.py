"""Full path downstream: material -> study -> evaluation -> adoption -> reuse.

Also pins stalls found by actually running the path: the laboratory
worker runs eva/dsl.py as a bare script, where the general-world
relative import crashed every evaluation; a ready ticket expiring
before study left the session ready forever; unmeasured stops consumed
the bounded attempts and sealed tasks.
"""
import asyncio
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from eva.cognition import independent_material
from eva.evolution import Evolution
from eva.kernel import digest
from eva.learning import Task
from eva.memory import Store
from daily_material_author import reference

ROOT = Path(__file__).resolve().parents[1]


def _rows(seed):
    ref = "research/1:texts>texts:compare"
    out = []
    for i in range(8):
        docs = [f"場強=A{i + seed} 温度=B{i}",
                f"温度=B{i} 場強=A{i + seed + (i % 2)}"]
        out.append((docs, reference(docs, ref)))
    return out


def test_dsl_worker_script_imports_general_world():
    # The laboratory launches dsl.py directly with -I -S; a relative
    # import there crashes every independent evaluation.
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-S",
         str(ROOT / "work/EVA/eva/dsl.py")],
        input=b'{"programs": [], "inputs": [], "skills": {}}',
        capture_output=True, timeout=30)
    assert proc.returncode == 0, proc.stderr.decode()[:500]


def test_research_task_adopted_inherited_and_reused(tmp_path):
    async def run():
        store = Store(tmp_path / "eva.db")
        evolution = Evolution(store, tmp_path / "scratch")
        task = Task("fullpath:research-compare",
                    "条件と結論の一致点を列挙する [d]", "texts", "texts",
                    _rows(0), _rows(100))
        result = await evolution.improve(task)
        assert result["status"] == "adopted", result
        assert result["holdout_score"] == 1.0
        assert len(store.genome()["inherited_skill_ids"]) == 1
        store.close()
        # Restart: the skill is inherited, and the same capability on
        # fresh material is recorded as already covered, not sealed.
        reopened = Store(tmp_path / "eva.db")
        evolution = Evolution(reopened, tmp_path / "scratch")
        assert len(reopened.genome()["inherited_skill_ids"]) == 1
        second = Task("fullpath:research-compare-2",
                      "条件と結論の一致点を列挙する [d2]", "texts", "texts",
                      _rows(200), _rows(300))
        result = await evolution.improve(second)
        # Either coverage is recorded or the capability is re-adopted
        # under the new task key; neither may seal or lose the skill.
        assert result["status"] in ("adopted", "rejected"), result
        if result["status"] == "rejected":
            assert result["reason"] == "already_covered_by_inherited_skill"
            statuses = [row.get("status")
                        for _, row in reopened.rows("learning_results", 10)]
            assert "already_covered" in statuses
            learned = reopened.get("operational", "learned:" + second.key, {})
            assert learned.get("attempts", 0) == 0  # coverage does not seal
        # The inherited skill actually runs on fresh inputs.
        skill_id = reopened.genome()["inherited_skill_ids"][0]
        docs, expected = _rows(400)[0]
        assert evolution.apply(skill_id, docs)["output"] == expected
        reopened.close()
    asyncio.run(run())


def test_ready_ticket_expiry_returns_session_to_held(tmp_path):
    store = Store(tmp_path / "eva.db")
    ident = digest("request")
    session_id = "cognition-session:" + digest("session")
    store.put("operational", session_id,
              {"id": session_id, "kind": "cognition_session",
               "state": "ready", "reason": None, "seed": {"label": "q"},
               "reasoning": {"question": "q"}, "journal": [],
               "independent_request": ident})
    store.put("operational", independent_material.REQUEST + ":" + ident,
              {"id": ident, "kind": independent_material.REQUEST,
               "status": "independent_material_registered",
               "supply_state": "supplied", "identity": "owner",
               "task": {"dataset": "d", "criterion": "c", "operation": "o",
                        "input_type": "texts", "output_type": "texts"}})
    store.put("operational", independent_material.TICKET + ":" + ident,
              {"kind": independent_material.TICKET, "id": ident,
               "state": "ready", "session": session_id,
               "expiry": time.time() - 60, "documents": {}})
    app = SimpleNamespace(store=store, activity_sleep=threading.Event())
    independent_material.refresh(app)
    ticket = store.get("operational", independent_material.TICKET + ":" + ident)
    assert ticket["state"] == "expired"
    wants = store.get("operational", independent_material.REQUEST + ":" + ident)
    assert wants["status"] == "pending_independent_material"
    assert wants["held_reason"] == "independent_material_expired"
    session = store.get("operational", session_id)
    assert session["state"] == "waiting"
    assert session["reason"] == independent_material.HELD_REASON
    store.close()


def test_material_inbox_loop_cannot_die_silently():
    source = (ROOT / "work/EVA/eva/daily.py").read_text(encoding="utf8")
    inbox = source[source.index("async def material_inbox"):]
    # poll/refresh failures are recorded and the cycle continues; an
    # OSError-only guard let KeyError/sqlite failures kill ingestion.
    assert "except Exception as exc:  # never let the inbox loop die" in inbox


def test_operator_scripts_surface_failures():
    register = (ROOT / "work/operator/Register-Supply.ps1").read_text()
    status = (ROOT / "work/operator/Status-Supply.ps1").read_text()
    stop = (ROOT / "work/operator/Stop-Supply.ps1").read_text()
    review = (ROOT / "work/operator/Review-Supply.ps1").read_text()
    start_daily = (ROOT / "work/EVA/Start-Daily.ps1").read_text()
    stop_daily = (ROOT / "work/EVA/Stop-Daily.ps1").read_text()
    # Target profile/request count are shown; start is verified alive.
    assert "Supply target: repo=" in register and "profile=$Profile" in register
    assert "Supply resident" in register and "alive: pid=" in register
    assert "EVA-Evaluation-Reviewer" in register
    assert "Auto reviewer" in register and "alive: pid=" in register
    assert "venv python not found" in register
    # Orphan fallback by command line in both register and stop.
    for script in (register, stop):
        assert "found by command line" in script
        assert "still running" in script
    # Status fails loudly instead of green on the wrong profile, and
    # does not close an interactive console with exit.
    assert "FAIL: evaluation-requests.json missing" in status
    assert "RESULT: FAIL" in status and "RESULT: OK" in status
    assert "267009 means" in status
    # Review wrapper sets PYTHONPATH and UTF-8 itself.
    assert "daily_supply_review.py" in review
    assert "-X', 'utf8'" in review and "PYTHONPATH" in review
    # Start-Daily warns on default profile and unreachable model server
    # (config-aware: daily-models.json router or legacy LAMQ).
    assert "No -Profile given" in start_daily
    assert "Cannot connect to" in start_daily
    assert "is not answering at" in start_daily
    assert "Waiting for the model server" in start_daily
    # Stop-Daily guides recovery instead of throwing on a dead pid.
    assert "already gone; nothing to stop" in stop_daily
