"""Audit fixes: startup/resident/GUI/diagnostics/backup operations.

PowerShell is pinned by string checks (no PS runtime here); the Python
mechanisms are exercised directly with synthetic fixtures only.
"""
import asyncio
import importlib.util
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from eva import observation_feed
from eva.daily import Daily
from eva.intelligence import daily_models
from eva.memory import Store
from eva.resources import Resources, sanitize_budget

ROOT = Path(__file__).resolve().parents[1]


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def load_diagnostics():
    spec = importlib.util.spec_from_file_location(
        "analyse_diagnostics", ROOT / "Analyse-Diagnostics.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- PowerShell wiring -------------------------------------------------

def test_desktop_opt_out_beats_leftover_environment():
    desktop = read("Start-Desktop-EVA.ps1")
    assert "if (-not $NoEvaluation -and -not $EvaluationRoot" in desktop
    assert "if (-not $NoSelfRewrite -and -not $SelfRewriteRoot" in desktop
    assert "$env:EVA_EVALUATION_ROOT = $null" in desktop
    assert "$env:EVA_SELF_REWRITE_ROOT = $null" in desktop
    # No silent borrowing of another checkout's venv.
    assert "EVA-Daily-Unified" not in desktop
    assert "Resolve-FromRepo" in desktop


def test_start_daily_resolves_relative_profile_and_checks_models():
    start = read("work/EVA/Start-Daily.ps1")
    assert "Resolve-FromScript" in start
    assert "NEW individual" in start
    assert "daily-models.json" in start
    assert "18081" in start and "qwen4-35b-a3b" in start
    assert "msedge.exe" in start
    setup = read("work/EVA/Setup-Daily.ps1")
    assert "Existing .venv is not Python 3.12" in setup


def test_stop_status_daily_freshness_and_pid_identity():
    for rel in ("work/EVA/Stop-Daily.ps1", "work/EVA/Status-Daily.ps1"):
        text = read(rel)
        assert "Encoding UTF8" in text
        assert "Win32_Process" in text
        assert "daily-profile.json" in text
    status = read("work/EVA/Status-Daily.ps1")
    assert "stale_status_possible_hang" in status
    assert "pid_reused_by_other_process" in status
    assert "exit $code" in status


def test_supply_status_fails_when_residents_dead():
    status = read("work/operator/Status-Supply.ps1")
    assert "supply resident process is dead" in status
    assert "auto reviewer process is dead" in status
    assert "self-rewrite watch process is dead" in status
    assert "is not running (state:" in status
    assert "exit $resultCode" in status


def test_register_validates_before_registering_and_adds_self_rewrite():
    register = read("work/operator/Register-Supply.ps1")
    assert register.index("evaluation-requests.json missing") < \
        register.index("Register-ScheduledTask -TaskName $TaskName")
    assert register.index("venv python not found") < \
        register.index("Register-ScheduledTask -TaskName $TaskName")
    assert "Start-SelfRewrite.ps1" in register
    assert "EVA-SelfRewrite-Watch" in register
    assert "-RestartCount 999" not in register
    start_self = read("work/operator/Start-SelfRewrite.ps1")
    assert "self_rewrite_operator.py" in start_self and "'watch'" in start_self
    for rel in ("work/operator/Start-Supply.ps1",
                "work/operator/Start-Reviewer.ps1",
                "work/operator/Start-SelfRewrite.ps1"):
        assert "Rotate-Log" in read(rel), rel
    stop = read("work/operator/Stop-Supply.ps1")
    # Orphan kill requires this deployment's root on the command line.
    assert 'notlike "*$Root*"' in stop
    assert "self_rewrite_operator" in stop


def test_batch_launchers_pause_on_failure():
    assert "pause" in read("Start-35B.cmd")
    assert "pause" in read("work/EVA/Start.bat")


# --- memory / backup ----------------------------------------------------

def make_store(tmp_path):
    path = tmp_path / "eva.db"
    store = Store(path)
    identity = store.identity()["id"]
    store.backup()
    store.backup()
    store.close()
    return path, identity


def test_missing_primary_restores_same_individual(tmp_path):
    path, identity = make_store(tmp_path)
    path.unlink()
    for suffix in ("-wal", "-shm"):
        Path(str(path) + suffix).unlink(missing_ok=True)
    restored = Store(path)
    try:
        assert restored.identity()["id"] == identity
        assert restored.recovery_notice["reason"] == "primary_missing"
        notice = restored.get("operational", "recovery-notice")
        assert notice["disabled"] and "無効化" in notice["message"]
    finally:
        restored.close()


def test_corrupt_latest_backup_falls_back_to_previous(tmp_path):
    path, identity = make_store(tmp_path)
    Path(str(path) + ".backup").write_bytes(b"garbage")
    path.write_bytes(b"garbage primary")
    restored = Store(path)
    try:
        assert restored.identity()["id"] == identity
        assert restored.recovery_notice["restored_from"].endswith(".backup.1")
    finally:
        restored.close()


def test_logical_damage_recovers_from_backup(tmp_path):
    path, identity = make_store(tmp_path)
    con = sqlite3.connect(path)
    con.execute("DROP TRIGGER identity_guard")
    con.execute("UPDATE identity SET principle='rewritten'")
    con.commit()
    con.close()
    restored = Store(path)
    try:
        assert restored.identity()["id"] == identity
        assert restored.recovery_notice["reason"] == "principle_mismatch"
    finally:
        restored.close()


def test_backup_rotation_keeps_previous_generation(tmp_path):
    path, identity = make_store(tmp_path)
    assert Path(str(path) + ".backup").is_file()
    assert Path(str(path) + ".backup.1").is_file()
    assert not list(tmp_path.glob(".eva-backup-*"))


# --- daily loops / backup / close ---------------------------------------

def fake_daily(tmp_path):
    daily = Daily.__new__(Daily)
    daily.directory = tmp_path
    daily.public = tmp_path / "public"
    daily.public.mkdir(exist_ok=True)
    daily.instance = "inst"
    daily.epoch = None
    daily.worker = None
    daily.wire = None
    daily.backup_status = "not_attempted"
    daily.backup_at = None
    daily.backup_failures = 0
    daily.backup_error = None
    daily.loop_errors = {}
    daily.inbox = None
    daily.protected_training = None
    daily.public_providers = ()
    return daily


def test_backup_not_permanently_blocked_by_storage_cap(tmp_path):
    daily = fake_daily(tmp_path)
    app = SimpleNamespace(
        store=SimpleNamespace(size=lambda: 10 * 1024**3),
        resources=SimpleNamespace(
            telemetry={"disk_free_gib": 100.0},
            budget=lambda: SimpleNamespace(storage_limit_mib=1),
            storage_available=lambda: False))
    assert daily.backup_allowed(app) is True
    app.resources.telemetry["disk_free_gib"] = 1.0
    assert daily.backup_allowed(app) is False
    daily.backup(app)
    assert daily.backup_failures == 1
    assert daily.backup_error == "disk_free_insufficient_for_backup"


def test_daily_close_isolates_failures_and_writes_stopped(tmp_path):
    daily = fake_daily(tmp_path)
    daily.wire = SimpleNamespace(
        close=lambda: (_ for _ in ()).throw(RuntimeError("wire boom")))
    daily.permit = lambda enabled: (_ for _ in ()).throw(OSError("permit"))
    backed = []
    daily.backup = lambda app: backed.append(True)
    daily.status = lambda app, stage: {"format": "eva-daily/1", "stage": stage}
    asyncio.run(daily.close(SimpleNamespace()))
    assert backed == [True]
    stopped = json.loads((tmp_path / "daily-status.json").read_text())
    assert stopped["stage"] == "stopped"
    assert stopped["close_errors"]


def test_material_inbox_publishes_empty_requests(tmp_path, monkeypatch):
    daily = fake_daily(tmp_path)
    daily.inbox = object()
    daily.request_cursor = ""
    (tmp_path / "evaluation-requests.json").write_text(
        json.dumps({"requests": [{"id": "stale"}]}))
    store = SimpleNamespace(
        get=lambda *a: None, put=lambda *a: None)
    app = SimpleNamespace(store=store, closed=False)

    async def fake_poll(*args):
        app.closed = True

    daily.inbox = SimpleNamespace(poll=fake_poll)
    import eva.cognition.independent_material as material
    monkeypatch.setattr(material, "rejudge_held", lambda store: None)
    monkeypatch.setattr(material, "hold_expired", lambda app: None)
    monkeypatch.setattr(material, "refresh", lambda app: None)
    monkeypatch.setattr(material, "request_page",
                        lambda store, kind, cursor: ([], ""))
    monkeypatch.setattr(material, "visible_examples", lambda store: [])
    asyncio.run(daily.material_inbox(app))
    published = json.loads((tmp_path / "evaluation-requests.json").read_text())
    assert published["requests"] == []


# --- daily-models / resources -------------------------------------------

def test_daily_models_errors_name_file_and_field(tmp_path):
    config = tmp_path / "daily-models.json"
    config.write_text("{not json")
    app = SimpleNamespace(store=SimpleNamespace(
        get=lambda *a: {}, rows=lambda *a, **k: []))
    with pytest.raises(ValueError, match="daily-models.json"):
        daily_models.configure(app, path=config)
    config.write_text(json.dumps({"mode": "C", "qwen": "a"}))
    with pytest.raises(ValueError, match="glimmer"):
        daily_models.configure(app, path=config)
    config.write_text(json.dumps(
        {"mode": "Z", "qwen": "a", "glimmer": "b",
         "context": 8192, "tokens": [1024, 1024]}))
    with pytest.raises(ValueError, match="mode"):
        daily_models.configure(app, path=config)


def test_resources_sanitize_wrong_types():
    values = sanitize_budget({"cpu_target": "fast", "ram_limit_gib": 10**9,
                              "token_budget": 2048.0, "unknown": 1})
    assert values["cpu_target"] == 70
    assert values["ram_limit_gib"] == 1024
    assert values["token_budget"] == 2048
    assert sanitize_budget("nonsense")["cpu_target"] == 70
    store = SimpleNamespace(
        get=lambda *a: {"mode": "BOGUS", "custom": {"cpu_target": "x"}},
        size=lambda: 0, path=Path("/tmp/eva.db"))
    resources = Resources.__new__(Resources)
    resources.store = store
    assert resources.mode == "AUTO"
    resources.telemetry = {"ram_total_gib": 16}
    assert resources.configured_budget().cpu_target == 70


# --- observation feed ----------------------------------------------------

def test_reasoning_before_observation_is_distinguishable():
    feed = observation_feed.Feed()
    feed.publish("reasoning_delta", {"request_id": "r1", "text": "secret"})
    records, _, _ = feed.read(0)
    assert [(kind, data.get("reason")) for _, _, kind, data in records] == [
        ("reasoning_unobserved", "queued_before_observation")]
    assert "secret" not in json.dumps(records)
    # Once per request, not per delta.
    feed.publish("reasoning_delta", {"request_id": "r1", "text": "more"})
    assert len(feed.read(0)[0]) == 1


# --- diagnostics ----------------------------------------------------------

def make_diag_db(path):
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE operational (id TEXT PRIMARY KEY, "
                "body TEXT NOT NULL, updated TEXT NOT NULL)")
    rows = [
        ("s1", {"kind": "cognition_session", "state": "done",
                "journal": [{"kind": "retrieval", "status": "ok",
                             "at": "2026-12-24T00:00:00+00:00",
                             "search": {"matches": 1,
                                        "term_feedback": {
                                            "best_window_term_count": "x",
                                            "term_count": None}}},
                            {"kind": "method_failure", "status": "x",
                             "at": "2026-12-24T00:00:00+00:00",
                             "detail": "not-a-list",
                             "search_error": "not-a-dict"}]}),
        ("s0", {"kind": "cognition_session", "state": "done",
                "journal": [{"kind": "retrieval", "status": "ok",
                             "at": "2026-01-01T00:00:00+00:00"}]}),
        ("h1", {"kind": "session_input_history",
                "at": "2026-12-24T00:00:00+00:00",
                "session_id": ["unhashable"], "reason_call": 1,
                "input_audit": "not-a-dict"}),
        ("daily-evaluation-exposure",
         {"status": "unavailable",
          "reason": "evaluation_exposure_incomplete:wire_unavailable"}),
        ("broken", None),
    ]
    for key, body in rows:
        con.execute("INSERT INTO operational VALUES (?,?,?)",
                    (key, "not json" if body is None else json.dumps(body),
                     "2026-12-24"))
    con.commit()
    con.close()


def test_diagnostics_window_exposure_and_broken_records(tmp_path):
    diag = load_diagnostics()
    db = tmp_path / "eva?#.db"
    make_diag_db(db)
    report = diag.aggregate_db(str(db), since="2026-12-01")
    assert report["sessions"] == 1
    assert report["sessions_total"] == 2
    assert report["exposure_incomplete_reason"]
    assert report["broken_records"]["operational_unparseable"] == 1
    assert report["scope"]["current_state_snapshot"]
    with pytest.raises(ValueError, match="--since"):
        diag.aggregate_db(str(db), since="not-a-date")
    with pytest.raises(FileNotFoundError):
        diag.aggregate_db(str(tmp_path / "missing.db"))


def test_diagnostics_missing_table_and_out_overwrite(tmp_path):
    diag = load_diagnostics()
    db = tmp_path / "empty.db"
    sqlite3.connect(db).close()
    report = diag.aggregate_db(str(db))
    assert report["missing_tables"] == ["operational"]
    out = tmp_path / "report.json"
    out.write_text("keep me")
    assert diag.main([str(db), "--out", str(out)]) == 2
    assert out.read_text() == "keep me"
    assert diag.main([str(db), "--out", str(out), "--force"]) == 0
    assert json.loads(out.read_text())["db"]["missing_tables"]


def test_diagnostics_dsl_broken_ast(tmp_path):
    diag = load_diagnostics()
    db = tmp_path / "dsl.db"
    con = sqlite3.connect(db)
    for table in ("learning_results", "evolution_candidates", "experiments",
                  "skills", "genomes", "operational", "improvement_methods"):
        con.execute(f"CREATE TABLE {table} (id TEXT PRIMARY KEY, "
                    "body TEXT NOT NULL, updated TEXT NOT NULL)")
    con.execute("INSERT INTO skills VALUES ('s1', ?, '2026-12-24')",
                (json.dumps({"executable_representation":
                             {"ast": {"op": "call", "args": "not-a-list"}}}),))
    con.execute("INSERT INTO learning_results VALUES ('l1', ?, '2026-12-24')",
                (json.dumps({"status": "rejected", "reason": ["x"],
                             "recorded_at": "2026-12-24"}),))
    con.commit()
    con.close()
    report = diag.aggregate_dsl(str(db), since="2026-12-01")
    assert report["episodes"]["total"] == 1
    assert report["scope"]["windowed"]


# --- GUI wiring (string-pinned; Qt exercised by existing GUI tests) ------

def test_gui_startup_snapshot_and_hidden_guards():
    gui = read("work/EVA/eva/gui/__init__.py")
    assert "startup_failed" in gui
    assert "snapshot_backoff_until" in gui
    assert "画面更新が止まっています" in gui
    assert "_last_hidden_refresh" in gui
    assert "モデル未接続（再接続試行中）" in gui
    assert "settings_dirty" in gui
    assert "応答生成に失敗" in gui
    assert "voice_last" in gui
    mascot = read("work/EVA/eva/gui/desktop_mascot.py")
    assert "_clamp_to_screen" in mascot
    assert "pending_text" in mascot
    assert "show_voice_result" in mascot
    archive = read("work/EVA/eva/gui/archive_inspection.py")
    assert "_timed_out" in archive
    observation = read("work/EVA/eva/gui/observation.py")
    assert "sample_error" in observation
    assert "reasoning_unobserved" in observation
