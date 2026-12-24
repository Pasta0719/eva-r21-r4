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
    assert "Resolve-FromRepo" in start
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
    # The wrappers restart forever with backoff; the task-level count
    # is a backstop and must not expire after ~40 minutes.
    assert "-RestartCount 999" in register
    assert "-RestartCount 20" not in register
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
    # No backup here: EVA.close() takes the single final backup after
    # daily.close() returns.  Backing up in both rotated the backup
    # generations twice per shutdown and destroyed the .1 copy.
    assert backed == []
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
    assert "EVA内部の処理が止まっています" in gui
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


# --- degradation fixes: lock / backup / GUI / entry points --------------

def test_stale_lock_only_removable_for_dead_pid_on_this_host():
    from eva.__main__ import stale_lock_removable
    dead = lambda pid: False
    alive = lambda pid: True
    assert stale_lock_removable(4242, "MYPC", local_hostname="mypc",
                                 pid_exists=dead)
    # FQDN vs short form of the same host still matches.
    assert stale_lock_removable(4242, "mypc.local", local_hostname="MYPC",
                                 pid_exists=dead)
    # Another host's lock (shared profile folder): never remove, even
    # though the pid means nothing locally.
    assert not stale_lock_removable(4242, "OTHERPC",
                                     local_hostname="mypc", pid_exists=dead)
    assert not stale_lock_removable(4242, "mypc", local_hostname="mypc",
                                     pid_exists=alive)
    assert not stale_lock_removable(4242, "", local_hostname="mypc",
                                     pid_exists=dead)
    main = read("work/EVA/eva/__main__.py")
    # Qt's timed stale detection stays off; removal is the explicit
    # dead-pid + same-host check above.
    assert "lock.setStaleLockTime(0)" in main
    assert "setStaleLockTime(30_000)" not in main
    assert "stale_lock_removable(pid, hostname)" in main


def test_shutdown_backup_happens_exactly_once_in_app_close():
    app = read("work/EVA/eva/app.py")
    daily = read("work/EVA/eva/daily.py")
    # The single final backup lives in EVA.close(), unconditional on
    # the daily step's success, after the checkpoint.
    assert app.count('sync_step("daily_backup"') == 1
    assert app.index('sync_step("checkpoint"') < \
        app.index('sync_step("daily_backup"')
    close_body = daily[daily.index("async def close"):]
    assert "self.backup(app)" not in close_body


def _qt_app():
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtWidgets", reason="Qt GUI tests need PySide6")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_mascot_plain_show_restarts_frame_timer():
    _qt_app()
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QWidget
    from eva.gui.desktop_mascot import DesktopMascot
    mascot = DesktopMascot.__new__(DesktopMascot)
    QWidget.__init__(mascot)
    mascot.frames = QTimer(mascot)
    mascot.frames.timeout.connect(mascot.update)
    try:
        mascot.show()  # plain show(), not show_desktop()
        assert mascot.frames.isActive()
        assert mascot.frames.interval() == 33
        mascot.hide()
        assert not mascot.frames.isActive()
        mascot.show()
        assert mascot.frames.isActive()
    finally:
        mascot.hide()
        mascot.deleteLater()


def _bare_window():
    _qt_app()
    from PySide6.QtWidgets import QMainWindow
    from eva.gui import Window
    window = Window.__new__(Window)
    QMainWindow.__init__(window)
    return window


def test_snapshot_success_reenables_mascot_even_if_entry_enabled():
    window = _bare_window()
    ready = []
    window.really_closing = False
    window.startup_failed = False
    window.data = {}
    window.synced = True
    window._memory_revision = None
    window._last_known_memory_revision = None
    window._memory_dialogs = {}
    window.observer = None
    window._paint_error_signature = None
    window.snapshot_failures = 0
    window.snapshot_hung = False
    window.refreshing = True
    window.daily = object()
    window.entry = SimpleNamespace(isEnabled=lambda: True)
    window.desktop_mascot = SimpleNamespace(
        set_ready=lambda enabled: ready.append(enabled))
    window.chat_inflight = set()
    window._speech_cursor = 0
    window._paint = lambda data: None
    window._invalidate_memory_caches = lambda: None
    window._stop_speech = lambda: None
    data = {"identity": {"id": "x"}, "genome": {"generation": 1},
            "settings": {"voice_auto": False}, "speech_sequence": 0}
    assert window._apply_snapshot(data) is True
    # The hang guard had disabled the mascot; the late snapshot must
    # bring it back even though the entry never toggled.
    assert ready == [True]
    window.deleteLater()


def _settings_window():
    window = _bare_window()
    window.settings_dirty = False
    window._settings_loaded = False
    window._settings_programmatic = False

    def control():
        state = {"checked": False}
        def set_checked(value):
            if state["checked"] != value:
                state["checked"] = value
                window._mark_settings_dirty()  # simulate toggled signal
        return SimpleNamespace(isChecked=lambda: state["checked"],
                               setChecked=set_checked)
    window.settings_checks = {"background_enabled": control(),
                              "tray": control()}
    window.forecast_record = control()
    window.forecast_review = SimpleNamespace(
        setEnabled=lambda value: None, setChecked=lambda value: None)
    window.notice_interval = SimpleNamespace(setValue=lambda value: None)
    window.notice_style = SimpleNamespace(
        findData=lambda value: 0, setCurrentIndex=lambda value: None)
    window.web_arxiv = control()
    window.web_contact = SimpleNamespace(setText=lambda value: None)
    window.data = {
        "settings": {"background_enabled": True, "tray": False,
                     "notification_interval": 60,
                     "notification_style": "chat"},
        "permissions": {"web": {"enabled": False, "arxiv": False,
                                "wikimedia_contact": ""}}}
    return window


def test_settings_first_load_runs_even_when_dirty():
    window = _settings_window()
    window.settings_dirty = True  # raised before the first snapshot
    window._load_settings()
    assert window.settings_checks["background_enabled"].isChecked()
    assert window.settings_dirty is False
    assert window._settings_loaded is True
    # Later loads still respect unsaved edits.
    window.settings_dirty = True
    window.data["settings"]["background_enabled"] = False
    window._load_settings()
    assert window.settings_checks["background_enabled"].isChecked()
    window.deleteLater()


def test_pause_button_programmatic_change_does_not_dirty_settings():
    window = _settings_window()
    window.synced = True
    sent = []
    window._send = lambda name, fn: sent.append(name)
    window._pause()
    assert sent == ["pause"]
    assert window.settings_checks["background_enabled"].isChecked() is False
    assert window.settings_dirty is False
    # A genuine user edit still dirties.
    window._mark_settings_dirty()
    assert window.settings_dirty is True
    window.deleteLater()


def test_notice_refresh_bypasses_hidden_gate():
    import time as time_module
    window = _bare_window()
    window.really_closing = False
    window.startup_failed = False
    window.refreshing = False
    window.snapshot_started_at = None
    window.snapshot_hung = False
    # Both gates closed: backoff running and hidden heartbeat fresh.
    window.snapshot_backoff_until = time_module.monotonic() + 60
    window._last_hidden_refresh = time_module.monotonic()
    window.desktop_mascot = None
    window.observer = None
    calls = []
    window.bridge = SimpleNamespace(
        _snapshot=lambda app: None,
        call=lambda name, fn: calls.append(name) or True)
    window._refresh()
    assert calls == []
    window.chat_inflight = set()
    window.data = {"settings": {"notification_style": "silent"}}
    window._notice(None)
    assert calls == ["snapshot"]
    assert window.refreshing is True
    window.deleteLater()


# --- PowerShell entry points (string + balance checks; no PS runtime) ---

PS_ENTRIES = (
    "Start-Desktop-EVA.ps1",
    "work/EVA/Setup-Daily.ps1",
    "work/EVA/Setup.ps1",
    "work/EVA/Start-Daily.ps1",
    "work/EVA/Status-Daily.ps1",
    "work/EVA/Stop-Daily.ps1",
    "work/operator/Register-Supply.ps1",
    "work/operator/Review-Supply.ps1",
    "work/operator/Start-Reviewer.ps1",
    "work/operator/Start-SelfRewrite.ps1",
    "work/operator/Start-Supply.ps1",
    "work/operator/Status-Supply.ps1",
    "work/operator/Stop-Supply.ps1",
)


def _ps_balance_ok(text):
    pairs = {")": "(", "]": "[", "}": "{"}
    stack = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "#":
            while i < len(text) and text[i] != "\n":
                i += 1
            continue
        if ch in "'\"":
            quote = ch
            i += 1
            while i < len(text):
                if quote == '"' and text[i] == "`":
                    i += 2
                    continue
                if text[i] == quote:
                    if quote == "'" and text[i + 1:i + 2] == "'":
                        i += 2
                        continue
                    break
                i += 1
            i += 1
            continue
        if ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack[-1] != pairs[ch]:
                return False
            stack.pop()
        i += 1
    return not stack


def test_powershell_entries_balance_and_repo_relative_rule():
    for rel in PS_ENTRIES:
        text = read(rel)
        assert _ps_balance_ok(text), rel
        # One rule everywhere, stated in each script.
        assert "repository root" in text, rel
        # No entry point resolves a user path against its own folder.
        for var in ("$Profile", "$Root", "$SelfRewriteRoot", "$Python"):
            assert f"Join-Path $PSScriptRoot {var}" not in text, (rel, var)
        # Resolved absolute paths are displayed.
        assert "target:" in text, rel
    start = read("work/EVA/Start-Daily.ps1")
    assert "Resolve-FromRepo" in start and "Resolve-FromScript" not in start
    # Default profile keeps its historical absolute location.
    assert 'Join-Path $PSScriptRoot "daily-profile"' in start
    stop_supply = read("work/operator/Stop-Supply.ps1")
    assert "[string]$Repo" in stop_supply


def test_model_wait_only_waits_for_mode_models_and_desktop_passes_it():
    start = read("work/EVA/Start-Daily.ps1")
    assert "'A' { @($dailyModels.qwen) }" in start
    assert "'B' { @($dailyModels.glimmer) }" in start
    assert "'C' { @($dailyModels.qwen, $dailyModels.glimmer) }" in start
    assert "'D' { @($dailyModels.qwen, $dailyModels.glimmer) }" in start
    assert "Ids = @($dailyModels.qwen, $dailyModels.glimmer)" not in start
    desktop = read("Start-Desktop-EVA.ps1")
    assert "[int]$ModelWaitSeconds = 60" in desktop
    assert "ModelWaitSeconds = $ModelWaitSeconds" in desktop


def test_missing_edge_warns_and_starts_anyway():
    start = read("work/EVA/Start-Daily.ps1")
    assert 'throw "Microsoft Edge' not in start
    assert 'Write-Warning "Microsoft Edge (msedge.exe) not found; EVA starts anyway' in start
    assert "waiting_provider" in start
    assert 'throw "Web provider dependency' not in start


def test_resident_wrappers_restart_forever_with_backoff():
    for rel in ("work/operator/Start-Supply.ps1",
                "work/operator/Start-Reviewer.ps1",
                "work/operator/Start-SelfRewrite.ps1"):
        text = read(rel)
        assert "while ($true)" in text, rel
        assert "wrapper: resident exited" in text, rel
        assert "[Math]::Min(900" in text, rel  # delay cap 15 minutes
        assert "if ($Once -or $code -eq 0) { exit $code }" in text, rel
    register = read("work/operator/Register-Supply.ps1")
    assert "-RestartCount 999" in register
    assert "New-TimeSpan -Minutes 5" in register


def test_status_supply_distinguishes_restart_waiting_from_fail():
    status = read("work/operator/Status-Supply.ps1")
    assert "WAITING:" in status
    assert "RESULT: WAITING" in status
    assert "restartScheduled" in status
    assert "Test-WrapperRestartWaiting" in status
    # Genuine failures still fail.
    assert "RESULT: FAIL" in status
    assert "supply resident process is dead" in status
