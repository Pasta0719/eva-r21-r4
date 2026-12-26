"""Lifecycle record: why EVA started, stopped, or vanished.

Real machine, repeatedly (2026-12-27 04:44 stop / 04:47 restart):
EVA stopped and came back with no crash record and no way to tell
afterwards whether the stop file, the GUI, Windows power/sleep, a
hang, or a forced kill did it.  These tests pin the append-only
record and the previous-exit classification that answer that.
"""
import json
import os

import pytest

from eva.daily import Daily
from eva.lifecycle import (REASON_NOT_PROVIDED_TEXT, LifecycleLog,
                           classify_previous, normalize_stop_reason,
                           record_start, windows_events)


def _run(log, instance, events):
    for event, kwargs in events:
        assert log.record(event, instance=instance, **kwargs)


def test_clean_stop_file_exit_is_classified_with_route_and_reason(tmp_path):
    log = LifecycleLog(tmp_path, "inst-1")
    _run(log, "inst-1", [
        ("start", {"route": "daily_gui"}),
        ("heartbeat", {}),
        ("stop_requested", {"route": "stop_file", "reason": "update",
                            "source": "owner@pc (Stop-Daily.ps1)"}),
        ("shutdown_completed", {"detail": {"complete": True}}),
        ("exit_completed", {"detail": {"exit_code": 0}}),
    ])
    previous = classify_previous(log.read(), current_instance="inst-2")
    assert previous["classification"] == "clean"
    assert previous["stop_route"] == "stop_file"
    assert previous["stop_reason"] == "update"
    assert previous["stop_reason_status"] == "provided"
    assert previous["exit_code"] == 0
    # Append-only: every line is still there, in order.
    lines = (tmp_path / "lifecycle.jsonl").read_text(
        encoding="utf-8").splitlines()
    assert [json.loads(line)["event"] for line in lines] == [
        "start", "heartbeat", "stop_requested", "shutdown_completed",
        "exit_completed"]


def test_vanished_without_stop_request_is_unclean(tmp_path):
    log = LifecycleLog(tmp_path, "inst-1")
    _run(log, "inst-1", [("start", {"route": "daily_gui"}),
                         ("heartbeat", {})])
    previous = classify_previous(log.read(), current_instance="inst-2")
    assert previous["classification"] == "unclean_no_stop_request"
    assert previous["stop_route"] is None
    assert previous["last_alive_at"] >= previous["started_at"]


def test_status_timestamp_tightens_last_alive(tmp_path):
    log = LifecycleLog(tmp_path, "inst-1")
    _run(log, "inst-1", [("start", {"route": "daily_gui"})])
    started = log.read()[0]["at"]
    later = "2999-01-01T00:00:00+00:00"
    assert later > started
    previous = classify_previous(log.read(), current_instance="inst-2",
                                 status_at=later)
    assert previous["last_alive_at"] == later
    # A status timestamp from before this run started is not trusted.
    previous = classify_previous(log.read(), current_instance="inst-2",
                                 status_at="2000-01-01T00:00:00+00:00")
    assert previous["last_alive_at"] == started


def test_stop_without_exit_is_shutdown_incomplete(tmp_path):
    # Hung during shutdown, or killed while stopping: the request
    # landed, the exit never did.
    log = LifecycleLog(tmp_path, "inst-1")
    _run(log, "inst-1", [
        ("start", {"route": "daily_gui"}),
        ("stop_requested", {"route": "gui_quit"}),
    ])
    previous = classify_previous(log.read(), current_instance="inst-2")
    assert previous["classification"] == "shutdown_incomplete"
    assert previous["stop_route"] == "gui_quit"


def test_force_close_exit_without_shutdown_complete(tmp_path):
    log = LifecycleLog(tmp_path, "inst-1")
    _run(log, "inst-1", [
        ("start", {"route": "daily_gui"}),
        ("stop_requested", {"route": "gui_close"}),
        ("stop_requested", {"route": "gui_force_close",
                            "reason": "closed again while saving"}),
        ("exit_completed", {"detail": {"exit_code": 0}}),
    ])
    previous = classify_previous(log.read(), current_instance="inst-2")
    assert previous["classification"] == "exit_without_shutdown_complete"
    assert previous["stop_route"] == "gui_force_close"


def test_incomplete_shutdown_line_does_not_count_as_clean(tmp_path):
    log = LifecycleLog(tmp_path, "inst-1")
    _run(log, "inst-1", [
        ("start", {"route": "daily_gui"}),
        ("stop_requested", {"route": "gui_quit"}),
        ("shutdown_completed",
         {"detail": {"complete": False, "errors": ["close:TimeoutError"]}}),
        ("exit_completed", {"detail": {"exit_code": 1}}),
    ])
    previous = classify_previous(log.read(), current_instance="inst-2")
    assert previous["classification"] == "exit_without_shutdown_complete"
    assert previous["shutdown_completed"] is False


def test_startup_failed_and_bridge_died(tmp_path):
    log = LifecycleLog(tmp_path, "inst-1")
    _run(log, "inst-1", [
        ("start", {"route": "daily_gui"}),
        ("startup_failed", {"route": "bridge_startup",
                            "reason": "RuntimeError: boom"}),
        ("exit_completed", {"detail": {"exit_code": 0}}),
    ])
    previous = classify_previous(log.read(), current_instance="inst-2")
    assert previous["classification"] == "startup_failed"
    assert previous["failure_reason"] == "RuntimeError: boom"

    log = LifecycleLog(tmp_path / "b", "inst-1")
    _run(log, "inst-1", [
        ("start", {"route": "daily_gui"}),
        ("bridge_died", {"route": "bridge_thread"}),
        ("shutdown_completed", {"detail": {"complete": True}}),
        ("exit_completed", {"detail": {"exit_code": 0}}),
    ])
    previous = classify_previous(log.read(), current_instance="inst-2")
    assert previous["classification"] == "bridge_died"


def test_no_previous_and_current_instance_ignored(tmp_path):
    log = LifecycleLog(tmp_path, "inst-1")
    assert classify_previous([], current_instance="inst-1")[
        "classification"] == "no_previous"
    _run(log, "inst-1", [("start", {"route": "daily_gui"})])
    # The running instance is not its own previous exit.
    assert classify_previous(log.read(), current_instance="inst-1")[
        "classification"] == "no_previous"


def test_torn_lines_skipped_and_record_never_raises(tmp_path):
    log = LifecycleLog(tmp_path, "inst-1")
    _run(log, "inst-1", [("start", {"route": "daily_gui"})])
    with (tmp_path / "lifecycle.jsonl").open("a", encoding="utf-8") as fh:
        fh.write('{"format": "eva-lifecycle/1", "event": "stop_req\n')
        fh.write("not json at all\n")
    assert [row["event"] for row in log.read()] == ["start"]
    # An unwritable profile must not stop EVA starting/stopping.
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    assert LifecycleLog(blocker / "sub", "i").record("start") is False


def test_heartbeat_is_throttled(tmp_path):
    log = LifecycleLog(tmp_path, "inst-1")
    assert log.heartbeat(monotonic=1000.) is True
    assert log.heartbeat(monotonic=1001.) is False
    assert log.heartbeat(monotonic=1000. + 301.) is True
    assert [row["event"] for row in log.read()] == ["heartbeat"] * 2


def test_windows_events_parses_single_and_many_rows():
    one = json.dumps({"id": 41, "provider": "Microsoft-Windows-Kernel-Power",
                      "at": "2026-12-27T04:44:00+00:00", "message": "x"})
    result = windows_events("2026-12-27T04:00:00+00:00",
                            "2026-12-27T05:00:00+00:00",
                            runner=lambda argv: one)
    assert result["status"] == "ok"
    assert [event["id"] for event in result["events"]] == [41]

    many = json.dumps([
        {"id": 6008, "provider": "EventLog",
         "at": "2026-12-27T04:47:00+00:00", "message": "unexpected"},
        {"id": 42, "provider": "Microsoft-Windows-Kernel-Power",
         "at": "2026-12-27T04:44:00+00:00", "message": "sleep"}])
    seen = {}

    def runner(argv):
        seen["argv"] = argv
        return many

    result = windows_events("2026-12-27T04:00:00+00:00",
                            "2026-12-27T05:00:00+00:00", runner=runner)
    # Sorted by time; the query names the power/sleep event IDs.
    assert [event["id"] for event in result["events"]] == [42, 6008]
    script = seen["argv"][-1]
    assert "Get-WinEvent" in script and "41" in script and "6008" in script


def test_windows_events_failure_never_raises():
    def boom(argv):
        raise TimeoutError("slow")

    result = windows_events("2026-12-27T04:00:00+00:00", runner=boom)
    assert result["status"] == "query_failed" and result["events"] == []
    result = windows_events("2026-12-27T04:00:00+00:00",
                            runner=lambda argv: "not json")
    assert result["status"] == "query_failed"
    assert windows_events(None, runner=lambda argv: "[]")["status"] == \
        "no_window"
    if os.name != "nt":
        assert windows_events("2026-12-27T04:00:00+00:00")["status"] == \
            "not_windows"


def test_record_start_classifies_previous_and_cross_checks(tmp_path):
    first = LifecycleLog(tmp_path, "inst-1")
    previous = record_start(first, route="daily_gui", background=False,
                            windows_runner=lambda argv: "[]")
    assert previous["classification"] == "no_previous"
    # First start writes only its own start line, no cross-check.
    assert [row["event"] for row in first.read()] == ["start"]

    second = LifecycleLog(tmp_path, "inst-2")
    fake = json.dumps([{"id": 41, "provider": "Kernel-Power",
                        "at": "2026-12-27T04:44:00+00:00",
                        "message": "rebooted without clean shutdown"}])
    previous = record_start(second, route="daily_gui", background=False,
                            windows_runner=lambda argv: fake)
    assert previous["classification"] == "unclean_no_stop_request"
    rows = second.read()
    assert [row["event"] for row in rows] == [
        "start", "previous_exit", "start", "windows_events"]
    assert rows[1]["detail"]["classification"] == \
        "unclean_no_stop_request"
    assert rows[3]["instance"] == "inst-1"
    assert rows[3]["detail"]["events"][0]["id"] == 41


def test_daily_stop_request_carries_reason(tmp_path):
    daily = object.__new__(Daily)
    daily.directory = tmp_path
    daily.instance = "inst-1"
    (tmp_path / "daily-stop.json").write_text(json.dumps(
        {"instance": "inst-1", "reason": "update",
         "requested_by": "owner@pc (Stop-Daily.ps1)"}), encoding="utf-8")
    request = daily.stop_request()
    assert request["reason"] == "update"
    assert daily.stopped_requested() is True
    (tmp_path / "daily-stop.json").write_text(
        json.dumps({"instance": "someone-else"}), encoding="utf-8")
    assert daily.stop_request() is None
    assert daily.stopped_requested() is False


def test_stop_file_without_reason_records_not_provided(tmp_path):
    # -Reason omitted (or blank): the stop still records, and the
    # record says the reason was not given instead of blank.
    for index, reason in enumerate((None, "", "   ")):
        log = LifecycleLog(tmp_path / str(index), "inst-1")
        _run(log, "inst-1", [
            ("start", {"route": "daily_gui"}),
            ("stop_requested", {"route": "stop_file", "reason": reason,
                                "source": "owner@pc (Stop-Daily.ps1)"}),
            ("shutdown_completed", {"detail": {"complete": True}}),
            ("exit_completed", {"detail": {"exit_code": 0}}),
        ])
        row = [r for r in log.read()
               if r["event"] == "stop_requested"][0]
        assert row["reason"] == REASON_NOT_PROVIDED_TEXT
        assert row["reason_status"] == "not_provided"
        previous = classify_previous(log.read(),
                                     current_instance="inst-2")
        assert previous["classification"] == "clean"
        assert previous["stop_reason"] == REASON_NOT_PROVIDED_TEXT
        assert previous["stop_reason_status"] == "not_provided"


def test_gui_routes_record_distinct_observed_reasons(tmp_path):
    # Tray quit, window close and startup failure: three routes,
    # three distinguishable observed-fact reasons, none blank and
    # none pretending a motive was supplied.
    cases = [
        ({"route": "gui_quit", "source": "tray_menu"},
         "トレイから終了が選ばれた"),
        ({"route": "gui_close", "source": "window_close"},
         "ウィンドウが閉じられた"),
        ({"route": "startup_failed", "source": "bridge_startup",
          "reason": "起動失敗のため終了した: RuntimeError: boom",
          "reason_status": "observed"},
         "起動失敗のため終了した: RuntimeError: boom"),
        ({"route": "gui_force_close", "source": "window_close"},
         "保存中に再度閉じられたため、保存を待たずに終了が選ばれた"),
        ({"route": "headless_duration"},
         "指定された実行時間が終わったため終了した"),
        ({"route": "keyboard_interrupt"},
         "Ctrl+C（KeyboardInterrupt）で中断された"),
        ({"route": "qt_about_to_quit", "source": "qt"}, None),
    ]
    reasons = set()
    for index, (kwargs, expected) in enumerate(cases):
        log = LifecycleLog(tmp_path / str(index), "inst-1")
        _run(log, "inst-1", [("start", {"route": "daily_gui"}),
                             ("stop_requested", kwargs)])
        row = log.read()[-1]
        assert row["reason"] and row["reason_status"] == "observed"
        if expected is not None:
            assert row["reason"] == expected
        reasons.add(row["reason"])
        previous = classify_previous(log.read(),
                                     current_instance="inst-2")
        assert previous["stop_reason"] == row["reason"]
        assert previous["stop_reason_status"] == "observed"
    assert len(reasons) == len(cases)
    # The Qt fallback must not assert an external cause.
    assert any("外部要因かは未確定" in reason for reason in reasons)


def test_legacy_blank_reasons_classify_non_empty(tmp_path):
    # Lines written before reason_status existed: PowerShell wrote
    # reason:"" for an omitted -Reason, Python omitted the field
    # for GUI routes, and a startup failure fell through to the
    # Qt fallback recorded as external.  Classification must give
    # each a non-empty reason with the right status.
    def legacy(name, rows):
        directory = tmp_path / name
        directory.mkdir()
        with (directory / "lifecycle.jsonl").open(
                "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(
                    {"format": "eva-lifecycle/1",
                     "at": "2026-12-27T05:43:00+00:00",
                     "instance": "inst-1", **row},
                    ensure_ascii=False) + "\n")
        return classify_previous(
            LifecycleLog(directory, "inst-2").read(),
            current_instance="inst-2")

    previous = legacy("ps-blank", [
        {"event": "start", "route": "daily_gui"},
        {"event": "stop_requested", "route": "stop_file",
         "reason": "", "source": "owner@pc (Stop-Daily.ps1)"},
        {"event": "shutdown_completed",
         "detail": {"complete": True}},
        {"event": "exit_completed", "detail": {"exit_code": 0}},
    ])
    assert previous["stop_reason"] == REASON_NOT_PROVIDED_TEXT
    assert previous["stop_reason_status"] == "not_provided"

    previous = legacy("gui-omitted", [
        {"event": "start", "route": "daily_gui"},
        {"event": "stop_requested", "route": "gui_quit"},
    ])
    assert previous["stop_reason"] == "画面から終了が選ばれた"
    assert previous["stop_reason_status"] == "observed"

    previous = legacy("startup-as-external", [
        {"event": "start", "route": "daily_gui"},
        {"event": "startup_failed", "route": "bridge_startup",
         "reason": "RuntimeError: boom"},
        {"event": "stop_requested", "route": "qt_about_to_quit",
         "source": "external"},
        {"event": "exit_completed", "detail": {"exit_code": 0}},
    ])
    assert previous["classification"] == "startup_failed"
    assert previous["stop_reason"] == \
        "起動失敗のため終了した: RuntimeError: boom"
    assert previous["stop_reason_status"] == "observed"

    previous = legacy("vanished", [
        {"event": "start", "route": "daily_gui"},
        {"event": "heartbeat"},
    ])
    assert previous["classification"] == "unclean_no_stop_request"
    assert previous["stop_reason"]  # says no request was recorded
    assert "停止要求の記録なし" in previous["stop_reason"]
    assert previous["stop_reason_status"] == "not_recorded"


def test_record_start_previous_exit_reason_never_blank(tmp_path):
    first = LifecycleLog(tmp_path, "inst-1")
    _run(first, "inst-1", [
        ("start", {"route": "daily_gui"}),
        ("stop_requested", {"route": "stop_file", "reason": ""}),
        ("shutdown_completed", {"detail": {"complete": True}}),
        ("exit_completed", {"detail": {"exit_code": 0}}),
    ])
    second = LifecycleLog(tmp_path, "inst-2")
    previous = record_start(second, route="daily_gui",
                            background=False,
                            windows_runner=lambda argv: "[]")
    assert previous["stop_reason"] == REASON_NOT_PROVIDED_TEXT
    row = [r for r in second.read()
           if r["event"] == "previous_exit"][0]
    assert row["reason"] == REASON_NOT_PROVIDED_TEXT
    assert row["reason_status"] == "not_provided"
    assert row["detail"]["stop_reason"] == REASON_NOT_PROVIDED_TEXT


def test_normalize_stop_reason_never_blank():
    for route in ("stop_file", "gui_quit", "gui_close",
                  "gui_force_close", "startup_failed",
                  "qt_about_to_quit", "headless_duration",
                  "keyboard_interrupt", "bridge_thread",
                  "some_future_route", None):
        text, status = normalize_stop_reason(route, "")
        assert text.strip() and status in (
            "provided", "not_provided", "observed", "not_recorded")


def test_powershell_entry_points_record_lifecycle():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    stop = open(os.path.join(root, "work/EVA/Stop-Daily.ps1"),
                encoding="utf-8").read()
    # Windows PowerShell 5.1 decodes a BOM-less .ps1 as the legacy
    # ANSI code page, so the Japanese strings below corrupt the
    # parse.  The file must keep its UTF-8 BOM.
    raw = open(os.path.join(root, "work/EVA/Stop-Daily.ps1"), "rb").read()
    assert raw.startswith(b"\xef\xbb\xbf")
    # -Reason stays optional (a missing reason must never block a
    # stop) but the procedure in the header requires passing it,
    # and omitting it records not_provided, never a blank reason.
    assert '[string]$Reason = ""' in stop
    assert "Mandatory" not in stop
    assert "-Reason '再起動のため（修正反映）'" in stop
    assert "not_provided" in stop and "reason_status" in stop
    assert REASON_NOT_PROVIDED_TEXT in stop
    assert "reason = $recordedReason" in stop
    assert "reason = $Reason" not in stop
    # Caller detail separates an SSH stop from a console stop.
    assert "ssh_session" in stop and "parent_process" in stop
    assert "lifecycle.jsonl" in stop and "stop_requested" in stop
    # The restart procedure documents carry -Reason as the
    # required form.
    for doc in ("DAILY-OPERATOR-JA.md", "INTEGRATED-START-JA.md"):
        text = open(os.path.join(root, doc), encoding="utf-8").read()
        assert "Stop-Daily.ps1 -Reason" in text, doc
    start = open(os.path.join(root, "work/EVA/Start-Daily.ps1"),
                 encoding="utf-8").read()
    assert "start_requested" in start and "launcher_exit" in start
    status = open(os.path.join(root, "work/EVA/Status-Daily.ps1"),
                  encoding="utf-8").read()
    assert "previous_exit" in status and "lifecycle_tail" in status


def test_gui_quit_records_route_and_ignores_action_bool(tmp_path):
    # Headless runners may have the PySide6 wheel but no libEGL,
    # and then eva.gui cannot import at all; skip only for that.
    try:
        from eva.gui import Window
    except ImportError as exc:
        pytest.skip(f"eva.gui unimportable here: {exc}")

    window = Window.__new__(Window)
    window.lifecycle = LifecycleLog(tmp_path, "inst-1")
    window._stop_recorded = False
    window.really_closing = False
    window.close = lambda: True
    # QAction.triggered passes its checked bool positionally; it
    # must not become the recorded route.
    window._quit(False)
    window._quit(route="stop_file")  # once-only: no second line
    rows = window.lifecycle.read()
    assert [(row["event"], row["route"]) for row in rows] == [
        ("stop_requested", "gui_quit")]
    assert rows[0]["reason"] == "画面から終了が選ばれた"
    assert rows[0]["reason_status"] == "observed"

    # Tray quit, window close and startup failure through the
    # window's own recording path stay distinguishable by reason.
    seen = {}
    for name, act in (
            ("tray", lambda w: w._quit(source="tray_menu")),
            ("close", lambda w: w._request_stop(
                "gui_close", source="window_close")),
            ("startup", lambda w: w._request_stop(
                "startup_failed",
                reason="起動失敗のため終了した: RuntimeError: boom",
                reason_status="observed", source="bridge_startup"))):
        window = Window.__new__(Window)
        window.lifecycle = LifecycleLog(tmp_path / name, "inst-1")
        window._stop_recorded = False
        window.really_closing = False
        window.close = lambda: True
        act(window)
        row = window.lifecycle.read()[0]
        assert row["reason"] and row["reason_status"] == "observed"
        seen[name] = row["reason"]
    assert seen == {
        "tray": "トレイから終了が選ばれた",
        "close": "ウィンドウが閉じられた",
        "startup": "起動失敗のため終了した: RuntimeError: boom"}

    # A stop file without -Reason reaches the log as not_provided
    # with its caller detail, and still quits the window.
    window = Window.__new__(Window)
    window.lifecycle = LifecycleLog(tmp_path / "stopfile", "inst-1")
    window._stop_recorded = False
    window.really_closing = False
    closed = []
    window.close = lambda: closed.append(True)
    window.daily = type("DailyStub", (), {"stop_request": lambda self: {
        "instance": "inst-1", "reason": REASON_NOT_PROVIDED_TEXT,
        "reason_status": "not_provided",
        "requested_by": "owner@pc (Stop-Daily.ps1)",
        "caller": {"ssh_session": True,
                   "parent_process": "sshd.exe"}}})()
    window._external_stop()
    assert closed == [True]
    row = window.lifecycle.read()[0]
    assert row["route"] == "stop_file"
    assert row["reason"] == REASON_NOT_PROVIDED_TEXT
    assert row["reason_status"] == "not_provided"
    assert row["detail"]["caller"]["ssh_session"] is True
