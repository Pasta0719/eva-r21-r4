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
from eva.lifecycle import (LifecycleLog, classify_previous, record_start,
                           windows_events)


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


def test_powershell_entry_points_record_lifecycle():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    stop = open(os.path.join(root, "work/EVA/Stop-Daily.ps1"),
                encoding="utf-8").read()
    assert "[string]$Reason" in stop
    assert "lifecycle.jsonl" in stop and "stop_requested" in stop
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
