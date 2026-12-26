"""Append-only lifecycle record: why did EVA start, stop, or vanish?

Real machine, repeatedly (most recently 2026-12-27 04:44 stop /
04:47 restart): EVA stopped and came back with no crash record and
no way to tell afterwards whether the stop file, the GUI, Windows
power/sleep, a hang, or a forced kill did it.  The daily-status.json
snapshot is overwritten every cycle, so it cannot answer that.

This module keeps one append-only JSONL file in the profile
(``lifecycle.jsonl``).  Every start, stop request (with its route:
stop file / GUI / daily loop / external), shutdown completion and
process exit is appended as one line and fsynced; nothing here ever
rewrites or truncates the file.  A periodic heartbeat bounds the
last-alive time, so the next start can classify the previous exit:

- ``clean``: stop requested, shutdown completed, exit completed.
- ``exit_without_shutdown_complete``: the process exited but the
  save/shutdown sequence never reported completion (force close).
- ``shutdown_incomplete``: a stop was requested but no exit ever
  completed -- hung during shutdown, or killed while stopping.
- ``unclean_no_stop_request``: started, then nothing -- forced
  kill, crash, or power loss.  The Windows event cross-check
  (below) separates power/sleep causes from a plain kill.
- ``startup_failed``: the start itself failed.
- ``no_previous`` / ``unknown``: nothing recorded / unreadable.

Stop reasons are never blank.  Every ``stop_requested`` line (and
``bridge_died`` / ``startup_failed`` / ``previous_exit``) carries
both ``reason`` (non-empty text) and ``reason_status``, written the
same way by Python and by Stop-Daily.ps1:

- ``provided``: the caller supplied the reason (Stop-Daily.ps1
  ``-Reason '...'``).  Omitting it never blocks the stop; see below.
- ``not_provided``: Stop-Daily.ps1 was called without ``-Reason``;
  the reason text says exactly that, so "no reason was given" is
  distinguishable from "the reason was not recorded".
- ``observed``: nobody was asked; the text is the observed fact of
  the route (tray quit chosen, window closed, startup failure,
  duration elapsed, ...), distinct per route.
- ``not_recorded``: no stop request exists at all (forced kill,
  crash, power loss); only ``previous_exit`` classification emits
  this, with text saying so.

An absent ``reason`` therefore means only "this event has no stop
reason" (start, heartbeat, ...) or a line written before this
scheme; classification re-derives the same non-empty reason and
status for those legacy lines from their route.  ``source`` names
where the request came from when known (tray menu, settings
button, the Stop-Daily caller); for the stop file the caller
detail (parent process, SSH session or local console) is recorded
as far as it can be observed, without claiming to identify the
person.

On Windows the next start also reads the System event log for the
previous run's window (Kernel-Power 41, unexpected shutdown 6008,
shutdown initiated 1074, clean shutdown 6006, sleep 42, resume 1,
...) and appends the matches, so a power or sleep cause is visible
next to EVA's own record.  That read is best-effort, time-bounded,
runs off the startup path, and can never stop EVA itself.  There
is deliberately no auto-restart here: this only makes the reason
knowable afterwards.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from datetime import datetime, timedelta, timezone

FORMAT = "eva-lifecycle/1"
FILENAME = "lifecycle.jsonl"
HEARTBEAT_SECONDS = 300.

# reason_status values; Stop-Daily.ps1 writes the same strings.
REASON_PROVIDED = "provided"
REASON_NOT_PROVIDED = "not_provided"
REASON_OBSERVED = "observed"
REASON_NOT_RECORDED = "not_recorded"
REASON_STATUSES = (REASON_PROVIDED, REASON_NOT_PROVIDED,
                   REASON_OBSERVED, REASON_NOT_RECORDED)

# The exact text Stop-Daily.ps1 records when -Reason is omitted.
# Keep the two in sync; tests pin both sides.
REASON_NOT_PROVIDED_TEXT = \
    "理由未指定でStop-Daily.ps1が呼ばれた（-Reason未指定）"

# Observed-fact reason per stop route: routes where nobody can be
# asked why still say what was seen happen, and each route's text
# differs so the routes stay distinguishable by reason alone.
OBSERVED_STOP_REASONS = {
    "gui_quit": "画面から終了が選ばれた",
    "gui_close": "ウィンドウが閉じられた",
    "gui_force_close": "保存中に再度閉じられたため、保存を待たずに終了が選ばれた",
    "startup_failed": "起動失敗のため終了した",
    "qt_about_to_quit": "QtのaboutToQuitが発火した（画面・停止ファイル経由の"
                        "停止記録なし。OSセッション終了等の外部要因かは未確定）",
    "headless_duration": "指定された実行時間が終わったため終了した",
    "keyboard_interrupt": "Ctrl+C（KeyboardInterrupt）で中断された",
    "bridge_thread": "内部処理（bridgeスレッド）が停止した",
}
# gui_quit reaches _quit from several places; the source refines
# the observed fact without inventing a motive.
OBSERVED_GUI_QUIT_SOURCES = {
    "tray_menu": "トレイから終了が選ばれた",
    "settings_button": "設定画面で「EVAを正常終了」が選ばれた",
    "desktop_mascot_menu": "マスコットのメニューから終了が選ばれた",
    "desktop_mascot_close": "デスクトップマスコットが閉じられた",
}
# Texts older builds wrote for an observed route; classification
# still recognises them as observed, not caller-provided.
_LEGACY_OBSERVED_TEXTS = {"closed again while saving"}


def normalize_stop_reason(route, reason=None, *, source=None,
                          reason_status=None, event="stop_requested"):
    """Return ``(reason_text, reason_status)``, never blank.

    One rule for every writer (Python routes and, by mirrored
    constants, Stop-Daily.ps1) and for reading legacy lines back:
    a supplied reason is ``provided`` unless the caller already
    classified it; an empty reason becomes the route's observed
    fact, or ``not_provided`` for the stop file, whose caller
    could have supplied one and did not.
    """
    text = str(reason).strip() if reason is not None else ""
    if text:
        if reason_status in REASON_STATUSES:
            return text, reason_status
        if event in ("bridge_died", "startup_failed"):
            return text, REASON_OBSERVED
        if text in _LEGACY_OBSERVED_TEXTS or \
                text in OBSERVED_STOP_REASONS.values() or \
                text in OBSERVED_GUI_QUIT_SOURCES.values():
            return text, REASON_OBSERVED
        if text == REASON_NOT_PROVIDED_TEXT:
            return text, REASON_NOT_PROVIDED
        return text, REASON_PROVIDED
    if event == "startup_failed":
        return "起動失敗（詳細の記録なし）", REASON_NOT_RECORDED
    if route == "stop_file":
        return REASON_NOT_PROVIDED_TEXT, REASON_NOT_PROVIDED
    if route == "gui_quit" and source in OBSERVED_GUI_QUIT_SOURCES:
        return OBSERVED_GUI_QUIT_SOURCES[source], REASON_OBSERVED
    if route in OBSERVED_STOP_REASONS:
        return OBSERVED_STOP_REASONS[route], REASON_OBSERVED
    return (f"停止理由の記録なし（経路: {route or '不明'}）",
            REASON_NOT_RECORDED)

# System-log event IDs that separate power/sleep/session causes
# from an ordinary process stop.  Kept as data so the query and
# the tests share one list.
WINDOWS_EVENT_IDS = (
    41,    # Kernel-Power: rebooted without a clean shutdown
    42,    # Kernel-Power: entering sleep
    107,   # Kernel-Power: resumed from sleep
    109,   # Kernel-Power: shutdown initiated
    13,    # Kernel-General: shutdown
    12,    # Kernel-General: startup
    1,     # Power-Troubleshooter: resumed from a low-power state
    506,   # Kernel-Power: entering connected standby
    507,   # Kernel-Power: exiting connected standby
    1074,  # User32: shutdown/restart initiated by a process or user
    1076,  # User32: shutdown reason supplied
    6005,  # EventLog: service started (boot)
    6006,  # EventLog: service stopped (clean shutdown)
    6008,  # EventLog: previous shutdown was unexpected
    6013,  # EventLog: system uptime (boot marker)
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse(at):
    try:
        value = datetime.fromisoformat(str(at))
    except (TypeError, ValueError):
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


class LifecycleLog:
    """Append-only writer/reader for one profile's lifecycle file.

    ``record`` never raises: a full disk or a locked file must not
    stop EVA from starting or stopping.  It returns whether the
    line landed, so callers/tests can tell.
    """

    def __init__(self, directory, instance=None):
        self.directory = Path(directory)
        self.path = self.directory / FILENAME
        self.instance = instance
        self._lock = threading.Lock()
        self._last_heartbeat = 0.
        self.stop_recorded = False
        # Set when the bridge reports a startup failure, so the
        # Qt about-to-quit fallback can name that cause instead
        # of guessing an external quit.
        self.startup_failed = False

    def record(self, event, *, route=None, reason=None, source=None,
               instance=None, detail=None, reason_status=None):
        entry = {"format": FORMAT, "at": _now(), "event": str(event),
                 "instance": instance if instance is not None else self.instance,
                 "pid": os.getpid()}
        if route:
            entry["route"] = str(route)
        if event in ("stop_requested", "bridge_died",
                     "startup_failed", "previous_exit"):
            # Always both fields, never blank: see module docstring.
            text, status = normalize_stop_reason(
                route, reason, source=source,
                reason_status=reason_status, event=event)
            entry["reason"] = text[:500]
            entry["reason_status"] = status
        elif reason:
            entry["reason"] = str(reason)[:500]
            if reason_status in REASON_STATUSES:
                entry["reason_status"] = reason_status
        if source:
            entry["source"] = str(source)
        if detail:
            entry["detail"] = detail
        try:
            line = json.dumps(entry, ensure_ascii=False) + "\n"
            with self._lock:
                self.directory.mkdir(parents=True, exist_ok=True)
                # O_APPEND + one write: lines from the GUI thread,
                # the asyncio thread and Stop-Daily.ps1 interleave
                # as whole lines, never torn halves.
                fd = os.open(self.path,
                             os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
                try:
                    os.write(fd, line.encode("utf-8"))
                    os.fsync(fd)
                finally:
                    os.close(fd)
        except Exception:
            return False
        if event == "stop_requested":
            self.stop_recorded = True
        if event == "startup_failed":
            self.startup_failed = True
        return True

    def heartbeat(self, *, force=False, monotonic=None):
        """Bound the last-alive time without flooding the file."""
        import time
        tick = time.monotonic() if monotonic is None else monotonic
        if not force and tick - self._last_heartbeat < HEARTBEAT_SECONDS:
            return False
        self._last_heartbeat = tick
        return self.record("heartbeat")

    def read(self, limit=None):
        """All readable records, oldest first.  Torn/foreign lines
        (a kill mid-write, a hand edit) are skipped, not fatal."""
        try:
            text = self.path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return []
        rows = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and row.get("format") == FORMAT:
                rows.append(row)
        return rows[-limit:] if limit else rows


def classify_previous(rows, *, current_instance=None, status_at=None):
    """Classify the most recent finished run in ``rows``.

    Returns a dict naming the previous instance, how it ended, the
    stop route/reason if any, and the last-alive bound (heartbeat
    or the daily-status timestamp the caller read before it was
    overwritten).  Pure function: the same rows always classify
    the same way, so a reader can re-derive it from the file.
    """
    started = [row for row in rows
               if row.get("event") == "start" and row.get("instance")
               and row.get("instance") != current_instance]
    if not started:
        return {"classification": "no_previous", "instance": None,
                "stop_route": None,
                "stop_reason": "前回の起動記録なし",
                "stop_reason_status": REASON_NOT_RECORDED,
                "stop_source": None}
    start = started[-1]
    instance = start["instance"]
    mine = [row for row in rows if row.get("instance") == instance]
    stops = [row for row in mine if row.get("event") == "stop_requested"]
    # A shutdown that timed out or errored still appends its line
    # (with complete=False) so the attempt is visible, but it does
    # not count as a completed save for classification.
    shutdown_done = any(
        row.get("event") == "shutdown_completed"
        and (row.get("detail") or {}).get("complete") is not False
        for row in mine)
    exit_done = [row for row in mine if row.get("event") == "exit_completed"]
    failed = [row for row in mine if row.get("event") == "startup_failed"]
    beats = [row["at"] for row in mine if row.get("event") == "heartbeat"
             and row.get("at")]
    last_alive = max(beats) if beats else start.get("at")
    if status_at and (last_alive is None or str(status_at) > str(last_alive)):
        # daily-status.json is rewritten every few seconds while
        # EVA runs; its timestamp at the next start is a tighter
        # last-alive bound than the five-minute heartbeat.  Only
        # trust it when it belongs to the previous run's window.
        if start.get("at") and str(status_at) >= str(start["at"]):
            last_alive = status_at
    if failed:
        classification = "startup_failed"
    elif any(row.get("event") == "bridge_died" for row in mine):
        # The asyncio bridge ended without a stop request; the
        # window may have exited cleanly afterwards, but the run
        # itself did not end by anyone's request.
        classification = "bridge_died"
    elif exit_done and shutdown_done:
        classification = "clean"
    elif exit_done:
        classification = "exit_without_shutdown_complete"
    elif stops:
        classification = "shutdown_incomplete"
    else:
        classification = "unclean_no_stop_request"
    # The stop reason is never blank or None here either: legacy
    # lines (reason "" from Stop-Daily.ps1, or the field omitted
    # by Python) re-derive the same text/status new lines carry,
    # and a run with no stop request says so instead of leaving
    # the reader to guess whether a reason was lost.
    stop_route = stops[-1].get("route") if stops else None
    stop_source = stops[-1].get("source") if stops else None
    if stops:
        stop_reason, stop_reason_status = normalize_stop_reason(
            stop_route, stops[-1].get("reason"), source=stop_source,
            reason_status=stops[-1].get("reason_status"))
    elif failed:
        stop_reason, stop_reason_status = normalize_stop_reason(
            "startup_failed", None)
    elif any(row.get("event") == "bridge_died" for row in mine):
        died = [row for row in mine
                if row.get("event") == "bridge_died"][-1]
        stop_reason, stop_reason_status = normalize_stop_reason(
            died.get("route") or "bridge_thread", died.get("reason"),
            source=died.get("source"),
            reason_status=died.get("reason_status"),
            event="bridge_died")
        stop_source = died.get("source")
    else:
        stop_reason = ("停止要求の記録なし（強制終了・クラッシュ・"
                       "電源断・スリープ等は未確定。"
                       "Windowsイベント照合を参照）")
        stop_reason_status = REASON_NOT_RECORDED
    failure_reason = None
    if failed:
        failure_reason, _ = normalize_stop_reason(
            failed[-1].get("route"), failed[-1].get("reason"),
            reason_status=failed[-1].get("reason_status"),
            event="startup_failed")
        if not stops or stop_route == "qt_about_to_quit":
            # Older builds let a startup failure fall through to
            # the Qt about-to-quit fallback and recorded it as an
            # external quit.  The recorded route stays as written,
            # but the reason names the actual cause.
            stop_reason = f"起動失敗のため終了した: {failure_reason}"
            stop_reason_status = REASON_OBSERVED
    result = {"classification": classification, "instance": instance,
              "started_at": start.get("at"), "last_alive_at": last_alive,
              "stop_route": stop_route,
              "stop_reason": stop_reason,
              "stop_reason_status": stop_reason_status,
              "stop_source": stop_source,
              "stop_requested_at": stops[-1].get("at") if stops else None,
              "shutdown_completed": shutdown_done,
              "exit_completed": bool(exit_done)}
    if exit_done:
        result["exited_at"] = exit_done[-1].get("at")
        detail = exit_done[-1].get("detail") or {}
        if "exit_code" in detail:
            result["exit_code"] = detail["exit_code"]
    if failed:
        result["failure_reason"] = failure_reason
    return result


def windows_events(since, until=None, *, runner=None, timeout=25.):
    """Read power/sleep/session events from the Windows System log.

    Windows only; anywhere else (or on any failure) returns a dict
    saying so instead of raising.  ``runner`` is injectable for
    tests: it receives the argv list and returns stdout text.
    The window is padded a little on both sides because the exact
    death time is what is being established.
    """
    if runner is None and os.name != "nt":
        return {"status": "not_windows", "events": []}
    start = _parse(since)
    if start is None:
        return {"status": "no_window", "events": []}
    end = _parse(until) or datetime.now(timezone.utc)
    start -= timedelta(minutes=5)
    end += timedelta(minutes=5)
    ids = ",".join(str(i) for i in WINDOWS_EVENT_IDS)
    # Local-time literals: Get-WinEvent compares against local
    # event times; formatting the UTC window in local time keeps
    # the comparison exact without timezone parsing in PowerShell.
    script = (
        "$ErrorActionPreference='Stop';"
        f"$f=@{{LogName='System';Id=@({ids});"
        f"StartTime=[datetime]'{start.astimezone():%Y-%m-%d %H:%M:%S}';"
        f"EndTime=[datetime]'{end.astimezone():%Y-%m-%d %H:%M:%S}'}};"
        "try{$e=Get-WinEvent -FilterHashtable $f -MaxEvents 200}"
        "catch{if($_.Exception.Message -match 'No events were found')"
        "{$e=@()}else{throw}};"
        "@($e|ForEach-Object{@{id=$_.Id;provider=$_.ProviderName;"
        "at=$_.TimeCreated.ToUniversalTime().ToString('o');"
        "message=([string]$_.Message).Substring(0,"
        "[Math]::Min(300,([string]$_.Message).Length))}})"
        "|ConvertTo-Json -Compress"
    )
    argv = ["powershell.exe", "-NoProfile", "-NonInteractive",
            "-Command", script]
    try:
        if runner is not None:
            out = runner(argv)
        else:
            done = subprocess.run(
                argv, capture_output=True, text=True, timeout=timeout,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if done.returncode != 0:
                return {"status": "query_failed", "events": [],
                        "error": (done.stderr or "")[:300]}
            out = done.stdout
    except Exception as exc:  # timeout, missing powershell, ...
        return {"status": "query_failed", "events": [],
                "error": f"{type(exc).__name__}: {exc}"[:300]}
    try:
        parsed = json.loads(out) if out and out.strip() else []
    except ValueError:
        return {"status": "query_failed", "events": [],
                "error": "unparseable Get-WinEvent output"}
    if isinstance(parsed, dict):  # ConvertTo-Json unwraps one row
        parsed = [parsed]
    events = [row for row in parsed if isinstance(row, dict)]
    events.sort(key=lambda row: str(row.get("at") or ""))
    return {"status": "ok", "events": events[:200]}


def record_start(log, *, route, status_at=None, detail=None,
                 windows_runner=None, background=True):
    """Classify the previous run, append it, then append this start.

    The Windows cross-check runs in a daemon thread (it can take
    seconds and must not delay or break startup) and appends its
    own ``windows_events`` line when it lands; with
    ``background=False`` it runs inline, which tests use.  Returns
    the classification dict.
    """
    previous = classify_previous(log.read(),
                                 current_instance=log.instance,
                                 status_at=status_at)
    if previous["classification"] != "no_previous":
        log.record("previous_exit", route=previous.get("stop_route"),
                   reason=previous.get("stop_reason"),
                   reason_status=previous.get("stop_reason_status"),
                   source=previous.get("stop_source"),
                   detail=previous)
    log.record("start", route=route,
               detail={"python": sys.version.split()[0],
                       "platform": sys.platform, **(detail or {})})

    def cross_check():
        result = windows_events(previous.get("started_at"),
                                detail_now(previous),
                                runner=windows_runner)
        log.record("windows_events", route="windows_event_log",
                   instance=previous.get("instance"),
                   detail={"classification": previous["classification"],
                           **result})

    if previous["classification"] == "no_previous":
        return previous
    if background:
        threading.Thread(target=cross_check, name="EVA lifecycle "
                         "windows events", daemon=True).start()
    else:
        cross_check()
    return previous


def detail_now(previous):
    """End of the previous run's window: its exit if recorded,
    else now (the death happened somewhere before this start)."""
    return previous.get("exited_at") or _now()
