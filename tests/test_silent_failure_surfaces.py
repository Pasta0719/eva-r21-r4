"""Silent failures must surface with a reason (audit 2026-12-24).

AivisSpeech->SAPI fallback, missing Japanese SAPI voice, stale
status display, caption priority, final-backup failure, and wedged
supply residents all used to look like normal operation.
"""
import asyncio
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from eva import perception
from eva.caption import CaptionState
from eva.wait_status import running_indicator

ROOT = Path(__file__).resolve().parents[1]


class _Store:
    def __init__(self):
        self.values = {}

    def put(self, table, key, item):
        self.values[key] = item

    def get(self, table, key, default=None):
        return self.values.get(key, default)


def test_aivis_fallback_records_reason(monkeypatch):
    monkeypatch.setenv("EVA_DESKTOP_SPEECH", "aivis")
    from eva.perception import aivis

    class Voice:
        def render(self, text, stop, on_play, play):
            raise OSError("engine down")

    monkeypatch.setattr(aivis, "VOICE", Voice())
    monkeypatch.setattr(perception, "_sapi",
                        lambda text, stop, on_play: None)
    store = _Store()
    tool = perception.Perception(store, None, None, None)
    asyncio.run(tool.say("こんにちは"))
    notice = store.values["speech-notice"]["message"]
    assert "OSの音声に切り替えて" in notice
    assert "engine down" in notice


def test_sapi_without_japanese_voice_records_notice(monkeypatch):
    monkeypatch.delenv("EVA_DESKTOP_SPEECH", raising=False)
    monkeypatch.setattr(
        perception, "_sapi",
        lambda text, stop, on_play:
        "日本語のSAPI音声が見つからないため、既定の音声で読み上げました。")
    store = _Store()
    tool = perception.Perception(store, None, None, None)
    asyncio.run(tool.say("こんにちは"))
    assert "日本語のSAPI音声" in store.values["speech-notice"]["message"]
    # A later clean utterance clears the notice.
    monkeypatch.setattr(perception, "_sapi",
                        lambda text, stop, on_play: None)
    asyncio.run(tool.say("やあ"))
    assert store.values["speech-notice"] == {}


def test_caption_reply_returns_after_notice():
    captions = CaptionState()
    captions.set_reply("返答です", now=0.)
    captions.set_notice("状態の集計に時間がかかっています", now=1.)
    assert captions.current(2.) == "状態の集計に時間がかかっています"
    # Speaking: the reply caption wins outright.
    assert captions.current(2., speaking=True) == "返答です"
    # Paint keeps running under the notice; when it expires the
    # reply comes back instead of vanishing.
    assert captions.current(8.5) == "状態の集計に時間がかかっています"
    assert captions.current(10.) == "返答です"
    assert captions.current(30.) == ""


def test_running_indicator_reflects_health():
    assert running_indicator(True) == "● 稼働中"
    assert running_indicator(False) == "● 一時停止中"
    assert "エラーあり" in running_indicator(True, {"loop": "boom"})
    stale = running_indicator(True, snapshot_failures=3)
    assert "状態取得に失敗" in stale and "前回の状態" in stale


def test_final_backup_failure_becomes_close_error():
    source = (ROOT / "work/EVA/eva/app.py").read_text(encoding="utf8")
    assert "final_backup_failed" in source
    gui = (ROOT / "work/EVA/eva/gui/__init__.py").read_text(
        encoding="utf8")
    assert "close_errors" in gui and "exit_code = 1" in gui
    assert "状態取得に失敗（前回の状態を表示中）" in (
        ROOT / "work/EVA/eva/wait_status.py").read_text(encoding="utf8")


def test_supply_check_fails_on_stale_queue(tmp_path):
    from daily_supply_check import check_supply
    root = tmp_path / "eval"
    for name in ("inbox", "issuer", "issuer/pool", "issuer/records",
                 "reviewer", "reviewer/drafts", "reviewer/reviewed",
                 "public"):
        (root / name).mkdir(parents=True)
    queue = root / "issuer/review-queue.json"
    queue.write_text(json.dumps({"requests": [
        {"request": "a" * 64, "reason": "generated_draft_awaiting_review"}]}),
        encoding="utf8")
    old = time.time() - 3600
    os.utime(queue, (old, old))
    ok, lines = check_supply(root)
    assert not ok
    assert any(line.startswith("FAIL review queue fresh")
               for line in lines)


def test_holder_heartbeat_and_stale_age(tmp_path):
    from daily_evaluation_supply import InstanceLock, read_holder, holder_path
    from daily_supply_check import _age_seconds
    lock = InstanceLock(tmp_path / "ledger.lock", stamp="s")
    lock.acquire()
    try:
        first = read_holder(holder_path(lock.path))
        assert first["heartbeat_at"] and first["started_at"]
        lock.heartbeat()
        second = read_holder(holder_path(lock.path))
        assert second["started_at"] == first["started_at"]
        assert second["heartbeat_at"] >= first["heartbeat_at"]
    finally:
        lock.release()
    stale = (datetime.now(timezone.utc)
             - timedelta(hours=1)).isoformat()
    assert _age_seconds(stale) > 1200
    assert _age_seconds("not-a-time") is None
    assert _age_seconds(None) is None


def test_status_supply_checks_log_freshness():
    status = (ROOT / "work/operator/Status-Supply.ps1").read_text(
        encoding="utf8")
    assert "Test-LogFresh 'Supply' $supplyLog 20" in status
    assert "Test-LogFresh 'Auto reviewer' $reviewerLog 20" in status
    assert "may be wedged" in status
    assert all(ord(ch) < 128 for ch in status)
