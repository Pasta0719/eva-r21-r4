"""Status refresh must distinguish busy from stuck, and stay cheap.

The real-machine symptom was a bare "状態取得が30秒以上返っていません。
再起動を検討してください" after a news question.  These tests pin the
mechanism that replaced it: a loop heartbeat naming the current work,
a wait message that only advises restart when the loop itself has
stopped, a backup that runs off the event loop, and a snapshot
projection that does not repeat the same store reads per row.
"""
import os
import threading
import time
from types import SimpleNamespace

import pytest

from eva.wait_status import activity_label, snapshot_wait_message
from eva.memory import Store
from eva.perception.gui_authority import GUIProjection


def test_wait_message_busy_loop_is_not_stuck_and_never_advises_restart():
    message, stuck = snapshot_wait_message(45, 0.4, "対話への応答")
    assert stuck is False
    assert "EVA自体は動いています" in message
    assert "対話への応答" in message
    assert "45秒" in message
    assert "再起動" not in message


def test_wait_message_stale_heartbeat_names_activity_and_elapsed():
    message, stuck = snapshot_wait_message(42, 40, "評価資料の露出確認")
    assert stuck is True
    assert "42秒止まっています" in message
    assert "評価資料の露出確認" in message
    # Short stalls recover on their own; restart advice waits.
    assert "再起動" not in message
    assert "自動で画面が更新" in message


def test_wait_message_long_stall_advises_restart():
    message, stuck = snapshot_wait_message(180, 180, "状態の集計")
    assert stuck is True
    assert "再起動を検討" in message


def test_long_inference_is_not_reported_as_stopped():
    # 2026-12-24 14:23 real machine: "EVA内部の処理が113秒止まって
    # います（モデル推論の最中）。再起動を検討してください" while
    # daily-status.json was updating and the backend was online.
    # Inference has a generation timeout (240s) plus queue time, so
    # inside the wait limit it is work in progress, not a stall.
    for activity in ("モデル推論", "対話への応答"):
        message, stuck = snapshot_wait_message(113, 113, activity)
        assert stuck is False
        assert "止まっています" not in message
        assert "再起動" not in message
        assert "113秒経過" in message
        assert "上限時間" in message


def test_voice_work_is_not_reported_as_stopped():
    # 2026-12-24 16:39 real machine: "EVA内部の処理が14秒止まって
    # います（発話の最中）" while EVA was audibly speaking.  Voice
    # work has its own bounds (capture 45s, recognition/synthesis
    # 90s, long read-aloud minutes); inside them it is progress.
    cases = [("発話", 14), ("音声の聞き取り", 30),
             ("音声の認識", 60), ("発話の準備", 60)]
    for activity, stale in cases:
        message, stuck = snapshot_wait_message(stale, stale, activity)
        assert stuck is False, activity
        assert "止まっています" not in message
        assert "再起動" not in message
        assert f"{activity}中です（{stale}秒経過）" in message


def test_voice_work_beyond_its_limit_is_stuck_again():
    for activity, stale in [("発話", 400), ("音声の聞き取り", 120),
                            ("音声の認識", 180), ("発話の準備", 180)]:
        message, stuck = snapshot_wait_message(stale, stale, activity)
        assert stuck is True, activity
        assert "止まっています" in message
        assert "再起動を検討" in message


def test_inference_beyond_its_limit_advises_restart():
    message, stuck = snapshot_wait_message(400, 400, "モデル推論")
    assert stuck is True
    assert "再起動を検討" in message


def test_activity_label_prefers_named_sync_section():
    section = ("評価資料の露出確認", 0.)
    assert activity_label(section, {"turn"}, True) == "評価資料の露出確認"
    assert activity_label(None, {"turn"}, True) == "対話への応答"
    assert activity_label(None, set(), True) == "モデル推論"
    assert activity_label(None, set(), False) == "待機中"


def _bare_window():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        from PySide6.QtWidgets import QApplication, QMainWindow
    except ImportError:
        pytest.skip("Qt GUI tests need a loadable PySide6")
    QApplication.instance() or QApplication([])
    from eva.gui import Window
    window = Window.__new__(Window)
    QMainWindow.__init__(window)
    return window


def test_refresh_wait_does_not_disable_mascot_while_busy():
    window = _bare_window()
    now = time.monotonic()
    window.really_closing = False
    window.startup_failed = False
    window.refreshing = True
    window.snapshot_started_at = now - 40
    window.snapshot_hung = False
    window.bridge = SimpleNamespace(
        loop_tick_at=now, loop_activity="モデル推論")
    ready_calls = []
    errors = []
    window.desktop_mascot = SimpleNamespace(
        set_ready=lambda enabled: ready_calls.append(enabled),
        show_error=lambda message: errors.append(message))
    window._refresh()
    assert ready_calls == []  # mascot stays usable while EVA is busy
    assert errors and "動いています" in errors[0]
    assert window.snapshot_hung is False
    window.deleteLater()


def test_backup_and_checkpoint_run_on_worker_thread(tmp_path):
    store = Store(tmp_path / "eva.db")
    store.put("operational", "probe", {"value": 1})
    errors = []

    def work():
        try:
            store.checkpoint()
            store.backup()
        except Exception as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    thread = threading.Thread(target=work)
    thread.start()
    thread.join(30)
    assert not thread.is_alive()
    assert errors == []
    assert store.backup_path.is_file()
    # The owner connection still works after the threaded backup.
    assert store.get("operational", "probe") == {"value": 1}


def test_projection_reads_policy_once_per_snapshot(tmp_path, monkeypatch):
    store = Store(tmp_path / "eva.db")
    for index in range(30):
        store.put("episodes", f"ep-{index}",
                  {"kind": "dialogue", "text": f"記録{index}"})
    import eva.perception.gui_authority as authority
    calls = []
    real_policy = authority.policy

    def counting_policy(store_arg):
        calls.append(1)
        return real_policy(store_arg)

    monkeypatch.setattr(authority, "policy", counting_policy)
    projection = GUIProjection(store)
    rows = projection.visible("episodes", 30)
    assert len(rows) == 30
    assert len(calls) == 1


def test_wait_message_elapsed_does_not_rewind_at_heartbeat_boundary():
    # Audit 2026-12-24: a 100s refresh wait with a 2.1s-old heartbeat
    # displayed "2秒止まっています" and dropped the restart advice.
    message, stuck = snapshot_wait_message(100, 2.1, "処理")
    assert stuck is True
    assert "100秒" in message
    assert "再起動を検討" in message
