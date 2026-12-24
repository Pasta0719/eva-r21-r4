"""Real Qt/Bridge/Daily startup; substitute only speech devices and model answers."""
import time

import pytest

pytest.importorskip("PySide6.QtWidgets", reason="Qt GUI tests need PySide6")

from PySide6.QtWidgets import QApplication, QPushButton

from eva import gui
from eva.app import EVA
from eva.daily import Daily, profile
from eva.perception import Perception


def test_character_startup_chat_voice_and_dashboard_use_one_eva(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    qt.setQuitOnLastWindowClosed(False)
    calls = []

    async def reply(app, text, turn_id, trace=None):
        calls.append(("dialogue", app.store.identity()["id"], text))
        return "応答：" + text, "fixture-model"

    async def microphone(self, *, conversation=False):
        assert conversation
        calls.append(("mic", self.store.identity()["id"]))
        return "声のテスト"

    async def say(self, text):
        calls.append(("speech", self.store.identity()["id"], text))

    monkeypatch.setattr(EVA, "_ordinary_reply", reply)
    monkeypatch.setattr(Perception, "voice_input", microphone)
    monkeypatch.setattr(Perception, "say", say)
    path = tmp_path / "daily"
    path.mkdir()
    profile(path)
    daily = Daily(path)
    window = gui.Window(path / "eva.db", path / "experiments", daily=daily)

    def wait(predicate, seconds=15):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            qt.processEvents()
            if predicate():
                return
            time.sleep(.015)
        raise AssertionError(f"Qt timeout; status={window.statusBar().currentMessage()!r}; calls={calls!r}")

    try:
        assert not window.entry.isEnabled()
        window.show()
        wait(lambda: window.synced and window.entry.isEnabled())
        assert window.stack.currentIndex() == 0
        assert window.dashboard.isHidden()
        assert window.mascot.isVisible() and not window.mascot.pixmap().isNull()
        assert window.voice_button.isEnabled()
        assert calls == []  # opening the window neither records nor speaks

        identity = window.data["identity"]["id"]
        window.entry.setPlainText("文字のテスト")
        window.chat_button.click()
        wait(lambda: "応答：文字のテスト" in window.transcript.toPlainText())
        window.voice_button.click()
        wait(lambda: "応答：声のテスト" in window.transcript.toPlainText() and not window.chat_inflight)
        window.stack.currentWidget().findChild(QPushButton, "readCharacterReply").click()
        wait(lambda: len(calls) == 4)
        assert calls == [
            ("dialogue", identity, "文字のテスト"),
            ("mic", identity),
            ("dialogue", identity, "声のテスト"),
            ("speech", identity, "応答：声のテスト"),
        ]

        window.dashboard_button.click()
        assert window.dashboard.isVisible()
        window.navigation.setCurrentRow(1)
        assert window.stack.currentIndex() == 1
        window.dashboard_button.click()
        assert window.dashboard.isHidden()
        assert window.stack.currentIndex() == 0
        assert window.data["identity"]["id"] == identity
        assert "文字のテスト" in window.transcript.toPlainText()
    finally:
        window._quit()
        wait(lambda: not window.bridge.thread.is_alive())
        window.deleteLater()
        qt.processEvents()

    from eva.research.public_lane import read
    status = read(path / "daily-status.json")
    assert status["stage"] == "stopped" and status["instance"] == daily.instance
