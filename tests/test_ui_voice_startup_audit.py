"""Fine-grained UI/voice/startup stalls found by sweeping the surface.

Each test pins one way the display could disagree with reality, a wait
could stack invisibly, or a hallucination could enter the conversation:
snapshot waits that reassured forever, voice work labelled as
inference, dropped bridge calls, a dead bridge behind a live-looking
window, microphone errors switching the mic off for good, speech-stop
not stopping the queue, and recognition queueing behind a wedged
thread.
"""
import asyncio
import os
import threading
import time
from types import SimpleNamespace

import pytest

from eva.wait_status import activity_label, snapshot_wait_message


def test_snapshot_wait_with_live_heartbeat_eventually_stops_reassuring():
    message, stuck = snapshot_wait_message(45, 0.4, "対話への応答")
    assert stuck is False and "再起動" not in message
    message, stuck = snapshot_wait_message(120, 0.4, "対話への応答")
    assert stuck is True
    assert "120秒返っていません" in message
    assert "再起動を検討" in message


def test_activity_label_names_voice_work_as_voice_work():
    assert activity_label(None, {"t"}, True, voice="対話を録音中") == "音声の聞き取り"
    assert activity_label(None, set(), False, voice="認識中") == "音声の認識"
    assert activity_label(None, set(), False, voice="preparing") == "発話の準備"
    assert activity_label(None, set(), False, voice="speaking") == "発話"
    assert activity_label(("状態の集計", 0.), {"t"}, True,
                          voice="speaking") == "状態の集計"


def _segment(text, start=0.0, end=2.0, silence=0.1, logprob=-0.1):
    return SimpleNamespace(text=text, start=start, end=end,
                           no_speech_prob=silence, avg_logprob=logprob)


def test_hallucination_phrases_and_impossible_rate_need_weak_acoustics():
    from eva.perception import _segment_is_hallucination

    weak = dict(silence=0.5, logprob=-0.5)
    assert _segment_is_hallucination(_segment("ありがとうございました", **weak))
    assert _segment_is_hallucination(_segment("お疲れ様でした", **weak))
    # Clearly spoken, the same words are the owner's speech.
    assert not _segment_is_hallucination(_segment("ありがとうございました"))
    # A long sentence inside half a second, weakly supported.
    assert _segment_is_hallucination(_segment(
        "これはとても長い文章で半秒では到底話せない内容です",
        start=0.0, end=0.5, **weak))
    assert not _segment_is_hallucination(_segment(
        "これはとても長い文章で半秒では到底話せない内容です",
        start=0.0, end=0.5))


def _bare_perception():
    from eva.perception import Perception

    tool = Perception.__new__(Perception)
    tool.active = {}
    tool.locks = {"microphone": asyncio.Lock()}
    tool.speech_lock = asyncio.Lock()
    tool.speech_cancel = None
    tool.speech_generation = 0
    tool.dialogue_capture = None
    tool.speech_quiet_until = 0.
    tool._transcribe_active = threading.Event()
    tool.resources = SimpleNamespace(storage_available=lambda: True)
    tool.store = SimpleNamespace(
        get=lambda *a, **k: {},
        path=SimpleNamespace(parent=SimpleNamespace()))
    return tool


def test_speech_stop_also_stops_queued_speech(monkeypatch):
    monkeypatch.delenv("EVA_DESKTOP_SPEECH", raising=False)
    import eva.perception as perception

    tool = _bare_perception()
    played = []
    release = threading.Event()

    def fake_sapi(text, stop=None, on_play=None):
        played.append(text)
        release.wait(5)

    monkeypatch.setattr(perception, "_sapi", fake_sapi)

    async def run():
        first = asyncio.create_task(tool.say("最初"))
        for _ in range(100):
            if played:
                break
            await asyncio.sleep(0.01)
        second = asyncio.create_task(tool.say("順番待ち"))
        await asyncio.sleep(0.05)
        tool.stop_speech()
        release.set()
        await asyncio.wait_for(asyncio.gather(first, second), 5)

    asyncio.run(run())
    assert played == ["最初"]


def test_voice_input_names_the_speech_wait_instead_of_hanging():
    tool = _bare_perception()

    async def run():
        await tool.speech_lock.acquire()
        try:
            with pytest.raises(RuntimeError, match="発話が終わるのを待っています"):
                # Shorten the bound for the test via the same path the
                # production wait uses.
                import eva.perception as perception
                original = asyncio.wait_for

                async def quick(awaitable, timeout):
                    return await original(awaitable, 0.05)

                perception.asyncio.wait_for = quick
                try:
                    await tool.voice_input(conversation=True)
                finally:
                    perception.asyncio.wait_for = original
        finally:
            tool.speech_lock.release()

    asyncio.run(run())


def test_conversation_transcribe_does_not_queue_behind_wedged_thread(tmp_path):
    tool = _bare_perception()
    model = tmp_path / "voice-model"
    model.mkdir()
    (model / "model.bin").write_bytes(b"x")
    tool.store = SimpleNamespace(
        get=lambda *a, **k: {"whisper_path": str(model)},
        path=tmp_path / "eva.db")
    tool._transcribe_active.set()
    with pytest.raises(RuntimeError, match="前の音声認識"):
        asyncio.run(tool.transcribe(object(), conversation=True))


def test_capture_overflow_resets_voice_streak():
    np = pytest.importorskip("numpy")
    from eva.perception import live_audio

    frames = [0.1, None, 0.1, 0.1] + [0.0] * 40

    class Stream:
        def read(self, count):
            value = frames.pop(0)
            if value is None:
                return np.zeros((count, 1), dtype=np.float32), True
            return np.full((count, 1), value, dtype=np.float32), False

    events = []
    utterance = live_audio.capture(
        Stream(), threading.Event(),
        lambda audio: float(np.max(np.abs(audio))) > 0.05,
        on_event=events.append)
    assert utterance is not None
    # The pre-overflow voiced frame must not combine with the next
    # one: capture starts at the second post-overflow frame pair.
    assert events == ["overflow_idle"]
    assert float(utterance.audio[0]) == pytest.approx(0.1)
    assert float(utterance.audio[live_audio.FRAME]) == pytest.approx(0.1)
    assert float(utterance.audio[2 * live_audio.FRAME]) == pytest.approx(0.0)


def test_sapi_long_text_is_chunked_not_cut(monkeypatch):
    import eva.perception as perception

    calls = []
    original = perception._sapi

    def counting(text, stop=None, on_play=None):
        calls.append(len(text))
        if len(text) > 900:
            return original(text, stop, on_play)
        return None  # a played chunk on the real machine

    monkeypatch.setattr(perception, "_sapi", counting)
    perception._sapi("あ。" * 1000)
    assert len(calls) > 2
    assert all(size <= 900 for size in calls[1:])
    assert sum(calls[1:]) >= 2000


def _qt_app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        from PySide6 import QtWidgets as widgets
    except ImportError:
        pytest.skip("Qt GUI tests need a loadable PySide6")
    return widgets.QApplication.instance() or widgets.QApplication([])


def test_bridge_call_dropped_at_shutdown_reports_failure():
    _qt_app()
    from eva.gui import Bridge

    bridge = Bridge.__new__(Bridge)
    from PySide6.QtCore import QObject
    QObject.__init__(bridge)
    bridge.app = object()
    bridge.calls = set()
    bridge.chat_calls = {}
    bridge.stop_requested = threading.Event()
    bridge.stop_signal = SimpleNamespace(is_set=lambda: True)
    scheduled = []
    bridge.loop = SimpleNamespace(
        call_soon_threadsafe=lambda fn: scheduled.append(fn))
    failures = []
    bridge.failure.connect(lambda name, error: failures.append((name, error)))
    assert bridge.call("chat:x", lambda app: None) is True
    scheduled[0]()
    assert failures and failures[0][0] == "chat:x"


def test_desktop_listen_error_keeps_mic_armed_with_backoff():
    _qt_app()
    from eva.gui.desktop_mascot import DesktopMascot

    owner = SimpleNamespace(really_closing=False, chat_inflight=set(),
                            _desktop_voice_turn=None, _speech_playing=False,
                            _speech_queue=[])
    mascot = DesktopMascot(owner)
    try:
        mascot.mic = True
        mascot.capture = threading.Event()
        mascot.capture_token = "1"
        mascot.listened(None, "マイクが使えません", token="1")
        assert mascot.mic is True
        assert mascot.capture is None
        assert mascot.listen_backoff_until > time.monotonic()
        assert "再開します" in mascot.caption
        # A stale token must not clear a newer capture.
        mascot.capture = threading.Event()
        mascot.capture_token = "2"
        mascot.listened("古い結果", token="1")
        assert mascot.capture is not None
        # Idle notes announce once, not every capture window.
        mascot.capture = threading.Event()
        mascot.capture_token = "3"
        mascot.listened("", token="3")
        first = mascot.caption
        mascot.capture = threading.Event()
        mascot.capture_token = "4"
        mascot.listened("", token="4")
        assert mascot.caption == first
        # Long captions are visibly truncated.
        mascot.set_caption("あ" * 300)
        assert mascot.caption.endswith("…") and len(mascot.caption) <= 150
    finally:
        mascot.deleteLater()


def test_window_reports_spontaneous_bridge_death():
    _qt_app()
    from PySide6.QtWidgets import QLabel, QMainWindow
    from eva.gui import Window

    window = Window.__new__(Window)
    QMainWindow.__init__(window)
    try:
        window.really_closing = False
        window.startup_failed = False
        window.bridge_dead = False
        window.desktop_mascot = None
        window.refresh_timer = SimpleNamespace(stop=lambda: None)
        window.indicator = QLabel()
        window.identity = QLabel()
        window.entry = window.chat_button = window.voice_button = None
        window.tray = SimpleNamespace(hide=lambda: None)
        window._stopped()
        assert window.bridge_dead is True
        assert "停止しました" in window.indicator.text()
        assert "再起動" in window.statusBar().currentMessage()
    finally:
        window.deleteLater()


def test_speech_queue_refused_call_is_requeued():
    _qt_app()
    from PySide6.QtWidgets import QMainWindow
    from eva.gui import Window

    window = Window.__new__(Window)
    QMainWindow.__init__(window)
    try:
        window._memory_revision = "rev"
        window._speech_playing = False
        window._speech_reading = False
        window._speech_queue = [("ep", "hash")]
        window._speech_cursor = 0
        window._speech_generation = 0
        window._speech_retry_after = 0.
        window.chat_inflight = set()
        window.really_closing = False
        window.desktop_mascot = None
        window.data = {"settings": {}}
        window.bridge = SimpleNamespace(call=lambda *a, **k: False)
        window._next_speech()
        assert window._speech_queue == [("ep", "hash")]
        assert window._speech_retry_after > time.monotonic()
    finally:
        window.deleteLater()


def test_aivis_ready_waits_through_half_started_engine():
    httpx = pytest.importorskip("httpx")
    from eva.perception.aivis import Voice

    voice = Voice()
    attempts = []

    def speakers(client):
        attempts.append(1)
        if len(attempts) < 3:
            raise httpx.ReadTimeout("slow", request=httpx.Request(
                "GET", "http://127.0.0.1:10101/speakers"))
        return [{"styles": [{"id": 1}]}]

    voice.speakers = speakers
    voice._start = lambda: None
    result = voice.ready(object(), threading.Event())
    assert result and len(attempts) == 3
