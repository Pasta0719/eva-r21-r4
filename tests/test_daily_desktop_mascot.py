"""Exercise the production startup, independent view and one Daily cognition."""
import time

import pytest

pytest.importorskip("PySide6.QtWidgets", reason="Qt GUI tests need PySide6")

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QInputDialog, QPushButton

from eva import gui
import asyncio
from eva.app import EVA
from eva.daily import Daily, profile
from eva.perception import Perception, local_voice_model
from eva.research.public_lane import read


def test_desktop_startup_same_identity_for_text_microphone_and_readback(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    qt.setQuitOnLastWindowClosed(False)
    calls = []

    voice_tries = []
    async def reply(app, req):
        text = req.messages[-1]["content"]
        assert ("この発言はマイクの自動文字起こしです" in req.messages[0]["content"]) == (text == "音声テスト")
        if text == "音声テスト":
            voice_tries.append(text)
            if len(voice_tries) == 1:
                return "下書き：音声テストの返答案です。", "fixture-model"
        calls.append(("dialogue", app.store.identity()["id"], text))
        return "応答：" + text, "fixture-model"

    async def microphone(self, *, cancel=None, conversation=False):
        assert conversation
        calls.append(("mic", self.store.identity()["id"]))
        if sum(c[0] == "mic" for c in calls) == 1:
            return "音声テスト"
        while not cancel.is_set():
            await asyncio.sleep(.025)
        return "オフの後に破棄する内容"

    async def say(self, text):
        calls.append(("speech", self.store.identity()["id"], text))

    monkeypatch.setattr(EVA, "_response", reply)
    monkeypatch.setattr(Perception, "voice_input", microphone)
    monkeypatch.setattr(Perception, "say", say)
    directory = tmp_path / "daily"
    directory.mkdir()
    profile(directory)
    daily = Daily(directory)
    main = gui.Window(directory / "eva.db", directory / "experiments", daily=daily)

    def wait(condition):
        end = time.monotonic() + 15
        while time.monotonic() < end:
            qt.processEvents()
            if condition():
                return
            QTest.qWait(15)
        raise AssertionError((calls, main.statusBar().currentMessage(), desktop.caption))

    try:
        main.show_startup()
        desktop = main.desktop_mascot
        assert desktop.isWindow() and desktop.parent() is None and desktop.isVisible()
        assert desktop.windowFlags() & Qt.WindowType.FramelessWindowHint
        assert desktop.windowFlags() & Qt.WindowType.WindowStaysOnTopHint
        assert not main.isVisible() and not desktop.findChildren(QPushButton)
        assert (desktop.width(), desktop.height()) == (340, 450)
        assert not desktop.ready and not desktop.mic
        wait(lambda: main.synced and desktop.ready)
        assert calls == []
        identity = main.data["identity"]["id"]
        monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("文字のテスト", True))
        desktop.chat()
        wait(lambda: calls and calls[-1] == ("speech", identity, "応答：文字のテスト"))
        assert not main.isVisible() and desktop.isVisible()
        QTest.mouseClick(desktop, Qt.MouseButton.LeftButton)
        assert desktop.mic
        wait(lambda: ("speech", identity, "応答：音声テスト") in calls)
        assert calls[:5] == [
            ("dialogue", identity, "文字のテスト"),
            ("speech", identity, "応答：文字のテスト"),
            ("mic", identity),
            ("dialogue", identity, "音声テスト"),
            ("speech", identity, "応答：音声テスト"),
        ]
        wait(lambda: sum(c[0] == "mic" for c in calls) >= 2)
        QTest.mouseClick(desktop, Qt.MouseButton.LeftButton)
        wait(lambda: desktop.capture is None)
        assert not desktop.mic
        assert not any("オフの後に破棄する内容" in c for c in calls)
        assert desktop.reply == "応答：音声テスト"
        main._show_management()
        assert main.isVisible() and main.dashboard.isVisible() and desktop.isVisible()
        assert "文字のテスト" in main.transcript.toPlainText()
        assert "音声テスト" in main.transcript.toPlainText()
        assert len(voice_tries) == 2
        assert "下書き" not in main.transcript.toPlainText()
        assert all("下書き" not in str(call) for call in calls)
        main.close()
        assert not main.isVisible() and desktop.isVisible() and main.bridge.thread.is_alive()
    finally:
        main._quit()
        wait(lambda: not main.bridge.thread.is_alive())
        main.deleteLater()
        qt.processEvents()

    assert not desktop.isVisible()
    assert read(directory / "daily-status.json")["stage"] == "stopped"


def test_local_voice_model_reuses_explicit_or_saved_cache_without_network(tmp_path):
    profile_dir = tmp_path / "profile"
    fallback = tmp_path / ".cache/huggingface/hub/models--Systran--faster-whisper-small"
    cached = fallback / "snapshots" / ("2" * 40)
    cached.mkdir(parents=True)
    (fallback / "refs").mkdir()
    (fallback / "refs/main").write_text("2" * 40)
    assert local_voice_model({}, profile_dir, {}, tmp_path) is None
    (cached / "model.bin").touch()
    (cached / "config.json").touch()
    assert local_voice_model({}, profile_dir, {}, tmp_path) == cached
    existing = tmp_path / "previous-model"
    existing.mkdir()
    (existing / "model.bin").touch()
    assert local_voice_model({}, profile_dir, {"EVA_WHISPER_MODEL": str(existing)}, tmp_path) == existing
    assert local_voice_model({"whisper_path": str(existing)}, profile_dir, {}, tmp_path) == existing


def test_local_voice_model_reuses_the_old_windows_mascot_download(tmp_path):
    old = tmp_path / 'Downloads/EVA-Mascot-v3.2/models/models--Systran--faster-whisper-small'
    model = old / 'snapshots' / '536b0662742c02347bc0e980a01041f333bce120'
    model.mkdir(parents=True)
    (model / 'config.json').touch()
    (model / 'model.bin').touch()
    assert local_voice_model({}, tmp_path / 'fresh', {}, tmp_path) == model


def test_classic_microphone_waits_for_voice_and_honors_cancel(monkeypatch):
    import sys
    from threading import Event
    from types import SimpleNamespace

    import numpy as np
    from eva.perception import live_audio

    cancel = Event()

    class Stream:
        def __init__(self, **options):
            assert options["samplerate"] == 16000
            assert options["device"] == 7
            assert "blocksize" not in options  # use the working push-to-talk stream configuration

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, size):
            return np.full((size,1),next(samples),dtype=np.float32), False

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(InputStream=Stream))
    # An injected speech decision lets the endpoint policy be checked independently.
    monkeypatch.setattr(live_audio, "detector", lambda: lambda audio: .03 < audio[-1] < .06)
    samples = iter([.01]*9 + [.025] + [.04]*4 + [.025] + [.01]*10)
    clip = Perception._microphone_utterance(7, cancel)
    assert clip is not None
    assert len(clip.audio) == (8+2+10)*live_audio.FRAME
    assert np.count_nonzero(clip.audio == np.float32(.025)) == 2*live_audio.FRAME
    assert clip.first_voice >= 6*live_audio.FRAME
    assert len(clip.audio)-clip.last_voice == 10*live_audio.FRAME
    samples = iter([.01]*live_audio.IDLE_LIMIT)
    assert Perception._microphone_utterance(7, cancel) is None
    samples = iter([])
    cancel.set()
    assert Perception._microphone_utterance(7, cancel) is None


def test_whisper_live_dialogue_uses_ja_and_one_segmenter_without_changing_other_media(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from threading import Event
    import numpy as np
    from eva.perception.live_audio import Utterance

    async def run():
        calls = []
        class Whisper:
            def __init__(self, path, **options):
                assert options["local_files_only"] is True

            def transcribe(self, audio, **options):
                calls.append(options)
                return iter([SimpleNamespace(text="夕飯のこと", start=0.1, end=1.2)]), None

        monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=Whisper))
        app = EVA(tmp_path / "eva.db", tmp_path / "experiments", daily=Daily(tmp_path))
        p = app.perception
        monkeypatch.setattr(p, "_local_voice_model", lambda config: tmp_path / "cached-model")
        monkeypatch.setattr(p, "_microphone_utterance",
                            lambda device, cancel, on_event=None: Utterance(np.zeros(32000,dtype=np.float32),1600,16000))
        monkeypatch.setattr(p, "_microphone", lambda device: [0.1])
        try:
            assert await p.voice_input(cancel=Event(), conversation=True) == "夕飯のこと"
            assert await p.voice_input(conversation=True) == "夕飯のこと"
            await p.transcribe([0.1])
            app.store.put("operational", "audio", {"language": "en"})
            await p.voice_input(cancel=Event(), conversation=True)
            # Conversation recognition is biased toward the staple
            # current-information words (hotwords) so ドル円相場 is not
            # heard as トルエンソーバ; other media is unchanged.
            for call in (calls[0], calls[1], calls[3]):
                assert "ドル円相場" in call.pop("hotwords")
            assert calls == [
                {"language": "ja", "beam_size": 5, "vad_filter": False,"temperature":0.0,"condition_on_previous_text": False},
                {"language": "ja", "beam_size": 5, "vad_filter": False,"temperature":0.0,"condition_on_previous_text": False},
                {"language": None, "beam_size": 3, "vad_filter": True},
                {"language": "en", "beam_size": 5, "vad_filter": False,"temperature":0.0,"condition_on_previous_text": False},
            ]
        finally:
            await app.close()
    asyncio.run(run())


def test_voice_transcript_requires_acoustic_support_not_a_phrase_blacklist(monkeypatch):
    from threading import Lock
    from types import SimpleNamespace, ModuleType
    import sys
    import eva.perception as perception

    phrase = "ご視聴ありがとうございました"
    def segment(text, silence, confidence):
        return SimpleNamespace(start=0., end=.7, text=text,
                               no_speech_prob=silence, avg_logprob=confidence)

    queued = [segment(phrase, .82, -.72)]
    class Whisper:
        def __init__(self, *_a, **_kw):
            pass
        def transcribe(self, audio, **opts):
            assert opts["vad_filter"] is False
            return iter(queued), None
    mod = ModuleType("faster_whisper")
    mod.WhisperModel = Whisper
    monkeypatch.setitem(sys.modules, "faster_whisper", mod)
    worker = SimpleNamespace(whisper_lock=Lock(), whisper_path=None)
    def recognize(speech_bounds=None):
        return perception.Perception._transcribe(
            worker, "fixture", [], "ja", conversation=True,
            segmented=True, speech_bounds=speech_bounds)
    assert recognize() == ""
    queued[:] = [segment("はい", .7, -.21)]
    assert "はい" in recognize()
    queued[:] = [segment(phrase, .02, -.17)]
    assert phrase in recognize()
    # 2026-12-24 13:10 real machine: the closing line appeared with
    # nobody speaking and sat at 回答待ち.  Either weak signal alone
    # is enough for a known hallucination phrase, and a speech span
    # far too short for the words is too.
    queued[:] = [segment(phrase, .5, -.2)]
    assert recognize() == ""
    queued[:] = [segment(phrase, .1, -.5)]
    assert recognize() == ""
    queued[:] = [segment(phrase, .02, -.17)]
    assert recognize(speech_bounds=(0.0, 0.2)) == ""
    assert phrase in recognize(speech_bounds=(0.0, 1.8))
    # Any wording the recogniser is near-certain is not speech falls,
    # while a short real reply with one weak signal stays.
    queued[:] = [segment("ありがとうございました", .9, -.1)]
    assert recognize() == ""
    queued[:] = [segment("はい", .7, -.21)]
    assert "はい" in recognize()


def test_mascot_keeps_smooth_frame_rate_in_every_visible_phase(monkeypatch):
    # Idle motion (bobbing, blinking, gaze) animates at rest too, so a
    # slower idle rate makes the mascot look choppy. Visible means
    # ~30fps in every phase; hidden stops the timer.
    from PySide6.QtWidgets import QWidget
    from eva.gui.desktop_mascot import DesktopMascot

    qt = QApplication.instance() or QApplication([])
    qt.setQuitOnLastWindowClosed(False)
    # Frame timing only; painting itself is covered elsewhere.
    monkeypatch.setattr(DesktopMascot, "paintEvent", lambda self, event: None)
    owner = QWidget()
    owner.really_closing = True
    mascot = DesktopMascot(owner)
    try:
        mascot.show()
        qt.processEvents()
        for phase in ("rest", "thinking", "listening", "speaking"):
            mascot.set_phase(phase)
            assert mascot.frames.isActive()
            assert mascot.frames.interval() == 33
        mascot.hide()
        qt.processEvents()
        assert not mascot.frames.isActive()
    finally:
        mascot.close()
        owner.close()
