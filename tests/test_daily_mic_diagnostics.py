import asyncio
from pathlib import Path
from threading import Event
from time import monotonic

import numpy as np
from scipy.io import wavfile

from eva.app import EVA
from eva.daily import Daily
from eva.perception import live_audio


def _app(folder):
    return EVA(folder/"eva.db",folder/"experiments",daily=Daily(folder))


def _clip():
    t = np.arange(16000,dtype=np.float32)
    return live_audio.Utterance(.012*np.sin(t*.1),2048,8192)


def test_diagnostics_is_opt_in_and_wav_equals_asr_input(tmp_path, monkeypatch):
    async def run():
        monkeypatch.delenv("EVA_VOICE_DIAGNOSTICS",raising=False)
        for enabled in [False,True]:
            if enabled:
                monkeypatch.setenv("EVA_VOICE_DIAGNOSTICS","1")
            folder = tmp_path/str(enabled)
            folder.mkdir()
            app = _app(folder)
            speech = _clip()
            tool = app.perception
            monkeypatch.setattr(tool,"_local_voice_model",lambda _: Path("test-model"))
            monkeypatch.setattr(tool,"_microphone_utterance",lambda *_: speech)

            async def decode(audio, **options):
                assert options["speech_bounds"] == speech.bounds
                if enabled:
                    [diagnostic] = (folder/"voice-diagnostics").glob("*/asr.wav")
                    rate, recorded = wavfile.read(diagnostic)
                    assert rate == live_audio.RATE and np.array_equal(recorded,audio)
                    assert np.array_equal(wavfile.read(diagnostic.with_name("captured.wav"))[1],speech.audio)
                return "公園です"

            monkeypatch.setattr(tool,"transcribe",decode)
            try:
                assert await tool.voice_input(conversation=True) == "公園です"
                assert (folder/"voice-diagnostics").exists() == enabled
            finally:
                await app.close()
    asyncio.run(run())


def test_playback_cancels_inflight_capture_and_rearms_after_tail(tmp_path, monkeypatch):
    from eva import perception

    async def run():
        monkeypatch.delenv("EVA_DESKTOP_SPEECH",raising=False)
        app = _app(tmp_path)
        tool = app.perception
        live = Event()
        cancelled = Event()
        played = Event()
        finish_playback = Event()
        starts = []
        monkeypatch.setattr(tool,"_local_voice_model",lambda _:Path("fixture"))

        def capture(index, stop, on_event=None):
            starts.append(monotonic())
            if len(starts)==1:
                live.set()
                if stop.wait(3):
                    cancelled.set()
                # Even if the driver delivered a last block, it is stale.
                return _clip()
            return None

        def playback(text, stop, on_play):
            assert text == "EVAからの発言です"
            assert cancelled.wait(2)
            on_play()
            played.set()
            finish_playback.wait(3)

        async def disallowed(*args, **kwargs):
            raise AssertionError("cancelled capture must not reach ASR")

        monkeypatch.setattr(tool,"_microphone_utterance",capture)
        monkeypatch.setattr(tool,"transcribe",disallowed)
        monkeypatch.setattr(perception,"_sapi",playback)
        try:
            heard = asyncio.create_task(app.voice_chat(turn_id="interrupted"))
            assert await asyncio.to_thread(live.wait,2)
            speaking = asyncio.create_task(tool.say("EVAからの発言です"))
            assert await asyncio.to_thread(played.wait,2)
            assert await heard == ""
            again = asyncio.create_task(app.voice_chat(turn_id="tail"))
            await asyncio.sleep(.08)
            assert len(starts)==1 and not again.done()
            finish_playback.set()
            await speaking
            after = monotonic()
            assert await again == ""
            assert starts[1]-after >= .49
            assert not app.store.get("episodes","interrupted") and not app.store.get("episodes","tail")
        finally:
            finish_playback.set()
            await app.close()

    asyncio.run(run())
