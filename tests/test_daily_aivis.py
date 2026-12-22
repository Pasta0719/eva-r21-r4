import asyncio
import io
import json
import threading
import wave
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

import eva.perception as perception
from eva.perception import aivis


def test_daily_reply_uses_aivis_and_old_speaker(tmp_path, monkeypatch):
    monkeypatch.setenv("EVA_DESKTOP_SPEECH", "aivis")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    cfg = tmp_path / "Downloads/EVA-Mascot-v3.2/voice.json"
    cfg.parent.mkdir(parents=True)
    cfg.write_text('{"speaker": 23, "speedScale": 1.2}')
    data = io.BytesIO()
    with wave.open(data, "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\0\0" * 2400)
    paths = []
    def handle(req):
        assert req.url.host == "127.0.0.1" and req.url.port == 10101
        paths.append(req.url.path)
        if req.url.path == "/engine_manifest":
            return httpx.Response(200, json={"name": "AivisSpeech Engine"})
        if req.url.path == "/speakers":
            return httpx.Response(200, json=[{"styles": [{"id": 17}, {"id": 23}]}])
        assert req.method == "POST" and req.url.params["speaker"] == "23"
        if req.url.path == "/audio_query":
            assert req.url.params["text"] == "おかえり"
            return httpx.Response(200, json={"speedScale": 1.0, "accent_phrases": []})
        assert req.url.path == "/synthesis"
        assert json.loads(req.content)["speedScale"] == 1.2
        return httpx.Response(200, content=data.getvalue())

    voice = aivis.Voice(httpx.MockTransport(handle))
    monkeypatch.setattr(aivis, "VOICE", voice)
    monkeypatch.setattr(voice, "_start", lambda: pytest.fail("existing engine should be reused"))
    monkeypatch.setattr(perception, "_sapi", lambda *a: pytest.fail("must not switch to SAPI"))
    audio = []
    def play(path, stop, on_play):
        assert not stop.is_set()
        on_play()
        with wave.open(str(path), "rb") as file:
            audio.append((file.getframerate(), file.getnframes()))
    monkeypatch.setattr(perception, "_play_wave", play)
    async def run():
        p = perception.Perception(None,None,None,None)
        await p.say("おかえり")
        assert p.active == {} and p.speech_cancel is None
    asyncio.run(run())
    assert audio == [(24000, 2400)]
    assert paths == ["/engine_manifest", "/speakers", "/audio_query", "/synthesis"]
    assert json.loads(cfg.read_text())["speaker"] == 23


@pytest.mark.parametrize("response", [
    httpx.Response(303, headers={"location": "https://example.com/"}),
    httpx.Response(200, json={"name": "Unrelated Service"}),
])
def test_no_utterance_sent_to_unverified_engine(response):
    paths = []
    def handle(req):
        paths.append(req.url.path)
        return response
    voice = aivis.Voice(httpx.MockTransport(handle))
    with pytest.raises((ValueError, OSError)):
        voice.render("secret utterance", threading.Event(), None, lambda *_: pytest.fail())
    assert paths == ["/engine_manifest"]


def test_stopped_speech_and_missing_old_speaker():
    def handle(req):
        pytest.fail("Cancelled speech must never send requests")
    aivis.Voice(httpx.MockTransport(handle)).render(
        "cancel", stop_set(), None, lambda *_: pytest.fail())
    with pytest.raises(ValueError):
        aivis.style([{"styles": [{"id": 2}]}], {"speaker": 87})


def stop_set():
    event = threading.Event()
    event.set()
    return event


def test_close_terminates_only_owned_process(monkeypatch):
    calls = []
    voice = aivis.Voice()
    voice.close()
    assert calls == []
    voice = aivis.Voice()
    voice.process = SimpleNamespace(poll=lambda: None, terminate=lambda: calls.append("owned"),
                                    wait=lambda **kw: calls.append(kw["timeout"]))
    voice.close()
    assert calls == ["owned", 3]


def test_installed_engine_discovery(tmp_path):
    parent = tmp_path / "Programs/AivisSpeech/AivisSpeech-Engine"
    parent.mkdir(parents=True)
    engine = parent / "run.exe"
    engine.touch()
    assert aivis.engine_path({"LOCALAPPDATA": str(tmp_path)}) == engine


def test_synthesis_waits_for_observed_cold_response_but_bounds_connect(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    played = []
    def handle(req):
        if req.url.path == "/engine_manifest":
            return httpx.Response(200, json={"name": "AivisSpeech Engine"})
        if req.url.path == "/speakers":
            return httpx.Response(200, json=[{"styles": [{"id": 1}]}])
        if req.url.path == "/audio_query":
            return httpx.Response(200, json={"speedScale": 1.0})
        assert req.url.path == "/synthesis"
        limits = req.extensions["timeout"]
        if limits["read"] < 49.59:
            raise httpx.ReadTimeout("simulated elapsed time", request=req)
        assert limits == {"read": 90, "connect": 5, "write": 5, "pool": 5}
        return httpx.Response(200, content=b"fixture wav")

    aivis.Voice(httpx.MockTransport(handle)).render(
        "おかえり", threading.Event(), None, lambda path, *_: played.append(path.read_bytes()))
    assert played == [b"fixture wav"]


@pytest.mark.parametrize("cancelled", [False, True])
def test_aivis_timeout_reports_stage_without_utterance(tmp_path, monkeypatch, cancelled):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    stop = threading.Event()
    def handle(req):
        if req.url.path == "/engine_manifest":
            return httpx.Response(200, json={"name": "AivisSpeech Engine"})
        if req.url.path == "/speakers":
            return httpx.Response(200, json=[{"styles": [{"id": 1}]}])
        if req.url.path == "/audio_query":
            return httpx.Response(200, json={})
        if cancelled:
            stop.set()
        raise httpx.ReadTimeout("must not show private text", request=req)
    voice = aivis.Voice(httpx.MockTransport(handle))
    if cancelled:
        voice.render("private text", stop, None, lambda *_: pytest.fail("must not play"))
    else:
        with pytest.raises(OSError, match="音声合成.*90秒") as exc:
            voice.render("private text", stop, None, lambda *_: pytest.fail("must not play"))
        assert "private text" not in str(exc.value)
        assert exc.value.__suppress_context__
