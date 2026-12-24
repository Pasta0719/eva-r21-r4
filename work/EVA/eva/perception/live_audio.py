"""Bounded streaming capture for local Japanese dialogue."""
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

RATE = 16000
FRAME = 1024
PRE_ROLL = 8
POST_ROLL = 10
IDLE_LIMIT = 14 * RATE // FRAME
TURN_LIMIT = 20 * RATE // FRAME


@dataclass(frozen=True)
class Utterance:
    audio: np.ndarray
    first_voice: int
    last_voice: int
    # Why capture ended early, when it did: "too_long" (turn limit) or
    # "overflow" (device dropped frames).  The audio heard so far is
    # still recognised instead of being silently discarded.
    truncated: str = "" 

    def recognizer_audio(self):
        return normalized(self.audio)

    @property
    def bounds(self):
        return self.first_voice / RATE, self.last_voice / RATE


def normalized(audio):
    centered = np.asarray(audio - audio.mean(dtype=np.float64), dtype=np.float32)
    peak = float(np.max(np.abs(centered)))
    # Make a quiet microphone usable while preserving the shape of weak
    # consonants. Nothing is trimmed, and absolute silence remains silent.
    return np.asarray(centered * min(8., .25 / max(peak, .03)), dtype=np.float32) if peak < .25 else centered


def detector():
    from faster_whisper.vad import VadOptions, get_speech_timestamps, get_vad_model

    options = VadOptions(threshold=.45, min_speech_duration_ms=48,
                         min_silence_duration_ms=96, speech_pad_ms=0)
    # Load the ONNX session before opening the device, so cold initialization
    # cannot overrun the input buffer at the start of a turn.
    get_vad_model()

    def voiced(audio):
        # Near-silence amplified by normalized() is how room noise
        # became a "voice" and then a hallucinated closing line.
        # Below this peak there is no usable speech to detect.
        if float(np.max(np.abs(audio))) < .008:
            return False
        window = normalized(audio)
        return any(span["end"] > len(window) - FRAME//2
                   for span in get_speech_timestamps(window, vad_options=options))
    return voiced


def capture(stream, stop, voiced, on_event=None):
    context = deque(maxlen=16)
    before = deque(maxlen=PRE_ROLL)
    kept = []
    first_voice = last_voice = streak = quiet = 0
    for frame in range(IDLE_LIMIT + TURN_LIMIT):
        if stop.is_set():
            return None
        raw, overflow = stream.read(FRAME)
        raw = raw[:,0].astype(np.float32, copy=True)
        if overflow or len(raw) != FRAME or not np.isfinite(raw).all():
            if kept:
                # Keep what was heard; flag it instead of dropping it.
                if on_event:
                    on_event("overflow")
                return Utterance(np.concatenate(kept), first_voice,
                                 last_voice, truncated="overflow")
            if on_event:
                on_event("overflow_idle")
            before.clear()
            context.clear()
            streak = 0
            continue
        before.append(raw)
        context.append(raw)
        heard = voiced(np.concatenate(context))
        if not kept:
            streak = streak + 1 if heard else 0
            if streak >= 2:
                kept.extend(before)
                first_voice = (len(kept) - streak) * FRAME
                last_voice = len(kept) * FRAME
            elif frame >= IDLE_LIMIT - 1:
                if on_event:
                    on_event("idle_timeout")
                return None
        else:
            kept.append(raw)
            if heard:
                last_voice = len(kept) * FRAME
                quiet = 0
            else:
                quiet += 1
            if quiet >= POST_ROLL:
                if not stop.is_set():
                    return Utterance(np.concatenate(kept), first_voice, last_voice)
                return None
            if len(kept) >= TURN_LIMIT:
                # A long utterance is recognised up to the limit and
                # flagged, not silently thrown away at 20 seconds.
                if on_event:
                    on_event("too_long")
                return Utterance(np.concatenate(kept), first_voice,
                                 last_voice, truncated="too_long")
    if kept:
        return Utterance(np.concatenate(kept), first_voice, last_voice,
                         truncated="too_long")
    if on_event:
        on_event("idle_timeout")
    return None


def resolve_device(sd, index, on_event=None):
    """Validate the configured device index against the live list.

    Device numbering shifts when hardware is plugged or unplugged; a
    stale index falls back to the system default input instead of
    failing every turn, and the fallback is reported via on_event.
    """
    query = getattr(sd, "query_devices", None)
    if index is None or query is None:
        return index
    try:
        devices = query()
        info = devices[index] if isinstance(index, int) and 0 <= index < len(devices) else None
    except Exception:
        info = None
    if info is not None and int(info.get("max_input_channels", 0)) > 0:
        return index
    if on_event:
        on_event("device_fallback")
    return None


def record(index, stop, on_event=None):
    if stop.is_set():
        return None
    import sounddevice as sd

    voiced = detector()
    index = resolve_device(sd, index, on_event)
    with sd.InputStream(samplerate=RATE, channels=1, dtype="float32", device=index) as stream:
        return capture(stream, stop, voiced, on_event=on_event)


def save_diagnostic(profile, captured, audio, model):
    """Write exactly the ASR float samples plus the unadjusted capture."""
    from scipy.io import wavfile

    directory = Path(profile) / "voice-diagnostics"
    directory.mkdir(mode=0o700, exist_ok=True)
    if sum(1 for _ in directory.glob("*/asr.wav")) >= 24:
        return
    date = datetime.now(timezone.utc)
    clip = directory / (date.strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:10])
    clip.mkdir(mode=0o700)
    wavfile.write(clip / "asr.wav", RATE, audio)
    wavfile.write(clip / "captured.wav", RATE, captured.audio)
    (clip / "capture.json").write_text(json.dumps({
        "at":date.isoformat(), "sample_rate":RATE, "samples":len(audio),
        "voice_bounds_samples":[captured.first_voice,captured.last_voice],
        "model_folder":model.name, "device_peak":float(np.max(np.abs(captured.audio))),
        "asr_peak":float(np.max(np.abs(audio))),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
