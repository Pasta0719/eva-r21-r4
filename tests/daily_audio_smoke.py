"""Check native SAPI synthesis and local Whisper with a generated WAV."""
import argparse
from pathlib import Path
import wave

import numpy as np
from scipy.signal import resample_poly
import sounddevice
from win32com.client import Dispatch
from eva.perception import Perception, sapi_voice


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--wav", type=Path, required=True)
    args = parser.parse_args()
    voice, japanese = sapi_voice()
    print("SAPI voice:", voice.Voice.GetDescription(), "Japanese:", japanese, flush=True)
    stream = Dispatch("SAPI.SpFileStream")
    stream.Open(str(args.wav.resolve()), 3, False)
    try:
        voice.AudioOutputStream = stream
        voice.Speak("今日は川の流れを調べています。" if japanese else
                    "Today I am studying the flow of the river.", 16)
    finally:
        stream.Close()
    with wave.open(str(args.wav)) as audio:
        print("SAPI waveform frames:", audio.getnframes(), "rate:", audio.getframerate(), flush=True)
        assert audio.getnframes() > 1000
        assert audio.getsampwidth() == 2
        samples = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
        samples = samples.reshape(-1, audio.getnchannels()).mean(axis=1).astype("float32") / 32768
        samples = resample_poly(samples, 16000, audio.getframerate())
    perception = Perception(None, None, None, None)
    text = perception._transcribe(str(args.model), samples, "ja" if japanese else "en")
    print("Whisper result:", repr(text), flush=True)
    assert "川" in text if japanese else "river" in text.lower()
    sounddevice.check_input_settings(samplerate=16000, channels=1, dtype="float32")
    print("Default device supports mono 16000 Hz. No microphone recording performed.")


if __name__ == "__main__":
    main()
