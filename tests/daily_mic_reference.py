"""Run the native neural detector on controlled Japanese SAPI speech, not a microphone."""
import argparse
import json
from pathlib import Path
from threading import Event
from time import perf_counter

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from win32com.client import Dispatch

from eva.perception import live_audio, sapi_voice


class WaveStream:
    def __init__(self, samples):
        self.samples = samples
        self.offset = 0

    def read(self, count):
        block = self.samples[self.offset:self.offset+count]
        self.offset += count
        return np.pad(block,(0,count-len(block)))[:,None],False


def synth(voice, text, path, lead):
    stream = Dispatch("SAPI.SpFileStream")
    stream.Open(str(path),3,False)
    try:
        voice.AudioOutputStream = stream
        voice.Speak(text,16)
    finally:
        stream.Close()
    rate,audio = wavfile.read(path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = resample_poly(audio.astype(np.float32)/32768,live_audio.RATE,rate)
    indices = np.flatnonzero(np.abs(audio)>.006)
    # Add a precisely known lead, and preserve very weak original edges.
    audio = audio[max(0,indices[0]-96):indices[-1]+97]
    return np.pad(audio*.13,(lead,live_audio.RATE))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    opts = parser.parse_args()
    root = opts.out.resolve()
    root.mkdir()
    voice, is_japanese = sapi_voice()
    assert is_japanese
    print(voice.Voice.GetDescription(),flush=True)
    cases = (
        ("weather","明日の天気を教えて",6144),
        ("prompt-start","練馬区",192),
        ("other-region","武蔵野市",5120),
        ("other-weather","武蔵野市の明日の天気を教えて",6144),
        ("small-talk","今日は散歩に行きました。",6144),
        ("spoken-phrase","では、ご視聴ありがとうございました。",6144),
    )
    capture_report = []
    manifest = []
    for name,text,lead in cases:
        audio = synth(voice,text,root/(name+"-sapi.wav"),lead)
        wavfile.write(root/(name+"-source.wav"),live_audio.RATE,audio)
        stream = WaveStream(audio)
        began = perf_counter()
        take = live_audio.capture(stream,Event(),live_audio.detector())
        row = {"id":name,"expected":text,"result":bool(take),
               "replay_after_synthesis_ms":round((perf_counter()-began)*1000,1)}
        capture_report.append(row)
        if take is None:
            continue
        physical_begin = stream.offset-len(take.audio)
        row["leading_source_samples_discarded"] = max(0,physical_begin-lead)
        row["captured_samples"] = len(take.audio)
        row["voice_bounds_samples"] = [take.first_voice,take.last_voice]
        use = root / name
        use.mkdir()
        wavfile.write(use/"asr.wav",live_audio.RATE,take.recognizer_audio())
        (use/"capture.json").write_text(json.dumps(row,ensure_ascii=False),encoding="utf-8")
        manifest.append({"id":name,"wav":f"{name}/asr.wav","expected":text})
    t = np.arange(16000,dtype=np.float32)/16000
    for name,data in (("silence",np.zeros(16000,np.float32)),("steady-tone",.03*np.sin(t*(2*np.pi*440)))):
        taken = live_audio.capture(WaveStream(data),Event(),live_audio.detector())
        capture_report.append({"id":name,"result":bool(taken)})
    (root/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(capture_report,ensure_ascii=False,indent=2),flush=True)
    if len(manifest)!=len(cases) or any(row["result"] for row in capture_report[-2:]):
        raise SystemExit(1)


if __name__=="__main__":
    main()
