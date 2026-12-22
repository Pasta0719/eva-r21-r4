"""Native Qt, Whisper, JMA and local TTS with WAV replay in place of the microphone."""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import threading
from time import monotonic, sleep
import wave

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from scipy.io import wavfile
import sounddevice

from eva import perception
from eva.daily import Daily, profile
from eva.gui import STYLE, Window
from eva.research.browser_web import WIBY
from eva.research.public_lane import publish, read
from daily_mic_reference import WaveStream


def run(base, model, sources, output):
    base.mkdir()
    profile(base)
    os.environ["EVA_WHISPER_MODEL"] = str(model)
    os.environ["EVA_VOICE_DIAGNOSTICS"] = "1"
    os.environ["EVA_DESKTOP_SPEECH"] = "aivis"
    qt = QApplication([])
    qt.setQuitOnLastWindowClosed(False)
    qt.setStyleSheet(STYLE)
    daily = Daily(base,authorize_public=True,public_providers=["Crossref","Web"],web_frontend=WIBY)
    window = Window(base/"eva.db",base/"experiments",daily=daily)
    window.show_startup()
    mascot = window.desktop_mascot
    names = ("weather","prompt-start","other-weather","small-talk")
    pending = deque(wavfile.read(sources/(name+"-source.wav"))[1] for name in names)
    input_open = []
    heard = []
    playing = threading.Event()
    collision = []
    real_play = perception._play_wave
    real_input = sounddevice.InputStream

    class Replay(WaveStream):
        def __init__(self, **settings):
            if playing.is_set():
                collision.append(len(input_open))
            input_open.append(monotonic())
            super().__init__(pending.popleft())

        def __enter__(self):
            return self

        def __exit__(self,*args):
            pass

        def read(self,count):
            sleep(count/16000)
            return super().read(count)

    def playback(path,stop,on_play):
        with wave.open(str(path),"rb") as stream:
            seconds = stream.getnframes()/stream.getframerate()
        def began():
            playing.set()
            on_play()
        try:
            real_play(path,stop,began)
            if playing.is_set() and not stop.is_set():
                heard.append({"seconds":seconds,"finished":monotonic()})
        finally:
            playing.clear()

    sounddevice.InputStream = Replay
    perception._play_wave = playback
    original_listened = mascot.listened

    def listen_once(*values):
        original_listened(*values)
        mascot.stop_listening()

    mascot.listened = listen_once
    started = monotonic()
    wait_at = None
    launched = 0
    failure = None
    errors = []

    window.bridge.failure.connect(lambda name, error: errors.append(str(error))
                                  if name in {"daily_speak","desktop_listen"} else None)

    def tick():
        nonlocal launched,wait_at,failure
        try:
            if launched==len(names) and len(heard)==len(names) and not window._speech_playing:
                publish(base/"daily-stop.json",{"instance":daily.instance})
                return
            if monotonic()-started>285 or wait_at and monotonic()-wait_at>105:
                failure = "deadline"
                publish(base/"daily-stop.json",{"instance":daily.instance})
                return
            if errors:
                failure = errors[-1]
                publish(base/"daily-stop.json",{"instance":daily.instance})
                return
            if window.synced and mascot.ready and launched==len(heard) and launched<len(names):
                if wait_at is not None and window._speech_playing:
                    QTimer.singleShot(220,tick)
                    return
                mascot.mic = True
                mascot.maybe_listen()
                if mascot.capture is not None:
                    launched += 1
                    wait_at = monotonic()
            if mascot.mic and mascot.capture is None:
                mascot.stop_listening()
        except Exception as err:
            failure = repr(err)
            publish(base/"daily-stop.json",{"instance":daily.instance})
            return
        QTimer.singleShot(220,tick)

    QTimer.singleShot(300,tick)
    try:
        qt.exec()
    finally:
        sounddevice.InputStream = real_input
        perception._play_wave = real_play
    answers = []
    for _,row in reversed(window.data.get("conversation", [])):
        source = row.get("provenance",{})
        if row["kind"] in {"dialogue","assistant"} and not row.get("spontaneous"):
            answers.append({"kind":row["kind"],"text":row["text"],
                            "voice_transcribed":source.get("voice_transcribed",False),
                            "sources":source.get("dialogue_web_sources",[])})
    status = read(base/"daily-status.json")
    report = {"input":"SAPI waveform through microphone stream replacement","platform":qt.platformName(),
              "physical_microphone":False,"failure":failure,"status":status.get("stage"),
              "playback":heard,"collisions_during_playback":collision,"turns":answers,"errors":errors}
    publish(output,report)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    users = [row for row in answers if row["kind"]=="dialogue"]
    verified_forecasts = [row for row in answers if row["sources"]]
    return int(failure is not None or len(heard)!=4 or collision or len(users)!=4
               or len(verified_forecasts)!=2 or users[1]["text"].strip("。")!="練馬区"
               or not all(row["voice_transcribed"] for row in users))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for value in ("profile","model","sources","out"):
        parser.add_argument("--"+value,type=Path,required=True)
    args = parser.parse_args()
    raise SystemExit(run(*((getattr(args,name).resolve()) for name in ("profile","model","sources","out"))))
