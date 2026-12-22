"""Replay Japanese audio through Daily voice_chat, local Whisper, and real JMA."""
import argparse
import asyncio
from datetime import datetime, timedelta
import json
import os
from pathlib import Path

import sounddevice

from daily_mic_reference import WaveStream, synth
from eva.app import EVA
from eva.daily import Daily, profile
from eva.perception import sapi_voice
from eva.research.browser_web import WIBY
from eva.research.jma_dialogue import AREAS_URL, FORECAST_URL, JST


async def run(directory, model, output):
    directory.mkdir()
    profile(directory)
    os.environ["EVA_WHISPER_MODEL"] = str(model)
    daily = Daily(directory,authorize_public=True,public_providers=["Crossref","Web"],web_frontend=WIBY)
    app = EVA(directory/"eva.db",directory/"experiments",daily=daily)
    sapi, japanese = sapi_voice()
    if not japanese:
        raise RuntimeError("Japanese SAPI synthesizer unavailable")
    reader = daily.dialogue_forecast
    request = reader._json
    urls = []
    results = []
    tomorrow = (datetime.now(JST).date()+timedelta(days=1)).isoformat()

    async def observe(url, allowed):
        urls.append(url)
        return await request(url, allowed)

    reader._json = observe
    original = sounddevice.InputStream
    await app.start()
    try:
        for key, phrase, expected, office in (
            ("single","明日の天気を教えて東京都練馬区で検索","練馬区","130000"),
            ("ask","明日の天気は？",None,None),
            ("answer","東京都練馬区","練馬区","130000"),
            ("tokyo","東京都府中市の明日の天気を教えて","府中市","130000"),
            ("hiroshima","広島県府中市の明日の天気を教えて","府中市","340000"),
            ("ambiguous","府中市の明日の天気を教えて",None,None),
        ):
            if key == "ask":
                app.store.put("operational","dialogue-weather",{})
            samples = synth(sapi,phrase,directory/(key+".wav"),6144)

            class Replay(WaveStream):
                def __enter__(self):
                    return self

                def __exit__(self,*args):
                    pass

            sounddevice.InputStream = lambda **settings: Replay(samples)
            before = len(urls)
            answer = await app.voice_chat(turn_id=key)
            incoming = app.store.get("episodes",key,{})
            reply = next((row for _,row in app.store.rows("episodes",32,kind="assistant")
                          if row["provenance"].get("conversation_event")==key),{})
            sources = reply.get("provenance",{}).get("dialogue_web_sources",[])
            if office:
                passed = (len(sources)==1 and sources[0]["location"]==expected
                          and sources[0]["forecast_date"]==tomorrow
                          and sources[0]["url"]==FORECAST_URL.format(office))
            else:
                passed = "天気ですか" in answer or "市区町村" in answer
                passed &= not sources and all(url==AREAS_URL for url in urls[before:])
            results.append({"turn":key,"requested_audio":phrase,"transcribed":incoming.get("text"),
                            "asr":incoming.get("provenance",{}).get("voice_transcribed",False),
                            "reply":answer,"sources":sources,"urls":urls[before:],"passed":passed})
    finally:
        sounddevice.InputStream = original
        await app.close()
    report = {"physical_microphone":False,"audio":"Japanese SAPI PCM as input to the microphone stream",
              "model":model.name,"expected_date":tomorrow,"results":results}
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    return int(not all(row["passed"] and row["asr"] for row in results))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("profile","model","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    args = parser.parse_args()
    raise SystemExit(asyncio.run(run(args.profile.resolve(),args.model.resolve(),args.out.resolve())))
