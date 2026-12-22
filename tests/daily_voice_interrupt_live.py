"""Real Windows SAPI playback-cancel smoke, without opening the microphone."""
import asyncio
import json
from time import monotonic

from eva.perception import Perception


async def run():
    audio = Perception(None, None, None, None)
    first = asyncio.create_task(audio.say("音声の中断を確認します。" * 16))
    for _ in range(240):
        if audio.active.get("speech") == "speaking":
            break
        if first.done():
            await first
        await asyncio.sleep(.02)
    assert audio.active.get("speech") == "speaking"
    await asyncio.sleep(.35)
    assert not first.done()
    at = monotonic()
    audio.stop_speech()
    await asyncio.wait_for(first, timeout=3)
    milliseconds = round((monotonic() - at) * 1000)
    assert not audio.active.get("speech")
    print(json.dumps({"platform": "native Windows SAPI", "interruption_ms": milliseconds,
                      "microphone_opened": False, "status": "PASS"}), flush=True)


if __name__ == "__main__":
    asyncio.run(run())
