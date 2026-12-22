"""Ordinary Bridge chat against malformed legacy SQLite state and a mock API."""
import asyncio
import json
from datetime import UTC, datetime

import pytest

from eva.emotion import BASELINE, update
from eva.gui import Bridge
from eva.memory import Store
from test_cognition_session import app_for
from test_prompt_budget import result


@pytest.mark.parametrize("case",["missing_channel","naive_timestamp","bad_channel","bad_receptivity","missing_row"])
def test_ordinary_bridge_delivery_recovers_legacy_affect_without_changing_identity(tmp_path,case):
    async def go():
        requests=[]
        def handle(req):
            requests.append(json.loads(req.content))
            return result("子、丑、寅、卯、辰、巳、午、未、申、酉、戌、亥です。",490,70)
        app,backend=await app_for(tmp_path,handle)
        bridge=Bridge(tmp_path/"unused.db",tmp_path)
        bridge.app,bridge.loop,bridge.stop_signal=app,asyncio.get_running_loop(),asyncio.Event()
        delivered=asyncio.Queue()
        bridge.result.connect(lambda name,value:delivered.put_nowait((name,value)))
        bridge.failure.connect(lambda name,value:delivered.put_nowait(("failure",value)))
        try:
            ordinary=app.store.get("emotion_states","current")
            ordinary["perceived_control"]=.77
            reg={"receptivity":.43}
            if case=="missing_channel":
                ordinary.pop("curiosity")
            elif case=="naive_timestamp":
                ordinary["timestamp"]="2026-08-25T16:40:00"
            elif case=="bad_channel":
                ordinary["curiosity"]={"value":.2}
                ordinary["valence"]=True
            elif case=="bad_receptivity":
                reg={"receptivity":"legacy-unknown"}
            if case=="missing_row":
                app.store.delete("emotion_states","current")
                reg=[]
            else:
                app.store.put("emotion_states","current",ordinary)
            app.store.put("operational","emotion_response",reg)
            identity,genome=app.store.identity(),app.store.genome()
            permissions=app.store.rows("permissions")
            private_note=app.store.episode("observation","未公開の作業記録",{"private":True})
            turn="chat:test-legacy-emotion"
            assert bridge.call(turn,lambda e:e.chat("日本の十二支を順に教えてください。",turn_id=turn))
            name,text=await asyncio.wait_for(delivered.get(),4)
            assert name==turn,text
            assert "子、丑、寅" in text
            assert len(requests)==1 and "pseudo_affect" not in str(requests[0])
            replies=[r for _,r in app.store.rows("episodes") if r["kind"]=="assistant"]
            assert len(replies)==1 and not replies[0].get("reply_failed")
            repaired=app.store.get("emotion_states","current")
            assert set(repaired)=={*BASELINE,"timestamp"}
            assert all(type(repaired[k]) in (int,float) and 0.<=repaired[k]<=1. for k in BASELINE)
            assert datetime.fromisoformat(repaired["timestamp"]).utcoffset().total_seconds()==0.
            assert app.store.identity()==identity and app.store.genome()==genome
            assert app.store.rows("permissions")==permissions
            assert app.store.get("episodes",private_note)["text"]=="未公開の作業記録"
        finally:
            await app.close()
            await backend.close()
        reopened=Store(tmp_path/"eva.db")
        try:
            assert reopened.get("emotion_states","current")==repaired
            assert reopened.identity()==identity and reopened.genome()==genome
        finally:
            reopened.close()
    asyncio.run(go())


def test_only_malformed_components_are_reinitialized(tmp_path):
    store=Store(tmp_path/"eva.db")
    at=datetime(2030,1,2,3,0,tzinfo=UTC)
    try:
        original={**BASELINE,"curiosity":.81,"arousal":.23,"timestamp":"unknown"}
        original.pop("social_interest")
        store.put("emotion_states","current",original)
        store.put("operational","emotion_response",{"receptivity":.42})
        observed=update(store,at=at)
        assert observed=={**BASELINE,"curiosity":.81,"arousal":.23,"timestamp":at.isoformat()}
        assert store.get("operational","emotion_response")["receptivity"]==pytest.approx(.42)
        unchanged=update(store,at=at)
        assert unchanged==observed
    finally:
        store.close()
