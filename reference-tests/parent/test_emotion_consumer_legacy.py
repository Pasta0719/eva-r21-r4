"""Read-only normal activity ranking on persisted legacy emotion state."""
import asyncio
import json

import pytest

from eva.cognition import session
from eva.emotion import BASELINE, update
from test_cognition_session import app_for, assessment, import_file
from test_inquiry_phases import server


@pytest.mark.parametrize("variant", ["healthy","missing","types","range","missing_row"])
def test_normal_tick_consumes_valid_projection_without_rewriting_legacy_state(tmp_path,variant):
    async def go():
        packets=[]
        def transport(req):
            packets.append(json.loads(json.loads(req.content)['messages'][-1]['content']))
            return server(assessment("wait",reason="明日の記録がまだない。",missing="明日の観測条件"))
        app,endpoint=await app_for(tmp_path,transport)
        try:
            await import_file(app,tmp_path,"ice-samples.txt","氷サンプルの重量は40gです。次の測定は明日です。")
            record=app.store.get("emotion_states","current")
            record.update(curiosity=.37,perceived_control=.76)
            missing=set()
            if variant=="missing":
                record.pop("curiosity")
                missing.add("curiosity")
            elif variant=="types":
                record.update(curiosity={"value":.37},perceived_control="unknown")
                missing={"curiosity","perceived_control"}
            elif variant=="range":
                record.update(curiosity=1.81,perceived_control=-1.9)
                missing={"curiosity","perceived_control"}
            elif variant=="missing_row":
                missing={"curiosity","perceived_control"}
            if variant=="missing_row":
                app.store.delete("emotion_states","current")
                record=None
            else:
                app.store.put("emotion_states","current",record)
            owned=[app.store.identity(),app.store.genome(),app.store.rows("permissions")]
            # The periodic once-every-six-ticks emotional update does not
            # coincide with this real scheduler recipient.
            assert app.tick_count in (0,1)
            app.configure(background_reasoning=True,initiative=False)
            for _ in range(2):
                await app.tick(wait=True)
            assert len(packets)==1
            key,row=session.rows(app.store)[0]
            assert row["state"]=="waiting"
            assert packets[0]["session"]["id"]==key
            fed=dict(zip(row["dispatch_selection"]["feature_names"],row["dispatch_selection"]["features"]))
            for k in ("curiosity","perceived_control"):
                assert fed[k]==(BASELINE[k] if k in missing else record[k])
            assert app.store.get("emotion_states","current")==record
            assert app.store.rows("knowledge_claims")==[]
            assert [app.store.identity(),app.store.genome(),app.store.rows("permissions")]==owned
            healthy=update(app.store)
            assert all(type(healthy[k]) in (int,float) and 0<=healthy[k]<=1 for k in BASELINE)
        finally:
            await app.close()
            await endpoint.close()
    asyncio.run(go())


def test_read_fractions_only_returns_asked_channels(tmp_path):
    from eva.emotion import read_fractions
    from eva.memory import Store
    store=Store(tmp_path/"state.db")
    try:
        state=store.get("emotion_states","current")
        data={**state,"curiosity":.11,"social_interest":{"unknown":True},"frustration":None,
              "legacy_free_prose":"not a fraction"}
        store.put("emotion_states","current",data)
        selected=read_fractions(store,("curiosity","social_interest","frustration"))
        assert selected=={"curiosity":.11,"social_interest":BASELINE["social_interest"],
                          "frustration":BASELINE["frustration"]}
        assert store.get("emotion_states","current")==data
    finally:
        store.close()
