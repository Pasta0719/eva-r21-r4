import asyncio
import json

import httpx
import numpy as np
import pytest

from eva.cognition import session, specialists
from eva.gui.observation import sample
from test_cognition_session import app_for, assessment, import_file
from test_inquiry_phases import server


@pytest.mark.parametrize(("term","linked","name"),[
    ("hygrometer","silica calibration","storage.txt"),
    ("tide gauge","harbour datum","coast.txt"),
    ("brine salinity","conductivity","lab-note.txt"),
])
def test_normal_tick_exposes_graph_goals_and_nine_rank_inputs(tmp_path, term, linked, name):
    async def go():
        packets=[]
        def handler(req):
            wire=json.loads(req.content)
            packet=json.loads(wire["messages"][-1]["content"])
            packets.append(packet)
            return server(assessment("wait",source=packet["sources"][0]["id"],
                quote=term,goal=f"Compare the {term} readings",question=f"What changed for {term}?",
                reason="An independently observed comparison is not available",missing="Independent comparison"))
        app,b=await app_for(tmp_path,handler)
        try:
            k=app.workspace.knowledge
            base=k.concept(term)
            other=k.concept(linked)
            k.connect(base,other,strength=.85,confidence=.9)
            await import_file(app,tmp_path,name,f"The {term} recorded an unfamiliar sample without an independent comparison.")
            app.configure(background_reasoning=True)
            for _ in range(3):
                await app.tick(wait=True)
            _, row=session.rows(app.store)[0]
            assert row["state"]=="waiting", row["journal"]
            assert packets[0]["specialists"]["association"]==[linked]
            assert other in row["specialist_context"]["attention"]
            assert set(row["dispatch_selection"]["specialist_deltas"])==set(specialists.ROLES)
            assert row["dispatch_selection"]["specialist_deltas"]["Association"]>0
            comp=row["dispatch_selection"]["specialist_comparison"]
            assert comp["scope"]=="same_candidates_same_draw" and comp["activity_outcomes"]=="not_measured"
            assert set(comp["without_role"])==set(specialists.ROLES)
            goal=app.store.get("goals",row["goal_id"])
            assert goal["status"]=="hold" and term in goal["description"]
            assert app.store.get("interests",base)["learning_progress"] is None
            assert sample(app)
            changes=app.store.db.execute("SELECT body FROM sync_events WHERE body IS NOT NULL").fetchall()
            assert not any(name in rec["body"] for rec in changes)
            assert not app.store.get("concepts",base).get("_local_experience")
        finally:
            await app.close()
            await b.close()
    asyncio.run(go())


def test_rank_comparison_detects_actual_change_not_outcome(tmp_path):
    async def go():
        app,b=await app_for(tmp_path,lambda _:server({}))
        try:
            pool=[({"id":"with_graph","priority":.03,"proposed_activity":"same","specialist_deltas":{"Association":.04}},np.zeros(12)),
                  ({"id":"base","priority":.01,"proposed_activity":"same","specialist_deltas":{"Association":0}},np.zeros(12))]
            chosen,_=app.workspace.bandit.choose(pool,shared_draw=True)
            c=chosen["specialist_comparison"]
            assert (c["chosen"],c["without_all"],c["without_role"]["Association"])==("with_graph","base","base")
            assert c["changed_choice"] and c["activity_outcomes"]=="not_measured"
        finally:
            await app.close()
            await b.close()
    asyncio.run(go())


def test_arxiv_end_to_end_requires_opt_in_and_preserves_abstract_scope(tmp_path):
    from eva.research import Research
    async def go():
        calls=[]
        def transport(req):
            calls.append(req)
            if req.url.host=="export.arxiv.org":
                return httpx.Response(200, headers={"Content-Type":"application/atom+xml"},content=b"""
                    <feed xmlns="http://www.w3.org/2005/Atom">
                      <entry><id>http://arxiv.org/abs/2501.12345v2</id><title>Wave calibration</title>
                      <summary>Offshore readings need a land control.</summary></entry>
                      <entry><id>http://localhost/abs/2501.12345</id><title>No</title><summary>A private endpoint.</summary></entry>
                    </feed>""")
            return httpx.Response(200,json={})
        app,b=await app_for(tmp_path,lambda _:server({}))
        research=Research(app.store,app.router,app.resources,transport=httpx.MockTransport(transport))
        try:
            with pytest.raises(PermissionError):
                await research.investigate("wave calibration",manual=True)
            assert not calls
            app.store.put("permissions","web",{"enabled":True})
            await research.investigate("wave calibration",manual=True)
            assert {req.url.host for req in calls}=={"en.wikipedia.org","api.crossref.org"}
            calls.clear()
            app.store.put("permissions","web",{"enabled":True,"arxiv":True})
            result=await research.investigate("wave calibration",manual=True)
            assert len(result["sources"])==1
            source=app.store.get("research_sources",result["sources"][0])
            assert source["coverage"]=="abstract" and source["url"]=="https://arxiv.org/abs/2501.12345v2"
            request=next(req for req in calls if req.url.host=="export.arxiv.org")
            assert request.url.params["search_query"]=='all:"wave calibration"'
        finally:
            await research.http.aclose()
            await app.close()
            await b.close()
    asyncio.run(go())
