"""Parent perspective for real independent DSL results, with no live provider."""
import asyncio
from copy import deepcopy
import json

import pytest
from eva.cognition import experience_context, parent_result, session
from eva.intelligence.prompt_budget import compact, estimate
from eva.kernel import digest
from eva.memory import Store
from test_cognition_session import app_for, assessment, import_file
from test_inquiry_phases import server

FOCUS="normalization-sample.json"
SECOND="other-normalization-sample.json"
PRIVATE="HOLDOUT_PRIVATE_ZWQ"
REPLAY="REPLAY_PRIVATE_ZWQ"
SPEC={"dataset":"facility identifiers","context":"施設識別子の例、照合に使う",
      "criterion":"識別子の外側の空白を除去し英字を小文字にする",
      "input_type":"text","output_type":"text"}
TRAINING=[[" STUDY ","study"],[" Map ","map"],[" Junction  ","junction"],[" COURT","court"]]


async def real_parent(tmp, *, long=False, wrong=False, repeated=False, damage=False):
    seen=[]
    heldout=[[f" {PRIVATE}-{x} ",f"{PRIVATE.lower()}-{x.lower()}" if not wrong else f"unrelated-{x}"]
             for x in ("Arctic","SLATE","Open","WALK")]
    replay=[[f" {REPLAY}-{x*(35 if long else 1)} "] for x in ("Arch","TOP","COCK","OAR")]
    def handler(req):
        wire=json.loads(req.content)
        p=json.loads(wire["messages"][-1]["content"])
        seen.append(p)
        assert req.url.host=="127.0.0.1"
        assert PRIVATE.casefold() not in json.dumps(wire,ensure_ascii=False).casefold()
        assert REPLAY.casefold() not in json.dumps(wire,ensure_ascii=False).casefold()
        if p.get("cognition_stage") not in {"learn","reason"}:
            return server({})
        if p["cognition_stage"]=="learn":
            return server({"dataset":p["datasets"][0]["id"]})
        if p["session"]["focus"] not in {FOCUS,SECOND}:
            return server(assessment("wait",reason="この資料には別の作業はない"))
        if any(e["kind"] in parent_result.KINDS for e in p["recent_outcomes"]):
            return server(assessment("finish",reason="隔離試験の測定範囲だけ確認した"))
        return server(assessment("learn",goal="施設識別子を揃えて比較する",
                                 question="表記を揃える方法は何か",missing="一致を判定する操作を獲得する"))
    app,backend=await app_for(tmp,handler)
    origin=app.store.genome()
    identities=app.store.identity()
    try:
        await import_file(app,tmp,FOCUS,'{"id":" New Site "}')
        for split,examples in (("training",TRAINING),("holdout",heldout),("replay",replay)):
            await import_file(app,tmp,split+".json",json.dumps({"format":"eva-observed-examples/1",
                                     "schema":SPEC,"split":split,"rows":examples}))
        permission_rows=app.store.rows("permissions",100)
        app.configure(background_reasoning=True)
        damaged=False
        for _ in range(7):
            await app.tick(wait=True)
            if any(p.get("session",{}).get("focus")==FOCUS and "parent_learning_result" in p for p in seen):
                break
            if damage and not damaged:
                current=next((r for _,r in session.rows(app.store) if r["seed"]["label"]==FOCUS),{})
                outcome=next((e for e in current.get("journal",[]) if parent_result.is_learning_entry(e)),{})
                if bound:=outcome.get("parent_result_binding"):
                    app.store.delete("operational","isolated-learning-check:"+bound["evaluation"])
                    damaged=True
        assert damaged is damage
        parent=next(row for _,row in session.rows(app.store) if row["seed"]["label"]==FOCUS)
        item,=[e for e in parent["journal"] if parent_result.is_learning_entry(e)] or (None,)
        assert item is not None,(parent,[(p.get("cognition_stage"),p.get("available_actions")) for p in seen])
        wire,=[p for p in seen if p.get("session",{}).get("focus")==FOCUS and
                              any(e["kind"] in parent_result.KINDS for e in p["recent_outcomes"])]
        assert app.store.identity()["id"]==identities["id"] and app.store.identity()["principle"]==identities["principle"]
        assert app.store.rows("permissions",100)==permission_rows
        assert not app.workers and parent["state"]=="finished"
        if repeated:
            before=[(k,digest(v)) for k,v in app.store.rows("experiments",100)]
            app.configure(background_reasoning=False)
            await import_file(app,tmp,SECOND,'{"id":" A different site "}')
            app.configure(background_reasoning=True)
            for _ in range(9):
                await app.tick(wait=True)
                if any(p.get("session",{}).get("focus")==SECOND and "parent_learning_result" in p for p in seen):
                    break
            later=next(row for _,row in session.rows(app.store) if row["seed"]["label"]==SECOND)
            reused,=[e for e in later["journal"] if parent_result.is_learning_entry(e)]
            newer,=[p for p in seen if p.get("session",{}).get("focus")==SECOND and "parent_learning_result" in p]
            assert later["state"]=="finished" and not app.workers
            return app,backend,parent,item,wire,before,later,reused,newer
        return app,backend,parent,item,wire,origin
    except BaseException:
        await app.close()
        await backend.close()
        raise


@pytest.mark.parametrize("long",[False,True])
def test_parent_packet_keeps_bounded_independent_measurement_not_raw_replay_or_alias(tmp_path,long):
    async def go():
        app,backend,parent,item,wire,origin=await real_parent(tmp_path,long=long)
        try:
            view=wire["parent_learning_result"]
            assert set(view)=={"proof","locator","cases","exact","passed","reproduced","mean_steps",
                              "adoption","replay","replay_cases","field_effect","evaluation_scope"}
            assert view["proof"]=="independent_holdout" and view["cases"]==view["exact"]==4
            assert view["passed"] is True and view["reproduced"] is True and view["mean_steps"]>0
            assert view["adoption"]=="current" and view["replay"]=="unlabelled" and view["replay_cases"]==4
            assert view["field_effect"]=="not_measured" and view["evaluation_scope"]=="originating_session_attempt"
            assert estimate(compact(view))<=parent_result.MAX_COMPACT_BYTES
            assert view["locator"]==item["parent_result_binding"]["evaluation"]
            assert digest(app.store.get("experiments",view["locator"]))==app.store.get(
                    "operational","isolated-learning-check:"+view["locator"])["experiment_hash"]
            assert all(x.get("id")!=view["locator"] for x in wire["sources"]+wire["memories"])
            safe,=[e for e in wire["recent_outcomes"] if e["kind"]=="skill_result"]
            assert safe=={"kind":"skill_result","summary":"parent_learning_result","id":parent_result.STATUS_MARKER}
            assert all(x.get("id")!=safe["id"] for x in wire["sources"]+wire["memories"])
            assert estimate(compact(item))>420
            frozen=app.store.db.serialize()
            after,_=session.packet_for(app,parent,session.refs_for(app,parent))
            assert after["parent_learning_result"]==view and app.store.db.serialize()==frozen
            assert not any("parent_result_binding" in r["body"] for r in app.store.db.execute("SELECT body FROM sync_events WHERE body IS NOT NULL"))
            assert app.store.move_genome(app.store.genome()["genome_id"],origin["genome_id"])
            recorded=parent_result.latest(app.store,parent)
            assert {**recorded,"adoption":"current"}==view and recorded["adoption"]=="historical"
            reopened=Store(app.store.path)
            try:
                assert parent_result.latest(reopened,reopened.get("operational",parent["id"]))==recorded
            finally:
                reopened.close()
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())


def test_independent_reproducible_rejection_not_adopted_or_confused_with_unavailable(tmp_path):
    async def go():
        app,backend,parent,item,wire,origin=await real_parent(tmp_path,wrong=True)
        try:
            view=wire["parent_learning_result"]
            assert item["kind"]=="evaluation_failure",item
            assert view["proof"]=="independent_holdout" and view["cases"]==4 and view["exact"]==0
            assert view["passed"] is False and view["reproduced"] is True
            assert view["adoption"]=="not_adopted" and view["replay"]=="not_verified"
            assert view["field_effect"]=="not_measured" and app.store.genome()==origin
            # A missing measurement never manufactures a failed measurement.
            app.store.delete("operational","isolated-learning-check:"+view["locator"])
            assert parent_result.latest(app.store,parent)=={"proof":"unavailable","field_effect":"not_measured"}
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())


def test_owner_relabel_legacy_locator_and_mutation_stay_unavailable(tmp_path):
    async def go():
        app,backend,parent,item,wire,_=await real_parent(tmp_path)
        try:
            view=wire["parent_learning_result"]
            stamp=deepcopy(item["parent_result_binding"])
            assert view["proof"]=="independent_holdout"
            before=app.store.db.total_changes
            def altered(**fields):
                return {**parent,"journal":[{**item,**fields}]}
            expected={"proof":"unavailable","field_effect":"not_measured"}
            assert parent_result.latest(app.store,altered(parent_result_binding=None))==expected
            assert parent_result.latest(app.store,altered(learning_id=["bad"]))==expected
            assert parent_result.latest(app.store,{**parent,"id":"cognition-session:"+"f"*64})==expected
            assert parent_result.latest(app.store,altered(parent_result_binding={**stamp,"candidate":stamp["evaluation"]}))==expected
            assert app.store.db.total_changes==before
            proof_id="isolated-learning-check:"+view["locator"]
            original=app.store.get("operational",proof_id)
            app.store.put("operational",proof_id,{**original,"skills_hash":"f"*64})
            assert parent_result.latest(app.store,parent)==expected
            app.store.put("operational",proof_id,original)
            assert parent_result.latest(app.store,parent)==view
            ident=item["learning_id"]
            owned=app.store.get("experience_learning",ident)
            app.store.put("experience_learning",ident,{**owned,"state":"failed","evaluation":None})
            assert parent_result.latest(app.store,altered(kind="execution_failure"))=={
                "proof":"execution_not_verified","field_effect":"not_measured"}
            assert parent_result.latest(app.store,parent)==expected
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())


@pytest.mark.parametrize("wrong",[True,False])
def test_second_owned_parent_cache_never_masquerades_as_new_evaluation(tmp_path,wrong):
    async def go():
        app,backend,parent,first,wire,before,later,second,newer=await real_parent(tmp_path,wrong=wrong,repeated=True)
        try:
            assert before and before==[(k,digest(v)) for k,v in app.store.rows("experiments",100)]
            assert wire["parent_learning_result"]["proof"]=="independent_holdout"
            assert wire["parent_learning_result"]["passed"] is (not wrong)
            assert newer["parent_learning_result"]=={"proof":"cached_result_not_remeasured","field_effect":"not_measured"}
            assert later["id"]!=parent["id"] and first["learning_id"]!=second["learning_id"]
            first_owned=app.store.get("experience_learning",first["learning_id"])
            second_owned=app.store.get("experience_learning",second["learning_id"])
            assert first_owned["task"]==second_owned["task"]
            assert first_owned["evaluation_origin"]=="own_attempt" and second_owned["evaluation_origin"]=="cached"
            assert {"locator","passed","cases"}.isdisjoint(newer["parent_learning_result"])
            assert not second.get("parent_result_binding")
            if not wrong:
                assert any(REPLAY.casefold() in out.casefold() for out in second_owned["result"]["outputs"])
                original=next(c for c in experience_context.read_cards(app.store)
                              if c["refs"][0]["id"]==first["learning_id"] and c["refs"][0]["table"]=="experience_learning")
                assert "暫定の処理結果" in experience_context.describe(original)
                recalled=[c["record"] for c in newer["memories"] if c["id"]==original["id"]]
                # The normal retrieval may prefer the new related card. Any
                # physically sent learning card keeps existing metadata, not the raw replay.
                assert all("暫定の処理結果" not in c for c in recalled)
            eid=wire["parent_learning_result"]["locator"]
            seal=app.store.get("operational","isolated-learning-check:"+eid)
            assert seal["parent_attempt"]==first_owned["evaluation_attempt"]
            claim={**first_owned["evaluation_attempt"],"parent":later["id"],"owner":second["learning_id"]}
            forged={**second_owned,"evaluation_origin":"own_attempt","evaluation_attempt":claim}
            app.store.put("experience_learning",second["learning_id"],forged)
            borrowed={**first["parent_result_binding"],"owner_hash":digest(forged)}
            assert parent_result.latest(app.store,{**later,"journal":[{**second,"parent_result_binding":borrowed}]})=={
                "proof":"unavailable","field_effect":"not_measured"}
            legacy={k:v for k,v in seal.items() if k!="parent_attempt"}
            app.store.put("operational","isolated-learning-check:"+eid,legacy)
            old_style={**first["parent_result_binding"],"seal_hash":digest(legacy)}
            assert parent_result.latest(app.store,{**parent,"journal":[{**first,"parent_result_binding":old_style}]})=={
                "proof":"unavailable","field_effect":"not_measured"}
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())


def test_damaged_local_seal_keeps_raw_unlabelled_replay_off_actual_next_wire(tmp_path):
    async def go():
        app,backend,parent,item,wire,origin=await real_parent(tmp_path,damage=True)
        try:
            assert app.store.genome()["generation"]==origin["generation"]+1  # prior real adoption is unchanged
            assert item["status"]=="applied" and item.get("parent_result_binding")
            owned=app.store.get("experience_learning",item["learning_id"])
            assert any(REPLAY.casefold() in x.casefold() for x in owned["result"]["outputs"])
            assert wire["parent_learning_result"]=={"proof":"unavailable","field_effect":"not_measured"}
            assert not any("暫定の処理結果" in m.get("record",{}) for m in wire["memories"])
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())


def test_after_human_reply_learning_marker_survives_uncalibrated_budget_then_measured_result(tmp_path,monkeypatch):
    from eva.intelligence.prompt_budget import LocalUsage
    from test_context_learning import test_prepared_learning_resumes_for_admitted_csv_holdout_then_uses_real_dsl

    # Replay the exact failed full-suite branch in its recorded cold estimator
    # mode. Keep its actual loopback contract; do not replace the mocked actor,
    # global budget thresholds or independent learning/calculation workers.
    monkeypatch.setattr(LocalUsage,"factor",lambda self,raw:None)
    test_prepared_learning_resumes_for_admitted_csv_holdout_then_uses_real_dsl(tmp_path,False,True)
