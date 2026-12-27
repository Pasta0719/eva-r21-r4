"""Exact continuation child; protected transfer stand-in, simulated LAMQ."""
import asyncio
import json
import sqlite3

import pytest

import httpx

from continuation_runtime import run
from eva.cognition import observation_experience
from eva.preview_model_transport import MODEL

from eva.app import EVA
from eva.cognition import center, evaluation_observation, session
from eva.kernel import digest
from eva.learning.preview_model import restrict_model_before_start
from eva.preview_model_transport import BACKEND
from test_cognition_session import app_for, assessment, import_file
from test_inquiry_phases import server


@pytest.mark.parametrize("archive_fails",[False,True])
def test_design_hypothesis_is_archived_in_ordinary_continuation(tmp_path,monkeypatch,archive_fails):
    from eva.cognition import design_findings
    original_archive=design_findings.archive
    archive_checks=[]
    def assert_invalid_before_real(store,row,plan,**trusted):
        before=store.db.serialize()
        invalid=({**plan,"target":"evaluation"},{**plan,"contrast":"run_code"},
                 {**plan,"allow":True},{**plan,"prediction":"verified"})
        for change in invalid:
            assert original_archive(store,row,change,**trusted) is None
        assert original_archive(store,row,plan,**{**trusted,"structure_sha256":digest("different epoch")}) is None
        outer=trusted["verified_outcome"]
        assert original_archive(store,row,plan,**{**trusted,"verified_outcome":{**outer,"status":"invented"}}) is None
        assert store.db.serialize()==before
        if archive_fails:
            archive_checks.append("optional_storage_failure_test")
            raise sqlite3.OperationalError("simulated design archive error")
        result=original_archive(store,row,plan,**trusted)
        archive_checks.append(result)
        return result
    monkeypatch.setattr(design_findings,"archive",assert_invalid_before_real)
    rejected_only=True
    tmp_path.chmod(0o700)
    async def exercise():
        title="A warehouse label review"
        blocker_title="Separate legacy question"
        later_name="next-shipment.json"
        bad={"dataset":"dock-notes-b","context":"Old dock crate labels","criterion":"Trim and lowercase dock crate labels",
             "input_type":"text","output_type":"text"}
        good={**bad,"dataset":"dock-notes-g","context":"New dock cargo labels","criterion":"Trim whitespace without changing cargo label casing"}
        stages=(("recall","prepare_learning","learn","wait") if rejected_only else
                ("recall","prepare_learning","learn","recall","prepare_learning","learn","wait"))
        decisions=[]
        dataset_selections=[]
        rejected_wire=[]
        research=[]
        app,backend=await app_for(tmp_path,lambda _:(_ for _ in ()).throw(AssertionError("no model before cold start")))
        try:
            original=app.store.identity()
            initial=app.store.genome()
            for tag,spec in ((("old",bad),) if rejected_only else (("old",bad),("new",good))):
                training=[[f" {tag}-TRAIN-{i} ",f"{tag}-train-{i}" if tag=="old"
                           else f"{tag}-TRAIN-{i}"] for i in range(6)]
                # The independently held old examples disagree with the
                # training hypothesis. R19 must distinguish a measured failure
                # from a refusal before the evaluator. A disjoint registered
                # scope separately supports a useful method.
                holdout=[[f" HIDDEN-HOLDOUT-{tag}-{i} ",f"unrelated-{i}" if tag=="old"
                          else f"HIDDEN-HOLDOUT-{tag}-{i}"] for i in range(6)]
                replay=[[f" HIDDEN-REPLAY-{tag}-{i} "] for i in range(3)]
                for split,rows in (("training",training),("holdout",holdout),("replay",replay)):
                    await import_file(app,tmp_path,f"{tag}-{split}.json",json.dumps(
                        {"format":"eva-observed-examples/1","schema":spec,"split":split,"rows":rows},indent=2))
            for key,_ in app.store.rows("observed_documents",16):
                center._seen(app.store,"observed_documents",key,reason="already_observed")

            blocker=session.new(app,{"table":"cognition_branch","record":"old-request","content":digest("old-request"),
                        "label":blocker_title,"refs":[],"experience":"","depth":0})
            app.configure(initiative=True)
            blocker=session._human_notice(app,blocker,"ask","旧版で別件の資料を求めた質問","legacy-test",None,"old-key")
            assert blocker["state"]=="waiting_for_human"
            row=session.new(app,{"table":"cognition_branch","record":"dock-work","content":digest(title),
                     "label":title,"refs":[],"experience":"","depth":0})
            row=session.save(app.store,row,reasoning={"question":"Can we normalize dock tags reliably?",
                "hypothesis":"Trim and lowercase cargo labels; verify an admitted scope","goal":"Test dock label normalization"})
            assert app.store.genome()==initial
            restrict_model_before_start(app)
            app.configure(background_enabled=True,background_reasoning=True,initiative=False,semantic_memory=False)
            with app.store.transaction():
                observation_experience.retain(app.store,"b"*64,"matched","synthetic_observation")
        finally:
            await app.close()
            await backend.close()

        def decision(req):
            wire=json.loads(req.content)
            raw=json.dumps(wire,ensure_ascii=False).casefold()
            assert all(secret not in raw for secret in (
                "hidden-holdout","hidden-replay","unrelated-0","旧版で別件の資料を求めた質問"))
            p=json.loads(wire["messages"][-1]["content"])
            if p.get("cognition_stage")=="learn":
                expected=bad if len(dataset_selections)==0 else good
                [selected]=[d for d in p["datasets"] if d["dataset"]==expected["dataset"]]
                assert len(p["datasets"])==1    # grounded preparation selects exact descriptor
                dataset_selections.append(expected["dataset"])
                return server({"dataset":selected["id"]})
            if p.get("cognition_stage")=="calculate":
                candidate=next(s["id"] for s in p["skills"] if s["signature"]=="text → text")
                ident=next(v["id"] for v in p["variables"] if v.get("preview")==" New-Truck ")
                return server({"steps":[{"op":candidate,"args":[ident]}]})
            actions=p.get("available_actions",[])
            assert "ask" not in actions
            focus=p.get("session",{}).get("focus")
            if p["session"].get("origin")==session.OUTCOME_RESEARCH:
                structure=p["self_structure"]
                assert structure["scope"]=="read_only_roles_not_live_authority"
                assert {r["role"] for r in structure["roles"]}=={"research","evaluation"}
                assert "owner" not in structure and "genome_at_observation" not in structure
                assert len(json.dumps(structure,separators=(",",":")).encode()) <= 420
                action="defer" if research else "recall"
                if p.get("budget_phase")=="select":
                    return server({"action":action})
                witness=p["continuation_context"]["prior_evaluation" if rejected_only else "prior_acquisition"]
                assert witness["scope"]=="previous_independent_holdout_only"
                assert len(p["session"]["origin_record_id"])==64
                if rejected_only:
                    assert witness=={"status":"independent_holdout_rejected","scope":"previous_independent_holdout_only",
                                     "reproduced":True,"adoption":"not_adopted"}
                else:
                    assert witness["skill_id"] in adopted["inherited_skill_ids"]
                research.append(action)
                finding={} if action!="defer" else {"design_finding":
                    {"target":"research","contrast":"compare_search_order","prediction":"uncertain"}}
                return server(assessment(action,**finding,hypothesis="Search order may change coverage.",
                    question="Will normalized tags retain meaningful capitalization?",
                    missing="Need to inspect existing local registry material and settle remaining uncertainty",
                    search_plan={"scope":"documents","terms":[],"files":["old-training.json" if rejected_only else "new-training.json"],"mode":"lines","lines":[1,4]}))
            assert "self_structure" not in p
            if focus==later_name:
                act="wait" if any(e["kind"]=="measured_result" for e in p["recent_outcomes"]) else "calculate"
                if p.get("budget_phase")=="select":
                    return server({"action":act})
                return server(assessment(act,calculation_goal="Normalize this unseen shipment label"))
            if focus!=title:
                if p.get("budget_phase")=="select":
                    return server({"action":"wait"})
                return server(assessment("wait",reason="No appropriate standalone work on the old exchange"))
            i=len(decisions)
            act=stages[i] if i<len(stages) else "wait"
            if p.get("budget_phase")=="select":
                return server({"action":act})
            decisions.append(act)
            tag,spec=("old",bad) if i<3 else ("new",good)
            target_file=f"{tag}-training.json"
            if i==3:
                observed=p.get("continuation_context",{}).get("last_learning",{})
                direct=p.get("parent_learning_result",{})
                assert ((observed.get("scope"),observed.get("passed"))==("independent_holdout",False)
                    or (direct.get("proof"),direct.get("passed"))==("independent_holdout",False)),p
                rejected_wire.append((observed,direct))
            if act=="recall":
                return server(assessment("recall",missing="Need admitted scope description",
                    search_plan={"scope":"documents","terms":[],"files":[target_file],"mode":"lines","lines":[1,4]}))
            if act in {"prepare_learning","learn"}:
                target=next(s for s in p["sources"] if s["file"]==target_file)
                proof={"source":target["id"],"quote":'"format": "eva-observed-examples/1"'}
                if act=="prepare_learning":
                    return server(assessment(act,**proof,missing="Need confirmed reusable label normalization",
                        learning_task={**{k:spec[k] for k in ("dataset","input_type","output_type","criterion")},
                           "operation":"Normalize dock labels","collection":"Use registered independent evaluation"}))
                return server(assessment(act,**proof,missing="Test the prepared reusable label operation"))
            return server(assessment("wait",reason="No further supported comparison is needed"))

        database=tmp_path/"eva.sqlite"
        (tmp_path/"eva.db").rename(database)
        database.chmod(0o600)
        (tmp_path/"lab").mkdir(mode=0o700,exist_ok=True)
        (tmp_path/"lab").chmod(0o700)
        identity=lambda p:[p.stat().st_dev,p.stat().st_ino]
        pin={"root":identity(tmp_path),"db":identity(database)}
        stopped=[]
        class SimulatedLAMQ(httpx.MockTransport):
            async def finish(self,status):
                stopped.append(status)
        def handler(req):
            if req.method=="GET":
                return httpx.Response(200,json={"data":[{"id":MODEL,"context_length":8192,
                    "structured_mode":"json_schema","capabilities":["chat","structured"]}]})
            if not req.url.path.endswith("/chat/completions"):
                return httpx.Response(404)
            raw=decision(req)
            if not json.loads(req.content).get("stream"):
                return raw
            # The existing scripted decision handler emits an OpenAI response.
            payload=raw.json()
            msg=payload["choices"][0]["message"]
            packet={"choices":[{"index":0,"delta":{"content":msg["content"]},"finish_reason":"stop"}]}
            return httpx.Response(200,headers={"content-type":"text/event-stream"},
                content="data: "+json.dumps(packet)+"\n\ndata: [DONE]\n\n")
        await run(tmp_path,pin,120,SimulatedLAMQ(handler))
        assert stopped==["evidence_wait"]
        assert research==["recall","defer"] and rejected_wire
        assert identity(database)==pin["db"]
        assert not list(tmp_path.glob("eva.sqlite-*"))
        reopened=EVA(database,tmp_path/"lab")
        try:
            assert reopened.store.identity()==original
            assert reopened.store.genome()==initial
            child,=[r for _,r in session.rows(reopened.store,50) if r["seed"]["table"]==session.OUTCOME_RESEARCH]
            assert child["state"]=="waiting"
            from eva.cognition.design_findings import KIND
            if archive_fails:
                assert reopened.store.rows("operational",2,kind=KIND)==[]
                assert archive_checks==["optional_storage_failure_test"]
            else:
                [(key,finding)]=reopened.store.rows("operational",2,kind=KIND)
                assert finding["scope"]=="verification_trial_registered_not_applied"
                assert finding["verification"]["status"]=="candidate_trialling"
                assert finding["evidence"]=="proposed" and finding["apply_allowed"] is False
                assert finding["target"]=="research" and finding["failure_impact"]=="missed_relevant_source"
                assert finding["session"]==child["id"]
                assert "HIDDEN" not in json.dumps(finding)
                assert archive_checks==[key]
            assert any(e["kind"]=="retrieval" for e in child["journal"])
        finally:
            await reopened.close()
    asyncio.run(exercise())
