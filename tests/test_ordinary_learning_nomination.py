"""Normal learn/adopt/apply, with a scripted model; no retained-A proof."""
import asyncio
import json
import pytest
from eva.app import EVA
from eva.cognition import session
from eva.kernel import digest
from test_cognition_session import app_for, assessment, import_file
from test_inquiry_phases import server


@pytest.mark.parametrize("paired_disposition",[None,"unmeasured_outside_scope","unmeasured_capture_spent"])
def test_normal_learning_selection_is_captured_but_not_attested(tmp_path,paired_disposition):
    async def go():
        def handler(req):
            packet=json.loads(json.loads(req.content)["messages"][-1]["content"])
            assert "ordinary_learning_nomination" not in json.dumps(packet)
            stage=packet["cognition_stage"]
            if stage=="learn":
                return server({"dataset":packet["datasets"][0]["id"]})
            if stage=="calculate":
                ref=next(v["ref"] for v in packet["variables"] if v["ref"].endswith(".sample"))
                return server({"steps":[{"op":packet["skills"][-1]["id"],"type":"text","args":[ref]}]})
            recent=packet["recent_outcomes"]
            if any(x["kind"]=="measured_result" for x in recent):
                return server(assessment("finish"))
            if any(x["kind"]=="skill_result" for x in recent):
                return server(assessment("calculate",missing="台帳の新しい入力を新能力で照合する"))
            return server(assessment("learn",missing="施設名の余白と大文字を統一する能力が不足"))
        app,backend=await app_for(tmp_path,handler)
        probes=[]
        try:
            if paired_disposition:
                from eva.cognition.experience_learning import PAIRED_CAPTURE_SPENT, PAIRED_OUTSIDE_SCOPE
                from eva.learning.typed_method_dispatch import Offer
                async def declined_nomination(*args,**kwargs):
                    # No inherited A or evaluator is fabricated for this test.
                    return Offer("incumbent_no_proven_applicability")
                async def different_scope(task,attempt,*,task_scope,source_check):
                    source_check()
                    probes.append((task.key,task_scope))
                    return PAIRED_CAPTURE_SPENT if paired_disposition=="unmeasured_capture_spent" else PAIRED_OUTSIDE_SCOPE
                app.evolution._trusted_typed_nomination=declined_nomination
                app.experience_learning._protected_paired_acquisition=different_scope
            await import_file(app,tmp_path,"registry.json",'{"sample":" Central Depot "}')
            spec={"dataset":"facility-check","context":"施設名の台帳照合","criterion":"余白と大文字を統一",
                  "input_type":"text","output_type":"text"}
            splits={"training":[[" Zebra ","zebra"],[" BRANCH ","branch"],[" Alley","alley"],[" EAST","east"]],
                    "holdout":[["\tOak  ","oak"],[" HALL ","hall"],[" Post","post"],[" LAGOON ","lagoon"]],
                    "replay":[[" New Plaza "]]}
            for split,examples in splits.items():
                await import_file(app,tmp_path,split+".json",json.dumps({"format":"eva-observed-examples/1",
                    "schema":spec,"split":split,"rows":examples}))
            identity=app.store.identity()
            parent_genome=app.store.genome()["genome_id"]
            epoch=app.store.genome_pointer_epoch(identity["id"],parent_genome)
            prior=set(app.store.genome()["inherited_skill_ids"])
            app.configure(background_reasoning=True)
            for _ in range(5):await app.tick(wait=True)
            new=set(app.store.genome()["inherited_skill_ids"])-prior
            assert len(new)==1
            journal=next(r["journal"] for _,r in session.rows(app.store) if r["seed"]["label"]=="registry.json")
            learned=next(x for x in journal if x["kind"]=="skill_result")
            assert learned["evaluation"] and any(x["passed"] and x["repeatable"] for x in learned["evaluation"])
            row=app.store.get("experience_learning",learned["learning_id"])
            choice=row["ordinary_learning_nomination"]
            assert row.get("paired_attribution")==paired_disposition
            assert learned.get("paired_attribution")==row.get("paired_attribution")
            assert probes==([(row["task"],choice["task_scope_sha256"])] if paired_disposition else [])
            assert choice=={
                "format":"eva-local-ordinary-learning-nomination/1","trust":"local_choice_only",
                "owner":identity["id"],"genome":parent_genome,"epoch":epoch,
                "session":row["evaluation_attempt"]["parent"],
                "attempt_sha256":digest(row["evaluation_attempt"]),
                "model_plan_sha256":digest(next(j for j in journal if j.get("dataset_selection"))),
                "task_scope_sha256":digest(["typed-observed-task/1",row["task"],row["sources"]]),
                "training_sha256":digest(splits["training"]),"input_type":"text","output_type":"text",
            }
            assert all(value not in json.dumps(choice) for value in ("Zebra","LAGOON","holdout","New Plaza"))
            from eva.cognition.ordinary_learning_nomination import capture
            from eva.learning import Task
            local=Task(row["task"],"",spec["input_type"],spec["output_type"],splits["training"],splits["holdout"])
            with app.store.transaction():
                assert capture(app.store,local,row["evaluation_attempt"],row["sources"]) is None
            measured=next(x for x in journal if x["kind"]=="measured_result")
            assert measured["outputs"]==["central depot"] and set(measured["skill_ids"])==new
            assert app.store.identity()["id"]==identity["id"]
            assert app.store.identity()["principle"]==identity["principle"]
            assert app.store.identity()["current_genome"]!=identity["current_genome"]
            assert app.store.rows("knowledge_claims")==[]  # nothing provisional promoted
        finally:
            await app.close()
            await backend.close()
        reopened=EVA(tmp_path/"eva.db",tmp_path/"lab")
        try:
            saved=reopened.store.get("experience_learning",learned["learning_id"])
            assert saved["ordinary_learning_nomination"]==choice
            assert saved["state"]=="applied"
            assert reopened.store.identity()["id"]==identity["id"]
        finally:
            await reopened.close()
    asyncio.run(go())

