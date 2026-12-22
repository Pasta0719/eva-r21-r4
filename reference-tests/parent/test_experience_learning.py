"""Pinned compatible HTTP simulation; real scheduler/database/split/DSL worker.
Owner Windows, LAMQ and real model inference are deliberately not exercised.
"""
import asyncio
import json

import httpx
import pytest

from eva.app import EVA
from eva.cognition.experience_learning import ExperienceLearning, input_key, parse_table
from eva.gui.observation import _pipeline_report, sample
from eva.kernel import now
from eva.evolution import initial_tasks


CASES = [
    ("施設名の台帳を照合するとき、余白や表記が異なる名前の扱いに困る。",
     "施設名の台帳の表記照合", "余白と大文字を統一した結果", "text", "text",
     [" Zebra ", " BRANCH ", " Alley", " EAST", "\tOak  ", " HALL ", " Post", " LAGOON "],
     " New Plaza ", lambda x: x.strip().lower()),
    ("観測列の測定誤差を比較したいが、計器の観測列から代表値を作れない。",
     "計器の観測列の測定誤差を比較", "測定誤差の中央値", "nums", "num",
     [[5,2,8], [4,6,12], [-7,2,1], [15,0,19], [4,5,9], [2,13,-4], [8,10,11], [3,-9,20]],
     [-2,4,9], lambda x: sorted(x)[1]),
    ("温室の給水点検で、数値を見ても要確認か分類できない。",
     "温室の給水点検を数値から分類", "点検表に記録された要確認ラベル", "num", "bool",
     [1, 3, 7, 9, 0, 2, 8, 10], 6, lambda x: x < 5),
]


def scenario(tmp_path, case, *, classification="capability", invalid=False, misleading=False):
    async def execute():
        aim, context, criterion, it, ot, values, replay, oracle = case
        model = "qwen4-35b-a3b"
        calls = []
        def simulate(request):
            if request.url.path.endswith("/models"):
                return httpx.Response(200,json={"data":[{"id":model,"context_length":8192}]})
            body=json.loads(request.content)
            assert request.url.path=="/v1/chat/completions" and body["model"]==model
            packet=json.loads(body["messages"][-1]["content"])
            assert packet["experience"]["aim"]==aim
            assert len(packet["datasets"])==1
            assert packet["datasets"][0]["context"]==context
            assert set(packet["datasets"][0])=={"id","dataset","context","criterion","input_type","output_type","sets"}
            calls.append(body)
            wire=json.dumps({"gap":classification,"dataset":"D1","reason":"経験上の不足と観測例を比較しました。",
                             "task":criterion},ensure_ascii=False)
            if body["stream"]:
                return httpx.Response(200,text="data: "+json.dumps({"choices":[{"delta":{"content":wire},
                      "finish_reason":"stop"}]})+"\n\ndata: [DONE]\n\n")
            return httpx.Response(200,json={"choices":[{"message":{"content":wire},"finish_reason":"stop"}]})
        def forbidden(request):
            assert request.method != "POST", "pinned request cannot use another backend"
            return httpx.Response(404)
        transports = {k:httpx.MockTransport(forbidden) for k in ("local-ollama","local-llama")}
        transports["pinned"]=httpx.MockTransport(simulate)
        db=tmp_path/"eva.db"
        lab=tmp_path/"lab"
        app=EVA(db,lab,transports=transports, _legacy_regression=True)
        spec={"dataset":"approved-example-set","context":context,"criterion":criterion,"input_type":it,"output_type":ot}
        train=[[x,oracle(x)] for x in values[:4]]
        holdout=[[x,oracle(x)] for x in values[4:]]
        if invalid:
            holdout[0]=train[0]
        if misleading:
            holdout[0][1]="this labelled result deliberately conflicts with the learned transformation"
        for split, rows in [("training",train),("holdout",holdout),("replay",[[replay]])]:
            path=tmp_path/(split+".json")
            path.write_text(json.dumps({"format":"eva-observed-examples/1","schema":spec,"split":split,"rows":rows},
                           ensure_ascii=False),encoding="utf-8")
            await app.perception.import_file(path)
        app.configure(background_reasoning=False, semantic_memory=False, initiative=False)
        await app._process_events()
        assert len(app.store.rows("observed_documents", status="complete"))==3
        # Begin from an unresolved inquiry (or a low-yield activity) as recorded by the existing component.
        if ot=="bool":
            origin="history"
            app.store.put("goals","goal-ref",{"description":context})
            original={"hypothesis":aim,"kind":"research","goal_ids":["goal-ref"],"gain":.1,"private":True}
        else:
            origin="inquiry_threads"
            original={"id":"origin","question":aim,"state":"awaiting_evidence","refs":[],
                      "reason":"unsupported_local_operation","history":[],"at":now()}
        app.store.put(origin,"origin",original)
        app.store.episode("dialogue","previous memory", key="legacy")
        await app.evolution.improve(next(t for t in initial_tasks() if t.key=="lab:word-count"))
        identity=app.store.identity()
        initial_ids=set(app.store.genome()["inherited_skill_ids"])
        old_skill_keys={k:app.store.get("skills",k) for k in initial_ids}
        assert initial_ids
        permissions=app.store.rows("permissions")
        app.registry.configure("compatible","http://127.0.0.1:8000/v1",key="pinned",schema_format="prompt")
        await app.registry.refresh()
        mid=next(k for k,r in app.store.rows("model_registry") if r["model_id"]==model)
        app.store.put("operational","inference",{"routes":{"think":mid},"auto":False})
        app.evolution.next_task=lambda **_: None  # Independent scheduled labs are not the subject of this trial.
        app.observation_review.next=lambda **_: None  # Prior observation review is covered by its own integration tests.
        app.configure(background_reasoning=True)
        async def forbidden_peer(*a):
            pytest.fail("observed examples must not go to an experiment peer")
        app.evolution.lab.replication=forbidden_peer
        for i in range(3):
            await app.tick(wait=True)
        [(_,row)]=app.store.rows("experience_learning")
        assert len(calls)==1
        assert row["gap"]==classification
        assert row["id"] in _pipeline_report(sample(app)["observation_pipeline"])
        if invalid or misleading or classification!="capability":
            assert row["state"]==("rejected" if invalid or misleading else "classified"),row
            if misleading:
                assert row["evaluation"] and not any(r["passed"] for r in row["evaluation"])
            assert not app.store.get(origin,"origin").get("skill_application")
            assert initial_ids==set(app.store.genome()["inherited_skill_ids"])
            await app.close()
            return
        assert row["state"]=="applied",row
        assert row["evaluation"] and row["evaluation"][0]["passed"] and row["evaluation"][0]["repeatable"]
        application=app.store.get(origin,"origin")["skill_application"]
        assert application["outputs"]==[oracle(replay)] and application["status"]=="provisional"
        assert len(app.store.genome()["inherited_skill_ids"]) == len(initial_ids)+1
        assert app.store.identity()["id"]==identity["id"] and app.store.identity()["principle"]==identity["principle"]
        assert app.store.rows("permissions")==permissions
        assert old_skill_keys=={k:app.store.get("skills",k) for k in initial_ids}
        assert app.store.get("episodes","legacy")["text"]=="previous memory"
        assert row["id"] not in str(app.hub._changes(0))
        raw_changes=[json.loads(r["body"]) for r in app.hub._changes(0)
                     if r["body"] and (r["row_id"]==application["skill_id"] or
                        r["table_name"]=="experiments" and json.loads(r["body"]).get("local_examples"))]
        assert raw_changes
        assert not {"training_examples","inputs","expected","regression_inputs"}.intersection(
            k for change in raw_changes for k in change)
        await app.close()
        again=EVA(db,lab,transports=transports, _legacy_regression=True)
        try:
            assert again.store.get(origin,"origin")["skill_application"]==application
            assert again.evolution.apply(row["skill_id"],replay)["output"]==oracle(replay)
        finally:
            await again.close()
    asyncio.run(execute())


@pytest.mark.parametrize("case",CASES,ids=["text-canonicalization","vector-median","numeric-threshold"])
def test_three_unknown_experience_chains(tmp_path,case):
    scenario(tmp_path,case)


@pytest.mark.parametrize("classification",["information","knowledge","unclear"])
def test_non_capability_gaps_do_not_train(tmp_path,classification):
    scenario(tmp_path,CASES[0],classification=classification)


def test_overlapping_holdout_does_not_train(tmp_path):
    scenario(tmp_path,CASES[0],invalid=True)


def test_conflicting_holdout_is_not_installed(tmp_path):
    scenario(tmp_path,CASES[0],misleading=True)


def test_malformed_tables_rejected_and_numeric_duplicates():
    assert parse_table('{"format":"eva-observed-examples/1","split":"training","split":"holdout"}') is None
    assert parse_table('{"format":"eva-observed-examples/1","split":"training","rows":[[3,9]]}') is None
    assert input_key([1.0, 0.0])==input_key([1,-0.0])
