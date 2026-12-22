"""Evidence is drawn from observed bytes only, using fresh inventories per case."""
import asyncio
import hashlib
from pathlib import Path

from eva.app import EVA
from eva.cognition.source_walk import retrieve


Q_COG = ("観測したソースコードから、あなた自身の認知活動と対話の仕組みについて何を理解しましたか？ "
         "各ファイルがどのように関係しているかも説明してください。")
Q_FLOW = ("私があなたに質問してから回答が表示されるまで、内部ではどのような処理が行われますか？ "
          "観測済みのソースコードを横断して調べ、実際の関数の呼び出し関係に基づいて説明してください。"
          "情報が不足している場合は、何が不足しているかも教えてください。")


async def observe(app,paths):
    ids={}
    for p in paths:
        ids[p]=await app.perception.import_file(p)
    await app._process_events()
    return ids


def test_windows_reported_prompts_use_distinct_evidence(tmp_path):
    import eva.app
    root=Path(eva.app.__file__).parent
    paths=[root / n for n in ("conversation.py","gui/__init__.py","cognition/__init__.py",
                              "cognition/document_dialogue.py","app.py")]
    async def run():
        app=EVA(tmp_path/"state.db",tmp_path/"lab")
        try:
            ids=await observe(app,paths)
            a=await app.chat(Q_COG,turn_id="walk-a")
            b=await app.chat(Q_FLOW,turn_id="walk-b")
            assert "Window._paint" in b and "self.transcript.setHtml" in b
            assert "Window._send" in b and "Bridge.call" in b and "app.chat" in b
            assert "結果通知" in b and "conversation.py:" in b and "app.py:" in b
            assert "実行した順序・結果ではありません" in b
            t1=app.store.get("dialogue_traces","walk-a")["phases"]["retrieval"]
            t2=app.store.get("dialogue_traces","walk-b")["phases"]["retrieval"]
            assert t1["status"]==t2["status"]=="symbol_expansion"
            p1={(r["id"],r["line"]) for r in t1["evidence"]}
            p2={(r["id"],r["line"]) for r in t2["evidence"]}
            assert p1!=p2 and len({i for i,_ in p2})>=3
            assert any(r["id"]==ids[paths[0]] for r in t2["evidence"])
            for evidence in [*t1["evidence"],*t2["evidence"]]:
                file=next(path for path,key in ids.items() if key==evidence["id"])
                assert evidence["sha256"]==hashlib.sha256(file.read_bytes()).hexdigest()
                assert 1<=evidence["line"]<=len(file.read_text().splitlines())
            assert a != b
        finally:
            await app.close()
    asyncio.run(run())


def test_new_domain_and_partial_observation_have_distinct_diagnoses(tmp_path):
    paths = {name:tmp_path/name for name in ("pond.py","filterbank.py","tide.py","ornament.py")}
    contents={
      "pond.py":"from filterbank import normalize_levels as revise\ndef compute_basin(data):\n    return revise(data)\n",
      "filterbank.py":"from tide import convert_depth\ndef normalize_levels(data):\n    return convert_depth(data)\n",
      "tide.py":"def convert_depth(data):\n    return [item * 3 for item in data]\n",
      "ornament.py":"def initialize_frame():\n    return 300\n",
    }
    for name,path in paths.items():
        path.write_text(contents[name],encoding="utf-8")
    query="観測したコードで、池の値を正規化する手順はどんな経路をたどる？"
    async def run():
        app=EVA(tmp_path/"state.db",tmp_path/"lab")
        try:
            ids=await observe(app,[paths["pond.py"],paths["filterbank.py"],paths["ornament.py"]])
            first=await app.chat(query,turn_id="pond-a")
            assert "normalize_levels" in first and "tide：対応する資料は観測一覧にありません" in first
            assert "ornament.py:" not in first
            assert "normalize_levels" in (await app.chat("観測済みのプログラムでは計測値がどう変換されるか、処理の流れを追ってください。",turn_id="pond-b"))
            more=await observe(app,[paths["tide.py"]])
            second=await app.chat(query,turn_id="pond-c")
            assert "`compute_basin` → `normalize_levels` → `convert_depth`" in second
            assert "[filterbank.py:3]" in second and "[tide.py:1]" in second
            app.store.delete("document_chunks",more[paths["tide.py"]]+":00000000")
            third=await app.chat(query,turn_id="pond-d")
            assert "保存断片を取り出せません" in third and "tide：対応する資料は観測一覧にありません" not in third
            trace=app.store.get("dialogue_traces","pond-d")["phases"]["retrieval"]
            assert "stored_content_unavailable" in trace["missing_kinds"]
        finally:
            await app.close()
    asyncio.run(run())


def test_shadowed_import_and_unrelated_same_function_are_not_linked(tmp_path):
    files=[tmp_path/k for k in ("tickets.py","signals.py","clone.py")]
    texts=[
        "from signals import notify\ndef dispatch(notify, data):\n    return notify(data)\n",
        "def notify(data):\n    return 'legitimate'\n",
        "def notify(data):\n    return 'unrelated'\n",
    ]
    for p,t in zip(files,texts):
        p.write_text(t)
    async def run():
        app=EVA(tmp_path/"state.db",tmp_path/"lab")
        try:
            ids=await observe(app,files)
            graph=retrieve(app.store,"観測済みコードで通知・配信の呼び出しを追って",
                           app.store.get("observed_documents",ids[files[0]]),("tickets.py",))
            assert not any(edge[0][1]=="dispatch" for edge in graph["edges"])
        finally:
            await app.close()
    asyncio.run(run())


def test_initiative_metrics_track_adoption_and_notice_repetition_separately(tmp_path):
    from eva.cognition.evaluation import quality_snapshot
    from eva.kernel import CognitiveEvent
    async def run():
        app=EVA(tmp_path/"state.db",tmp_path/"lab")
        try:
            app.configure(initiative=True)
            for key,task in (("one","outcome-a"),("two","outcome-a"),("three","outcome-b")):
                app.store.put("learning_results",key,{"task":task,"status":"adopted","holdout_score":1.})
                app.store.put("evolution_candidates",key,{"target_capability":task})
                origin=app.store.emit(CognitiveEvent("laboratory","learning_result",{"candidate":key}))
                app.store.put("thoughts","t-"+key,{"triggering_event_ids":[origin]})
                app.store.episode("assistant","通知 "+key,{"thought":"t-"+key},spontaneous=True)
            app.store.episode("assistant","通常応答",spontaneous=False)
            metrics=quality_snapshot(app.store)
            assert metrics["initiative_enabled"] is True
            assert metrics["adopted_task_counts"]=={"outcome-a":2,"outcome-b":1}
            assert metrics["notice_kind_counts"]=={"learning_result":3}
            assert metrics["notices_repeated_target_or_text"]==1
            assert metrics["recorded_skill_calls"]=={}
        finally:
            await app.close()
    asyncio.run(run())
