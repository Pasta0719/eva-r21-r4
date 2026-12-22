import asyncio
import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from eva.app import EVA
from eva.cognition import Workspace
from eva.cognition.semantic import Deliberation, PERSPECTIVES
from eva.dsl import execute, node
from eva.emotion import BASELINE, update
from eva.evolution import Evolution
from eva.kernel import CognitiveEvent, ThoughtCandidate, digest
from eva.learning import Task, record_method, reusable_recipes, synthesize
from eva.memory import Store
from update_install import update as install_update


def test_independent_llm_roles_ground_concepts_and_share_results(tmp_path):
    async def run():
        store = Store(tmp_path / "eva.db")
        try:
            workspace = Workspace(store)
            canonical = workspace.knowledge.concept("光合成")
            event = CognitiveEvent("research", "research_result", {"text": "光合成の速度は日射量に依存した。使用率の次時点を記録。"})
            store.emit(event)
            prior = store.episode("source_review", "別の実験では日射量が影響した。")
            row = {**store.get("events", event.id), "related_memory_ids": [prior]}
            observed = []
            recovered = []

            class Local:
                def ranked(self, request):
                    return [("local", {})]

                async def generate(self, request):
                    assert request.local_only
                    packet = json.loads(request.messages[1]["content"])
                    if "existing_concepts" in packet:
                        return {"concepts": [
                            {"name": "光合成速度", "meaning": "光合成の反応速度", "same_as": "光合成", "quote": "光合成の速度"},
                            {"name": "日射量", "meaning": "入射する放射の量", "same_as": "", "quote": "日射量に依存"},
                            {"name": "使用率の", "meaning": "", "same_as": "", "quote": "使用率の次時点"},
                            {"name": "次時点を", "meaning": "", "same_as": "", "quote": "次時点を記録"},
                        ], "relations": [{"source": "光合成速度", "target": "日射量",
                                         "kind": "depends_on", "quote": "日射量に依存"}]}, "local"
                    role = next(name for name in PERSPECTIVES if "担当は" + name in request.messages[0]["content"])
                    if "evidence_id" in request.response_schema["properties"]:
                        recovered.append(role)
                        if role == "Planning":
                            return {"next_step": "研究資料から実験条件と測定値を比較する。",
                                    "goal": {"description": "光量と反応速度の飽和点を判別する",
                                             "criterion": "異なる実験条件を報告する資料で飽和点の有無を確認する"},
                                    "evidence_id": "M1"}, "local"
                        return {"idea": "飽和すると高日射量でも光合成速度は変化しないと予測する。",
                                "question": "飽和するか", "evidence_id": "M1"}, "local"
                    observed.append((role, packet))
                    return {"idea": f"{role} 光合成速度と日射量を別の実験条件で照合する",
                        "action": PERSPECTIVES[role][1][0],
                        "evidence_ids": [] if role == "Imagination" else [event.id, prior, "invented"],
                        "question": "日射量の増加と光合成速度の関係に飽和はあるか",
                        "query": "日射量 光合成速度 飽和", "goal": {"description": "", "criterion": ""},
                        "skill_id": "", "skill_input": ""}, "local"

            frame, contributions = await Deliberation(store, Local()).generate(row, workspace.routes(row), [])
            candidates = workspace.process(row, frame, contributions)
            assert {name for name, _ in observed} == set(PERSPECTIVES)
            assert recovered == ["Imagination", "Planning"]
            assert "別の実験では日射量が影響した。" in {entry["text"] for entry in observed[0][1]["relevant_memory"]}
            assert observed[-1][1]["workspace_contributions"]
            assert all("invented" not in item.evidence_ids for item in candidates)
            assert store.get("concepts", canonical)["aliases"] == ["光合成速度"]
            assert {row["name"] for _, row in store.rows("concepts")} == {"光合成", "日射量"}
            assert store.rows("relations", relation_type="depends_on")
            assert len(store.get("operational", "workspace")["contributions"]) == 7
            goal = store.rows("goals")[0][1]
            assert goal["criterion"] and goal["progress"] == 0
            assert any(item.goal_ids == [goal["id"]] for item in candidates)
        finally:
            store.close()
    asyncio.run(run())


def test_goals_use_outcomes_and_deduplicate_evidence(tmp_path):
    from dataclasses import asdict

    store = Store(tmp_path / "eva.db")
    try:
        workspace = Workspace(store)
        event = CognitiveEvent("observation", "observation", {"text": "比較対象となる実測条件"}).record()
        store.put("events", event["id"], event)
        concept = workspace.knowledge.concept("比較条件")
        goal = workspace._goal(event, "", [concept],
            proposal={"description": "対象の測定条件を比較", "criterion": "条件について独立した根拠を比較"}, evidence=[event["id"]])

        def finish(id_, **details):
            item = asdict(ThoughtCandidate("Planning", [event["id"]], [concept], "測定条件の違いを調べる",
                "thought", .6, .3, .2, .5, .7, id=id_, goal_ids=[goal]))
            features = workspace.features(item, store.get("emotion_states", "current"), 0.)
            return workspace.finish(item, features, gain=.45, quality=.8, cost=0, **details)

        finish("first", result_evidence_ids=["quote-1"])
        progress = store.get("goals", goal)["progress"]
        assert progress > 0
        finish("second", result_evidence_ids=["quote-1"])
        assert store.get("goals", goal)["progress"] == progress
        finish("third", conflicting=True, result_evidence_ids=["quote-2"])
        assert store.get("goals", goal)["status"] == "review"
        finish("fourth", result_evidence_ids=["quote-3", "quote-4"], decisive=True, criterion_verified=True)
        assert store.get("goals", goal)["status"] == "achieved"
        child = workspace._goal(event, "", [concept],
            proposal={"description": "温度依存性を新しい条件で検証", "criterion": "温度別の結果を確認"}, parent_ids=[goal])
        assert store.get("goals", child)["parent_goal_ids"] == [goal]
        for i in range(8):
            item = asdict(ThoughtCandidate("Planning", [event["id"]], [concept], "温度測定",
                "thought", .5, .3, .2, .5, .6, id=f"no-results-{i}", goal_ids=[child]))
            workspace.finish(item, workspace.features(item, store.get("emotion_states", "current"), 0.),
                gain=0, quality=0, cost=0)
        assert store.get("goals", child)["status"] == "abandoned"
    finally:
        store.close()


def test_emotions_recover_even_after_a_burst_and_legacy_saturation(tmp_path):
    store = Store(tmp_path / "emotion.db")
    try:
        at = datetime.now(UTC)
        prior = {key: (0.0 if index % 2 else 1.0) for index, key in enumerate(BASELINE)}
        store.put("emotion_states", "current", {**prior, "timestamp": at.isoformat()})
        for _ in range(120):
            burst = update(store, at=at, success=0., novelty=1., pressure=1., error=1., stagnation=1.)
        assert all(.04 <= burst[key] <= .96 for key in BASELINE)
        rested = update(store, at=at + timedelta(minutes=70))
        assert max(abs(rested[key] - BASELINE[key]) for key in BASELINE) < .006
        light = update(store, at=at + timedelta(minutes=71), success=.95, intensity=.1)
        strong = update(store, at=at + timedelta(minutes=72), success=.95, intensity=1.)
        assert strong["satisfaction"] > light["satisfaction"] > BASELINE["satisfaction"]
    finally:
        store.close()


def test_legacy_telemetry_stays_in_memory_but_cannot_drive_new_work(tmp_path):
    from dataclasses import asdict

    async def run():
        eva = EVA(tmp_path / "eva.db", tmp_path / "scratch")
        try:
            old_dataset = {"key": "telemetry:cpu", "description": "実測CPU使用率の次時点を推定", "input_type": "nums",
                           "output_type": "num", "training": [], "holdout": []}
            eva.store.put("operational", "dataset:telemetry:cpu", {"kind": "dataset", "task": old_dataset})
            memory = eva.store.episode("observation", "旧版の実測値")
            event = eva.store.emit(CognitiveEvent("telemetry", "numeric_observation", {"text": old_dataset["description"]},
                                                  related_memory_ids=[memory]))
            fragment = eva.workspace.knowledge.concept("使用率の")
            eva.store.put("interests", fragment, {"concept_ids": [fragment], "strength": .6})
            idea = ThoughtCandidate("Metacognition", [event], [fragment], old_dataset["description"],
                                    "experiment", .7, .7, .2, .4, .4, grounding="telemetry:cpu")
            eva.store.put("thoughts", idea.id, asdict(idea))
            eva._retire_telemetry()
            await eva._process_events()
            assert eva.evolution.next_task().key == "lab:quadratic"
            assert eva.store.get("thoughts", idea.id)["status"] == "deferred"
            assert eva.store.get("events", event)["reason"] == "retired_telemetry"
            assert eva.store.get("operational", "dataset:telemetry:cpu")
            assert eva.store.get("episodes", memory)
            assert not eva.snapshot()["interests"]
        finally:
            await eva.close()
    asyncio.run(run())


def test_bibliography_has_zero_gain_and_research_feeds_typed_evidence(tmp_path):
    def transport(request):
        if request.url.path == "/works":
            return httpx.Response(200, json={"message": {"items": [{"DOI": "10.01/doc", "title": ["独立した書誌"]}]}})
        if request.url.path == "/summary":
            return httpx.Response(200, json={"query": {"pages": []}})
        if request.url.path == "/w/api.php":
            return httpx.Response(200, json={"query": {"pages": []}})
        return httpx.Response(200, text="The WAL reader retains a stable snapshot. A writer appends records to the log.",
                              headers={"content-type": "text/plain"})

    async def run():
        eva = EVA(tmp_path / "eva.db", tmp_path / "scratch", research_transport=httpx.MockTransport(transport))
        try:
            eva.store.put("permissions", "web", {"enabled": True})
            metadata = await eva.research.investigate("metadata", manual=True)
            assert metadata["gain"] == metadata["quality"] == 0. and not metadata["claims"]
            assert eva.store.get("research_sources", metadata["sources"][0])["document_kind"] == "bibliographic"

            class Extractor:
                async def generate(self, request):
                    if "claims" in request.response_schema["properties"]:
                        evidence = "The WAL reader retains a stable snapshot."
                        return {"claims": [{"subject": "SQLite WAL", "predicate": "読取り状態", "value": "安定したスナップショット",
                            "scope": "WALを利用した読取り", "evidence": evidence}, {"subject": "WAL", "predicate": "幻覚",
                            "value": "不明", "scope": "", "evidence": "This quote does not exist in the source."}],
                            "concepts": [{"name": "安定スナップショット", "meaning": "読取りの可視範囲", "same_as": "", "quote": evidence}],
                            "relations": [], "question": "長時間スナップショットは同期にどう影響するか",
                            "question_evidence": evidence}, "local"
                    return {"comparisons": [], "question": "", "support": [], "criterion_met": False}, "local"

            eva.research.router = Extractor()
            result = await eva.research.investigate("WAL", url="https://example.org/body", manual=True)
            assert len(result["claims"]) == 1 and result["gain"] > 0.
            record = eva.store.get("research_sources", result["sources"][0])
            assert record["document_kind"] == "full_text"
            assert record["semantic_concepts"][0]["quote"] in record["body"]
            followup = eva.store.rows("events", event_type="research_followup")[0][1]
            assert followup["content"]["claim_ids"] == result["claims"]
            again = await eva.research.investigate("WAL", url="https://example.org/body", manual=True)
            assert again["gain"] == 0.
        finally:
            await eva.close()
    asyncio.run(run())


def test_compares_two_independent_sources_and_marks_actual_evidence(tmp_path):
    async def run():
        eva = EVA(tmp_path / "eva.db", tmp_path / "scratch")
        try:
            class Examiner:
                async def generate(self, request):
                    claims = json.loads(request.messages[-1]["content"])["claims"]
                    assert len(claims) == 2
                    return {"comparisons": [{"left": claims[0]["id"], "right": claims[1]["id"], "verdict": "conflicts",
                        "reason": "同じ温度で報告された傾向が反対"}],
                        "question": "同じ温度の測定結果が異なる理由は何か", "support": [claims[0]["id"]], "criterion_met": False}, "local"

            first = eva.workspace.knowledge.claim("試験材料", "乾燥速度", "増加", kind="inference",
                confidence=.7, provenance={"source_id": "paper-1", "url": "https://example.org/a"},
                evidence="20 ℃で拘束下の乾燥速度は増加した。", scope="20 ℃", compare=False)
            second = eva.workspace.knowledge.claim("試験材料", "乾燥速度", "低下", kind="inference",
                confidence=.7, provenance={"source_id": "paper-2", "url": "https://example.net/b"},
                evidence="20 ℃で拘束下の乾燥速度は低下した。", scope="20 ℃", compare=False)
            eva.research.router = Examiner()
            claims = {key: eva.store.get("knowledge_claims", key) for key in (first, second)}
            finding = await eva.research._compare("乾燥速度", claims, {second}, ["乾燥速度の傾向を検証"])
            (pair, comparison), = finding["pairs"].items()
            assert comparison["verdict"] == "conflicts"
            assert eva.workspace.knowledge.conflict(*pair, comparison["reason"], {"source": "review"})
            assert eva.store.get("knowledge_claims", first)["contradictions"] == [second]
            assert not finding["criterion_met"] and finding["question"]
        finally:
            await eva.close()
    asyncio.run(run())


def test_synthesis_composes_two_inherited_steps_and_reuses_a_validated_recipe(tmp_path):
    lower = {"input_type": "text", "output_type": "text", "ast": node("lower", "text", node("input", "text"))}
    split = {"input_type": "text", "output_type": "texts", "ast": node("split", "texts", node("input", "text"))}
    skills = {"lower": lower, "split": split}
    train = [(text, text.lower().split()) for text in ("ALPHA BETA", "ONE Two", "SOME TEXT", "A B C")]
    holdout = [(text, text.lower().split()) for text in ("Hello World", "D E", "HI", "MuLtI PlE")]
    task = Task("normalize1", "文字列を小文字化して分割", "text", "texts", train, holdout)
    candidates, _ = synthesize(task, skills, "reuse")
    winner = candidates[0]
    assert winner["program"]["ast"]["skill"] == "split"
    assert winner["program"]["ast"]["args"][0]["skill"] == "lower"
    assert execute(winner["program"], "TWO WORDS", skills)[0] == ["two", "words"]
    store = Store(tmp_path / "procedures.db")
    try:
        record_method(store, task, "reuse", True, 2, {"recipe": winner["recipe"], "used_skills": ["lower", "split"],
                                                     "holdout_score": 1., "candidate_steps": 5})
        another = Task("normalize2", task.description, task.input_type, task.output_type, train, holdout)
        recipes = reusable_recipes(store, another, skills)
        assert recipes == [winner["recipe"]]
        composed, attempts = synthesize(another, skills, "reuse", recipes=recipes)
        assert composed[0]["recipe"] == recipes[0] and attempts <= 2
    finally:
        store.close()


def test_acquired_dsl_runs_in_later_research_on_new_material(tmp_path):
    def server(request):
        return httpx.Response(200, text="Source evidence compares dry and wet materials under constant temperature.",
                              headers={"content-type": "text/plain"})

    async def run():
        from eva.evolution import initial_tasks
        eva = EVA(tmp_path / "test.db", tmp_path / "scratch", research_transport=httpx.MockTransport(server))
        try:
            training = next(task for task in initial_tasks() if task.key == "lab:word-count")
            assert (await eva.evolution.improve(training))["status"] == "adopted"
            eva.store.put("permissions", "web", {"enabled": True})
            outcome = await eva.research.investigate("material comparison", url="https://example.org/note", manual=True)
            source = eva.store.get("research_sources", outcome["sources"][0])
            measurement = source["coverage_analysis"]
            assert measurement["sample_tokens"] == len(source["body"].split())
            assert measurement["steps"] > 0 and measurement["skill_id"] in eva.evolution.inherited()
            assert eva.store.rows("episodes", 5, kind="skill_application")
        finally:
            await eva.close()
    asyncio.run(run())


def test_v11_update_preserves_database_identity_genome_and_memory(tmp_path):
    async def prepare(path):
        store = Store(path)
        try:
            from eva.evolution import initial_tasks
            store.episode("observation", "維持する既存経験")
            await Evolution(store, tmp_path / "scratch").improve(next(initial_tasks()))
            return store.identity(), store.genome(), store.rows("episodes", 100)
        finally:
            store.close()

    install = tmp_path / "old"
    data = install / "data"
    data.mkdir(parents=True)
    (install / "Start.bat").write_text("original", encoding="ascii")
    (install / "pyproject.toml").write_text("original", encoding="ascii")
    database = data / "eva.db"
    identity, genome, memories = asyncio.run(prepare(database))
    old_bytes = database.read_bytes()
    backup = install_update(Path(__file__).resolve().parents[1], install, data)
    assert database.read_bytes() == old_bytes
    assert (backup / "files/Start.bat").read_text(encoding="ascii") == "original"
    with sqlite3.connect(backup / "eva.db") as copy:
        assert copy.execute("SELECT current_genome FROM identity").fetchone()[0] == genome["genome_id"]
    upgraded = Store(database)
    try:
        assert upgraded.identity() == identity and upgraded.genome() == genome
        assert upgraded.rows("episodes", 100) == memories
        assert (install / "pyproject.toml").read_bytes() == (Path(__file__).resolve().parents[1] / "pyproject.toml").read_bytes()
    finally:
        upgraded.close()
