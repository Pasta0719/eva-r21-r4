"""Ordinary scheduler must not reserve the whole runtime for an unserved assay."""
import asyncio
import json

from r4_citation_fixture import select as citation_fixture, text as source_text

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import httpx

from eva.app import EVA
from eva.cognition import independent_material
from eva.daily import Daily, LAMQ, MODEL
from eva.kernel import digest
from eva.research import public_lane
from test_daily_audit_fixes import TASK
from test_daily_desktop import SAMPLE, workspace


def test_pending_assay_does_not_block_second_research_request(tmp_path):
    async def run():
        path = workspace(tmp_path)
        inbox = tmp_path / "empty-evaluator-inbox"
        inbox.mkdir()
        signer = Ed25519PrivateKey.generate().public_key().public_bytes_raw().hex()
        daily = Daily(path, evaluation_inbox=inbox, evaluation_signer=signer, fresh_profile=True)
        app = EVA(path / "eva.db", path / "experiments", daily=daily)
        daily.configure(app)
        app.resources.pressure = lambda *_: .1
        app.configure(semantic_memory=False, initiative=False)
        visited = set()

        def llm(request):
            if request.method == "GET":
                return httpx.Response(200, json={"data": [{"id": MODEL, "context_length": 8192}]})
            pkt = json.loads(json.loads(request.content)["messages"][-1]["content"])
            ref = next((s for s in pkt.get("sources", []) if "codes" in source_text(s)), None)
            actions = pkt.get("available_actions", [])
            action = "prepare_learning" if ref and "prepare_learning" in actions else "wait"
            if pkt.get("budget_phase") == "select":
                # Split budget protocol: selection returns the action only.
                return httpx.Response(200, json={"choices": [{"message": {
                    "content": json.dumps({"action": action})}, "finish_reason": "stop"}]})
            result = {"action": action, "goal": "資料ごとの識別子を照合する", "hypothesis": "表記差を解消できる",
                      "question": "記録を安全に整形できるか？", "understanding": "資料に識別子の記述がある",
                      "reason": "資料に根拠がある", "missing": "未見の記録で方法を検証する必要がある"}
            if action == "prepare_learning":
                prefix = "greenhouse" if "greenhouse" in source_text(ref) else "river"
                visited.add(prefix)
                result.update(source=ref["id"], quote=source_text(ref)[:42].strip(),
                              learning_task={**TASK, "dataset": prefix + "-codes"})
            citation_fixture(pkt, result, ref)
            return httpx.Response(200, json={"choices": [{"message": {
                "content": json.dumps(result, ensure_ascii=False)}, "finish_reason": "stop"}]})

        def ingest(row, query):
            daily.permit(True)
            batch = {"epoch": daily.epoch, "query": query, "at": "fixture",
                     "sources": [public_lane.source(row)]}
            daily.ingest(app, {"batches": [{**batch, "id": digest(batch)}]})
            daily.permit(False)

        async def requests(expected):
            for _ in range(18):
                await app.tick(wait=True)
                current = [row for _, row in app.store.rows("operational", kind=independent_material.REQUEST)]
                if len(current) >= expected:
                    return current
            raise AssertionError((visited, [(r.get("seed", {}).get("table"), r["state"], r.get("reason"))
                                            for _, r in app.store.rows("operational", kind="cognition_session")]))

        try:
            app.registry.transports[LAMQ] = httpx.MockTransport(llm)
            await app.registry.refresh()
            ingest({**SAMPLE[0], "abstract": "River station codes use consistent names in these rainfall observations."},
                   "river station codes")
            first, = await requests(1)
            assert first["task"]["dataset"] == "river-codes"
            assert not list(inbox.iterdir())
            ingest({"DOI": "10.1234/other", "title": ["Greenhouse inventory"],
                    "abstract": "The greenhouse tray codes are preserved in reports on seedling growth."},
                   "greenhouse tray codes")
            rows = await requests(2)
            assert visited == {"river", "greenhouse"}
            assert {row["task"]["dataset"] for row in rows} == {"river-codes", "greenhouse-codes"}
            assert {row["status"] for row in rows} == {"pending_independent_material"}
            assert len({row["session"] for row in rows}) == 2
            assert any(row["id"] == first["id"] for row in rows)
            assert not app.store.genome()["inherited_skill_ids"]
        finally:
            await app.close()

    asyncio.run(run())
