import asyncio
from datetime import datetime, timedelta, timezone
import hashlib
import json

from r4_citation_fixture import select as citation_fixture, text as source_text
import sqlite3
import os
from pathlib import Path
import subprocess
import sys

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import httpx
import pytest

from eva.app import EVA
from eva.cognition import center, independent_material as independent, session
from eva.daily import Daily, LAMQ, MODEL
from eva.kernel import canonical, digest
from eva.research import public_lane
from test_daily_desktop import SAMPLE, response, workspace


def test_audit_repeat_cannot_drain_scheduler_or_multiply_rows(tmp_path):
    async def run():
        path = workspace(tmp_path)
        daily = Daily(path)
        app = EVA(path / "eva.db", path / "experiments", daily=daily)
        calls = []
        def catalogue(query):
            calls.append(query.url.params.get("query.bibliographic"))
            return response(SAMPLE[:1])
        try:
            daily.permit(True)
            async with httpx.AsyncClient(transport=httpx.MockTransport(catalogue)) as transport:
                for i in range(40):
                    await public_lane.step(daily.public, transport, daily.epoch, clock=lambda: 1000+i*70)
                    daily.ingest(app, public_lane.read(daily.public / "state.json"))
            # A different receipt or retrieval time must not recreate work.
            for day in range(40):
                historical = {"epoch": daily.epoch, "query": "second intent", "at": str(day),
                              "sources": [public_lane.source(SAMPLE[0])]}
                daily.ingest(app, {"batches": [{**historical, "id": digest(historical)}]})
            assert len(calls) < 7 and calls.count(None) == 1
            assert len(app.store.rows("research_sources")) == 1
            assert len(app.store.rows("events", event_type="research_followup")) == 1
        finally:
            await app.close()
    asyncio.run(run())


def test_japanese_history_rephrasing_period_and_privacy(tmp_path):
    async def run():
        path = workspace(tmp_path)
        app = EVA(path / "eva.db", path / "experiments", daily=Daily(path))
        try:
            with app.store.local_experience():
                old = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
                yesterday = app.store.episode("dialogue", "北側の会場は閉鎖です。", timestamp=old)
                app.store.episode("assistant", "北側は閉じています。", {"conversation_event": yesterday}, timestamp=old)
                today = app.store.episode("dialogue", "訂正です。会場の北側が開き、南側を閉鎖しました。")
                app.store.episode("assistant", "北側から入ります。", {"conversation_event": today})
                app.store.episode("assistant", "hidden-canary", {"local_document": True, "conversation_event": today})
            for prompt in ("すみません、改めて言い直してもらえる？", "もう少し平易にお願いします。", "前の説明をかみくだいて"):
                _, ctx = app._dialogue_context(prompt)
                assert ctx["conversation_history"][-1]["text"] == "北側から入ります。"
            _, ctx = app._dialogue_context("昨日の相談内容はどうでしたか。")
            assert "閉じています" in ctx["conversation_history"][-1]["text"]
            # Recent conversation is always supplied to the local model;
            # relevance is the model's call, not a surface-form gate. It
            # still never leaves for a remote provider (asserted below).
            _, ctx = app._dialogue_context("ラベンダーの栽培条件は？")
            assert ctx["conversation_history"][-1]["text"] == "北側から入ります。"
            app.configure(allow_remote_chat=True)
            assert "conversation_history" not in app._dialogue_context("さっきの話を言い換えて。")[1]
        finally:
            await app.close()
    asyncio.run(run())


SPEC = {"dataset": "river-station", "context": "観測地点の文字表記", "criterion": "空白除去と小文字化",
        "input_type": "text", "output_type": "text"}
TASK = {k: SPEC[k] for k in ("dataset", "criterion", "input_type", "output_type")} | {
    "operation": "観測地点名を正規化する", "collection": "訓練とは独立した記録の評価例"}


def signed_material(private, request):
    samples = {
        "training": [[" ALTA  ", "alta"], [" NR ", "nr"], ["EAST", "east"], ["P-20 ", "p-20"]],
        "holdout": [[" UNSEEN-2", "unseen-2"], [" WEST ", "west"], [" RIM", "rim"], [" B-77", "b-77"]],
        "replay": [["  NEWLAB  "]],
    }
    return {"format": "eva-independent-daily/1", "request": request["id"], "identity": request["identity"],
          "research_sources": request["sources"], "expires": (datetime.now(timezone.utc) + timedelta(days=3)).isoformat(),
          "non_exposure_attested": True,
          "provenance": {"training": "local station field book", "holdout": "independent reviewer registry",
                         "replay": "new trial acquisition"},
          "material": {split: {"format": "eva-observed-examples/1", "schema": SPEC, "split": split, "rows": rows}
                       for split, rows in samples.items()}}


def signed(private, manifest):
    return canonical({"manifest": manifest, "signature": private.sign(canonical(manifest).encode()).hex()}).encode()


def test_external_supplier_can_answer_without_per_request_human_input(tmp_path):
    from daily_evaluation_supply import emit
    signer = Ed25519PrivateKey.generate()
    pool, inbox = tmp_path / "pool", tmp_path / "inbox"
    pool.mkdir()
    inbox.mkdir()
    req = {"id": "1"*64, "identity": "fixture-only", "sources": ["s1"], "task": TASK,
           "status": "pending_independent_material"}
    item = {**signed_material(signer, req), "research_anchors": ["s1"]}
    source = canonical(item).encode()
    (pool / "release.dataset.json").write_bytes(source)
    (pool / "catalogue.json").write_text(canonical({"approved_files": {
        "release.dataset.json": hashlib.sha256(source).hexdigest()}}), encoding="utf-8")
    request = tmp_path / "requests.json"
    request.write_text(canonical({"format": "eva-evaluation-requests/1", "requests": [
        req, {**req, "id": "2"*64}, {**req, "id": "3"*64, "sources": ["other"]}]}), encoding="utf-8")
    with sqlite3.connect(tmp_path / "evaluator-ledger.db") as ledger:
        ledger.executescript("CREATE TABLE issuance(request TEXT PRIMARY KEY,item TEXT UNIQUE,payload TEXT);"
                             "CREATE TABLE reserved(input TEXT PRIMARY KEY);")
        assert emit(request, pool, inbox, ledger, signer) == {"new_issuance": 1, "waiting_for_qualified_material": 2}
        assert emit(request, pool, inbox, ledger, signer) == {"new_issuance": 0, "waiting_for_qualified_material": 2}
        value = json.loads(next(inbox.iterdir()).read_bytes())
        signer.public_key().verify(bytes.fromhex(value["signature"]), canonical(value["manifest"]).encode())
        assert value["manifest"]["request"] == req["id"]


def test_daily_p0_native_request_import_resume_and_evaluation(tmp_path):
    async def run():
        path = workspace(tmp_path)
        inbox = tmp_path / "independent"
        inbox.mkdir()
        key = Ed25519PrivateKey.generate()
        public = key.public_key().public_bytes_raw().hex()
        seen_wire = []

        def llm(http_request):
            if http_request.method == "GET":
                return httpx.Response(200, json={"data": [{"id": MODEL, "context_length": 8192}]})
            body = json.loads(http_request.content)
            seen_wire.append(body)
            if "probe" in body:
                return httpx.Response(400)
            packet = json.loads(body["messages"][-1]["content"])
            if packet.get("cognition_stage") == "learn":
                answer = {"dataset": packet["datasets"][0]["id"]}
            else:
                actions = packet.get("available_actions", [])
                choice = "learn" if "learn" in actions else "prepare_learning" if "prepare_learning" in actions and packet.get("sources") else "wait"
                ref = next(iter(packet.get("sources", [])), {})
                answer = {"action": choice, "goal": "観測地点の表記を検証する", "hypothesis": "地点表記を統一できる",
                    "source": ref.get("id", "") if choice == "prepare_learning" else "",
                    "quote": ref.get("text", "")[:42].strip() if choice == "prepare_learning" else "",
                    "question": "観測地点の表記を揃えられるか？", "missing": "観測地点を正規化する能力が必要",
                    "understanding": "資料中に観測地点の記録がある", "reason": "地点の表記を照合する"}
                if choice == "prepare_learning":
                    answer["learning_task"] = TASK
                citation_fixture(packet, answer, ref)
                if packet.get("budget_phase") == "select":
                    # Split budget protocol: selection is action-only.
                    answer = {"action": choice}
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(answer, ensure_ascii=False)},
                                                          "finish_reason": "stop"}]})

        async def open_app():
            daily = Daily(path, evaluation_inbox=inbox, evaluation_signer=public, fresh_profile=not (path / "eva.db").exists())
            app = EVA(path / "eva.db", path / "experiments", daily=daily)
            daily.configure(app)
            app.resources.pressure = lambda *_: .1
            app.configure(semantic_memory=False, initiative=False)
            app.registry.transports[LAMQ] = httpx.MockTransport(llm)
            await app.registry.refresh()
            return app, daily

        app, daily = await open_app()
        try:
            daily.permit(True)
            batch = {"epoch": daily.epoch, "query": "river monitoring", "at": "fixture",
                     "sources": [public_lane.source(SAMPLE[0])]}
            daily.ingest(app, {"batches": [{**batch, "id": digest(batch)}]})
            for _ in range(10):
                await app.tick(wait=True)
                rows = app.store.rows("operational", kind=independent.REQUEST)
                if rows:
                    break
            assert len(rows) == 1
            wants = rows[0][1]
            assert wants["status"] == "pending_independent_material"
            assert not app.store.genome()["inherited_skill_ids"]
            assert not session.learning_choices(app, app.store.get("operational", wants["session"]))
            manifest = signed_material(key, wants)
            with pytest.raises(ValueError, match="signature_invalid"):
                independent.register_bundle(app.store, signed(Ed25519PrivateKey.generate(), manifest), public)
            with pytest.raises(ValueError, match="research_provenance"):
                independent.register_bundle(app.store, signed(key, {**manifest, "research_sources": []}), public)
            with pytest.raises(ValueError, match="expired"):
                independent.register_bundle(app.store, signed(key, manifest), public,
                                            at=(datetime.now(timezone.utc) + timedelta(days=8)).timestamp())
            exposed = json.loads(json.dumps(manifest))
            exposed["material"]["holdout"]["rows"][0] = exposed["material"]["training"]["rows"][0]
            with pytest.raises(ValueError, match="split_overlap"):
                independent.register_bundle(app.store, signed(key, exposed), public)
            from eva.cognition.daily_wire_exposure import CHECK
            manifest_checked = json.loads(json.dumps(manifest))
            manifest_checked["material"]["holdout"]["rows"][0] = ["TRANSIENT-9", "transient-9"]
            guarded = signed(key, {**manifest_checked, "exposure_check": CHECK})
            with pytest.raises(ValueError, match="inventory_unbound"):
                independent.register_bundle(app.store, guarded, public)
            # A protected input can become visible after an earlier inventory
            # snapshot. The actual HTTP client and the current journal decide.
            earlier = daily.wire.snapshot([wants], set())
            assert earlier and not daily.wire.rejects(["TRANSIENT-9"])
            with pytest.raises(httpx.HTTPStatusError):
                await app.registry.backends[LAMQ].request("POST", "v1/chat/completions",
                    json={"probe": " trANSIENT-9 "})
            assert daily.wire.rejects(["TRANSIENT-9"])
            with pytest.raises(ValueError, match="wire_previously_observed"):
                independent.register_bundle(app.store, guarded, public, wire=daily.wire)
            assert not independent.reserved(app.store, wants["id"])
            raw = signed(key, manifest)
            assert independent.register_bundle(app.store, raw, public)[0]["state"] == "staging"
            assert not session.learning_choices(app, app.store.get("operational", wants["session"]))
            (inbox / "station.evidence.json").write_bytes(raw)
        finally:
            await app.close()

        app, daily = await open_app()
        try:
            await daily.inbox.poll(app, path / "evaluation-material")
            for _ in range(18):
                await app.tick(wait=True)
                independent.refresh(app)
                if app.store.genome()["inherited_skill_ids"]:
                    break
            assert independent.usable(app.store, wants["id"])
            got = app.store.genome()["inherited_skill_ids"]
            assert len(got) == 1
            assert app.evolution.apply(got[0], "  NEWCITY ")["output"] == "newcity"
            assert "UNSEEN-2" not in json.dumps(seen_wire)
            assert independent.register_bundle(app.store, raw, public)[0]["state"] == "ready"
        finally:
            await app.close()

    asyncio.run(run())


def test_signed_research_a_b_matched_and_c_after_reopen(tmp_path):
    async def run():
        path = workspace(tmp_path)
        inbox = tmp_path / "signed"
        inbox.mkdir()
        signer = Ed25519PrivateKey.generate()
        public = signer.public_key().public_bytes_raw().hex()
        pool = tmp_path / "isolated-fixture-custody"
        pool.mkdir(mode=0o700)
        supply_requests = tmp_path / "requests.json"
        root = Path(__file__).resolve().parents[1]
        from cryptography.hazmat.primitives import serialization
        key = pool / "fixture-only.pem"
        fd = os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(signer.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                             serialization.NoEncryption()))
        issue = [sys.executable, "-B", str(root / "work/operator/daily_evaluation_supply.py"),
                 "--requests", str(supply_requests), "--pool", str(pool), "--inbox", str(inbox),
                 "--ledger", str(pool / "ledger.sqlite"), "--private-key", str(key)]
        empty_pool = {"approved_files": {}}
        public_lane.publish(pool / "catalogue.json", empty_pool)
        targets = {
            "alpha": ([-8, -4, 0, 2, 5, 7], [-11, 4, 10, 26], 13, lambda x: 2*x*x + 7),
            "beta": ([-18, -14, -3, 12, 15, 17], [-21, 14, 20, 36], 23, lambda x: 5*x*x - 11),
        }
        skill_ids = []
        identity = None

        for phase in ("alpha", "beta", "followup"):
            # Canonical numeric kind: free wording here would map to the
            # general claims family (texts), and the custodian's numeric
            # material could never bind to that request.
            spec = {"dataset": f"river-{phase}", "context": "観測装置の独立校正",
                    "criterion": "二乗", "input_type": "num", "output_type": "num"}
            task = {k: spec[k] for k in ("dataset", "criterion", "input_type", "output_type")} | {
                "operation": "観測値の変換を検証する", "collection": "異なる観測から独立評価を確保する"}
            def llm(request):
                if request.method == "GET":
                    return httpx.Response(200, json={"data": [{"id": MODEL, "context_length": 8192}]})
                packet = json.loads(json.loads(request.content)["messages"][-1]["content"])
                stage = packet["cognition_stage"]
                if stage == "learn":
                    label = next(v["id"] for v in packet["datasets"] if v["dataset"] == spec["dataset"])
                    result = {"dataset": label}
                elif stage == "calculate":
                    candidate = packet["skills"][0]
                    operand = next(item["ref"] for item in packet["variables"] if item["ref"].endswith(".sample"))
                    result = {"steps": [{"op": candidate["id"], "type": "num", "args": [operand]}]}
                else:
                    menu = packet["available_actions"]
                    ref = next((r for r in packet["sources"] if f"calibration {phase}" in source_text(r)), {})
                    if phase == "followup":
                        ref = next((r for r in packet["sources"] if "sample" in source_text(r)), {})
                    used = any(r.get("kind") == "measured_result" for r in packet.get("recent_outcomes", []))
                    action = ("calculate" if ref and phase == "followup" and "calculate" in menu and not used else
                              "learn" if ref and phase != "followup" and "learn" in menu else
                              "prepare_learning" if ref and phase != "followup" and "prepare_learning" in menu else "wait")
                    result = {"action": action, "goal": f"{phase}の観測値を比較する",
                              "hypothesis": "計測値の変換が共通する", "source": ref.get("id", "") if action != "wait" else "",
                              "quote": (ref.get("text") or "")[:38].strip() if action != "wait" else "",
                              "question": f"{phase}の観測値を検証できるか？", "missing": "校正に必要な変換が不足",
                              "understanding": "独立した照合が必要", "reason": "観測値を照合する"}
                    if action == "prepare_learning":
                        result["learning_task"] = task
                    citation_fixture(packet, result, ref)
                    if packet.get("budget_phase") == "select":
                        result = {"action": action}
                return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(result, ensure_ascii=False)},
                                                              "finish_reason": "stop"}]})

            daily = Daily(path, evaluation_inbox=inbox, evaluation_signer=public)
            app = EVA(path / "eva.db", path / "experiments", daily=daily)
            daily.configure(app)
            app.resources.pressure = lambda *_: .1
            app.configure(semantic_memory=False, initiative=False)
            app.registry.transports[LAMQ] = httpx.MockTransport(llm)
            await app.registry.refresh()
            try:
                if identity is None:
                    identity = app.store.identity()["id"]
                assert app.store.identity()["id"] == identity
                assert app.store.genome()["inherited_skill_ids"] == skill_ids
                if phase == "followup":
                    fresh = tmp_path / "fresh-measurement.json"
                    fresh.write_text('{"sample":31}', encoding="utf-8")
                    await app.observe_file(fresh)
                    for _ in range(16):
                        await app.tick(wait=True)
                        executions = [entry for _, row in session.rows(app.store) for entry in row["journal"]
                                      if entry["kind"] == "measured_result"]
                        if executions:
                            break
                    assert any(entry.get("outputs") == [targets["beta"][3](31)] and skill_ids[-1] in entry.get("skill_ids", [])
                               for entry in executions)
                    continue
                daily.permit(True)
                doi = "10.1234/a" if phase == "alpha" else "10.1234/b"
                origin = {"epoch": daily.epoch, "query": "river calibration " + phase, "at": "fixture-" + phase,
                          "sources": [public_lane.source({"DOI": doi, "title": ["River calibration " + phase],
                              "abstract": f"Independent calibration {phase} of river measurement sensors uses recorded cases."})]}
                daily.ingest(app, {"batches": [{**origin, "id": digest(origin)}]})
                for _ in range(14):
                    await app.tick(wait=True)
                    requests = [r for _, r in app.store.rows("operational", kind=independent.REQUEST)
                                if r["task"]["dataset"] == spec["dataset"]]
                    if requests:
                        break
                assert len(requests) == 1, [(row["seed"]["label"], row.get("reason")) for _, row in session.rows(app.store)]
                request = requests[0]
                manifest = signed_material(signer, request)
                training, holdout, replay, oracle = targets[phase]
                def material(split, items):
                    return {"format": "eva-observed-examples/1", "schema": spec, "split": split, "rows": items}
                manifest["material"] = {"training": material("training", [[v, oracle(v)] for v in training]),
                    "holdout": material("holdout", [[v, oracle(v)] for v in holdout]),
                    "replay": material("replay", [[replay]])}
                if phase == "beta":
                    manifest["comparison"] = {"provenance": "separate evaluation of subsequent field samples",
                        "data": material("holdout", [[v, oracle(v)] for v in range(301, 317)])}
                # The fixture custodian determines inputs/answers; the actual issuing
                # CLI validates the pinned catalogue, reserves and signs before ingestion.
                approved = {"research_anchors": request["sources"],
                            **{k: v for k, v in manifest.items()
                               if k in {"non_exposure_attested", "provenance", "material", "comparison"}}}
                public_lane.publish(supply_requests, {"format": "eva-evaluation-requests/1",
                                                      "requests": [request]})
                pending = await asyncio.to_thread(subprocess.run, issue, check=True, timeout=25,
                                                   capture_output=True, text=True)
                assert json.loads(pending.stdout)["waiting_for_qualified_material"] == 1
                dat = canonical(approved).encode()
                name = f"{phase}.dataset.json"
                (pool / name).write_bytes(dat)
                public_lane.publish(pool / "catalogue.json",
                                    {"approved_files": {name: hashlib.sha256(dat).hexdigest()}})
                supplied = await asyncio.to_thread(subprocess.run, issue, check=True, timeout=25,
                                                    capture_output=True, text=True)
                assert json.loads(supplied.stdout) == {"new_issuance": 1, "waiting_for_qualified_material": 0}
                public_lane.publish(pool / "catalogue.json", empty_pool)
                repeated = await asyncio.to_thread(subprocess.run, issue, check=True, timeout=25,
                                                    capture_output=True, text=True)
                assert json.loads(repeated.stdout) == {"new_issuance": 0, "waiting_for_qualified_material": 0}
                assert (inbox / (request["id"] + ".evidence.json")).is_file()
                await daily.inbox.poll(app, path / "evaluation-material")
                for _ in range(18):
                    await app.tick(wait=True)
                    independent.refresh(app)
                    now_skills = app.store.genome()["inherited_skill_ids"]
                    if len(now_skills) > len(skill_ids):
                        break
                assert len(now_skills) == len(skill_ids) + 1
                skill_ids = now_skills
                proof = app.store.get("operational", "daily-growth-attribution:" + request["id"])
                assert proof["status"] == ("unmeasured" if phase == "alpha" else "positive"), proof
                if phase == "beta":
                    assert proof["cases_using_prior"] == proof["cases"] == 16
            finally:
                await app.close()
    asyncio.run(run())
