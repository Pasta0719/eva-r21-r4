import asyncio
import httpx
import pytest

from eva.app import EVA
from eva.cognition import center, context
from eva.daily import Daily, MODEL, profile
from eva.kernel import digest
from eva.research import public_lane


SAMPLE = [{"DOI": "10.1234/a", "title": ["River sediment monitoring"],
           "abstract": "The samples were collected after rainfall at two stations."},
          {"DOI": "10.1234/b", "title": ["River sediment sampling"],
           "abstract": "The observations describe redistribution after a storm."}]


def workspace(tmp_path):
    path = tmp_path / "daily"
    path.mkdir()
    profile(path)
    return path


def response(rows):
    return httpx.Response(200, json={"message": {"items": rows}})


def test_public_only_discovery_and_revocation(tmp_path):
    async def run():
        calls = []
        root = tmp_path / "public"
        root.mkdir()
        (tmp_path / "private.db").write_text("private-canary-98")
        permission = root / "permission.json"
        public_lane.publish(permission, {"epoch": "one"})

        def handle(request):
            assert request.url.host == "api.crossref.org" and request.url.path == "/works"
            assert request.method == "GET" and not request.content
            assert "authorization" not in request.headers
            calls.append(str(request.url))
            return response(SAMPLE if len(calls)==1 else [{**SAMPLE[0], "DOI": "10.1234/c"}])

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            await public_lane.step(root, http, "one", clock=lambda: 150)
            await public_lane.step(root, http, "one", clock=lambda: 151)
            assert len(calls) == 1
            await public_lane.step(root, http, "one", clock=lambda: 220)
            assert len(calls) == 2 and "query.bibliographic=river+sediment" in calls[1]
            assert all("private-canary" not in call for call in calls)
            public_lane.publish(permission, {"epoch": None})
            await public_lane.step(root, http, "one", clock=lambda: 999)
            assert len(calls) == 2
        groups = public_lane.read(root / "state.json")["batches"]
        assert len(groups) == 2 and groups[0]["sources"][0]["coverage"] == "abstract"

    asyncio.run(run())


def test_public_rate_limit_preserves_evidence_and_provider_deadline(tmp_path):
    async def run():
        public_lane.publish(tmp_path / "permission.json", {"epoch": "one"})
        calls = []

        def handle(request):
            calls.append(request)
            if len(calls) == 1:
                return response(SAMPLE)
            return httpx.Response(429, headers={"Retry-After": "600"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            await public_lane.step(tmp_path, http, "one", clock=lambda: 100)
            await public_lane.step(tmp_path, http, "one", clock=lambda: 170)
            failed = public_lane.read(tmp_path / "state.json")
            assert failed["error"] == "HTTP 429" and failed["next"] == 770
            assert failed["batches"][0]["sources"]
            await public_lane.step(tmp_path, http, "one", clock=lambda: 250)
            assert len(calls) == 2

    asyncio.run(run())


def test_revocation_during_response_and_invalid_media(tmp_path):
    async def run():
        permission = tmp_path / "permission.json"
        public_lane.publish(permission, {"epoch": "one"})

        def revoked(request):
            public_lane.publish(permission, {"epoch": None})
            return response(SAMPLE)

        async with httpx.AsyncClient(transport=httpx.MockTransport(revoked)) as http:
            await public_lane.step(tmp_path, http, "one", clock=lambda: 5)
        # Revoked mid-response: nothing fetched is stored as a batch.
        assert not public_lane.read(tmp_path / "state.json").get("batches")
        public_lane.publish(permission, {"epoch": "two"})
        transport = httpx.MockTransport(lambda request: httpx.Response(200, text="<html>bad</html>"))
        async with httpx.AsyncClient(transport=transport) as http:
            await public_lane.step(tmp_path, http, "two", clock=lambda: 600)
        assert public_lane.read(tmp_path / "state.json")["status"] == "waiting_provider"

    asyncio.run(run())


def test_profile_cold_identity_and_shared_voice_and_public_experience(tmp_path, monkeypatch):
    async def run():
        path = workspace(tmp_path)
        daily = Daily(path)
        app = EVA(path / "eva.db", path / "experiments", daily=daily)
        daily.configure(app)
        identity = app.store.identity()["id"]
        assert app.store.get("operational", "inference")["routes"]["chat"] == digest(["daily-lamq", MODEL])
        assert any(r["kind"] == "observation" for _, r in app.store.rows("episodes"))
        model_key = digest(["daily-lamq", MODEL])
        app.store.put("model_registry", model_key, {"backend_id": "daily-lamq", "availability": True})
        await app.close()

        daily = Daily(path)
        app = EVA(path / "eva.db", path / "experiments", daily=daily)
        daily.configure(app)
        try:
            assert app.store.identity()["id"] == identity
            assert app.store.get("model_registry", model_key)["availability"] is False
            assert len(app.store.rows("episodes", kind="observation")) == 1
            daily.permit(True)
            group = {"epoch": daily.epoch, "query": "river sediment", "at": "2026-01-01",
                     "sources": [public_lane.source(item) for item in SAMPLE]}
            state = {"batches": [{**group, "id": digest(group)}]}
            daily.ingest(app, {"batches": [{**group, "id": digest("altered")}]})
            assert not app.store.rows("research_sources")
            daily.ingest(app, state)
            daily.ingest(app, state)
            assert len(app.store.rows("research_sources")) == 2
            events = app.store.rows("events", event_type="research_followup")
            seed = center._seed(app)
            assert len(events) == 1 and seed["record"] == events[0][0] and seed["refs"]
            bundle = context.acquire(app, "river sediment の調査資料を教えてください。")
            assert bundle.provenance["public_source_ids"]
            assert all("https://doi.org/" in row["label"] for row in bundle.rows if row["provider"] == "research")
            assert not context.acquire(app, "画像認識の調査資料を教えてください。").provenance.get("public_source_ids")

            model = path / "speech"
            model.mkdir()
            (model / "model.bin").touch()
            app.store.put("operational", "audio", {"whisper_path": str(model), "language": "ja"})
            import numpy as np
            from eva.perception.live_audio import Utterance

            voiced = Utterance(np.zeros(16000,dtype=np.float32),0,8000)
            monkeypatch.setattr(app.perception, "_microphone_utterance", lambda dev, cancel, on_event=None: voiced)

            async def transcript(audio, *, conversation, segmented, speech_bounds, hint="", hotwords=""):
                assert conversation and segmented and speech_bounds == (0.,.5)
                assert isinstance(hint, str) and isinstance(hotwords, str)
                assert np.array_equal(audio,voiced.audio)
                return "[0.1–1.4 秒] 川の濁りが気になります。"

            async def reply(text, turn_id, trace=None):
                return "わたしもその変化が気になります。", "mock"

            monkeypatch.setattr(app.perception, "transcribe", transcript)
            monkeypatch.setattr(app, "_ordinary_reply", reply)
            assert "気になります" in await app.voice_chat()
            dialogue = app.store.rows("episodes", kind="dialogue")
            assert dialogue[0][1]["text"] == "川の濁りが気になります。"
            assert dialogue[0][1].get("_local_experience") is True
            assert not app.store.get("permissions", "microphone", {}).get("enabled")
        finally:
            await app.close()

    asyncio.run(run())


def test_refuses_existing_data_and_never_changes_sentinel(tmp_path):
    existing = tmp_path / "eva.db"
    existing.write_bytes(b"retained")
    with pytest.raises(PermissionError):
        profile(tmp_path)
    assert existing.read_bytes() == b"retained"
    assert list(tmp_path.iterdir()) == [existing]
