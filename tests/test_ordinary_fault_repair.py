import asyncio

from eva.app import EVA
from eva.cognition import session


def test_ordinary_tick_saves_fault_and_resumes_analysis_after_restart(tmp_path, monkeypatch, caplog):
    async def run():
        database, lab = tmp_path / "eva.sqlite", tmp_path / "lab"
        app = EVA(database, lab)
        # Isolate from host resource pressure, like the daily fixtures:
        # at pressure >= .98 the tick defers background sessions entirely.
        app.resources.pressure = lambda *_: .1
        secret = "private-run-input-sentinel"

        def fail(*args, **kwargs):
            raise RuntimeError(secret)

        try:
            monkeypatch.setattr(app, "_local_think_ready", lambda: True)
            monkeypatch.setattr(app.router, "ranked", lambda request: [])
            monkeypatch.setattr(session, "packet_for", fail)
            row = session.new(app, {"table": "test", "record": "fault", "content": "fault",
                                    "label": "再開できる作業", "experience": "入力資料", "refs": [], "depth": 0})
            await app.tick(wait=True)
            recovery = app.store.get("operational", row["id"])
            assert recovery["state"] == "ready"
            assert recovery["runtime_recovery"]["attempts"] == 1
            assert secret not in caplog.text
            [(_, fault)] = app.store.rows("operational", kind="runtime_fault")
            assert fault["repair_status"] == "pending"
            assert not app.store.rows("episodes", kind="repair_proposal")
        finally:
            await app.close()

        app = EVA(database, lab)
        app.resources.pressure = lambda *_: .1
        try:
            requests = []

            async def generate(request):
                requests.append(request)
                request.local_source_check()
                return "再現後、異常終了時の処理を見直す。", "fixture"

            monkeypatch.setattr(app, "_local_think_ready", lambda: False)
            monkeypatch.setattr(app.router, "ranked", lambda request: ["fixture"])
            monkeypatch.setattr(app.router, "generate", generate)
            await app.tick(wait=True)
            await app.last_repair
            [request] = requests
            assert request.local_only
            packet = request.messages[-1]["content"]
            assert "cognition/session.py" in packet and "internal_exception_retry" in packet
            assert secret not in packet and "入力資料" not in packet
            [(_, proposal)] = app.store.rows("episodes", kind="repair_proposal")
            assert proposal["provenance"]["requires_external_review"] is True
            assert proposal["_local_experience"] is True
            assert "異常終了時の処理を見直す" in proposal["text"]
            assert not app.store.db.execute(
                "SELECT 1 FROM sync_events WHERE row_id IN (SELECT id FROM episodes "
                "WHERE json_extract(body,'$.kind') IN ('fault','repair_proposal'))"
            ).fetchone()
            assert app.store.get("operational", proposal["provenance"]["fault"])["repair_status"] == "proposed"
            assert app.store.get("operational", row["id"]) == recovery
            await app.tick(wait=True)
            assert len(requests) == 1
        finally:
            await app.close()

    asyncio.run(run())


def test_repair_output_is_discarded_after_background_stop(tmp_path, monkeypatch):
    async def run():
        app = EVA(tmp_path / "eva.sqlite", tmp_path / "lab")
        begun, release = asyncio.Event(), asyncio.Event()

        async def generate(request):
            request.local_source_check()
            begun.set()
            await release.wait()
            return "停止後の試験応答", "fixture"

        try:
            monkeypatch.setattr(app.router, "ranked", lambda request: ["fixture"])
            monkeypatch.setattr(app.router, "generate", generate)
            app._fault("cognition_session", RuntimeError("injected fault"), runtime_only=True)
            await asyncio.wait_for(begun.wait(), timeout=2)
            app.configure(background_reasoning=False)
            release.set()
            await app.last_repair
            assert not app.store.rows("episodes", kind="repair_proposal")
            [(_, fault)] = app.store.rows("operational", kind="runtime_fault")
            assert fault["repair_status"] == "pending"
        finally:
            await app.close()

    asyncio.run(run())
