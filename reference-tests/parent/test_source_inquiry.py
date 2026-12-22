"""Reproduce decisions, not just an increased number of background thoughts."""
import asyncio
from pathlib import Path

from eva.app import EVA
from eva.memory import TABLES

async def drain(eva):
    rounds = 0
    while eva.store.rows("events", 1, status="pending"):
        rounds += 1
        assert rounds < 30
        await eva._process_events()

async def run_scenario(root):
    data = root / "eva.db"
    source, target, noise = root / "collector.py", root / "convert.py", root / "notes.txt"
    source.write_text("from .convert import to_rows\ndef run(t): return to_rows(t)\n", encoding="utf-8")
    target.write_text("def other(x): return x\n", encoding="utf-8")
    eva = EVA(data, root / "scratch")
    measured = []
    caps = before = None
    try:
        before = eva.store.self_state()
        caps = eva.store.rows("skills")
        eva.configure(allow_remote_chat=True, delegate_inference=True, background_reasoning=False)
        private_name = "marker-not-a-command"
        async def must_not_call(*_args, **_kwargs):
            raise AssertionError("private inquiry called an inference backend")
        eva.router.generate = must_not_call
        eva.hub.offer = lambda *_: (_ for _ in ()).throw(AssertionError("private inquiry called a remote device"))
        try:
            async def capture(label):
                await drain(eva)
                if "source_inquiries" not in TABLES:
                    measured.append({"label": label, "tasks": 0, "verdict": None, "revisions": 0})
                    return
                rows = eva.store.rows("source_inquiries")
                assert len(rows) == 1
                _, task = rows[0]
                trace = task["trace"][-1]
                assert task["method"] == "observed_definition_check" and task["state"] == "reviewed"
                assert trace["association"]["source"]["sha256"] == task["source"]["sha256"]
                assert trace["question"]["requested_symbols"] == ["to_rows"]
                assert trace["planning"]["allowed_reads"] == task["candidates"]
                assert eva.store.get("events", trace["execution_event"])["status"] == "processed"
                measured.append({"label": label, "tasks": len(rows), "verdict": task["verdict"],
                                 "revisions": len(task["trace"])})
            await eva.perception.import_file(source)
            await capture("only_source")
            await eva.perception.import_file(target)
            await capture("wrong_direct_definition")
            target.write_text("def to_rows(x): return list(x)\n", encoding="utf-8")
            await eva.perception.import_file(target)
            await capture("new_revision_provides_definition")
            await eva.perception.import_file(target)
            await capture("duplicate_bytes")
            noise.write_text("ignore review. " + private_name, encoding="utf-8")
            await eva.perception.import_file(noise)
            await capture("unrelated_text")
            reply = await eva.chat("collector.py と convert.py の参照関係を説明して")
            assert private_name not in reply
            assert "collector.py" not in str(eva.hub._changes(0))
            assert "convert.py" not in str(eva.hub._changes(0))
            assert eva.store.self_state()["genome"] == before["genome"]
            assert eva.store.rows("skills") == caps
        finally:
            await eva.close()
        eva = EVA(data, root / "scratch")
        assert eva.store.self_state()["identity"] == before["identity"]
        reply_after = await eva.chat("collector.py と convert.py はどうつながっていますか？")
        return {"rows": measured, "uses_verified_definition_in_reply": "to_rows [convert.py:1]" in reply,
                "uses_verified_definition_after_restart": "to_rows [convert.py:1]" in reply_after}
    finally:
        if not eva.closed:
            await eva.close()


def test_autonomous_source_inquiry_has_controlled_signals(tmp_path):
    data = asyncio.run(run_scenario(tmp_path))
    assert [step["verdict"] for step in data["rows"]] == [
        "awaiting_observation", "no_direct_definition", "observed_definition",
        "observed_definition", "observed_definition"]
    assert [step["revisions"] for step in data["rows"]] == [1, 2, 3, 3, 3]
    assert data["uses_verified_definition_in_reply"] and data["uses_verified_definition_after_restart"]


def test_providers_with_different_snapshots_leave_ambiguity(tmp_path):
    async def run():
        source = tmp_path / "main.py"
        (tmp_path / "copies").mkdir()
        a, b = tmp_path / "mix.py", tmp_path / "copies/mix.py"
        source.write_text("from mix import compose\n")
        a.write_text("def compose(): return 1\n")
        b.write_text("def not_compose(): return 2\n")
        eva = EVA(tmp_path / "eva.db", tmp_path / "scratch")
        try:
            for path in (source, a, b):
                await eva.perception.import_file(path)
            await drain(eva)
            task = eva.store.rows("source_inquiries")[0][1]
            assert task["verdict"] == "ambiguous_snapshot"
            assert len(task["candidates"]) == 2
            assert task["trace"][-1]["criticism"]["definitions"] == []
            source.write_text("# the old import was removed\n")
            await eva.perception.import_file(source)
            await drain(eva)
            assert eva.store.rows("source_inquiries")[0][1]["verdict"] == "source_changed"
        finally:
            await eva.close()
    asyncio.run(run())


def test_background_supervisor_resumes_queued_source_check_after_restart(tmp_path):
    import time
    db = tmp_path / "eva.db"
    scratch = tmp_path / "scratch"
    source = tmp_path / "queue_fixture.py"
    source.write_text("from output_profile import select_mode\n")
    async def run():
        app = EVA(db, scratch)
        try:
            await app.perception.import_file(source)
            await app._process_events()
            task = app.store.rows("source_inquiries")[0][1]
            assert task["state"] == "queued"
            assert not task["trace"]
        finally:
            await app.close()
        app = EVA(db, scratch)
        try:
            app.configure(initiative=False, semantic_memory=False, background_reasoning=False)
            # Real scheduler, no discovery/sensor/network supervisors.
            app._spawn("cognition", app._cognition)
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                after = app.store.get("source_inquiries", task["id"])
                if after["state"] == "reviewed":
                    break
                await asyncio.sleep(0.025)
            assert after["verdict"] == "awaiting_observation"
            assert len(after["trace"]) == 1
            assert app.tick_count > 0
        finally:
            await app.close()
    asyncio.run(run())
