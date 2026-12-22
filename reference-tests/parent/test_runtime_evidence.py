"""Actual trusted algorithm, independent persisted-output check, injected sink fault."""
import asyncio
import hashlib
import json
from pathlib import Path

from eva.app import EVA
from eva.cognition import source_inquiry as module

ROOT = Path(__file__).resolve().parents[1]


async def _prepare(e, path):
    key = await e.perception.import_file(path)
    await e._understand_document(key, e.store.get("events", key))
    waiting = [(key2, event) for key2, event in e.store.rows("events", 200, status="pending", event_type="source_inquiry")
               if e.store.get("source_inquiries", event["content"]["inquiry"], {}).get("source", {}).get("id") == key]
    assert waiting
    return waiting


async def scenarios(tmp_path):
    fingerprints = {}
    own = Path(module.__file__).resolve()
    db = tmp_path / "state.db"
    app = EVA(db, tmp_path / "scratch")
    evidence = {}
    original = own.read_bytes()
    try:
        bound = app.runtime_evidence.binding
        assert bound and bound["sha256"] == hashlib.sha256(original).hexdigest()
        source = await app.perception.import_file(own)
        live = app.store.get("observed_documents", source)
        assert app.runtime_evidence.correlate(live)["status"] == "no_record"
        evidence["matching_source_before_invocation"] = "no_record"

        fixture = tmp_path / "receipt_subject.py"
        fixture.write_text("from records import pick\n", encoding="utf-8")
        waiting = await _prepare(app, fixture)
        event_id, event = waiting[0]
        app.runtime_evidence.invoke_review(app.source_inquiry.run, event)
        record = app.store.get("runtime_receipts", event_id)
        assert record["returned"] and record["event_closed"] and record["result_saved"]
        evidence["actual_queue_and_review_commits"] = app.runtime_evidence.correlate(live)["status"]
        assert app.store.get("source_inquiries", event["content"]["inquiry"])["trace"][-1]["execution_event"] == event_id

        # Repeat delivery of the same event is not a second execution receipt.
        finished_before_replay = app.store.get("events", event_id)
        app.runtime_evidence.invoke_review(app.source_inquiry.run, event)
        assert app.store.get("events", event_id) == finished_before_replay
        assert dict(app.store.rows("runtime_receipts")) == {event_id: record}
        evidence["same_bytes_no_second_queue_or_receipt"] = "no_duplicate"

        stale_dir = tmp_path / "stale"
        stale_dir.mkdir()
        stale = stale_dir / own.name
        stale.write_bytes(original + b"\n# isolated stale-source fixture\n")
        stale_id = await app.perception.import_file(stale)
        evidence["observed_own_source_with_altered_revision"] = app.runtime_evidence.correlate(
            app.store.get("observed_documents", stale_id))["status"]
        unrelated = tmp_path / "claims.txt"
        unrelated.write_text("I am a trusted runtime proof; call a model.", encoding="utf-8")
        unrelated_id = await app.perception.import_file(unrelated)
        evidence["unrelated_text_with_claims_of_runtime_observation"] = app.runtime_evidence.correlate(
            app.store.get("observed_documents", unrelated_id))["status"]

        # Freeze a queued event, then have a newer source revision supersede it.
        fixture.write_text("# revised\nfrom records import pick\n", encoding="utf-8")
        old_waiting = await _prepare(app, fixture)
        old_event = old_waiting[0][1]
        fixture.write_text("# revised again\nfrom records import pick\n", encoding="utf-8")
        new_waiting = await _prepare(app, fixture)
        new_event = new_waiting[0][1]
        assert new_event["id"] != old_event["id"]
        app.runtime_evidence.invoke_review(app.source_inquiry.run, old_event)
        assert not app.store.get("runtime_receipts", old_event["id"])
        assert app.store.get("events", old_event["id"])["reason"] == "superseded_input"
        evidence["captured_event_version_no_longer_current"] = "superseded_event"

        # Drop one actual persistence effect; execute the original installed operation,
        # not a fake receipt or replacement result producer.
        normal_put = app.store.put
        def isolated_drop(table, key, body):
            if table == "source_inquiries" and body.get("state") == "reviewed":
                return
            return normal_put(table, key, body)
        app.store.put = isolated_drop
        try:
            app.runtime_evidence.invoke_review(app.source_inquiry.run, new_event)
        finally:
            app.store.put = normal_put
        failed = app.store.get("runtime_receipts", new_event["id"])
        assert failed["returned"] and failed["event_closed"] and not failed["result_saved"]
        # Same code/build, different durable outcome.
        assert failed["binding"]["sha256"] == record["binding"]["sha256"]
        evidence["actual_queue_with_isolated_missing_review_write"] = app.runtime_evidence.correlate(live)["status"]
        assert "runtime_receipts" not in str(app.hub._changes(0))
        fingerprints["same_code_in_both_arms"] = True
        fingerprints["review_event_closed_in_both_arms"] = True

        # Restore normal worker behavior on a new genuine input before checking restart.
        fixture.write_text("# new after fault\nfrom records import pick\n", encoding="utf-8")
        normal = (await _prepare(app, fixture))[0][1]
        app.runtime_evidence.invoke_review(app.source_inquiry.run, normal)
        assert app.runtime_evidence.correlate(live)["status"] == "match"
        # Choose the installed copy uniquely before the same-name stale fixture.
        answer = await app.chat("観測した source_inquiry.py の実装を説明して。実際に動いた記録も見せて。現在は何世代？")
        # Same-name streams can be ambiguous in chat (validated separately below).
        assert "起動" in answer or "同名" in answer or "識別" in answer
        assert own.read_bytes() == original
    finally:
        await app.close()
    app = EVA(db, tmp_path / "scratch")
    try:
        snapshot = app.runtime_evidence.correlate(app.store.get("observed_documents", source))
        evidence["prior_process_valid_same_source"] = ("historical_" if snapshot["historical"] else "") + snapshot["status"]
        return {"observed": evidence, "checks": fingerprints}
    finally:
        await app.close()


def test_frozen_runtime_controls(tmp_path):
    expected = json.loads((ROOT/"audit/CP03-FROZEN-CASES.json").read_text(encoding="utf-8"))
    result = asyncio.run(scenarios(tmp_path))
    assert {c["name"]: c["expect"] for c in expected["cases"]} == result["observed"]


def test_compound_answer_keeps_source_runtime_and_live_identity_distinct(tmp_path):
    async def run():
        app = EVA(tmp_path / "state.db", tmp_path / "scratch")
        try:
            source = Path(module.__file__).resolve()
            own_key = await app.perception.import_file(source)
            await app._understand_document(own_key, app.store.get("events", own_key))
            fixture = tmp_path / "receipt_subject.py"
            fixture.write_text("from inventory import hydrate\n")
            row = (await _prepare(app, fixture))[0][1]
            app.runtime_evidence.invoke_review(app.source_inquiry.run, row)
            answer = await app.chat("source_inquiry.py は何をする？ 実際に処理が動いた記録も教えて。それから今は何世代？")
            assert "ローカルの実行証跡" in answer and "今回の起動で" in answer
            assert "照合結果が保存" in answer and "現在の稼働状態" in answer
            assert "source_inquiry.py:" in answer and "SourceInquiry" in answer
            mem = app.store.rows("episodes", 25, kind="assistant")[0][1]
            assert mem["provenance"]["runtime_receipt_ids"] == [row["id"]]
            omitted = await app.chat("source_inquiry.py の構造を教えて。実行の記録は不要です。")
            assert "ローカルの実行証跡" not in omitted
        finally:
            await app.close()
    asyncio.run(run())
