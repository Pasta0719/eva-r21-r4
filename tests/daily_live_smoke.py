"""Opt-in smoke test against the operator's already running LAMQ and Crossref."""
import argparse
import asyncio
import json
from pathlib import Path

from eva.app import EVA
from eva.daily import Daily, LAMQ, MODEL, profile
from eva.intelligence.backends import InferenceUnavailable
from eva.kernel import digest
from eva.research.public_lane import publish, read


async def smoke(directory, output):
    directory.mkdir(parents=True)
    profile(directory)
    daily = Daily(directory, authorize_public=True)
    app = EVA(directory / "eva.db", directory / "experiments", daily=daily)
    result = {"chat": "BLOCKED", "public": "BLOCKED", "native": True, "model": MODEL}

    async def chat():
        model = digest([LAMQ, MODEL])
        for _ in range(22):
            if app.store.get("model_registry", model, {}).get("availability"):
                break
            await asyncio.sleep(1)
        else:
            result["chat_reason"] = "configured_model_unavailable"
            return
        text = "こんにちは。短く自然に挨拶を返してください。"
        turn = "daily-live-smoke"
        try:
            async with asyncio.timeout(115):
                reply = await app.chat(text, turn_id=turn)
        except TimeoutError:
            result["chat_reason"] = "test_deadline"
            return
        except InferenceUnavailable as error:
            result["chat_reason"] = str(error)
            trace = app.store.get("dialogue_traces", turn, {})
            result["chat_attempts"] = trace.get("phases", {}).get("reasoning", {}).get("attempts", [])
            return
        saved = next((row for _, row in app.store.rows("episodes", kind="assistant")
                      if (row.get("provenance") or {}).get("conversation_event") == turn), {})
        result.update(prompt=text, reply=reply, reply_provider=(saved.get("provenance") or {}).get("model"),
                      reply_failed=saved.get("reply_failed", False))
        if result["reply_provider"] == model and reply and not result["reply_failed"]:
            result["chat"] = "PASS"

    async def public():
        for _ in range(85):
            state = read(daily.public / "state.json")
            sources = app.store.rows("research_sources", 6, daily_public=True)
            if sources:
                result["public"] = "PARTIAL"
                result["public_sources"] = [{k: row[k] for k in ("url", "title", "coverage", "retrieved_at")}
                                            for _, row in sources]
            batch = next((group for group in reversed(state.get("batches", [])) if group.get("query")), None)
            receipt = app.store.get("operational", "daily-research:" + batch["id"], {}) if batch else {}
            if receipt.get("sources"):
                result["public"] = "PASS"
                result["public_query"] = batch["query"]
                result["public_ingested_ids"] = receipt["sources"]
                result["public_followups"] = len(app.store.rows("events", event_type="research_followup"))
                return
            if state.get("status") == "waiting_provider":
                result["public_reason"] = state.get("error")
                return
            await asyncio.sleep(1)
        result["public_reason"] = "test_deadline"

    try:
        await app.start()
        await asyncio.gather(chat(), public())
        result["activity"] = app.store.get("operational", "activity_dispatch", {})
    finally:
        await app.close()
        publish(output, result)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return int(result["chat"] != "PASS" or result["public"] != "PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    raise SystemExit(asyncio.run(smoke(args.profile.resolve(), args.out.resolve())))
