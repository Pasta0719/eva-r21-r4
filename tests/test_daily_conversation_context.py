"""General conversation context: history and obtained information are
retained across turns without depending on follow-up surface patterns."""
import asyncio
from datetime import datetime, timedelta, timezone
import json

from eva.app import EVA
from eva.cognition import respond
from eva.cognition.context import Bundle
from eva.cognition.dialogue_recall import recent, recall
from eva.daily import Daily, profile


class Trace:
    def stage(self, *parts, **fields):
        pass


def seed(app, user, assistant, *, sources=None, at=None):
    key = app.store.episode("dialogue", user, timestamp=at) if at else \
        app.store.episode("dialogue", user)
    provenance = {"conversation_event": key}
    if sources:
        provenance["dialogue_web_sources"] = sources
    if at:
        app.store.episode("assistant", assistant, provenance, timestamp=at)
    else:
        app.store.episode("assistant", assistant, provenance)
    return key


def test_elliptical_followup_receives_whole_recent_window(tmp_path, monkeypatch):
    async def run():
        profile(tmp_path)
        app = EVA(tmp_path / "eva.db", tmp_path / "experiments", daily=Daily(tmp_path))
        app.daily.configure(app)
        seen = []
        replies = iter(["朝はつらいですね。", "9時からですね。", "前の晩に準備しておくのはどうですか。"])

        async def response(request):
            seen.append(request)
            return next(replies), "fixture"

        monkeypatch.setattr(app, "_response", response)
        try:
            await app.chat("私は朝に弱いんです。")
            await app.chat("仕事は9時からです。")
            # No reference marker and little shared vocabulary: this is the
            # shape that used to lose the conversation entirely.
            await app.chat("で、どうすればいい？")
            history = seen[-1].context["conversation_history"]
            assert [row["text"] for row in history] == [
                "私は朝に弱いんです。", "朝はつらいですね。",
                "仕事は9時からです。", "9時からですね。"]
        finally:
            await app.close()
    asyncio.run(run())


def test_obtained_information_survives_into_followup(tmp_path, monkeypatch):
    async def run():
        profile(tmp_path)
        app = EVA(tmp_path / "eva.db", tmp_path / "experiments", daily=Daily(tmp_path))
        app.daily.configure(app)
        seen = []

        async def response(request):
            seen.append(request)
            return "雪の予報はありません。", "fixture"

        monkeypatch.setattr(app, "_response", response)
        try:
            with app.store.local_experience():
                seed(app, "東京都練馬区です",
                     "12月25日、練馬区（東京地方）はくもり 時々 雨の予報です。",
                     sources=[{"title": "気象庁 東京地方の予報",
                               "excerpt": "くもり 時々 雨 降水確率60パーセント"}])
            reply = await app.chat("雪は降らない？")
            assert reply == "雪の予報はありません。"
            history = seen[-1].context["conversation_history"]
            texts = [row["text"] for row in history]
            assert any("くもり 時々 雨の予報" in text for text in texts)
            assert any(row["role"] == "source" and "降水確率60パーセント" in row["text"]
                       for row in history)
        finally:
            await app.close()
    asyncio.run(run())


def test_old_window_not_attached_but_explicit_reference_recalls(tmp_path):
    async def run():
        profile(tmp_path)
        app = EVA(tmp_path / "eva.db", tmp_path / "experiments", daily=Daily(tmp_path))
        app.daily.configure(app)
        try:
            old = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
            with app.store.local_experience():
                seed(app, "会場は北側です。", "北側ですね。", at=old)
            assert recent(app.store, None) == []
            rows, status = recall(app.store, "さっきの話を言い換えて。", None)
            assert status == "matched"
            assert rows[-1]["text"] == "北側ですね。"
            # A long silence also ends the window inside one day.
            with app.store.local_experience():
                seed(app, "新しい話題です。", "はい。")
            rows = recent(app.store, None)
            assert [row["text"] for row in rows] == ["新しい話題です。", "はい。"]
        finally:
            await app.close()
    asyncio.run(run())


def test_evidence_route_packet_carries_conversation(tmp_path, monkeypatch):
    async def run():
        profile(tmp_path)
        app = EVA(tmp_path / "eva.db", tmp_path / "experiments", daily=Daily(tmp_path))
        app.daily.configure(app)
        seen = []

        async def generate(req):
            seen.append(req)
            return {"summary": "北側から入れます。", "citations": ["R1"]}, "fixture"

        monkeypatch.setattr(app.router, "generate", generate)
        monkeypatch.setattr(app.router, "ranked",
                            lambda req: [("mock", {"backend_id": "mock"})])

        async def stage(app_, request, packet, required, options, trace, budget):
            return request, False

        monkeypatch.setattr(respond, "stage_inputs", stage)
        try:
            with app.store.local_experience():
                seed(app, "会場の入口はどこですか。", "北側の入口が開いています。")
            bundle = Bundle("そこから入れますか。")
            bundle.add("runtime", {"state": "open"}, label="個体の保存状態")
            reply, _ = await respond.synthesize(app, bundle, "next-turn", Trace())
            assert reply == "北側から入れます。"
            packet = json.loads(seen[0].messages[-1]["content"])
            assert [row["text"] for row in packet["conversation_history"]] == [
                "会場の入口はどこですか。", "北側の入口が開いています。"]
        finally:
            await app.close()
    asyncio.run(run())


def test_history_budget_drops_oldest_first():
    from eva.intelligence.backends import InferenceRequest
    from eva.intelligence.prompt_budget import pack

    history = [{"role": "user", "text": "古い発言" * 200},
               {"role": "assistant", "text": "古い返答" * 200},
               {"role": "user", "text": "直前の質問です。"},
               {"role": "assistant", "text": "直前の返答です。"}]
    req = InferenceRequest("chat", [{"role": "system", "content": "指示"},
                                    {"role": "user", "content": "続きは？"}],
                           context={"conversation_history": history},
                           optional_context=("conversation_history",),
                           token_budget=100, context_length=1200)
    _, payload, _, _ = pack(req, lambda messages, context: (
        "wire", {"messages": messages + [{"role": "user",
                                          "content": json.dumps(context, ensure_ascii=False)}]}))
    kept = json.loads(payload["messages"][-1]["content"])["conversation_history"]
    assert kept[-1]["text"] == "直前の返答です。"
    assert all("古い" not in row["text"] for row in kept)
