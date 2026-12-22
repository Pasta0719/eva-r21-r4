import asyncio
import json

from eva.app import EVA
from eva.cognition.self_model import requested
from eva.daily import Daily


def test_voice_repair_and_casual_limitation_replay(tmp_path, monkeypatch):
    async def run():
        app = EVA(tmp_path/"eva.db", tmp_path/"experiments", daily=Daily(tmp_path))
        app.daily.configure(app)
        original = "そうだな、ビューファンドを食べようかなって思って、何食べるといいと思う?"
        correction = "いや、あの、夕飯、夜ご飯のことです"
        casual = ("え、そんなことできたんだ?いやなんだけどね、あの、あいにく全然なんか、"
                  "何もないというか、あの、めんどくさがりなので、たぶんできない。")
        calls = []

        async def respond(req):
            calls.append(req)
            text = req.messages[-1]["content"]
            if text == original:
                return "「ビューファンド」の部分は聞き取れませんでした。", "fixture"
            if text == correction:
                packet = json.dumps(req.context, ensure_ascii=False)
                assert "ビューファンド" not in packet
                assert "何食べるといいと思う" in packet
                return "夜ご飯なら、うどんはどう？", "fixture"
            if text == casual:
                return "じゃあ無理に作らなくていいよ。そのまま食べられるものにしよう。", "fixture"
            return "そのまま食べるのはどう？", "fixture"

        try:
            monkeypatch.setattr(app, "_response", respond)
            await app.chat(original, turn_id="original", from_microphone=True)
            assert await app.chat(correction, turn_id="correction", from_microphone=True) == "夜ご飯なら、うどんはどう？"
            assert app.store.get("episodes","original")["text"] == original
            assert app.store.get("episodes","correction")["text"] == correction
            await app.chat("家にあるのがリンゴ2つだけです", from_microphone=True)
            assert (await app.chat(casual, from_microphone=True)).startswith("じゃあ無理に")
            assert calls[-1].response_schema is None
        finally:
            await app.close()
    asyncio.run(run())


def test_eva_limitation_is_not_the_speakers_limitation():
    user = "え、そんなことできたんだ?いやなんだけどね、あの、あいにく全然なんか、何もないというか、あの、めんどくさがりなので、たぶんできない。"
    assert "limitations" not in requested(user)[0]
    assert "limitations" in requested("EVAができないことは何ですか？")[0]
    assert "limitations" in requested("苦手なことは何？")[0]
    assert "limitations" in requested("それはできないの？", ("capabilities",))[0]


def test_correction_is_tied_to_an_actual_voice_clarification():
    from eva.cognition.dialogue_recall import _voice_repair
    from eva.cognition.spoken_final import final_text
    incoming = {"provenance": {"voice_transcribed": True}}
    turns = [("prior", {**incoming, "text": "週末は美術館じゃなくて、水角館へどう行こうか？"})]
    replies = {"prior": [("reply", {"text": "「水角館」の部分が聞き取れませんでした。"})]}
    answer, mode = _voice_repair("違います、あの、水族館の話です", turns, replies, incoming)
    assert mode == "voice_repair"
    assert answer == [{"role":"user", "text":"週末は美術館じゃなくて、（聞き違いの箇所）へどう行こうか？"}]
    assert _voice_repair("違います、あの、水族館の話です", turns, replies, {}) is None
    assert _voice_repair("別の話もしよう", turns, replies, incoming) is None
    ordinary = {"prior": [("reply", {"text": "「水角館」へ行く計画ですね。"})]}
    assert _voice_repair("違います、あの、水族館の話です", turns, ordinary, incoming) is None
    assert final_text("店名的吗、それとも料理の名前でしょうか。") is None
    assert final_text("「是店名吗？」は中国語で店名か尋ねています。")


def test_recent_research_uses_verified_title_if_model_explanation_fails(tmp_path, monkeypatch):
    from eva.kernel import digest, now
    from eva.research import public_lane

    async def run():
        app = EVA(tmp_path/"eva.db", tmp_path/"experiments", daily=Daily(tmp_path))
        app.daily.configure(app)
        app.daily.permit(True)
        safe_title = "沿岸湿地の再生と水鳥の生息地"
        row = public_lane.source({"DOI":"10.1234/wetland","title":[safe_title],
             "abstract":"沿岸湿地で水鳥の生息地を比較した調査です。"})
        row["retrieved_at"] = now()
        group = {"epoch":app.daily.epoch,"query":"coastal wetlands","at":now(),"sources":[row]}
        async def unsupported(_req):
            return {"summary": "記録にない結論です。", "citations": ["UNKNOWN"]}, "fixture"
        monkeypatch.setattr(app.router, "generate", unsupported)
        monkeypatch.setattr(app.router, "ranked", lambda _req: [("fixture", {"backend_id":"fixture"})])
        query = "まあいいやあなたが最近研究している内容ってなんですか"
        try:
            empty = await app.chat(query, from_microphone=True)
            assert "公開調査の記録" in empty and safe_title not in empty
            app.daily.ingest(app, {"batches":[{**group,"id":digest(group)}]})
            result = await app.chat(query, from_microphone=True)
            assert safe_title in result and "公開資料" in result
            assert "調査中" not in result and "記録にない結論" not in result
            key, original = app.store.rows("research_sources", 1)[0]
            app.store.put("research_sources",key,{**original,"body":"変更済み"})
            corrupted = await app.chat(query, from_microphone=True)
            assert safe_title not in corrupted
        finally:
            await app.close()
    asyncio.run(run())
