"""Daily conversation presentation with the actual evidence validator and store."""
import asyncio
import json

from eva.app import EVA
from eva.cognition import respond
from eva.cognition.context import Bundle
from eva.daily import Daily, profile


class Trace:
    def __init__(self):
        self.steps = []

    def stage(self, *parts, **fields):
        self.steps.append((parts, fields))


def test_daily_stores_citations_without_reciting_them_and_rejects_unknown_ids(tmp_path, monkeypatch):
    async def run():
        profile(tmp_path)
        daily = Daily(tmp_path, authorize_public=True, public_providers=["Crossref", "Web"],
                      web_frontend="https://wiby.me/")
        app = EVA(tmp_path / "eva.db", tmp_path / "experiments", daily=daily)
        try:
            daily.configure(app)
            seen = []
            candidate = {"summary": "WibyとCrossrefで公開情報を調べる設定ですが、この発言で検索はしていません。",
                         "citations": ["R1"]}

            async def generate(req):
                seen.append(req)
                return candidate, "local-fixture"

            def ranked(req):
                return [("mock", {"backend_id": "mock"})]

            async def stage(app, request, packet, required, options, trace, time_budget):
                return request, False

            monkeypatch.setattr(app.router, "generate", generate)
            monkeypatch.setattr(app.router, "ranked", ranked)
            monkeypatch.setattr(respond, "stage_inputs", stage)

            def bundle(query):
                out = Bundle(query)
                out.add("runtime", {"web": "configured"}, label="個体の保存状態")
                return out

            trace = Trace()
            # An explicit search request ("ニュースを調べて") now really
            # goes to the Web route; this test is about citation
            # storage, so it asks about the configuration instead.
            turn = bundle("公開情報を調べる設定になってる？")
            reply, method = await respond.synthesize(app, turn, "normal", trace)
            assert reply == candidate["summary"] and method == "local-fixture"
            assert turn.provenance["citations"] == ["R1"]
            assert any(fields.get("citation_validation") for _, fields in trace.steps)
            assert "短い確認は一、二文で" in seen[0].messages[0]["content"]
            packet = json.loads(seen[0].messages[-1]["content"])
            assert packet["current_eva"]["public_research"]["providers_configured"] == ["Crossref", "Wiby"]
            assert packet["current_eva"]["public_research"]["state"] == "configured"
            assert seen[0].local_only

            detail = bundle("公開調査について根拠も教えて。")
            reply, method = await respond.synthesize(app, detail, "detailed", Trace())
            assert "根拠：個体の保存状態" in reply and method == "local-fixture"
            assert detail.provenance["citations"] == ["R1"]

            candidate["citations"] = ["UNKNOWN-ID"]
            rejected = bundle("いま調査できるの？")
            trace = Trace()
            reply, method = await respond.synthesize(app, rejected, "rejected", trace)
            assert "確かなことは言えません" in reply and method == "observation_status"
            assert not rejected.provenance.get("citations")
            assert any("unknown_citation" in fields.get("candidate_rejection_codes", [])
                       for _, fields in trace.steps)
        finally:
            await app.close()

    asyncio.run(run())


def test_daily_public_status_does_not_start_a_search(tmp_path, monkeypatch):
    async def run():
        profile(tmp_path)
        daily = Daily(tmp_path, authorize_public=True, public_providers=["Crossref", "Web"],
                      web_frontend="https://wiby.me/")
        app = EVA(tmp_path / "eva.db", tmp_path / "experiments", daily=daily)
        try:
            daily.configure(app)
            def unexpected(*args, **kwargs):
                raise AssertionError("status must be answered without model or web dispatch")

            monkeypatch.setattr(app.router, "ranked", unexpected)
            monkeypatch.setattr(app.research, "capability_status", unexpected)
            result = await app.chat("インターネットで検索できますか？")
            assert "CrossrefとWiby" in result and "設定です" in result
            assert "この会話をそのまま検索サイトに送ることはありません" in result
            assert not app.store.rows("research_sources")
            assert daily.worker is None

            app.configure(background_enabled=False)
            result = await app.chat("Webで検索できますか？")
            assert "いまは自律活動を止めています" in result

            app.store.put("permissions", "web", {"enabled": False})
            assert await app.chat("Webで検索できますか？") == "いまは公開情報の調査がオフです。"
        finally:
            await app.close()

    asyncio.run(run())


def test_daily_retries_mixed_draft_without_publishing_or_reusing_it(tmp_path, monkeypatch):
    draft = ("こんにちは。お越しください、とwelcoming但不要接客調。简短即可。\n\n"
             "こんにちは。お話しください。——逆質問は避けるべきなので、もう少し単純に。\n\n"
             "こんにちは。こちらにおいでいただけて、よかったです。")
    async def run():
        app = EVA(tmp_path/"eva.db", tmp_path/"experiments", daily=Daily(tmp_path))
        app.daily.configure(app)
        seen = []
        async def response(req):
            seen.append(req)
            assert req.response_schema is None
            assert req.token_budget >= 2200
            assert req.messages[-1]["content"] == "こんにちは"
            assert draft not in json.dumps(req.messages, ensure_ascii=False)
            return (draft if len(seen) == 1 else "こんにちは。今日はどう？"), "fixture"
        monkeypatch.setattr(app, "_response", response)
        try:
            assert await app.chat("こんにちは") == "こんにちは。今日はどう？"
            assert len(seen) == 2
            assert [row["text"] for _, row in app.store.rows("episodes", kind="assistant")] == [
                "こんにちは。今日はどう？"]
        finally:
            await app.close()
    asyncio.run(run())


def test_daily_rejects_repeated_drafts(tmp_path, monkeypatch):
    async def run():
        app = EVA(tmp_path/"eva.db", tmp_path/"experiments", daily=Daily(tmp_path))
        app.daily.configure(app)
        seen = []
        async def response(req):
            seen.append(req)
            return ("下書き：こんにちは。" if len(seen) == 1 else
                    "推論：穏やかに答える。\nこんにちは。"), "fixture"
        monkeypatch.setattr(app, "_response", response)
        try:
            reply = await app.chat("こんにちは")
            assert reply == ("ごめん、うまく答えをまとめられませんでした"
                             "（考え方のメモが答えに混ざってしまいました）。")
            assert len(seen) == 2
            assert [row["text"] for _, row in app.store.rows("episodes", kind="assistant")] == [reply]
        finally:
            await app.close()
    asyncio.run(run())


def test_final_reply_preserves_real_prose_and_quoted_discussion():
    from eva.cognition.spoken_final import final_text
    assert final_text("最近は、言葉の選び方が気になっています。") == "最近は、言葉の選び方が気になっています。"
    assert final_text("「逆質問は避けるべき」は、直前に出た言葉です。")
    assert not final_text("いまは穏やかな感觉が強いです。")
    assert not final_text("ここで知っていることだけ啦。")
    assert not final_text("<think>考え中</think>こんにちは。")
    assert not final_text("こんにちは。\n\nもう少し自然に。\n\nやあ。")


def test_lamq_compatible_http_plain_final_is_stored_without_reasoning(tmp_path, monkeypatch):
    import httpx
    from eva.intelligence.backends import InferenceBackend
    final = "こんにちは。ちょうど一息ついていたところです。"
    async def run():
        calls = []
        def handler(request):
            assert request.url.path == "/v1/chat/completions"
            packet = json.loads(request.content)
            calls.append(packet)
            assert "response_format" not in packet
            assert packet["messages"][-1]["content"] == "こんにちは"
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
                "content": final, "reasoning_content": "下書き：相手の挨拶にどう答えるか。"}}],
                "usage": {"prompt_tokens": 300, "completion_tokens": 100}})
        backend = InferenceBackend("compatible", "http://127.0.0.1:8000/v1",
                                   transport=httpx.MockTransport(handler), schema_format="prompt",
                                   reasoning_effort="low")
        app = EVA(tmp_path/"eva.db", tmp_path/"experiments", daily=Daily(tmp_path))
        app.daily.configure(app)
        async def response(req):
            assert req.response_schema is None
            return await backend.generate("qwen4-35b-a3b", req, {"structured": False}), "lamq-fixture"
        monkeypatch.setattr(app, "_response", response)
        try:
            assert await app.chat("こんにちは") == final
            assert len(calls) == 1
            assert [row["text"] for _, row in app.store.rows("episodes", kind="assistant")] == [final]
        finally:
            await app.close()
            await backend.close()
    asyncio.run(run())


def test_mixed_language_is_retried_without_fixed_vocabulary_or_reinjection(tmp_path, monkeypatch):
    mixed = "温かいものの组合がおすすめです。taste の評価はできません。"
    async def run():
        app = EVA(tmp_path / "eva.db", tmp_path / "experiments", daily=Daily(tmp_path))
        app.daily.configure(app)
        seen = []
        async def response(req):
            seen.append(req)
            assert req.response_schema is None
            assert all(mixed not in row["content"] for row in req.messages)
            return (mixed if len(seen) == 1 else "温かいスープと卵炒めはどう？"), "fixture"
        monkeypatch.setattr(app, "_response", response)
        try:
            assert await app.chat("夜ご飯は何がいいと思う？") == "温かいスープと卵炒めはどう？"
            assert len(seen) == 2
            assert "具体案を先に" in seen[0].messages[0]["content"]
            assert [row["text"] for _, row in app.store.rows("episodes", kind="assistant")] == [
                "温かいスープと卵炒めはどう？"]
        finally:
            await app.close()
    asyncio.run(run())


def test_letter_words_and_quotes_have_contextual_exceptions():
    from eva.cognition.spoken_final import final_text
    assert not final_text("そちらはどうですか。rather、続きからでも。")
    assert not final_text("応答の出来是否だけが分かります。")
    assert not final_text("一般的に taste の評価は難しいです。")
    assert final_text("LAMQを起動しています。")
    assert final_text("この例では httpx を使います。", "httpxの使い方を教えて")
    assert final_text("「taste」は味という意味です。")


def test_voice_transcript_remains_verbatim_and_uncertainty_applies_only_to_mic(tmp_path, monkeypatch):
    async def run():
        app = EVA(tmp_path / "eva.db", tmp_path / "experiments", daily=Daily(tmp_path))
        app.daily.configure(app)
        seen = []
        async def response(req):
            seen.append(req.messages)
            voice = "この発言はマイクの自動文字起こしです" in req.messages[0]["content"]
            return ("夕飯のこと？" if voice else "もう少し詳しく聞かせて。"), "fixture"
        monkeypatch.setattr(app, "_response", response)
        try:
            original = "今日の誘伐は何が良いと思いますか?"
            assert await app.chat(original, from_microphone=True) == "夕飯のこと？"
            assert await app.chat("今日の予定で迷っています。") == "もう少し詳しく聞かせて。"
            assert seen[0][-1]["content"] == original
            assert any(row["text"] == original and row["provenance"]["voice_transcribed"]
                       for _, row in app.store.rows("episodes", kind="dialogue"))
        finally:
            await app.close()
    asyncio.run(run())


def test_daily_retry_is_a_short_conversation_prompt_and_keeps_latest_input(tmp_path, monkeypatch):
    async def run():
        app = EVA(tmp_path/"eva.db", tmp_path/"experiments", daily=Daily(tmp_path))
        app.daily.configure(app)
        seen = []
        user = "はい、夕飯をどうしようかなと思って考えているところでした"
        rejected = "回答案：組み合わせを考える。"
        final = "卵とじうどんはどう？ 温かいし、手早く作れますよ。"
        async def response(req):
            seen.append(req)
            return (rejected if len(seen) == 1 else final), "fixture"
        monkeypatch.setattr(app, "_response", response)
        try:
            assert await app.chat(user, from_microphone=True) == final
            first, retry = seen
            assert len(retry.messages[0]["content"]) < len(first.messages[0]["content"])
            assert "一つ具体案" in retry.messages[0]["content"]
            assert "マイクの自動文字起こし" in retry.messages[0]["content"]
            assert retry.context == first.context
            assert retry.messages[-1]["content"] == user
            assert rejected not in json.dumps(retry.messages, ensure_ascii=False)
            assert retry.local_only and retry.response_schema is None
        finally:
            await app.close()
    asyncio.run(run())


def test_unintroduced_name_never_reaches_daily_history(tmp_path, monkeypatch):
    async def run():
        app = EVA(tmp_path/"eva.db", tmp_path/"experiments", daily=Daily(tmp_path))
        app.daily.configure(app)
        draft = "卵焼きとお味噌汁はどう？ 由美子さんの方はどうですか？"
        clean = "卵焼きとお味噌汁はどう？"
        calls = []
        async def response(req):
            calls.append(req)
            return (draft if len(calls) == 1 else clean), "fixture"
        monkeypatch.setattr(app, "_response", response)
        try:
            assert await app.chat("夕飯をどうしようかなと思って", from_microphone=True) == clean
            assert len(calls) == 2
            assert all("由美子" not in m["content"] for m in calls[1].messages)
            assert [row["text"] for _, row in app.store.rows("episodes", kind="assistant")] == [clean]
        finally:
            await app.close()
    asyncio.run(run())


def test_structured_spoken_reply_also_rejects_mixed_prose(tmp_path, monkeypatch):
    async def run():
        app = EVA(tmp_path/"eva.db", tmp_path/"experiments", daily=Daily(tmp_path))
        app.daily.configure(app)
        async def generate(req):
            return {"summary": "これは内部の指標ですが、人間の感情如其親を感觉として感じてはいません。",
                    "citations": ["R1"]}, "fixture"
        monkeypatch.setattr(app.router, "generate", generate)
        monkeypatch.setattr(app.router, "ranked", lambda _: [("fixture", {"backend_id": "fixture"})])
        try:
            bundle = Bundle("その値が高いと何が変わるの？")
            bundle.add("runtime", {"state":"emotion"}, label="個体の保存状態")
            trace = Trace()
            reply, method = await respond.synthesize(app, bundle, "next", trace)
            assert "感觉" not in reply
            assert method == "observation_status"
            assert not bundle.provenance.get("citations")
        finally:
            await app.close()
    asyncio.run(run())


def test_guard_allows_user_supplied_name_and_quoted_examples():
    from eva.cognition.spoken_final import has_unintroduced_address
    assert has_unintroduced_address("由美子さんの方はどうですか？", "夕飯を考えています")
    assert not has_unintroduced_address("由美子さんの方はどうですか？", "由美子にも聞こう")
    assert not has_unintroduced_address("「由美子さん、」は文頭の例です。", "宛名の例を出して")
    assert not has_unintroduced_address("皆さん、こんにちは。", "挨拶して")


def test_name_followup_supplies_actual_prior_assistant_reply(tmp_path, monkeypatch):
    async def run():
        app = EVA(tmp_path/"eva.db", tmp_path/"experiments", daily=Daily(tmp_path))
        app.daily.configure(app)
        try:
            spoken = "卵焼きはどう？ 由美子さんの方はどうですか？"
            key = app.workspace.observe("夕飯は何がいいと思う？", "human", kind="dialogue",
                                        key="first")
            app.store.episode("assistant", spoken, {"conversation_event": "first"},
                              spontaneous=False)
            from eva.cognition.dialogue_recall import recall
            app.workspace.observe("ユミコさんって誰？", "human", kind="dialogue", key="follow-up")
            rows, status = recall(app.store, "ユミコさんって誰？", "follow-up")
            assert status == "matched"
            assert rows[-1] == {"role":"assistant", "text":spoken}
        finally:
            await app.close()
    asyncio.run(run())


def test_salvage_is_last_resort_after_repair_generation(tmp_path, monkeypatch):
    salvageable = ("今日は穏やかな一日でした。rather、続きです。"
                   "明日も晴れるといいですね。")

    async def scenario(name, replies):
        root = tmp_path / name
        root.mkdir()
        app = EVA(root / "eva.db", root / "experiments", daily=Daily(root))
        app.daily.configure(app)
        seen = []

        async def response(req):
            seen.append(req)
            return replies[len(seen) - 1], "fixture"
        monkeypatch.setattr(app, "_response", response)
        try:
            return await app.chat("こんにちは"), len(seen)
        finally:
            await app.close()

    async def run():
        # A salvageable first draft still gets a whole rephrasing.
        reply, calls = await scenario(
            "repair", [salvageable, "こんにちは。今日は穏やかですね。"])
        assert reply == "こんにちは。今日は穏やかですね。" and calls == 2
        # Only when the repair also fails strict publication are
        # sentences dropped, instead of a canned failure.
        reply, calls = await scenario(
            "salvage", [salvageable,
                        "明日は雨の予報です。rather、続きです。"
                        "傘を持っていくといいですよ。"])
        assert calls == 2
        assert "rather" not in reply and "傘" in reply
    asyncio.run(run())
