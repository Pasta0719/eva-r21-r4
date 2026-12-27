"""Startup self-check: the three real-machine questions, asked by EVA
itself through the public-lookup route, recorded in selfcheck.json.

The owner must not have to ask three questions and paste the answers
back before a fresh build is known to work on the real machine.
"""
import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from eva import selfcheck

ROOT = Path(__file__).resolve().parents[1]

_DAY = datetime.now(timezone(timedelta(hours=9))).date()
GOOD = {
    "fx": (f"1ドルは161.76円です（{_DAY.year}年{_DAY.month}月"
           f"{_DAY.day}日公表の基準レート）。"
           "公開ページでも現在値を確認しました。"
           f"{_DAY.month}月{_DAY.day}日0時0分時点で161.90円です。",
           "public_lookup_fx_rate"),
    "weather": ("明日の練馬区は晴れで、最高気温は12度です。",
                "public_lookup_jma"),
    "news": ("野球の見出しです。「巨人が勝ちました」（NHK）",
             "public_lookup_news_feed"),
}


def news_source(title="巨人が勝ちました", *, hours_ago=1, **extra):
    """A fresh headline-feed source in the structured shape."""
    published = datetime.now(timezone(timedelta(hours=9))) \
        - timedelta(hours=hours_ago)
    row = {"title": title, "url": "https://example.invalid/x",
           "kind": "headline_feed", "source_name": "NHK",
           "publisher": "NHK",
           "published_at": published.isoformat(),
           "published_at_status": "confirmed",
           "retrieved_at": datetime.now(
               timezone(timedelta(hours=9))).isoformat(),
           "verified_quotes": [title],
           "context_excerpt": "プロ野球の巨人が勝ちました",
           "excerpt": "プロ野球の巨人が勝ちました"}
    row.update(extra)
    return row


def stamp_news(bundle):
    bundle.provenance["dialogue_web_sources"] = [
        news_source(),
        {"title": "ドル円 現在値", "url": "https://example.invalid/fx",
         "kind": "web_page", "source_name": "example.invalid",
         "publisher": "example.invalid",
         "published_at": datetime.now(
             timezone(timedelta(hours=9))).isoformat(),
         "retrieved_at": datetime.now(
             timezone(timedelta(hours=9))).isoformat(),
         "verified_quotes": ["161.90円"],
         "context_excerpt": "161.90円", "excerpt": "161.90円"}]
    bundle.provenance["dialogue_web_result"] = {
        "format": "eva-dialogue-web-result/1",
        "result_kind": "headline",
        "route_kind": "public_lookup_news_feed",
        "synthesis": {"attempted": False, "ok": None,
                      "disposition": "not_attempted", "reason": ""},
        "topic_terms": "野球 ニュース"}


def fake_app(tmp_path, *, web_enabled=True):
    daily = SimpleNamespace(
        directory=tmp_path, instance="test-instance",
        web_frontend="https://example.invalid",
        protected_training=None, selfcheck_state=None)
    store = SimpleNamespace(
        get=lambda section, key, default=None:
            {"enabled": web_enabled} if (section, key) == ("permissions", "web")
            else default)
    return SimpleNamespace(
        daily=daily, store=store, closed=False, chat_pending=set(),
        settings={"background_enabled": True})


def run(app, answers):
    calls = []
    sleeps = []

    async def respond(app_, bundle, turn, trace):
        calls.append((bundle.query, turn))
        for check in selfcheck.CHECKS:
            if bundle.query == check["question"]:
                stamp_news(bundle)
                return answers[check["id"]]
        raise AssertionError(bundle.query)

    async def sleep(seconds):
        sleeps.append(seconds)

    record = asyncio.run(selfcheck.run_checks(
        app, respond_fn=respond, pacing_seconds=13.0, sleep=sleep))
    return record, calls, sleeps


def test_three_checks_pass_and_record_is_written(tmp_path):
    app = fake_app(tmp_path)
    record, calls, sleeps = run(app, GOOD)
    assert record["overall"] == "pass"
    assert [c["id"] for c in record["checks"]] == [
        "fx", "weather", "news"]
    assert all(c["ok"] for c in record["checks"])
    # Asked through the lookup route with a self-check turn id, never
    # as a conversation turn the owner did not make.
    assert all(turn.startswith("selfcheck:") for _, turn in calls)
    # Pacing between checks respects the search interval.
    assert sleeps == [13.0, 13.0]
    saved = json.loads((tmp_path / "selfcheck.json").read_text("utf-8"))
    assert saved["overall"] == "pass"
    assert saved["checks"][2]["sources"][0]["url"].endswith("/x")
    # Retrieval / answer / overall are recorded separately, and
    # the news source carries kind, date, and verified quotes
    # apart from its context fragment.
    news = saved["checks"][2]
    assert news["retrieval"]["ok"] and news["answer_judgement"]["ok"]
    assert news["overall_ok"] and news["result_kind"] == "headline"
    assert news["sources"][0]["kind"] == "headline_feed"
    assert news["sources"][0]["published_at"]
    assert news["sources"][0]["verified_quotes"] == ["巨人が勝ちました"]
    assert news["model_judge"]["status"] == "not_required"
    assert app.daily.selfcheck_state["overall"] == "pass"


def test_failure_is_recorded_with_reason_not_raised(tmp_path):
    answers = dict(GOOD)
    answers["weather"] = (
        "調べましたが、資料に答えの根拠が見つかりませんでした。",
        "public_lookup_sources")
    answers["fx"] = ("公開情報を確認できませんでした。",
                     "public_lookup_unavailable")
    record, _, _ = run(fake_app(tmp_path), answers)
    assert record["overall"] == "fail"
    by_id = {c["id"]: c for c in record["checks"]}
    assert by_id["news"]["ok"]
    assert not by_id["weather"]["ok"] and by_id["weather"]["reason"]
    assert not by_id["fx"]["ok"] and by_id["fx"]["reason"]


def test_clarification_and_empty_answers_fail():
    assert not selfcheck.judge(
        "weather", "どこの天気ですか？地域名を教えてください。",
        "public_lookup_clarification")[0]
    assert not selfcheck.judge("weather", "", "no_route")[0]
    # An answer about the wrong thing is not a pass.
    assert not selfcheck.judge(
        "news", "今日の見出しです。", "public_lookup_news_feed")[0]


def test_exception_in_one_check_does_not_stop_the_rest(tmp_path):
    answers = dict(GOOD)

    async def respond(app_, bundle, turn, trace):
        if "天気" in bundle.query:
            raise RuntimeError("jma down")
        for check in selfcheck.CHECKS:
            if bundle.query == check["question"]:
                return answers[check["id"]]

    async def sleep(seconds):
        pass

    record = asyncio.run(selfcheck.run_checks(
        fake_app(tmp_path), respond_fn=respond,
        pacing_seconds=0, sleep=sleep))
    assert record["overall"] == "fail"
    by_id = {c["id"]: c for c in record["checks"]}
    assert len(record["checks"]) == 3
    assert "jma down" in by_id["weather"]["reason"]


def test_disabled_configuration_records_skipped(tmp_path, monkeypatch):
    monkeypatch.delenv("EVA_SELFCHECK", raising=False)
    app = fake_app(tmp_path, web_enabled=False)

    async def sleep(seconds):
        raise AssertionError("skipped check must not wait")

    record = asyncio.run(selfcheck.run_once(app, sleep=sleep))
    assert record["overall"] == "skipped"
    saved = json.loads((tmp_path / "selfcheck.json").read_text("utf-8"))
    assert saved["overall"] == "skipped" and saved["reason"]


def test_partial_success_is_not_a_pass():
    # The reference rate was read and stated, but the current-value
    # page check after it failed.  That is a partial acquisition
    # failure, never a pass: passing here read as "the FX route
    # answers the current value" when nothing had proved it.
    ok, reason = selfcheck.judge(
        "fx",
        f"1ドルは161.76円です（{_DAY.year}年{_DAY.month}月"
        f"{_DAY.day}日公表の基準レート）。"
        "公開ページの現在値も確認に行きましたが、今回は根拠のある値を"
        "取れませんでした。公開情報を確認できませんでした"
        "（検索先へ間隔を空けています）。",
        "public_lookup_fx_rate",
        [{"title": "ドル円相場 161.76", "url": "https://example.invalid/"}])
    assert not ok and "現在値未確認" in reason
    # No rate stated is still a failure, failure phrase or not.
    assert not selfcheck.judge(
        "fx", "ドル円相場のこととして調べました。"
              "公開情報を確認できませんでした。",
        "public_lookup_unavailable")[0]
    # Category headlines need not contain the topic word: 巨人 is
    # baseball whether or not the headline says 野球.
    ok, _reason = selfcheck.judge(
        "news",
        "いまの見出しです。「菅野智之投手が3年ぶりに巨人復帰へ」（NHK）。",
        "public_lookup_news_feed",
        [news_source(
            "菅野智之投手が3年ぶりに巨人復帰へ",
            context_excerpt="プロ野球の巨人は、菅野智之投手が復帰すると発表",
            excerpt="プロ野球の巨人は、菅野智之投手が復帰すると発表")])
    assert ok
    # The same answer without obtained sources proves nothing.
    assert not selfcheck.judge(
        "news", "いまの見出しです。「巨人が勝ちました」。",
        "public_lookup_news_feed")[0]



def test_synthesised_topic_news_answer_passes_without_quotes():
    # Real machine, 2026-12-24: 野球のニュース教えて was answered by
    # synthesis over three obtained baseball headlines, with no
    # quote marks and no word 野球, and judged fail for missing
    # content.  The answer being about its sources is the proof
    # the route worked.
    sources = [
        news_source(
            "巨人・阿部前監督が編成担当として球団復帰へ",
            url="https://example.invalid/1",
            source_name="Yahoo!ニュース", publisher="Yahoo!ニュース",
            verified_quotes=["巨人・阿部前監督が編成担当として球団復帰へ"],
            context_excerpt="プロ野球の巨人で監督を務めた阿部さんが球団に戻る",
            excerpt="プロ野球の巨人で監督を務めた阿部さんが球団に戻る"),
        news_source("阪神が新外国人選手の獲得を発表",
                    url="https://example.invalid/2",
                    verified_quotes=[], context_excerpt="",
                    excerpt=""),
        news_source("大谷翔平が自主トレを公開",
                    url="https://example.invalid/3",
                    verified_quotes=[], context_excerpt="",
                    excerpt=""),
    ]
    detail = {"result_kind": "synthesis",
              "route_kind": "public_lookup_web",
              "synthesis": {"attempted": True, "ok": True,
                            "disposition": "supported", "reason": ""}}
    answer = ("巨人の前監督だった阿部さんが、編成の役職で球団に戻って"
              "くるんだって。")
    def item(v, reason, q, f="body_excerpt"):
        return {"verdict": v, "reason_code": reason,
                "evidence": {"source_id": "S1", "field": f,
                             "quote": q}}
    verdict = {key: item("はい", "supported",
                         "阿部さんが球団に戻る")
               for key in ("answers_question", "on_topic",
                           "claims_supported")}
    # The verified quote is the headline alone; it does not by
    # itself carry the claim, and that is recorded, not hidden.
    verdict["citation_sufficiency"] = item(
        "いいえ", "quote_insufficient", "阿部さんが球団に戻る")
    # A model name/hash as route is normalised to the enum label.
    assessed = selfcheck.assess(
        "news", answer, "some-model-hash", sources, detail,
        model_verdict=verdict)
    assert assessed["ok"] and assessed["route"] == "public_lookup_web"
    assert assessed["model_judge"]["status"] == \
        "passed_citation_insufficient"
    assert assessed["answer_judgement"]["label"] == "回答合格／引用不足"
    # Without the model verdict the same answer is unjudged, not
    # a pass: synthesis needs the veto, headlines do not.
    unjudged = selfcheck.assess(
        "news", answer, "public_lookup_web", sources, detail)
    assert not unjudged["ok"]
    assert unjudged["answer_judgement"]["status"] == "unjudged"
    # Empty, generic, and off-topic answers still fail even with
    # the same sources obtained.
    assert not selfcheck.judge(
        "news", "", "public_lookup_web", sources, detail)[0]
    veto = {key: item("いいえ", "contradicts_source",
                      "阿部さんが球団に戻る")
            for key in verdict}
    assert not selfcheck.judge(
        "news", "今日の見出しです。", "public_lookup_web",
        sources, detail, model_verdict=veto)[0]
    veto = {key: item("いいえ", "off_topic",
                      "阿部さんが球団に戻る")
            for key in verdict}
    assert not selfcheck.judge(
        "news", "明日の天気は晴れで、最高気温は12度です。",
        "public_lookup_web", sources, detail,
        model_verdict=veto)[0]
    # A topical-sounding answer with no obtained source proves
    # nothing about the route.
    assert not selfcheck.judge(
        "news", "野球のニュースです。巨人が勝ちました。",
        "public_lookup_news_feed")[0]


def test_known_region_names_the_weather_question(tmp_path):
    # The settled weather region outlives the twelve-hour
    # conversation window: asked bare the next morning, weather
    # answers with a clarification question and the check fails
    # although the route is healthy.
    app = fake_app(tmp_path)
    app.store.get = lambda section, key, default=None: (
        {"place": "練馬区", "need_place": False,
         "at": "2026-12-20T09:00:00+09:00"}
        if (section, key) == ("operational", "dialogue-weather")
        else {"enabled": True}
        if (section, key) == ("permissions", "web") else default)
    asked = []

    async def respond(app_, bundle, turn, trace):
        asked.append(bundle.query)
        trace.stage("retrieval", "public_lookup_read",
                    provider="test", candidate_failures=[(None, "x")])
        for check in selfcheck.CHECKS:
            if check["id"] in turn:
                stamp_news(bundle)
                return GOOD[check["id"]]
        raise AssertionError(turn)

    async def sleep(seconds):
        pass

    record = asyncio.run(selfcheck.run_checks(
        app, respond_fn=respond, pacing_seconds=0, sleep=sleep))
    assert record["region"] == "練馬区"
    assert "練馬区の明日の天気はどう？" in asked
    assert not any("図書館" in question for question in asked)
    assert record["overall"] == "pass"
    # The retrieval trace and the source name reach the record, so
    # selfcheck.json alone says which provider answered and which
    # candidates failed.
    saved = json.loads((tmp_path / "selfcheck.json").read_text("utf-8"))
    assert saved["checks"][0]["trace"][0]["provider"] == "test"
    assert "candidate_failures" in saved["checks"][0]["trace"][0]
    assert saved["checks"][0]["sources"][0]["source_name"] == "NHK"


def test_region_from_recent_turn_when_weather_never_asked(tmp_path):
    app = fake_app(tmp_path)
    app.store.rows = lambda *args, **kwargs: [
        ("t1", {"text": "杉並区の図書館の開館時間を教えて"})]
    assert selfcheck._known_region(app) == "杉並区"
    # A turn naming two regions settles nothing.
    app.store.rows = lambda *args, **kwargs: [
        ("t1", {"text": "練馬区と杉並区の図書館を比べたい"})]
    assert selfcheck._known_region(app) == ""


def test_start_eva_updates_itself_safely():
    script = (ROOT / "Start-EVA.ps1").read_text(encoding="utf-8")
    # Fast-forward only, never a merge that can conflict or destroy,
    # and to what the fetch actually brought in (no second fetch).
    assert "merge --ff-only" in script and "FETCH_HEAD" in script
    assert "merge-base --is-ancestor" in script
    # Tracked local changes and a non-main branch are left untouched;
    # untracked files alone do not disable self-update forever.
    assert "status --porcelain --untracked-files=no" in script
    # The fetch can never hang the launch on a credential prompt.
    assert "GIT_TERMINAL_PROMPT" in script
    assert '$branch -ne "main"' in script
    # Opt-out and the restart-once guard exist, and the outcome is
    # recorded where it can be read afterwards.
    assert "-NoUpdate" in script and "EVA_NO_UPDATE" in script
    assert "EVA_SELF_UPDATED" in script
    assert "startup-update.json" in script
    # ASCII only (Windows PowerShell 5.1 mojibake rule, PR #66).
    script.encode("ascii")


def test_eva_selfcheck_zero_records_skipped_without_asking(tmp_path,
                                                           monkeypatch):
    monkeypatch.setenv("EVA_SELFCHECK", "0")
    app = fake_app(tmp_path)  # otherwise fully enabled

    async def sleep(seconds):
        raise AssertionError("EVA_SELFCHECK=0 must not wait or ask")

    record = asyncio.run(selfcheck.run_once(app, sleep=sleep))
    assert record["overall"] == "skipped"
    assert app.daily.selfcheck_state["overall"] == "skipped"


def test_record_write_failure_does_not_abort_checks(tmp_path):
    app = fake_app(tmp_path)

    async def respond(app_, bundle, turn, trace):
        for check in selfcheck.CHECKS:
            if bundle.query == check["question"]:
                stamp_news(bundle)
                return GOOD[check["id"]]
        raise AssertionError(bundle.query)

    async def sleep(seconds):
        pass

    def broken_publish(record):
        raise OSError("read-only profile")

    record = asyncio.run(selfcheck.run_checks(
        app, respond_fn=respond, pacing_seconds=0, sleep=sleep,
        publish_fn=broken_publish))
    assert record["overall"] == "pass"
    assert len(record["checks"]) == 3
    assert "read-only profile" in record["record_error"]
    assert app.daily.selfcheck_state["overall"] == "pass"


def test_hanging_check_times_out_and_rest_still_run(tmp_path):
    app = fake_app(tmp_path)

    async def respond(app_, bundle, turn, trace):
        if "天気" in bundle.query:
            await asyncio.sleep(30)
        for check in selfcheck.CHECKS:
            if bundle.query == check["question"]:
                stamp_news(bundle)
                return GOOD[check["id"]]
        raise AssertionError(bundle.query)

    async def sleep(seconds):
        pass

    record = asyncio.run(selfcheck.run_checks(
        app, respond_fn=respond, pacing_seconds=0, sleep=sleep,
        check_timeout_seconds=0.05))
    assert record["overall"] == "fail"
    assert len(record["checks"]) == 3
    by_id = {c["id"]: c for c in record["checks"]}
    assert not by_id["weather"]["ok"]
    assert "時間切れ" in by_id["weather"]["reason"]
    assert by_id["news"]["ok"]


def test_selfcheck_turns_do_not_write_weather_conversation_state():
    # The self-check travels the real lookup route, but the owner
    # never asked its questions: it must not leave a pending
    # "which region?" behind, nor clear a real one.
    from datetime import datetime, timedelta, timezone
    from eva.cognition import dialogue_web

    instant = datetime(2026, 12, 24, 18, 0,
                       tzinfo=timezone(timedelta(hours=9)))
    trace = SimpleNamespace(stage=lambda *a, **k: None)

    def weather_app(state):
        puts = []
        store = SimpleNamespace(
            get=lambda section, key, default=None:
                state if (section, key) == ("operational", "dialogue-weather")
                else default,
            rows=lambda *a, **k: [],
            put=lambda section, key, value: puts.append((section, key, value)))
        return SimpleNamespace(store=store, daily=SimpleNamespace()), puts

    # No region known: a real turn records the pending question,
    # a self-check turn must not.
    app, puts = weather_app({})
    found = asyncio.run(dialogue_web._weather(
        app, "明日の天気はどう？", "selfcheck:weather", trace,
        lambda: True, {}, instant))
    assert found[1] == "public_lookup_clarification"
    assert puts == []

    app, puts = weather_app({})
    asyncio.run(dialogue_web._weather(
        app, "明日の天気はどう？", "turn-1", trace,
        lambda: True, {}, instant))
    assert len(puts) == 1 and puts[0][2]["need_place"] is True

    # A real pending region question survives the self-check's
    # non-weather questions; a real topic change still clears it.
    pending = {"day": "2026-12-25", "place": "", "need_place": True,
               "at": instant.isoformat(), "prefecture": "",
               "forecast": None}
    app, puts = weather_app(dict(pending))
    found = asyncio.run(dialogue_web._weather(
        app, "現時点のドル円相場を調べて教えて", "selfcheck:fx", trace,
        lambda: True, {}, instant))
    assert found is None
    assert puts == []

    app, puts = weather_app(dict(pending))
    asyncio.run(dialogue_web._weather(
        app, "現時点のドル円相場を調べて教えて", "turn-2", trace,
        lambda: True, {}, instant))
    assert len(puts) == 1 and puts[0][2]["need_place"] is False
