"""Startup self-check asks FX, weather, and news only.

Facility opening hours (the library check) were removed from the
startup check by the owner's decision: a real conversation answers
them through the visible browser, and re-checking one at every
startup only recorded search-engine pacing as a route failure.
"""
import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from eva import selfcheck


def test_checks_are_fx_weather_news_only():
    assert [check["id"] for check in selfcheck.CHECKS] == [
        "fx", "weather", "news"]
    assert not any("図書館" in check["question"]
                   or "開館" in check["question"]
                   for check in selfcheck.CHECKS)


def test_run_checks_never_asks_about_a_library(tmp_path):
    daily = SimpleNamespace(
        directory=tmp_path, instance="test-instance",
        web_frontend="https://example.invalid",
        protected_training=None, selfcheck_state=None)
    store = SimpleNamespace(
        get=lambda section, key, default=None:
            {"place": "練馬区"}
            if (section, key) == ("operational", "dialogue-weather")
            else {"enabled": True}
            if (section, key) == ("permissions", "web") else default)
    app = SimpleNamespace(
        daily=daily, store=store, closed=False, chat_pending=set(),
        settings={"background_enabled": True})
    asked = []
    day = datetime.now(timezone(timedelta(hours=9))).date()
    answers = {
        "fx": (f"1ドルは161.76円です（{day.year}年{day.month}月"
               f"{day.day}日公表の基準レート）。"
               "公開ページでも現在値を確認しました。"
               f"{day.month}月{day.day}日0時0分時点で161.90円です。",
               "public_lookup_fx_rate"),
        "weather": ("明日の練馬区は晴れです。", "public_lookup_jma"),
        "news": ("野球の見出しです。「巨人が勝ちました」（NHK）",
                 "public_lookup_news_feed"),
    }

    async def respond(app_, bundle, turn, trace):
        asked.append(bundle.query)
        published = datetime.now(timezone(timedelta(hours=9))) \
            - timedelta(hours=1)
        bundle.provenance["dialogue_web_sources"] = [{
            "title": "巨人が勝ちました",
            "url": "https://example.invalid/x",
            "kind": "headline_feed", "publisher": "NHK",
            "source_name": "NHK",
            "published_at": published.isoformat(),
            "retrieved_at": published.isoformat(),
            "verified_quotes": ["巨人が勝ちました"],
            "context_excerpt": "プロ野球の巨人が勝ちました",
            "excerpt": "プロ野球の巨人が勝ちました"},
            {"title": "ドル円 現在値",
             "url": "https://example.invalid/fx",
             "kind": "web_page", "publisher": "example.invalid",
             "source_name": "example.invalid",
             "published_at": published.isoformat(),
             "retrieved_at": published.isoformat(),
             "verified_quotes": ["161.90円"],
             "context_excerpt": "161.90円", "excerpt": "161.90円"}]
        bundle.provenance["dialogue_web_result"] = {
            "result_kind": "headline",
            "route_kind": "public_lookup_news_feed",
            "synthesis": {"attempted": False, "ok": None,
                          "disposition": "not_attempted",
                          "reason": ""}}
        return answers[turn.split(":", 1)[1]]

    async def sleep(seconds):
        pass

    record = asyncio.run(selfcheck.run_checks(
        app, respond_fn=respond, pacing_seconds=0, sleep=sleep))
    assert record["overall"] == "pass"
    assert [c["id"] for c in record["checks"]] == [
        "fx", "weather", "news"]
    assert not any("図書館" in question or "開館" in question
                   for question in asked)
