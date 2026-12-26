"""Startup self-check asks FX, weather, and news only.

Facility opening hours (the library check) were removed from the
startup check by the owner's decision: a real conversation answers
them through the visible browser, and re-checking one at every
startup only recorded search-engine pacing as a route failure.
"""
import asyncio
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
    answers = {
        "fx": ("1ドルは161.76円です。", "public_lookup_fx_rate"),
        "weather": ("明日の練馬区は晴れです。", "public_lookup_jma"),
        "news": ("野球の見出しです。「巨人が勝ちました」（NHK）",
                 "public_lookup_news_feed"),
    }

    async def respond(app_, bundle, turn, trace):
        asked.append(bundle.query)
        bundle.provenance["dialogue_web_sources"] = [
            {"title": "巨人が勝ちました", "url": "https://example.invalid/x",
                     "excerpt": "プロ野球の巨人が勝ちました"}]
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
