"""Audit fixes: dialogue / web lookup / weather / voice mechanisms."""
import asyncio
from datetime import date, datetime, timedelta
import threading
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from eva.cognition import dialogue_recall, dialogue_web as lookup
from eva.cognition.respond import _rejection_reason
from eva.cognition.spoken_final import (
    failure_message, final_text, final_text_reason, salvage_sentences)
from eva.perception import aivis, live_audio
from eva.research import browser_web as web
from eva.research.jma_dialogue import JST, Place, forecast_on


# --- search terms: no all-or-nothing vetoes -------------------------------

def test_search_terms_keep_public_part_and_drop_private_clause():
    assert lookup.search_terms("あのラーメン屋の営業時間を調べて")
    assert "ラーメン屋" in lookup.search_terms("あのラーメン屋の営業時間を調べて")
    assert lookup.search_terms("田中さんの最新ニュースを調べて")
    assert lookup.search_terms("先生の研究の最新ニュースは？")
    assert "時刻表" in lookup.search_terms("どうすればいい？東京駅の時刻表を調べて")
    assert lookup.search_terms("2026年のオリンピック開催地はどこ？").startswith("2026年")
    long_turn = "あ" * 200 + "Pythonの最新バージョンを調べて"
    assert "Python" in lookup.search_terms(long_turn)
    # Private material still never becomes search terms.
    assert lookup.search_terms("秘密の認証情報を調べて") is None
    assert lookup.search_terms("NASAのニュースは？ 私の電話番号は123456789") is None
    terms = lookup.search_terms("私の住所は東京都です。Pythonの最新バージョンを調べて")
    assert terms and "住所" not in terms and "東京都です" not in terms


# --- web synthesis salvage -------------------------------------------------

PAGE = {1: {"url": "https://example.jp/", "title": "例",
            "text": "The Golden Record includes sounds and images from Earth. "
                    "It was launched in 1977."},
        2: {"url": "https://example.org/", "title": "他",
            "text": "Another page with entirely different content here."}}


def test_support_salvages_bad_items_short_quotes_and_long_answers():
    draft = {"answer": "地球の音と画像です。",
             "evidence": [{"source": 1, "quote": "存在しない引用文ですこれは"},
                          {"source": 2, "quote": "Golden Record"}]}
    answer, sources, disposition = lookup._support(draft, PAGE, "中身は？")
    assert answer and disposition == "supported"
    assert sources[0]["url"] == "https://example.jp/"  # re-bound to its page
    assert len(sources[0]["excerpt"]) >= 12  # extended from the page itself
    long_answer = "地球の音と画像が収められています。" * 20
    answer, _, disposition = lookup._support(
        {"answer": long_answer,
         "evidence": [{"source": 1, "quote": "The Golden Record includes sounds"}]},
        PAGE, "中身は？")
    assert answer and len(answer) <= 260 and disposition == "supported"
    # Validation itself is not relaxed: fabricated quotes still fail.
    answer, _, disposition = lookup._support(
        {"answer": "何かです。",
         "evidence": [{"source": 1, "quote": "fabricated quote not present"}]},
        PAGE, "中身は？")
    assert not answer and disposition == "quote_not_in_page"


def test_affirmation_is_compositional_and_source_titles_are_cleaned(monkeypatch):
    for text in ("うん", "うん、お願いします", "そうです、その意味で", "合ってる"):
        assert lookup._AFFIRMATION.fullmatch(text), text
    history = [
        {"role": "source", "text": "取得済み情報（【速報】「富士山」| 公式）: 標高3776メートル"},
        {"role": "source", "text": "取得済み情報（気象庁 東京地方の予報）: 晴れ"},
    ]
    monkeypatch.setattr(dialogue_recall, "recent", lambda store, turn: history)
    app = SimpleNamespace(store=None)
    terms = lookup._source_followup_terms(app, "t", "それはいつ登れる？")
    assert terms and "富士山" in terms and "【" not in terms and "「" not in terms


# --- weather dates / intent ------------------------------------------------

class FakeStore:
    def __init__(self, state=None):
        self.state = state or {}

    def get(self, _kind, _key, default=None):
        return self.state

    def rows(self, *_args, **_kwargs):
        return []


def _weather_app(state=None):
    return SimpleNamespace(store=FakeStore(state))


def test_weather_dates_resolve_instead_of_clarification_loop():
    today = date(2026, 12, 24)  # Thursday
    assert lookup._when("週末の天気", today) == date(2026, 12, 26)
    assert lookup._when("土曜日の天気", today) == date(2026, 12, 26)
    assert lookup._when("3日後の天気", today) == date(2026, 12, 27)
    assert lookup._when("三日後の天気", today) == date(2026, 12, 27)
    assert lookup._when("昨日の天気", today) == date(2026, 12, 23)
    assert lookup._when("12月20日の天気", today) == date(2026, 12, 20)
    app = _weather_app({"place": "東京", "day": "2026-12-24",
                        "at": "2026-12-24T09:00:00+09:00"})
    for text in ("東京の天気を知りたい", "明日の東京の天気を見せて",
                 "週末の東京の天気は？", "3日後の東京の天気は？"):
        request = lookup.weather_request(app, text, "t", today)
        assert request is not None and request[1] is not None, text


def test_pending_place_does_not_swallow_topic_change():
    state = {"need_place": True, "day": "2026-12-25",
             "at": "2026-12-24T09:00:00+09:00"}
    app = _weather_app(state)
    instant = datetime(2026, 12, 24, 9, 5, tzinfo=JST)
    assert lookup.weather_request(
        app, "おすすめの映画を教えてください", "t", date(2026, 12, 24),
        instant) is None
    request = lookup.weather_request(
        app, "練馬区", "t", date(2026, 12, 24), instant)
    assert request is not None and request[0] == ("練馬区",)


def test_forecast_carries_temperatures_and_drops_past_pops():
    instant = datetime(2026, 12, 24, 13, 0, tzinfo=JST)
    records = [{"reportDatetime": "2026-12-24T11:00:00+09:00", "timeSeries": [
        {"timeDefines": ["2026-12-24T00:00:00+09:00"],
         "areas": [{"area": {"code": "130010", "name": "東京地方"},
                    "weathers": ["晴れ"], "winds": ["北の風"]}]},
        {"timeDefines": ["2026-12-24T00:00:00+09:00",
                         "2026-12-24T06:00:00+09:00",
                         "2026-12-24T12:00:00+09:00",
                         "2026-12-24T18:00:00+09:00"],
         "areas": [{"area": {"code": "130010", "name": "東京地方"},
                    "pops": ["10", "20", "30", "40"]}]},
        {"timeDefines": ["2026-12-24T09:00:00+09:00"],
         "areas": [{"area": {"code": "44132", "name": "東京"},
                    "temps": ["8"]}]},
        {"timeDefines": ["2026-12-24T00:00:00+09:00"],
         "areas": [{"area": {"code": "44132", "name": "東京"},
                    "tempsMin": ["3"], "tempsMax": ["11"]}]},
    ]}]
    place = Place("東京", "130000", "130010")
    forecast = forecast_on(records, place, date(2026, 12, 24), instant)
    assert forecast["weather"] == "晴れ"
    assert [row["value"] for row in forecast["pops"]] == ["30", "40"]
    assert {row["value"] for row in forecast["temps"]} >= {"8", "3", "11"}
    answer = lookup._weather_fallback(
        "気温は何度ですか", "東京地方", date(2026, 12, 24),
        date(2026, 12, 24), forecast)
    assert "気温" in answer and "度" in answer


# --- spoken publication salvage -------------------------------------------

def test_spoken_final_reason_salvage_and_introduced_terms():
    assert final_text_reason("そちらはどうですか。rather、続きからでも。")
    assert final_text("serendipityという言葉は、偶然の幸運という意味です。")
    salvaged = salvage_sentences(
        "今日は穏やかな一日でした。rather、続きです。明日も晴れるといいですね。")
    assert salvaged and "rather" not in salvaged and "穏やか" in salvaged
    assert salvage_sentences("<think>考え中</think>こんにちは。元気です。") is None
    assert _rejection_reason("unknown_citation,language")


# --- recall rendering ------------------------------------------------------

def test_recall_render_drops_whole_exchanges_and_clips_head_tail():
    chosen = [(f"k{i}", {"text": f"質問{i}" + "あ" * 900}) for i in range(6)]
    replies = {f"k{i}": [(f"a{i}", {"text": f"回答{i}" + "い" * 900,
                                    "provenance": {}})] for i in range(6)}
    out = dialogue_recall._render(chosen, replies)
    assert out[0]["role"] == "user"
    assert sum(len(row["text"]) for row in out) <= dialogue_recall.MAX_HISTORY_CHARS + 1600
    assert "中略" in out[0]["text"] or len(out[0]["text"]) <= 800


# --- browser discovery -----------------------------------------------------

def test_discover_continues_past_failed_hosts():
    class FakeBrowser:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

        async def read(self, markup, *, searching):
            if searching:
                return [f"https://host{i}.example.jp/page" for i in range(6)]
            return ["題名", markup]

    class FakeReader:
        def __init__(self, permitted):
            self.permitted = permitted
            self.http = self

        async def aclose(self):
            pass

        async def document(self, url):
            if "host0" in url or "host1" in url:
                raise ValueError("web_robots_disallowed")
            return "本文です。" * 30

    async def run():
        return await web.discover(
            "https://search.example.jp/search", "query", lambda: True,
            reader_factory=FakeReader, browser_factory=FakeBrowser)

    results = asyncio.run(run())
    assert len(results) == 4
    assert all("host0" not in url and "host1" not in url
               for url, _title, _body in results)


def test_same_host_redirect_is_followed_and_revalidated(monkeypatch):
    async def run():
        loop = asyncio.get_running_loop()

        async def resolve(host, *_args, **_kwargs):
            return [(2, 1, 6, "", ("93.184.216.34", 443))]

        monkeypatch.setattr(loop, "getaddrinfo", resolve)
        seen = []

        def transport(request):
            seen.append(request.url.path)
            if request.url.path == "/old":
                return httpx.Response(302, headers={"Location": "/new"})
            return httpx.Response(200, stream=httpx.ByteStream(b"ok"),
                                  headers={"content-type": "text/html"})

        reader = web.Reader(lambda: True)
        await reader.http.aclose()
        reader.http = httpx.AsyncClient(transport=httpx.MockTransport(transport))
        async with reader.http:
            assert await reader.get("https://www.iana.org/old",
                                    {"text/html"}) == "ok"
        assert seen == ["/old", "/new"]

    asyncio.run(run())


# --- voice -----------------------------------------------------------------

class FakeStream:
    def __init__(self, frames):
        self.frames = iter(frames)

    def read(self, size):
        return next(self.frames)


def test_capture_keeps_long_and_overflowed_utterances():
    frame = (np.full((live_audio.FRAME, 1), 0.05, dtype=np.float32), False)
    stream = FakeStream([frame] * (live_audio.TURN_LIMIT + 30))
    events = []
    clip = live_audio.capture(stream, threading.Event(), lambda audio: True,
                              on_event=events.append)
    assert clip is not None and clip.truncated == "too_long"
    assert "too_long" in events

    overflow = (np.zeros((live_audio.FRAME, 1), dtype=np.float32), True)
    stream = FakeStream([frame] * 4 + [overflow])
    clip = live_audio.capture(stream, threading.Event(), lambda audio: True)
    assert clip is not None and clip.truncated == "overflow"


def test_aivis_text_is_chunked_not_cut():
    text = "今日は晴れです。" * 200
    chunks = aivis.split_speech_text(text)
    assert len(chunks) > 1
    assert "".join(chunks) == text
    assert all(len(chunk) <= 180 for chunk in chunks)


# --- remaining fixes: failure reasons are recorded, not discarded ----------

def test_discover_reports_excluded_host_reasons():
    class FakeBrowser:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

        async def read(self, markup, *, searching):
            if searching:
                return [f"https://host{i}.example.jp/page" for i in range(6)]
            return ["題名", markup]

    class FakeReader:
        def __init__(self, permitted):
            self.permitted = permitted
            self.http = self

        async def aclose(self):
            pass

        async def document(self, url):
            if "host0" in url:
                raise web.WebStopped("web_robots_pacing_over_budget")
            if "host1" in url:
                raise ValueError("web_redirect_not_followed")
            return "本文です。" * 30

    failures = []

    async def run():
        return await web.discover(
            "https://search.example.jp/search", "query", lambda: True,
            reader_factory=FakeReader, browser_factory=FakeBrowser,
            on_failure=lambda host, code: failures.append((host, code)))

    results = asyncio.run(run())
    assert len(results) == 4
    assert ("host0.example.jp", "web_robots_pacing_over_budget") in failures
    assert ("host1.example.jp", "web_redirect_not_followed") in failures
    message = lookup._fetch_failure_message(failures)
    assert "待ち時間が長すぎて" in message
    assert "別のサイトへ転送" in message
    assert lookup._fetch_failure_message([]) == lookup.FAIL
    assert "取得できませんでした" in lookup._fetch_failure_message(
        [("x.example.jp", "some_unknown_code")])


def test_final_apology_carries_reason_even_for_unknown_codes():
    assert "考え方のメモ" in failure_message("draft_meta")
    assert "検証を通りませんでした" in failure_message("totally_unknown")
    assert _rejection_reason("totally_unknown") == "回答の検証を通りませんでした"
    assert _rejection_reason("") == ""
