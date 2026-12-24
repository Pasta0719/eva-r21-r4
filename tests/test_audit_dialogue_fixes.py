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
import eva.perception as perception
from eva.perception import aivis, live_audio
from eva.research import browser_web as web, public_lane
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


def test_support_salvages_bad_items_but_never_pads_evidence():
    draft = {"answer": "地球の音と画像です。",
             "evidence": [{"source": 1, "quote": "存在しない引用文ですこれは"},
                          {"source": 2, "quote": "Golden Record"}]}
    answer, sources, disposition = lookup._support(draft, PAGE, "中身は？")
    assert answer and disposition == "supported"
    assert sources[0]["url"] == "https://example.jp/"  # re-bound to its page
    # The excerpt is exactly the cited quote, never extended with
    # page text the model did not cite.
    assert sources[0]["excerpt"] == "Golden Record"
    # A quote under 12 chars fails instead of being padded to 12.
    answer, _, disposition = lookup._support(
        {"answer": "地球の音です。",
         "evidence": [{"source": 1, "quote": "Golden"}]},
        PAGE, "中身は？")
    assert not answer and disposition == "quote_too_short"
    # Numbers must be inside the cited quote, not merely nearby.
    answer, _, disposition = lookup._support(
        {"answer": "1977年に打ち上げられました。",
         "evidence": [{"source": 1,
                       "quote": "The Golden Record includes sounds"}]},
        PAGE, "いつ？")
    assert not answer and disposition == "unsupported_number"
    # An over-long answer fails for rephrasing; it is not cut at a
    # sentence boundary where a later caveat could be dropped.
    long_answer = "地球の音と画像が収められています。" * 20
    answer, _, disposition = lookup._support(
        {"answer": long_answer,
         "evidence": [{"source": 1, "quote": "The Golden Record includes sounds"}]},
        PAGE, "中身は？")
    assert not answer and disposition == "answer_too_long"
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
    assert sum(len(row["text"]) for row in out) <= dialogue_recall.MAX_HISTORY_CHARS
    assert "中略" in out[0]["text"] or len(out[0]["text"]) <= 800
    # The cap also covers an older exchange prepended to the window,
    # and a single oversized exchange is clipped, not passed through.
    older = [{"role": "user", "text": "古い質問" + "あ" * 2000},
             {"role": "assistant", "text": "古い回答" + "い" * 2000}]
    combined = dialogue_recall._bound_history(older + out, keep_first=True)
    assert sum(len(row["text"]) for row in combined) \
        <= dialogue_recall.MAX_HISTORY_CHARS
    assert combined[0]["text"].startswith("古い質問")
    single = dialogue_recall._bound_history(older)
    assert sum(len(row["text"]) for row in single) \
        <= dialogue_recall.MAX_HISTORY_CHARS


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
    # An empty lookup still says why; never the bare sentence.
    assert lookup._fetch_failure_message([]) != lookup.FAIL
    assert "見つかりませんでした" in lookup._fetch_failure_message([])
    assert "取得できませんでした" in lookup._fetch_failure_message(
        [("x.example.jp", "some_unknown_code")])


def test_final_apology_carries_reason_even_for_unknown_codes():
    assert "考え方のメモ" in failure_message("draft_meta")
    assert "検証を通りませんでした" in failure_message("totally_unknown")
    assert _rejection_reason("totally_unknown") == "回答の検証を通りませんでした"
    assert _rejection_reason("") == ""


# --- degradation fixes: dates / place / relations ---------------------------

def test_weather_weekend_weekday_and_next_period_dates():
    sunday = date(2026, 12, 27)
    assert sunday.weekday() == 6
    assert lookup._when("今週末の天気", sunday) == sunday
    assert lookup._when("週末の天気", sunday) == sunday
    assert lookup._when("日曜日の天気", sunday) == sunday
    assert lookup._when("来週末の天気", sunday) == date(2027, 1, 2)
    assert lookup._when("来週の天気", sunday) == date(2026, 12, 28)
    saturday = date(2026, 12, 26)
    assert lookup._when("今週末の天気", saturday) == saturday
    assert lookup._when("土曜日の天気", saturday) == saturday
    assert lookup._when("来月の天気", date(2026, 12, 30)) == date(2027, 1, 1)
    assert lookup._when("来月の天気", date(2026, 12, 24)) == date(2027, 1, 1)


def test_greeting_or_thanks_keeps_pending_place_question():
    state = {"need_place": True, "day": "2026-12-25",
             "at": "2026-12-24T09:00:00+09:00"}
    puts = []

    class Store(FakeStore):
        def put(self, _kind, _key, value):
            puts.append(value)

    app = SimpleNamespace(store=Store(state))
    instant = datetime(2026, 12, 24, 9, 5, tzinfo=JST)

    async def run():
        for text in ("こんにちは", "ありがとうございます",
                     "こんにちは、ありがとう"):
            assert await lookup._weather(
                app, text, "t", SimpleNamespace(stage=lambda *a, **k: None),
                lambda: True, {}, instant) is None
    asyncio.run(run())
    assert puts == []  # need_place was not cleared
    # A real topic change still ends it.
    async def change():
        assert await lookup._weather(
            app, "おすすめの映画を教えてください", "t",
            SimpleNamespace(stage=lambda *a, **k: None),
            lambda: True, {}, instant) is None
    asyncio.run(change())
    assert puts and puts[-1]["need_place"] is False


def test_long_place_reply_with_region_name_is_accepted():
    state = {"need_place": True, "day": "2026-12-25",
             "at": "2026-12-24T09:00:00+09:00"}
    app = _weather_app(state)
    instant = datetime(2026, 12, 24, 9, 5, tzinfo=JST)
    text = "すみません、聞き取りが悪かったみたいで、私は東京都練馬区に住んでいます"
    assert len(text) > 24
    request = lookup.weather_request(app, text, "t", date(2026, 12, 24), instant)
    assert request is not None
    assert any("練馬区" in name for name in request[0])


def test_search_terms_drop_relationship_words_and_named_clauses():
    # Bare public name stays searchable.
    assert "田中" in lookup.search_terms("田中さんの最新ニュースを調べて")
    # Name + relationship in one clause: the clause is dropped.
    assert lookup.search_terms("私の友達の田中さんの最新ニュースを調べて") is None
    assert lookup.search_terms("同僚の佐藤さんの最新ニュースを調べて") is None
    terms = lookup.search_terms(
        "友達の田中さんの最新ニュースを調べて。Pythonの最新バージョンを調べて")
    assert terms and "Python" in terms and "田中" not in terms
    # Relationship words themselves never reach the terms.
    for text in ("家族で旅行する京都の営業時間を調べて",
                 "家族と登る富士山の高さは？",
                 "同僚と行く東京駅の時刻表を調べて"):
        terms = lookup.search_terms(text)
        assert terms, text
        for word in ("私", "家族", "同僚", "友達"):
            assert word not in terms, (text, terms)


# --- degradation fixes: voice events ----------------------------------------

class _VoiceStore:
    def __init__(self):
        self.values = {}
        self.path = SimpleNamespace(parent=None)

    def get(self, _kind, key, default=None):
        return self.values.get(key, {} if default is None else default)

    def put(self, _kind, key, value):
        self.values[key] = value

    def rows(self, *_args, **_kwargs):
        return []


def _voice_perception(monkeypatch, captured, events=()):
    store = _VoiceStore()
    resources = SimpleNamespace(storage_available=lambda: True)
    tool = perception.Perception(store, None, None, resources)
    monkeypatch.setattr(tool, "_local_voice_model",
                        lambda config: SimpleNamespace(name="model"))

    def utterance(device, stop, on_event=None):
        for event in events:
            on_event(event)
        return captured
    monkeypatch.setattr(tool, "_microphone_utterance", utterance)

    async def transcribe(audio, **_kwargs):
        return "[0.0-1.0 秒] 明日の天気を教えて"
    monkeypatch.setattr(tool, "transcribe", transcribe)
    return tool, store


def test_voice_input_wires_events_and_resets_them(monkeypatch):
    clip = live_audio.Utterance(
        np.zeros(16000, dtype=np.float32), 0, 8000, truncated="too_long")
    tool, store = _voice_perception(
        monkeypatch, clip, events=("device_fallback", "too_long"))
    tool.last_voice_event = "stale_event"
    text = asyncio.run(tool.voice_input(conversation=True))
    assert text == "明日の天気を教えて"
    heard = store.values["voice-last"]
    assert heard["event"] == "too_long"
    assert heard["events"] == ["device_fallback", "too_long"]
    assert heard["truncated"] == "too_long"
    assert "既定のマイクに切り替え" in heard["message"]
    assert "20秒で録音を切った" in heard["message"]
    # The next, clean recording does not inherit the old events.
    clean = live_audio.Utterance(np.zeros(16000, dtype=np.float32), 0, 8000)
    tool2_events = []

    def utterance(device, stop, on_event=None):
        tool2_events.append(tool.last_voice_event)
        return clean
    monkeypatch.setattr(tool, "_microphone_utterance", utterance)
    asyncio.run(tool.voice_input(conversation=True))
    assert tool2_events == [""]
    assert store.values["voice-last"]["message"] == ""
    assert store.values["voice-last"]["truncated"] == ""


def test_aivis_partial_failure_reads_only_the_remainder(monkeypatch, tmp_path):
    monkeypatch.setenv("EVA_DESKTOP_SPEECH", "aivis")
    monkeypatch.setattr(perception.Path, "home", lambda: tmp_path)
    played = []

    def handle(req):
        if req.url.path == "/engine_manifest":
            return httpx.Response(200, json={"name": "AivisSpeech Engine"})
        if req.url.path == "/speakers":
            return httpx.Response(200, json=[{"styles": [{"id": 1}]}])
        if req.url.path == "/audio_query":
            return httpx.Response(200, json={})
        if len(played) >= 1:
            raise httpx.ReadTimeout("boom", request=req)
        return httpx.Response(200, content=b"wav")
    voice = aivis.Voice(httpx.MockTransport(handle))
    monkeypatch.setattr(aivis, "VOICE", voice)
    monkeypatch.setattr(perception, "_play_wave",
                        lambda path, stop, on_play: played.append(path))
    spoken = []
    monkeypatch.setattr(perception, "_sapi",
                        lambda text, stop, on_play: spoken.append(text))
    first = "今日は晴れです。" * 30
    second = "明日は雨です。" * 30
    text = first + "\n\n" + second
    chunks = aivis.split_speech_text(text)
    assert len(chunks) > 1 and "\n\n" in "".join(chunks)
    tool = perception.Perception(None, None, None, None)
    asyncio.run(tool.say(text))
    assert len(played) == 1
    assert spoken and first.strip() not in spoken[0]
    assert "明日は雨です" in spoken[0]


def test_aivis_split_keeps_paragraph_breaks():
    text = "一段落目です。\n\n二段落目です。\n三行目です。"
    chunks = aivis.split_speech_text(text)
    assert "".join(chunks) == text
    assert aivis.split_speech_text("\n\n") == []


# --- degradation fixes: web fetch / public lane ------------------------------

def test_redirect_body_is_not_read(monkeypatch):
    read = []

    class TrackingStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            read.append(True)
            yield b"x" * 100000

        async def aclose(self):
            pass

    async def run():
        loop = asyncio.get_running_loop()

        async def resolve(host, *_args, **_kwargs):
            return [(2, 1, 6, "", ("93.184.216.34", 443))]
        monkeypatch.setattr(loop, "getaddrinfo", resolve)

        def transport(request):
            if request.url.path == "/old":
                return httpx.Response(
                    302, headers={"Location": "/new"},
                    stream=TrackingStream())
            return httpx.Response(200, stream=httpx.ByteStream(b"ok"),
                                  headers={"content-type": "text/html"})
        reader = web.Reader(lambda: True)
        await reader.http.aclose()
        reader.http = httpx.AsyncClient(
            transport=httpx.MockTransport(transport))
        async with reader.http:
            assert await reader.get("https://www.iana.org/old",
                                    {"text/html"}) == "ok"
    asyncio.run(run())
    assert read == []


def test_public_lane_waiting_step_writes_only_on_change(tmp_path, monkeypatch):
    root = tmp_path / "public"
    root.mkdir()
    public_lane.publish(root / "permission.json",
                        {"epoch": "e1", "providers": ["Crossref"]})
    now = 1_000_000.0
    state = {"epoch": "e1", "batches": [], "next": now + 999999,
             "retry_after_until": now + 999999, "parked_until": 0}
    public_lane.publish(root / "state.json", state)
    writes = []
    monkeypatch.setattr(public_lane, "publish",
                        lambda path, value: writes.append(value))
    for _ in range(3):
        asyncio.run(public_lane.step(
            root, None, "e1", clock=lambda: now))
    # The provider's long Retry-After is neither shortened nor
    # rewritten every step.
    assert writes == []
    # A state that needs carrying/pruning is written once, then quiet.
    monkeypatch.undo()
    public_lane.publish(root / "state.json",
                        {**state, "batches": [{"bogus": True}]})
    writes = []
    real_publish = public_lane.publish
    monkeypatch.setattr(
        public_lane, "publish",
        lambda path, value: (writes.append(value), real_publish(path, value)))
    for _ in range(3):
        asyncio.run(public_lane.step(
            root, None, "e1", clock=lambda: now))
    assert len(writes) == 1
    saved = public_lane.read(root / "state.json")
    assert saved["next"] == now + 999999
    assert saved["batches"] == []
