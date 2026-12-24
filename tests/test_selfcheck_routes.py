"""The four self-check questions through the real lookup route.

test_selfcheck.py covers the record and the judging with a fake
respondent; this file runs ``selfcheck.run_checks`` against the
real ``dialogue_web.respond`` with only the network and the model
replaced, using the live data shapes measured on 2026-12-24
(NHK/Yahoo! category feeds, Frankfurter, ExchangeRate-API, the JMA
Tokyo forecast, the official library page).  Routing, search-term
generation, candidate reading, relevance, sources, failure reasons
and the self-check record are all the production code.

The settled region is deliberately stale (days old): at startup
after a quiet night the conversation context has expired, and the
check must still reach the forecast and the library instead of
recording two clarification questions as route failures.
"""
import asyncio
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from types import SimpleNamespace

from eva import selfcheck
from eva.research import browser_web, jma_dialogue

JST = timezone(timedelta(hours=9))
NOW = datetime.now(JST)
TODAY, TOMORROW = NOW.date(), NOW.date() + timedelta(days=1)


def _rss(items):
    body = "".join(
        f"<item><title>{title}</title><link>{link}</link>{description}"
        f"<pubDate>{format_datetime(datetime.now(timezone.utc) - timedelta(minutes=age))}</pubDate>"
        f'<guid isPermaLink="false">{guid}</guid></item>'
        for title, link, description, age, guid in items)
    return ('<?xml version="1.0" encoding="UTF-8"?>'
            f'<rss version="2.0"><channel>{body}</channel></rss>')


# NHK category items carry a description and a guid equal to the
# link; Yahoo! topics items carry neither description nor source
# and a comments guid.  Neither headline contains the word 野球.
NHK_SPORTS = _rss([(
    "菅野智之投手が3年ぶりに巨人復帰へ",
    "https://news.web.nhk/newsweb/na/nd-20261224de96780",
    "<description>プロ野球の巨人は、菅野智之投手が3年ぶりに"
    "チームに復帰すると発表しました。</description>",
    60, "https://news.web.nhk/newsweb/na/nd-20261224de96780")])
YAHOO_SPORTS = _rss([(
    "阪神・中野 5年総額20億円の契約",
    "https://news.yahoo.co.jp/pickup/6607435?source=rss", "",
    30, "https://news.yahoo.co.jp/articles/abc/comments")])

AREA = {
    "offices": {"130000": {"name": "気象庁", "children": ["130010"]}},
    "class10s": {"130010": {"name": "東京地方", "parent": "130000"}},
    "class15s": {"1312000": {"name": "練馬区", "parent": "130010"}},
    "class20s": {"1312070": {"name": "練馬区", "kana": "ねりまく",
                             "parent": "1312000"}}}


def _jma_tokyo():
    issued = NOW.replace(minute=0, second=0, microsecond=0).isoformat()

    def at(day, hour=0):
        return f"{day.isoformat()}T{hour:02d}:00:00+09:00"

    return [
        {"publishingOffice": "気象庁", "reportDatetime": issued,
         "timeSeries": [
             {"timeDefines": [at(TODAY, 17), at(TOMORROW),
                              at(TOMORROW + timedelta(days=1))],
              "areas": [
                  {"area": {"name": "東京地方", "code": "130010"},
                   "weathers": ["晴れ　夜遅く　くもり",
                                "くもり　朝　から　夕方　雨",
                                "晴れ　後　くもり"],
                   "winds": ["北の風", "北の風　やや強く", "北の風"]},
                  {"area": {"name": "伊豆諸島北部", "code": "130020"},
                   "weathers": ["くもり", "くもり　雨", "くもり"],
                   "winds": ["東の風"] * 3},
                  {"area": {"name": "小笠原諸島", "code": "130040"},
                   "weathers": ["晴れ", "くもり", "くもり"],
                   "winds": ["北東の風"] * 3}]},
             {"timeDefines": [at(TOMORROW), at(TOMORROW, 6),
                              at(TOMORROW, 12)],
              "areas": [{"area": {"name": "東京地方", "code": "130010"},
                         "pops": ["20", "90", "80"]}]},
             {"timeDefines": [at(TOMORROW), at(TOMORROW, 9)],
              "areas": [
                  {"area": {"name": "東京", "code": "44132"},
                   "temps": ["5", "6"]},
                  {"area": {"name": "大島", "code": "44172"},
                   "temps": ["9", "11"]},
                  {"area": {"name": "父島", "code": "44301"},
                   "temps": ["20", "26"]}]}]},
        {"publishingOffice": "気象庁", "reportDatetime": issued,
         "timeSeries": [
             {"timeDefines": [at(TOMORROW),
                              at(TOMORROW + timedelta(days=1))],
              "areas": [{"area": {"name": "東京地方", "code": "130010"},
                         "weatherCodes": ["203", "111"],
                         "pops": ["", "40"]}]},
             {"timeDefines": [at(TOMORROW),
                              at(TOMORROW + timedelta(days=1))],
              "areas": [
                  {"area": {"name": "東京", "code": "44132"},
                   "tempsMin": ["", "2"], "tempsMax": ["", "9"]},
                  {"area": {"name": "父島", "code": "44301"},
                   "tempsMin": ["", "18"], "tempsMax": ["", "23"]}]}]}]


LIBRARY_BODY = (
    "利用案内 開館時間 施設 平日 土・日・祝休日 "
    "光が丘図書館・練馬図書館・石神井図書館 午前9時～午後8時 "
    "貫井図書館・春日町図書館 午前9時～午後9時 "
    "練馬区立図書館の開館時間は平日午前9時から午後8時までです。") * 4
MUSEUM_BODY = (
    "練馬区立美術館は美術館である。近くの図書館と連携する。"
    "開館時間は午前10時から午後6時までです。") * 2


class _Reader:
    """The guarded reader, answered from the measured shapes."""

    def __init__(self, permitted):
        self.permitted = permitted
        self.http = self

    async def aclose(self):
        pass

    async def api(self, url):
        if "frankfurter" in url:
            # Published the previous working day, the normal shape:
            # the current-value check that follows it is what used
            # to fail this check at the search gate.
            day = TODAY - timedelta(days=1)
            return json.dumps({"amount": 1.0, "base": "USD",
                               "date": day.isoformat(),
                               "rates": {"JPY": 161.76}})
        if "er-api" in url:
            return json.dumps({
                "result": "success", "base_code": "USD",
                "time_last_update_unix":
                    int(datetime.now(timezone.utc).timestamp()),
                "rates": {"JPY": 161.81486}})
        raise AssertionError(url)

    async def feed(self, url):
        if "news.google.com" in url:
            raise ValueError("web_robots_disallowed")
        if "nhk" in url:
            return NHK_SPORTS
        if "yahoo" in url:
            return YAHOO_SPORTS
        raise AssertionError(url)

    async def get(self, url, types=None):
        if url.endswith("area.json"):
            return json.dumps(AREA, ensure_ascii=False)
        if "/forecast/data/forecast/130000.json" in url:
            return json.dumps(_jma_tokyo(), ensure_ascii=False)
        raise AssertionError(url)


class _Store:
    def __init__(self, weather):
        self.db = sqlite3.connect(":memory:")
        self.db.execute(
            "CREATE TABLE episodes (id TEXT, body TEXT, updated TEXT)")
        self.data = {("permissions", "web"): {"enabled": True}}
        if weather is not None:
            self.data[("operational", "dialogue-weather")] = weather

    def get(self, section, key, default=None):
        return self.data.get(
            (section, key), default if default is not None else {})

    def put(self, section, key, value):
        self.data[(section, key)] = value

    def rows(self, *args, **kwargs):
        return []


class _Router:
    def __init__(self, down=False):
        self.down = down

    async def generate(self, request):
        if self.down:
            from eva.intelligence.backends import InferenceUnavailable
            raise InferenceUnavailable("model down")
        if request.request_id.endswith(":weather-answer"):
            return ("明日の練馬区（東京地方）は、くもりで朝から夕方に"
                    "雨の予報です。", "fake-model")
        packet = json.loads(request.messages[-1]["content"])
        if "野球" in packet["query"]:
            return ({"answer": "野球の見出しでは、菅野智之投手が巨人に"
                               "復帰する見通しです。",
                     "evidence": [{"source": 1, "quote":
                                   "菅野智之投手が3年ぶりに巨人復帰へ"}]},
                    "fake-model")
        return ({"answer": "練馬区立図書館の開館時間は、平日午前9時から"
                           "午後8時までです。",
                 "evidence": [{"source": 1, "quote":
                               "練馬区立図書館の開館時間は平日午前9時から"
                               "午後8時までです。"}]},
                "fake-model")


def _run(tmp_path, monkeypatch, *, weather, model_down=False):
    searched = []

    async def discover(frontend, query, permitted, *,
                       edge_profile_dir=None, on_failure=None):
        searched.append(query)
        if "ドル円" in query:
            # The dedicated-browser gate refusing the current-value
            # look, as it does inside its minimum interval.
            if on_failure:
                on_failure("www.bing.com", "web_edge_search_pacing")
            return []
        if "図書館" in query:
            return [
                ("https://www.lib.example.jp/hours",
                 "利用案内 | 練馬区立図書館 公式ホームページ", LIBRARY_BODY),
                ("https://museum.example.jp/", "練馬区立美術館",
                 MUSEUM_BODY)]
        return []

    monkeypatch.setattr(browser_web, "Reader", _Reader)
    monkeypatch.setattr(jma_dialogue, "Reader", _Reader)
    monkeypatch.setattr(browser_web, "discover", discover)
    daily = SimpleNamespace(
        directory=tmp_path, instance="test",
        web_frontend="https://duckduckgo.com/html/",
        protected_training=None, selfcheck_state=None,
        dialogue_forecast=jma_dialogue.ForecastReader())
    app = SimpleNamespace(
        daily=daily, store=_Store(weather), closed=False,
        chat_pending=set(), settings={"background_enabled": True},
        router=_Router(down=model_down), scratch=tmp_path)

    async def sleep(seconds):
        pass

    record = asyncio.run(selfcheck.run_checks(
        app, pacing_seconds=0, sleep=sleep))
    return record, searched, app


STALE_REGION = {"place": "練馬区", "need_place": False,
                "at": (NOW - timedelta(days=3)).isoformat(),
                "prefecture": "東京都"}


def test_four_routes_pass_with_a_stale_region(tmp_path, monkeypatch):
    record, searched, _app = _run(
        tmp_path, monkeypatch, weather=dict(STALE_REGION))
    assert record["overall"] == "pass", record["checks"]
    by_id = {c["id"]: c for c in record["checks"]}
    # FX: the reference rate is stated with its publication date
    # and source; the refused current-value look is noted, and the
    # search terms it used are in the record's trace/answer.
    assert "1ドルは161.76円" in by_id["fx"]["answer"]
    assert "Frankfurter" in by_id["fx"]["answer"]
    assert "現在値確認" in by_id["fx"]["reason"]
    assert by_id["fx"]["sources"][0]["source_name"].startswith(
        "Frankfurter")
    # Weather: tomorrow's JMA forecast for the known region, with
    # the JMA source; the island temperatures never reach it.
    assert "雨" in by_id["weather"]["answer"]
    assert by_id["weather"]["question"] == "練馬区の明日の天気はどう？"
    assert by_id["weather"]["sources"][0]["source_name"] == "気象庁"
    # News: category headlines survive the Google refusal and are
    # relevant by category, with publisher names as sources.
    assert "菅野智之" in by_id["news"]["answer"]
    assert by_id["news"]["sources"]
    # Library: searched under the known region by its official
    # name first (only the first variant queries Bing), the
    # official page is the source that answers, not the museum.
    assert "練馬区立図書館 開館時間" in searched
    assert "午前9時から午後8時" in by_id["library"]["answer"]
    assert by_id["library"]["sources"][0]["url"].endswith("/hours")
    saved = json.loads((tmp_path / "selfcheck.json").read_text("utf-8"))
    assert saved["overall"] == "pass" and saved["region"] == "練馬区"
    assert all(c["trace"] for c in saved["checks"])


def test_four_routes_pass_when_the_model_is_down(tmp_path, monkeypatch):
    # Deterministic fallbacks carry every route: the JMA forecast
    # text, the headlines themselves (no 野球 in either title), and
    # the library passage with its hours.
    record, _searched, _app = _run(
        tmp_path, monkeypatch, weather=dict(STALE_REGION),
        model_down=True)
    assert record["overall"] == "pass", record["checks"]
    by_id = {c["id"]: c for c in record["checks"]}
    assert by_id["weather"]["route"] == "public_lookup_jma"
    assert by_id["news"]["route"] == "public_lookup_news_feed"
    assert "阪神" in by_id["news"]["answer"]
    assert "午前9時" in by_id["library"]["answer"]


def test_no_known_region_records_the_clarifications(tmp_path, monkeypatch):
    # With no region ever settled, weather and library correctly
    # ask which region; that is recorded as the failure, with the
    # reason, while the direct-data checks still pass.
    record, _searched, _app = _run(tmp_path, monkeypatch, weather=None)
    assert record["overall"] == "fail"
    by_id = {c["id"]: c for c in record["checks"]}
    assert by_id["fx"]["ok"] and by_id["news"]["ok"]
    assert not by_id["weather"]["ok"]
    assert "どこの天気" in by_id["weather"]["reason"]
    assert not by_id["library"]["ok"]
    assert "どこの図書館" in by_id["library"]["reason"]
