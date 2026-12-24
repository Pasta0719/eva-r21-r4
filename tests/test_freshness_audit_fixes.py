"""Freshness audit fixes: FX base/staleness, news age, JMA issue time.

Each test names a way stale or mismatched data used to be presented
as current: a rate denominated in another currency read as ドル円,
a two-week-old rate accepted as the latest, three-day-old /
undated / future-dated headlines announced as いまの見出し, and a
forecast issued up to 36 hours earlier answered without its issue
time (with short-range and weekly precipitation probabilities
merged on an issued-time tie).
"""
import asyncio
from datetime import date, datetime, timedelta, timezone
from email.utils import format_datetime
import json

from eva.cognition import dialogue_web as lookup
from eva.research import fx_rate, news_feed
from eva.research.jma_dialogue import JST, Place, forecast_on


def _fx_reader(payloads):
    class Reader:
        def __init__(self, permitted):
            self.http = self

        async def aclose(self):
            pass

        async def api(self, url):
            return payloads["frankfurter" if "frankfurter" in url
                            else "er"]

    return Reader


def _run_rate(payloads):
    failures = []
    found = asyncio.run(fx_rate.rate(
        "USD", "JPY", lambda: True,
        reader_factory=_fx_reader(payloads),
        on_failure=lambda host, code: failures.append(code)))
    return found, failures


def _frankfurter(base="USD", days_old=1, rate=161.76):
    day = datetime.now(JST).date() - timedelta(days=days_old)
    return json.dumps({"base": base, "date": day.isoformat(),
                       "rates": {"JPY": rate}})


def _er(base_code="USD", days_old=0, rate=161.9):
    stamp = int((datetime.now(timezone.utc)
                 - timedelta(days=days_old)).timestamp())
    return json.dumps({"result": "success", "base_code": base_code,
                       "time_last_update_unix": stamp,
                       "rates": {"JPY": rate}})


def test_fx_base_mismatch_falls_back_instead_of_misreading_rate():
    # USD/JPY asked, EUR-based payload answered: its JPY figure is
    # 1ユーロ = 何円 and must never be read as 1ドル = 何円.
    found, failures = _run_rate({
        "frankfurter": _frankfurter(base="EUR", rate=180.0),
        "er": _er()})
    assert found["rate"] == 161.9
    assert failures == ["fx_rate_base_mismatch"]

    # The same on the fallback source, and a payload naming no
    # base at all (denomination unverifiable), are refused too.
    found, failures = _run_rate({
        "frankfurter": _frankfurter(base="EUR", rate=180.0),
        "er": _er(base_code="EUR", rate=180.0)})
    assert found is None
    assert failures == ["fx_rate_base_mismatch"] * 2

    no_base = json.dumps({
        "date": datetime.now(JST).date().isoformat(),
        "rates": {"JPY": 161.0}})
    found, failures = _run_rate({"frankfurter": no_base, "er": _er()})
    assert found["rate"] == 161.9
    assert failures == ["fx_rate_base_mismatch"]


def test_fx_stale_beyond_holiday_window_falls_back():
    # Five days covers a weekend plus back-to-back holidays; six
    # days means the source stopped updating.
    found, failures = _run_rate({
        "frankfurter": _frankfurter(days_old=5), "er": _er()})
    assert found["rate"] == 161.76 and failures == []

    found, failures = _run_rate({
        "frankfurter": _frankfurter(days_old=6), "er": _er()})
    assert found["rate"] == 161.9
    assert failures == ["fx_rate_stale"]

    # Both sources stale: no rate at all, both reasons recorded,
    # rather than the older number presented as the latest.
    found, failures = _run_rate({
        "frankfurter": _frankfurter(days_old=14),
        "er": _er(days_old=14)})
    assert found is None
    assert failures == ["fx_rate_stale", "fx_rate_stale"]


def _feed(items):
    body = "".join(
        f"<item><title>{title}</title><link>{link}</link>"
        + (f"<pubDate>{format_datetime(when)}</pubDate>"
           if when is not None else "")
        + "</item>"
        for title, link, when in items)
    return f"<rss><channel>{body}</channel></rss>"


def _headlines(terms, feeds, now):
    class Reader:
        def __init__(self, permitted):
            self.http = self

        async def aclose(self):
            pass

        async def feed(self, url):
            return feeds[url]

    failures = []
    pages, items = asyncio.run(news_feed.headlines(
        terms, lambda: True, reader_factory=Reader, now=now,
        on_failure=lambda host, code: failures.append((host, code))))
    return pages, items, failures


def test_broad_headlines_drop_stale_undated_and_future_items():
    now = datetime(2026, 12, 24, 12, 0, tzinfo=JST)
    stale = _feed([
        ("3日前の見出し", "https://example.com/old",
         now - timedelta(days=3)),
        ("日付なしの見出し", "https://example.com/undated", None),
        ("未来の見出し", "https://example.com/future",
         now + timedelta(days=1)),
    ])
    feeds = {url: stale for url in news_feed.TOP_FEEDS}
    pages, items, failures = _headlines("ニュース 見出し", feeds, now)
    assert pages == [] and items == []
    # All dropped is reported with its reason, not as a bare empty.
    assert [code for _host, code in failures] == \
        ["news_feed_stale"] * 3

    mixed = _feed([
        ("3日前の見出し", "https://example.com/old",
         now - timedelta(days=3)),
        ("今朝の見出し", "https://example.com/new",
         now - timedelta(hours=2)),
    ])
    feeds = {url: mixed for url in news_feed.TOP_FEEDS}
    _pages, items, _failures = _headlines("ニュース 見出し", feeds, now)
    assert [item["title"] for item in items] == ["今朝の見出し"]


def test_topical_headlines_keep_older_but_drop_future_items():
    now = datetime(2026, 12, 24, 12, 0, tzinfo=JST)
    urls = news_feed.feed_urls("野球 ニュース 見出し")
    older = _feed([
        ("先週の野球の記事", "https://example.com/old",
         now - timedelta(days=7)),
        ("未来の野球の記事", "https://example.com/future",
         now + timedelta(days=1)),
    ])
    # The recent window holds only a future-dated item, so the
    # wider window is asked and its older article is kept, dated.
    future_only = _feed([
        ("未来の野球の記事", "https://example.com/future",
         now + timedelta(days=1))])
    keyword = [url for url in urls if "news.google.com" in url]
    feeds = {url: future_only for url in urls}
    feeds[keyword[1]] = older
    _pages, items, failures = _headlines(
        "野球 ニュース 見出し", feeds, now)
    assert [item["title"] for item in items] == ["先週の野球の記事"]
    assert ("news.google.com", "news_feed_stale") in failures


def test_headline_fallback_claims_now_only_for_fresh_dated_items():
    now = datetime(2026, 12, 24, 12, 0, tzinfo=JST)

    def item(title, published):
        return {"title": title, "url": "https://example.com/x",
                "source": "", "publisher": "NHK", "description": "",
                "published": published}

    answer, _route = lookup._headline_fallback(
        [item("今朝の見出し", now - timedelta(hours=2))], {},
        instant=now)
    assert answer.startswith("いまの見出しです。")

    for published in (now - timedelta(days=3), None):
        answer, _route = lookup._headline_fallback(
            [item("古いか日付なしの見出し", published)], {},
            instant=now)
        assert not answer.startswith("いまの見出し")
        assert "古いか日付なしの見出し" in answer

    # Future-dated items are dropped outright.
    assert lookup._headline_fallback(
        [item("未来の見出し", now + timedelta(days=1))], {},
        instant=now) is None


def test_forecast_pops_not_merged_across_same_issued_bulletins():
    issued = "2026-12-24T11:00:00+09:00"
    instant = datetime(2026, 12, 24, 13, 0, tzinfo=JST)
    area = {"code": "130010", "name": "東京地方"}
    records = [
        {"reportDatetime": issued, "timeSeries": [
            {"timeDefines": ["2026-12-25T00:00:00+09:00"],
             "areas": [{"area": area, "weathers": ["くもり"]}]},
            {"timeDefines": ["2026-12-25T00:00:00+09:00",
                             "2026-12-25T06:00:00+09:00",
                             "2026-12-25T12:00:00+09:00",
                             "2026-12-25T18:00:00+09:00"],
             "areas": [{"area": area,
                        "pops": ["30", "40", "50", "60"]}]},
        ]},
        # Weekly bulletin, same issued time, one daily probability.
        {"reportDatetime": issued, "timeSeries": [
            {"timeDefines": ["2026-12-25T00:00:00+09:00"],
             "areas": [{"area": area, "weathers": ["雨"],
                        "pops": ["80"]}]},
        ]},
    ]
    place = Place("練馬区", "130000", "130010", "東京都")
    forecast = forecast_on(records, place, date(2026, 12, 25), instant)
    assert forecast["pops"] == [
        {"time": "0時", "value": "30"}, {"time": "6時", "value": "40"},
        {"time": "12時", "value": "50"}, {"time": "18時", "value": "60"}]


def test_stale_forecast_answer_names_its_issue_time():
    issued = datetime(2026, 12, 23, 17, 0, tzinfo=JST)
    forecast = {"weather": "晴れ", "region": "東京地方",
                "issued": issued, "pops": [], "winds": "",
                "temps": []}
    day = date(2026, 12, 24)

    # 20 hours after issue: the fallback names the issue time.
    answer = lookup._weather_fallback(
        "今日の天気は", "東京地方", day, day, forecast,
        instant=datetime(2026, 12, 24, 13, 0, tzinfo=JST))
    assert "12月23日17時00分発表の予報です" in answer

    # Within one publication cycle it stays unadorned.
    answer = lookup._weather_fallback(
        "今日の天気は", "東京地方", day, day, forecast,
        instant=datetime(2026, 12, 24, 4, 0, tzinfo=JST))
    assert "発表" not in answer

    # The model route receives the issue time as a fact and the
    # stale flag, and the note is appended even if the model
    # leaves it out.
    packets = []

    class Router:
        async def generate(self, request):
            packets.append(request.messages[-1]["content"])
            return "今日は晴れの予報です。", "local-fixture"

    class App:
        router = Router()

    class Trace:
        def stage(self, *args, **kwargs):
            pass

    answer, _model = asyncio.run(lookup._answer_weather(
        App(), "今日の天気は", "turn", Trace(), "東京地方", day, day,
        forecast, instant=datetime(2026, 12, 24, 13, 0, tzinfo=JST)))
    assert "12月23日17時00分発表の予報です" in answer
    assert '"発表時刻": "12月23日17時00分"' in packets[-1]
    assert '"発表から12時間以上経過": true' in packets[-1]
