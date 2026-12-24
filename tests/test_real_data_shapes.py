"""Real public-data shapes measured on 2026-12-24, kept as fixtures.

The audit found the suite passing on mocks while the real routes
were untested.  These fixtures copy the *shape* of live responses
fetched that day (NHK/Yahoo! category feeds, Frankfurter,
ExchangeRate-API, the JMA Tokyo forecast) with values trimmed, so
a parser change that breaks the real shape fails here instead of
on the owner's machine.  Google News could not be fetched from
the measurement network (blocked), so no Google shape is claimed.
"""
import asyncio
from datetime import date, datetime, timedelta, timezone
from email.utils import format_datetime

from eva.cognition import dialogue_web
from eva.research import edge_search, fx_rate, jma_dialogue, news_feed

JST = timezone(timedelta(hours=9))


def _recent_rss(items):
    now = datetime.now(timezone.utc)
    body = "".join(
        f"<item><title>{title}</title><link>{link}</link>"
        f"{description}"
        f"<pubDate>{format_datetime(now - timedelta(minutes=age))}</pubDate>"
        f'<guid isPermaLink="false">{guid}</guid></item>'
        for title, link, description, age, guid in items)
    return f'<?xml version="1.0" encoding="UTF-8"?>' \
        f"<rss version=\"2.0\"><channel>{body}</channel></rss>"


# NHK category items: description text, +0900 pubDate in the live
# feed, guid equal to the link with isPermaLink="false".
NHK_SPORTS = _recent_rss([(
    "菅野智之投手が3年ぶりに巨人復帰へ",
    "https://news.web.nhk/newsweb/na/nd-20261224de96780",
    "<description>プロ野球の巨人は、菅野智之投手が3年ぶりに"
    "チームに復帰すると発表しました。</description>",
    60,
    "https://news.web.nhk/newsweb/na/nd-20261224de96780")])

# Yahoo! topics items: no description/source, GMT pubDate in the
# live feed, guid pointing at the comments page.
YAHOO_SPORTS = _recent_rss([(
    "阪神・中野 5年総額20億円の契約",
    "https://news.yahoo.co.jp/pickup/6607435?source=rss",
    "",
    30,
    "https://news.yahoo.co.jp/articles/abc/comments")])


def test_category_topic_reads_category_feeds_not_only_google():
    urls = news_feed.feed_urls("野球 ニュース 見出し 2026年12月24日")
    assert "https://www.nhk.or.jp/rss/news/cat7.xml" in urls
    assert "https://news.yahoo.co.jp/rss/topics/sports.xml" in urls
    assert news_feed.category_for_terms("野球 ニュース 見出し") == "sports"
    assert news_feed.category_for_terms("ドル円 為替") is None


def test_category_headlines_survive_google_refusal_and_filter():
    async def run():
        feeds = {}
        for url in news_feed.feed_urls("野球 ニュース 見出し"):
            if "news.google.com" in url:
                feeds[url] = ValueError("web_robots_disallowed")
            elif "nhk" in url:
                feeds[url] = NHK_SPORTS
            else:
                feeds[url] = YAHOO_SPORTS

        class Reader:
            def __init__(self, permitted):
                self.http = self

            async def aclose(self):
                pass

            async def feed(self, url):
                result = feeds[url]
                if isinstance(result, Exception):
                    raise result
                return result

        failures = []
        pages, items = await news_feed.headlines(
            "野球 ニュース 見出し", lambda: True,
            reader_factory=Reader,
            on_failure=lambda host, code: failures.append((host, code)))
        assert items and all(
            item.get("category") == "sports" for item in items)
        # Neither headline contains 野球 in its title; the
        # category provenance is what keeps them relevant.
        kept_pages, kept_items = dialogue_web._filter_relevant(
            pages, items, "野球 ニュース 見出し", failures)
        assert len(kept_items) == len(items)
        assert len(kept_pages) == len(pages)

    asyncio.run(run())


class _ApiReader:
    def __init__(self, permitted, bodies):
        self.http = self
        self.bodies = bodies

    async def aclose(self):
        pass

    async def api(self, url):
        for host, body in self.bodies.items():
            if host in url:
                if isinstance(body, Exception):
                    raise body
                return body
        raise AssertionError(url)


def test_frankfurter_live_shape_with_amount():
    # Live 2026-12-24: {"amount":1.0,"base":"USD",
    # "date":"2026-12-23","rates":{"JPY":161.76}}
    today = datetime.now(JST).date().isoformat()
    body = ('{"amount": 1.0, "base": "USD", "date": "%s", '
            '"rates": {"JPY": 161.76}}' % today)
    found = asyncio.run(fx_rate.rate(
        "USD", "JPY", lambda: True,
        reader_factory=lambda permitted: _ApiReader(
            permitted, {"frankfurter": body})))
    assert found["rate"] == 161.76
    assert found["source_name"].startswith("Frankfurter")


def test_frankfurter_amount_is_divided_down():
    today = datetime.now(JST).date().isoformat()
    body = ('{"amount": 100.0, "base": "USD", "date": "%s", '
            '"rates": {"JPY": 16176.0}}' % today)
    found = asyncio.run(fx_rate.rate(
        "USD", "JPY", lambda: True,
        reader_factory=lambda permitted: _ApiReader(
            permitted, {"frankfurter": body})))
    assert found["rate"] == 161.76


def test_er_api_live_shape_and_error_result_refused():
    stamp = int(datetime.now(timezone.utc).timestamp())
    body = ('{"result": "success", "base_code": "USD", '
            f'"time_last_update_unix": {stamp}, '
            '"rates": {"JPY": 161.81486}}')
    found = asyncio.run(fx_rate.rate(
        "USD", "JPY", lambda: True,
        reader_factory=lambda permitted: _ApiReader(
            permitted, {"frankfurter": ValueError("web_site_error"),
                        "er-api": body})))
    assert found["rate"] == 161.81486

    error_body = body.replace('"success"', '"error"')
    found = asyncio.run(fx_rate.rate(
        "USD", "JPY", lambda: True,
        reader_factory=lambda permitted: _ApiReader(
            permitted, {"frankfurter": ValueError("web_site_error"),
                        "er-api": error_body})))
    assert found is None


# Trimmed copy of the live JMA Tokyo forecast structure measured
# 2026-12-24 17:00 JST: districts and temperature points in the
# same order, weekly pops/tempsMin carrying empty strings.
def _jma_tokyo():
    issued = "2026-12-24T17:00:00+09:00"
    return [
        {"publishingOffice": "気象庁", "reportDatetime": issued,
         "timeSeries": [
             {"timeDefines": ["2026-12-24T17:00:00+09:00",
                              "2026-12-25T00:00:00+09:00",
                              "2026-12-26T00:00:00+09:00"],
              "areas": [
                  {"area": {"name": "東京地方", "code": "130010"},
                   "weathers": ["晴れ　夜遅く　くもり",
                                "くもり　朝　から　夕方　雨",
                                "晴れ　後　くもり"],
                   "winds": ["北の風", "北の風　やや強く", "北の風"]},
                  {"area": {"name": "伊豆諸島北部", "code": "130020"},
                   "weathers": ["くもり", "くもり　雨", "くもり"],
                   "winds": ["東の風", "北東の風", "西の風"]},
                  {"area": {"name": "小笠原諸島", "code": "130040"},
                   "weathers": ["晴れ", "くもり", "くもり"],
                   "winds": ["北東の風", "南西の風", "北西の風"]}]},
             {"timeDefines": ["2026-12-25T00:00:00+09:00",
                              "2026-12-25T06:00:00+09:00",
                              "2026-12-25T12:00:00+09:00"],
              "areas": [
                  {"area": {"name": "東京地方", "code": "130010"},
                   "pops": ["20", "90", "80"]}]},
             {"timeDefines": ["2026-12-25T00:00:00+09:00",
                              "2026-12-25T09:00:00+09:00"],
              "areas": [
                  {"area": {"name": "東京", "code": "44132"},
                   "temps": ["5", "6"]},
                  {"area": {"name": "大島", "code": "44172"},
                   "temps": ["9", "11"]},
                  {"area": {"name": "父島", "code": "44301"},
                   "temps": ["20", "26"]}]}]},
        {"publishingOffice": "気象庁", "reportDatetime": issued,
         "timeSeries": [
             {"timeDefines": ["2026-12-25T00:00:00+09:00",
                              "2026-12-26T00:00:00+09:00"],
              "areas": [
                  {"area": {"name": "東京地方", "code": "130010"},
                   "weatherCodes": ["203", "111"],
                   "pops": ["", "40"]}]},
             {"timeDefines": ["2026-12-25T00:00:00+09:00",
                              "2026-12-26T00:00:00+09:00"],
              "areas": [
                  {"area": {"name": "東京", "code": "44132"},
                   "tempsMin": ["", "2"], "tempsMax": ["", "9"]},
                  {"area": {"name": "父島", "code": "44301"},
                   "tempsMin": ["", "18"], "tempsMax": ["", "23"]}]}]},
    ]


def test_jma_live_shape_temps_reach_nerima_not_islands():
    place = jma_dialogue.Place(
        "練馬区", "130000", "130010", "東京都")
    instant = datetime(2026, 12, 24, 17, 30, tzinfo=JST)
    found = jma_dialogue.forecast_on(
        _jma_tokyo(), place, date(2026, 12, 25), instant)
    assert found is not None
    assert "雨" in found["weather"]
    assert [row["value"] for row in found["pops"]] == ["20", "90", "80"]
    # 東京 point temps, never 父島's 20/26.
    assert [row["value"] for row in found["temps"]] == ["5", "6"]


def test_bing_rss_cdata_and_xml_viewer_shapes():
    rss = """<rss><channel><item>
    <title><![CDATA[練馬区立図書館 開館時間]]></title>
    <link><![CDATA[https://www.lib.example.jp/hours]]></link>
    </item></channel></rss>"""
    assert edge_search.bing_rss_links(rss) == [
        ("https://www.lib.example.jp/hours", "練馬区立図書館 開館時間")]
    viewer = ("<html><body><pre>&lt;rss&gt;&lt;channel&gt;&lt;item&gt;"
              "&lt;title&gt;図書館&lt;/title&gt;"
              "&lt;link&gt;https://www.lib.example.jp/hours&lt;/link&gt;"
              "&lt;/item&gt;&lt;/channel&gt;&lt;/rss&gt;</pre></body></html>")
    assert edge_search.bing_rss_links(viewer) == [
        ("https://www.lib.example.jp/hours", "図書館")]
