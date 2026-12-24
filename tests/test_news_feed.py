"""Headlines come from news feeds, and empty searches say why.

Regression for the real-machine turn where a broad news request ended
in the bare sentence 「公開情報を確認できませんでした。」: the general
Web frontend (Wiby) holds no Japanese headlines, the search returned
no candidates, and no failure reason was recorded anywhere.
"""
import asyncio
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

from eva.research import browser_web, news_feed


def _rss():
    # Relative dates: a fixed pubDate turns this fixture stale (and
    # the broad freshness filter then rightly drops every item)
    # once the calendar moves past it.
    now = datetime.now(timezone.utc)
    older = format_datetime(now - timedelta(hours=3))
    newer = format_datetime(now - timedelta(minutes=30))
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>トップニュース</title>
<item><title>古い見出しです - 通信社</title>
<link>https://example.com/old</link>
<pubDate>{older}</pubDate>
<source url="https://example.com">通信社</source></item>
<item><title>新しい見出しです - 新聞社</title>
<link>https://example.org/new</link>
<description>&lt;a href="https://example.org/new"&gt;新しい見出しです&lt;/a&gt;</description>
<pubDate>{newer}</pubDate>
<source url="https://example.org">新聞社</source></item>
<item><title>リンクのない見出し</title><link>not-a-url</link></item>
</channel></rss>"""


RSS = _rss()


def test_parse_feed_orders_newest_first_and_drops_bad_links():
    items = news_feed.parse_feed(RSS)
    assert [item["title"] for item in items] == [
        "新しい見出しです - 新聞社", "古い見出しです - 通信社"]
    assert items[0]["source"] == "新聞社"
    assert news_feed.parse_feed("not xml") == []
    assert news_feed.parse_feed("") == []


def test_feed_urls_broad_vs_topical():
    broad = news_feed.feed_urls("ニュース 見出し 2026年12月24日")
    # NHK and Yahoo! were measured serving real headlines with
    # robots.txt allowing this reader; Google is the last fallback.
    assert broad == [news_feed.NHK_TOP, news_feed.YAHOO_TOP,
                     news_feed.GOOGLE_TOP]
    topical = news_feed.feed_urls("ドル円 為替 2026年12月24日")
    assert all(url.startswith("https://news.google.com/rss/search?")
               for url in topical)
    assert "when" in topical[0] and "when" not in topical[1]


class FakeReader:
    def __init__(self, permitted, feeds):
        self.permitted = permitted
        self.feeds = feeds
        self.http = self
        self.seen = []

    async def aclose(self):
        pass

    async def feed(self, url):
        self.seen.append(url)
        result = self.feeds[url]
        if isinstance(result, Exception):
            raise result
        return result


def test_feed_urls_request_shape_words_are_not_a_topic():
    # Terms built from 「お昼のニュースについてまとめて」 must read
    # the top feeds, not keyword-search the request-shape fragments.
    for terms in ("お昼 ニュース 見出し 2026年12月24日",
                  "ついてま めて ニュース 見出し 2026年12月24日",
                  "夕方 まとめて ニュース 2026年12月24日"):
        assert news_feed.feed_urls(terms) == [
            news_feed.NHK_TOP, news_feed.YAHOO_TOP,
            news_feed.GOOGLE_TOP], terms
    topical = news_feed.feed_urls("野球 ニュース 見出し 2026年12月24日")
    # Category feeds first, then the keyword search windows.
    assert topical[:2] == [
        "https://www.nhk.or.jp/rss/news/cat7.xml",
        "https://news.yahoo.co.jp/rss/topics/sports.xml"]
    assert all("search" in url for url in topical[2:])


def test_keyword_feed_refusal_falls_back_to_top_feeds():
    # A topical request whose keyword index refuses automated
    # fetching must not end the headline route: the top feeds are
    # read next (the caller filters them by relevance), and the
    # same publisher is not asked twice after a refusal.
    async def run():
        failures = []
        keyword = news_feed.feed_urls("野球 ニュース 見出し")
        feeds = {url: ValueError("web_robots_disallowed")
                 for url in keyword}
        feeds.update({news_feed.NHK_TOP: RSS,
                      news_feed.YAHOO_TOP: RSS,
                      news_feed.GOOGLE_TOP: RSS})
        reader = FakeReader(None, feeds)
        pages, items = await news_feed.headlines(
            "野球 ニュース 見出し", lambda: True,
            reader_factory=lambda permitted: reader,
            on_failure=lambda host, code: failures.append((host, code)))
        assert len(items) == 2 and len(pages) == 2
        # The keyword publisher is asked once, not twice, after
        # its refusal (category feeds refused too in this fixture,
        # so the top feeds carried the answer).
        google = [url for url in keyword if "news.google.com" in url]
        assert reader.seen.count(google[0]) == 1
        assert google[1] not in reader.seen
        assert ("news.google.com", "web_robots_disallowed") in failures

    asyncio.run(run())


def test_headlines_fall_back_to_second_feed_and_report_failures():
    async def run():
        failures = []
        feeds = {news_feed.NHK_TOP: ValueError("web_access_restricted"),
                 news_feed.YAHOO_TOP: RSS,
                 news_feed.GOOGLE_TOP: RSS}
        pages, items = await news_feed.headlines(
            "ニュース 見出し 2026年12月24日", lambda: True,
            reader_factory=lambda permitted: FakeReader(permitted, feeds),
            on_failure=lambda host, code: failures.append((host, code)))
        assert len(pages) == 2 and len(items) == 2
        assert pages[0][1].startswith("新しい見出し")
        local = items[0]["published"].astimezone(news_feed.JST)
        assert "新聞社" in pages[0][2]
        assert f"{local.hour}時{local.minute}分" in pages[0][2]
        assert ("www.nhk.or.jp", "web_access_restricted") in failures

        failures.clear()
        empty = {url: "<rss><channel></channel></rss>"
                 for url in news_feed.feed_urls("ニュース 見出し")}
        pages, items = await news_feed.headlines(
            "ニュース 見出し", lambda: True,
            reader_factory=lambda permitted: FakeReader(permitted, empty),
            on_failure=lambda host, code: failures.append((host, code)))
        assert pages == [] and items == []
        assert sorted(code for _host, code in failures) == [
            "news_feed_empty"] * 3

    asyncio.run(run())


def test_discover_reports_empty_search_instead_of_silence():
    async def run():
        class Reader:
            def __init__(self, permitted):
                self.permitted = permitted
                self.http = self

            async def aclose(self):
                pass

            async def document(self, url):
                return "<html><body>no results</body></html>"

        class Browser:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                pass

            async def read(self, markup, *, searching):
                return []

        failures = []
        pages = await browser_web.discover(
            browser_web.WIBY, "ニュース 見出し", lambda: True,
            reader_factory=Reader, browser_factory=Browser,
            on_failure=lambda host, code: failures.append((host, code)))
        assert pages == []
        assert failures == [("wiby.me", "web_search_no_results")]

    asyncio.run(run())


# Shapes measured from the real NHK and Yahoo! feeds on 2026-12-24:
# NHK items carry description text and a guid equal to the link;
# Yahoo! topics items carry no source/description and a comments guid.
NHK_SHAPED = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>NHKONEニュース</title>
<item><title>京成電鉄脱線事故 影響続く</title>
<link>https://news.web.nhk/newsweb/na/nd-20261224de96565</link>
<description>23日、京成電鉄押上線で普通電車が脱線し5人がけがをした事故で、影響が続いています。</description>
<pubDate>Thu, 24 Dec 2026 11:49:39 +0900</pubDate>
<guid isPermaLink="false">https://news.web.nhk/newsweb/na/nd-20261224de96565</guid></item>
</channel></rss>"""

YAHOO_SHAPED = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Yahoo!ニュース・トピックス - 主要</title>
<item><title>失効免許の流用 33道府県警で確認</title>
<link>https://news.yahoo.co.jp/pickup/6607410?source=rss</link>
<pubDate>Thu, 24 Dec 2026 01:36:53 GMT</pubDate>
<guid isPermaLink="false">https://news.yahoo.co.jp/articles/07308cbad133564d92d2d1639785aafad6405f4b/comments</guid></item>
</channel></rss>"""


def test_parse_feed_real_nhk_and_yahoo_shapes():
    nhk = news_feed.parse_feed(NHK_SHAPED)
    assert [item["title"] for item in nhk] == ["京成電鉄脱線事故 影響続く"]
    assert "脱線" in nhk[0]["description"]
    yahoo = news_feed.parse_feed(YAHOO_SHAPED)
    assert [item["title"] for item in yahoo] == [
        "失効免許の流用 33道府県警で確認"]
    assert yahoo[0]["url"].startswith("https://news.yahoo.co.jp/pickup/")


def test_slow_first_feed_does_not_starve_the_fallbacks():
    async def run():
        class SlowReader(FakeReader):
            async def feed(self, url):
                if url == news_feed.NHK_TOP:
                    await asyncio.sleep(30)
                return await super().feed(url)

        feeds = {news_feed.NHK_TOP: RSS, news_feed.YAHOO_TOP: RSS,
                 news_feed.GOOGLE_TOP: RSS}
        pages, items = await asyncio.wait_for(
            news_feed.headlines(
                "ニュース 見出し 2026年12月24日", lambda: True,
                reader_factory=lambda permitted: SlowReader(
                    permitted, feeds)),
            timeout=5)
        assert len(items) == 2 and len(pages) == 2

    asyncio.run(run())



def test_reader_decodes_gzip_feed_instead_of_refusing_it():
    # Some publishers gzip even when identity encoding was requested;
    # refusing those responses turned readable feeds into failures.
    async def run():
        import gzip

        import httpx

        body = "<rss><channel></channel></rss>"

        def handler(request):
            return httpx.Response(
                200, content=gzip.compress(body.encode()),
                headers={"content-type": "application/rss+xml",
                         "content-encoding": "gzip"})

        reader = browser_web.Reader(lambda: True)
        await reader.http.aclose()
        reader.http = httpx.AsyncClient(
            transport=httpx.MockTransport(handler))
        try:
            out = await reader._get_once(
                "https://example.com/feed.xml", "example.com",
                httpx.URL("https://example.com/feed.xml"),
                {"application/rss+xml"}, False, 0, None)
        finally:
            await reader.http.aclose()
        assert out == body

    asyncio.run(run())
