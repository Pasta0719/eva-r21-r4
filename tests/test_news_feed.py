"""Headlines come from news feeds, and empty searches say why.

Regression for the real-machine turn where a broad news request ended
in the bare sentence 「公開情報を確認できませんでした。」: the general
Web frontend (Wiby) holds no Japanese headlines, the search returned
no candidates, and no failure reason was recorded anywhere.
"""
import asyncio

from eva.research import browser_web, news_feed

RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>トップニュース</title>
<item><title>古い見出しです - 通信社</title>
<link>https://example.com/old</link>
<pubDate>Wed, 24 Dec 2026 00:00:00 GMT</pubDate>
<source url="https://example.com">通信社</source></item>
<item><title>新しい見出しです - 新聞社</title>
<link>https://example.org/new</link>
<description>&lt;a href="https://example.org/new"&gt;新しい見出しです&lt;/a&gt;</description>
<pubDate>Thu, 24 Dec 2026 02:30:00 GMT</pubDate>
<source url="https://example.org">新聞社</source></item>
<item><title>リンクのない見出し</title><link>not-a-url</link></item>
</channel></rss>"""


def test_parse_feed_orders_newest_first_and_drops_bad_links():
    items = news_feed.parse_feed(RSS)
    assert [item["title"] for item in items] == [
        "新しい見出しです - 新聞社", "古い見出しです - 通信社"]
    assert items[0]["source"] == "新聞社"
    assert news_feed.parse_feed("not xml") == []
    assert news_feed.parse_feed("") == []


def test_feed_urls_broad_vs_topical():
    broad = news_feed.feed_urls("ニュース 見出し 2026年12月24日")
    assert broad[0].startswith("https://news.google.com/rss?")
    assert broad[1] == news_feed.NHK_TOP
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


def test_headlines_fall_back_to_second_feed_and_report_failures():
    async def run():
        failures = []
        feeds = {news_feed.GOOGLE_TOP: ValueError("web_access_restricted"),
                 news_feed.NHK_TOP: RSS}
        pages, items = await news_feed.headlines(
            "ニュース 見出し 2026年12月24日", lambda: True,
            reader_factory=lambda permitted: FakeReader(permitted, feeds),
            on_failure=lambda host, code: failures.append((host, code)))
        assert len(pages) == 2 and len(items) == 2
        assert pages[0][1].startswith("新しい見出し")
        assert "新聞社" in pages[0][2] and "11時30分" in pages[0][2]
        assert failures == [("news.google.com", "web_access_restricted")]

        failures.clear()
        empty = {url: "<rss><channel></channel></rss>"
                 for url in news_feed.feed_urls("ニュース 見出し")}
        pages, items = await news_feed.headlines(
            "ニュース 見出し", lambda: True,
            reader_factory=lambda permitted: FakeReader(permitted, empty),
            on_failure=lambda host, code: failures.append((host, code)))
        assert pages == [] and items == []
        assert [code for _host, code in failures] == [
            "news_feed_empty", "news_feed_empty"]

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
