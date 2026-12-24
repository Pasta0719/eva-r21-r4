"""Research-path stalls enumerated and fixed together (2026-12-24).

Each test names a way the investigation route used to lose obtained
material, present stale/irrelevant material, or end in a reason that
did not say which route failed: candidate reading (redirects,
charsets, size, content type, robots, footer text), headline feeds
(Atom, merge/grace, keyword query), FX (malformed/stale payloads,
false currency words, small-rate digits), and the answer layer
(relevance folding, passage selection, quote whitespace, headline
dates, source-fallback passages, weather/FX failure reasons).
"""
import asyncio
from datetime import date, datetime, timedelta, timezone

import httpx
import pytest

from eva.cognition import dialogue_web as lookup
from eva.research import browser_web as web, edge_search as edge
from eva.research import fx_rate, jma_dialogue, news_feed

JST = timezone(timedelta(hours=9))


def _reader(handler):
    reader = web.Reader(lambda: True)
    return reader, handler


def _run_get(handler, url="https://example.com/page",
             media={"text/html"}):
    async def run():
        reader = web.Reader(lambda: True)
        await reader.http.aclose()
        reader.http = httpx.AsyncClient(
            transport=httpx.MockTransport(handler))
        try:
            return await reader._get_once(
                url, "example.com", httpx.URL(url), media, False, 0, None)
        finally:
            await reader.http.aclose()
    return asyncio.run(run())


def test_cross_host_public_redirect_is_followed(monkeypatch):
    async def run():
        loop = asyncio.get_running_loop()

        async def resolve(host, *_a, **_k):
            import socket
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "",
                     ("93.184.216.34", 443))]
        monkeypatch.setattr(loop, "getaddrinfo", resolve)
        seen = []

        def handler(request):
            seen.append(str(request.url))
            if len(seen) == 1:
                return httpx.Response(
                    302, headers={
                        "Location": "https://www.example.org/final"})
            return httpx.Response(
                200, text="<html>本文です</html>",
                headers={"Content-Type": "text/html"})

        reader = web.Reader(lambda: True)
        await reader.http.aclose()
        reader.http = httpx.AsyncClient(
            transport=httpx.MockTransport(handler))
        try:
            body = await reader.get(
                "https://example.com/page", {"text/html"})
        finally:
            await reader.http.aclose()
        assert "本文です" in body
        assert len(seen) == 2
    asyncio.run(run())


def test_http_statuses_become_named_reasons():
    for status, code in ((404, "web_page_not_found"),
                         (429, "web_rate_limited"),
                         (503, "web_site_error"),
                         (418, "web_http_error")):
        with pytest.raises(ValueError, match=code):
            _run_get(lambda req, s=status: httpx.Response(s))
    error = httpx.HTTPStatusError(
        "x", request=httpx.Request("GET", "https://example.com"),
        response=httpx.Response(404))
    assert web.failure_reason(error) == "web_page_not_found"
    message = lookup._fetch_failure_message(
        [("example.com", "web_rate_limited")])
    assert "候補のページを取得できませんでした" not in message


def test_missing_content_type_and_pdf_are_distinguished():
    body = _run_get(lambda req: httpx.Response(
        200, content="<html>開館時間</html>".encode()))
    assert "開館時間" in body
    with pytest.raises(ValueError, match="web_pdf_unreadable"):
        _run_get(lambda req: httpx.Response(
            200, content=b"%PDF-1.4",
            headers={"Content-Type": "application/pdf"}))


def test_windows31j_and_bom_charsets_decode():
    text = "<html><body>開館時間は午前9時からです</body></html>"
    body = _run_get(lambda req: httpx.Response(
        200, content=text.encode("cp932"),
        headers={"Content-Type": "text/html; charset=Windows-31J"}))
    assert "開館時間は午前9時" in body
    body = _run_get(lambda req: httpx.Response(
        200, content=b"\xff\xfe" + text.encode("utf-16-le"),
        headers={"Content-Type": "text/html"}))
    assert "開館時間は午前9時" in body


def test_large_html_page_is_truncated_not_refused():
    big = "<html><body>開館時間は午前9時" + "あ" * 900_000 + "</body></html>"
    body = _run_get(lambda req: httpx.Response(
        200, content=big.encode(),
        headers={"Content-Type": "text/html; charset=utf-8"}))
    assert "開館時間は午前9時" in body
    assert len(body.encode()) <= web.MAX_BYTES + 100


def test_footer_hours_survive_inert_rendering():
    clean = web.InertDocument.render(
        "<main>図書館の案内</main>"
        "<footer>開館時間 午前9時から午後8時</footer>"
        "<nav>メニュー</nav>")
    assert "開館時間 午前9時から午後8時" in clean
    assert "メニュー" not in clean


def test_atom_feed_and_dc_date_parse():
    atom = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom"
          xmlns:dc="http://purl.org/dc/elements/1.1/">
    <entry><title>速報の見出し</title>
    <link rel="alternate" href="https://example.com/news/1"/>
    <summary>概要です</summary>
    <dc:date>2026-12-24T11:00:00+09:00</dc:date></entry>
    <entry><title>HTTPの見出し</title>
    <link href="http://example.jp/news/2"/>
    <published>2026-12-24T10:00:00+09:00</published></entry>
    </feed>"""
    items = news_feed.parse_feed(atom)
    assert [item["title"] for item in items] == [
        "速報の見出し", "HTTPの見出し"]
    assert items[0]["published"].hour == 11
    assert items[1]["url"].startswith("http://")


def test_keyword_feed_query_is_topic_only():
    urls = news_feed.feed_urls("野球 ニュース 見出し 2026年12月24日")
    keyword = [url for url in urls if "news.google.com" in url]
    assert "q=%E9%87%8E%E7%90%83" in keyword[0]
    assert "%E8%A6%8B%E5%87%BA%E3%81%97" not in keyword[0]


def test_headlines_merge_publishers_within_grace():
    from email.utils import format_datetime
    now = datetime.now(timezone.utc)
    rss_a = ("<rss><channel><item><title>NHKの見出し</title>"
             "<link>https://example.com/a</link>"
             f"<pubDate>{format_datetime(now - timedelta(hours=2))}</pubDate>"
             "</item></channel></rss>")
    rss_b = ("<rss><channel><item><title>Yahooの見出し</title>"
             "<link>https://example.org/b</link>"
             f"<pubDate>{format_datetime(now - timedelta(hours=1))}</pubDate>"
             "</item></channel></rss>")

    class Reader:
        def __init__(self, permitted):
            self.http = self

        async def aclose(self):
            pass

        async def feed(self, url):
            if url == news_feed.GOOGLE_TOP:
                raise ValueError("web_robots_disallowed")
            return rss_a if url == news_feed.NHK_TOP else rss_b

    async def run():
        pages, items = await news_feed.headlines(
            "ニュース 見出し 2026年12月24日", lambda: True,
            reader_factory=Reader)
        assert [item["title"] for item in items] == [
            "Yahooの見出し", "NHKの見出し"]
    asyncio.run(run())


def test_currency_words_inside_other_words_are_not_a_pair():
    assert fx_rate.currency_pair("元気の相場を教えて") is None
    assert fx_rate.currency_pair("地元のニュース") is None
    assert fx_rate.currency_pair("円形の建物") is None
    assert fx_rate.currency_pair("人民元円の相場")[:2] == ("CNY", "JPY")


def test_fx_malformed_and_stale_payloads_fall_back():
    today = datetime.now(JST).date()
    fresh = (today - timedelta(days=1)).isoformat()
    stale = (today - timedelta(days=60)).isoformat()

    class Reader:
        def __init__(self, permitted):
            self.http = self
            self.calls = 0

        async def aclose(self):
            pass

        async def api(self, url):
            self.calls += 1
            if "frankfurter" in url:
                return '["not", "an", "object"]'
            stamp = int(datetime.now(timezone.utc).timestamp())
            return ('{"result": "success", "base_code": "USD", "rates": {"JPY": 161.5}, '
                    f'"time_last_update_unix": {stamp}}}')

    async def run():
        failures = []
        found = await fx_rate.rate(
            "USD", "JPY", lambda: True, reader_factory=Reader,
            on_failure=lambda host, code: failures.append(code))
        assert found["rate"] == 161.5
        assert failures == ["fx_rate_missing"]

        class Stale(Reader):
            async def api(self, url):
                if "frankfurter" in url:
                    return (f'{{"base": "USD", "date": "{stale}", '
                            '"rates": {"JPY": 150.0}}')
                return (f'{{"date": "{fresh}", '
                        '"rates": {"JPY": 161.0}}') \
                    if False else await super().api(url)

        failures.clear()
        found = await fx_rate.rate(
            "USD", "JPY", lambda: True, reader_factory=Stale,
            on_failure=lambda host, code: failures.append(code))
        assert found["rate"] == 161.5
        assert failures == ["fx_rate_stale"]
    asyncio.run(run())


def test_relevance_folds_width_and_spacing():
    pages = [("https://example.com/gpu", "ＲＴＸ５０６０Ｔｉ 仕様",
              "ＲＴＸ ５０６０ ＴｉのVRAMは16GBです。" * 3),
             ("https://example.org/other", "別の製品",
              "関係ない本文です。" * 5)]
    kept = lookup._relevant_pages(pages, "RTX 5060 Ti VRAM")
    assert [title for _url, title, _body in kept] == [
        "ＲＴＸ５０６０Ｔｉ 仕様"]


def test_passage_reaches_table_text_without_sentences():
    body = ("案内 " * 800) + "開館時間 午前9時から午後8時 休館日 月曜日" \
        + (" その他" * 800)
    passage = lookup._passage(body, "図書館 開館時間")
    assert "午前9時から午後8時" in passage


def test_support_quote_whitespace_flexible():
    excerpts = {1: {"title": "図書館", "url": "https://example.jp/",
                    "text": "開館時間は\n午前9時から\n午後8時までです。"}}
    draft = {"answer": "午前9時から午後8時までです。",
             "evidence": [{"source": 1,
                           "quote": "開館時間は 午前9時から 午後8時までです"}]}
    answer, sources, disposition = lookup._support(
        draft, excerpts, "開館時間は？")
    assert disposition == "supported"
    assert sources and "9時" in answer


def test_headline_fallback_shows_date_and_dedupes():
    published = datetime(2026, 12, 24, 11, 30, tzinfo=JST)
    items = [
        {"title": "同じ見出し", "url": "https://example.com/1",
         "source": "", "publisher": "NHK", "description": "",
         "published": published},
        {"title": "同じ見出し", "url": "https://example.org/2",
         "source": "", "publisher": "Yahoo!ニュース",
         "description": "", "published": published},
    ]
    answer, _route = lookup._headline_fallback(items, {})
    assert answer.count("同じ見出し") == 1
    assert "12月24日11時30分" in answer


def test_source_fallback_quotes_obtained_passage():
    excerpts = {1: {"title": "練馬区立図書館",
                    "url": "https://example.jp/",
                    "text": "練馬区立図書館の開館時間は午前9時から午後8時までです。"
                            "休館日は月曜日です。"}}
    answer, route = lookup._source_fallback(
        excerpts, {}, "資料に答えの根拠が見つかりませんでした", [])
    assert route == "public_lookup_sources"
    assert "午前9時から午後8時" in answer


def test_terms_truncate_at_word_boundary():
    terms = lookup._truncate_terms("あ" * 30 + " " + "い" * 30 + " "
                                   + "う" * 30)
    assert terms == "あ" * 30 + " " + "い" * 30


def test_forecast_skips_malformed_bulletins():
    place = jma_dialogue.Place("練馬区", "130000", "130010", "東京都")
    day = date(2026, 12, 24)
    instant = datetime(2026, 12, 24, 12, 0, tzinfo=JST)
    data = [
        {"reportDatetime": "not-a-date"},
        "broken",
        {"reportDatetime": "2026-12-24T11:00:00+09:00",
         "timeSeries": [
             {"timeDefines": ["2026-12-24T12:00:00+09:00"],
              "areas": [{"area": {"code": "130010", "name": "東京地方"},
                         "weathers": ["晴れ"]},
                        {"broken": True}]},
             "broken-series",
         ]},
    ]
    found = jma_dialogue.forecast_on(data, place, day, instant)
    assert found["weather"] == "晴れ"


def test_edge_candidate_failure_new_classes():
    assert edge.candidate_failure(
        RuntimeError("net::ERR_TOO_MANY_REDIRECTS")) \
        == "web_redirect_not_followed"
    assert edge.candidate_failure(
        RuntimeError("net::ERR_EMPTY_RESPONSE")) == "web_site_error"
    assert edge.stop_reason(
        "https://www.bing.com/search",
        "<html>Please accept all cookies to continue</html>",
        has_results=False) == "web_edge_consent_wall"
