"""General Web search: a real Japanese-capable frontend, with fallbacks.

Measured 2026-12-24 with Japanese general queries (product spec, local
facility, official procedure, plain fact): Wiby returned zero result
links for every one, Bing/Yahoo! JAPAN/Brave/Mojeek returned rich
results but their robots.txt disallows automated reading of the search
path, public SearXNG instances mostly answered 429, and DuckDuckGo's
HTML frontend (robots-permitted) answered a bot-check page from the
measurement network.  These tests pin the resulting chain --
DuckDuckGo, then the Japanese Wikipedia API, then Wiby last -- and
that every step's failure reason survives.  They do not prove what
DuckDuckGo returns from the owner's home line; that stays a
real-machine check.
"""
import asyncio
import json

import pytest

from eva.cognition.dialogue_web import _fetch_failure_message
from eva.daily import resolve_input_channels
from eva.research import browser_web as web, public_lane as lane

GOOD = "https://www.iana.org/help/example-domains"
# The candidate body mentions the queried topics, as a page a search
# engine returns for those queries does; a readable page mentioning
# none of the query terms no longer ends the chain (2026-12-24
# library self-check: English quote sites for a Japanese query).
BODY = ("<main>公開ページの本文です。RTX 5060 Ti VRAM、練馬区の図書館、"
        "パスポート更新の手続き、富士山について書かれています。</main>") * 4
DDG_RESULTS = (
    '<a rel="nofollow" class="result__a" '
    'href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.iana.org%2Fhelp%2F'
    'example-domains&amp;rut=abc">Example domains</a>'
    '<a class="result__a" href="https://127.0.0.1/private">refused</a>'
    '<a class="result__snippet" href="//duckduckgo.com/l/?uddg='
    'https%3A%2F%2Fexample.org%2F">snippet, not a result</a>')
DDG_CHALLENGE = '<div class="anomaly-modal">Please verify you are human</div>'
WIKI_JSON = json.dumps({"query": {"pages": [
    {"pageid": 12345, "index": 1, "title": "富士山",
     "extract": "富士山は静岡県と山梨県にまたがる活火山で、標高は3776メートル、"
                "日本で最も高い山です。山頂には浅間大社の奥宮があり、"
                "古くから信仰の対象として親しまれてきました。"}]}},
    ensure_ascii=False)


def test_default_frontend_is_duckduckgo_chain_with_wiby_last():
    providers, frontend = resolve_input_channels()
    assert frontend == web.DUCKDUCKGO == lane.DEFAULT_WEB_FRONTEND
    assert web.DEFAULT_SEARCH_CHAIN == (web.DUCKDUCKGO, "wikipedia-ja", web.WIBY)
    assert web.search_url(web.DUCKDUCKGO, "富士山 高さ") == (
        "https://html.duckduckgo.com/html/?q=%E5%AF%8C%E5%A3%AB%E5%B1%B1+"
        "%E9%AB%98%E3%81%95&kl=jp-jp")
    for endpoint in ("https://html.duckduckgo.com/lite/",
                     "https://duckduckgo.com/html/",
                     "https://html.duckduckgo.com/html/?q=x"):
        with pytest.raises(ValueError):
            web.search_url(endpoint, "富士山 高さ")


def test_duckduckgo_links_unwrap_redirect_and_drop_private():
    assert web.duckduckgo_result_links(DDG_RESULTS) == [GOOD]
    with pytest.raises(web.WebStopped, match="web_search_challenge"):
        web.duckduckgo_result_links(DDG_CHALLENGE)
    assert web.duckduckgo_result_links("<p>no results</p>") == []


class FakeBrowser:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        pass

    async def read(self, markup, *, searching):
        if searching:
            return [GOOD]
        return ["公開ページ", markup]


class ChainReader:
    """Search pages by host; records every URL it was asked for."""

    def __init__(self, permitted, ddg=DDG_RESULTS, wiki=WIKI_JSON):
        self.permitted = permitted
        self.ddg = ddg
        self.wiki = wiki
        self.seen = []
        self.http = self

    async def aclose(self):
        pass

    async def document(self, url):
        assert self.permitted()
        self.seen.append(url)
        if url.startswith(web.DUCKDUCKGO):
            if isinstance(self.ddg, Exception):
                raise self.ddg
            return self.ddg
        return BODY

    async def get(self, url, media, **_kwargs):
        assert self.permitted()
        self.seen.append(url)
        if isinstance(self.wiki, Exception):
            raise self.wiki
        return self.wiki


def run_discover(reader, frontend=web.DUCKDUCKGO, query="富士山 高さ",
                 permitted=lambda: True):
    failures = []
    results = asyncio.run(web.discover(
        frontend, query, permitted,
        reader_factory=lambda _p: reader, browser_factory=FakeBrowser,
        on_failure=lambda host, code: failures.append((host, code))))
    return results, failures


@pytest.mark.parametrize("query", [
    "RTX 5060 Ti VRAM 容量",          # product specification
    "練馬区 図書館 開館時間",          # local facility
    "パスポート 更新 手続き 必要書類",  # official procedure
    "富士山 高さ",                     # plain fact
])
def test_japanese_general_query_reaches_duckduckgo_first(query):
    reader = ChainReader(lambda: True)
    results, failures = run_discover(reader, query=query)
    assert [row[0] for row in results] == [GOOD]
    assert reader.seen[0].startswith(web.DUCKDUCKGO + "?q=")
    assert "kl=jp-jp" in reader.seen[0]
    # The Wikipedia step is a fallback, not a parallel second opinion.
    assert not any("ja.wikipedia.org" in url for url in reader.seen)


def test_challenged_duckduckgo_falls_back_to_japanese_wikipedia():
    reader = ChainReader(lambda: True, ddg=DDG_CHALLENGE)
    results, failures = run_discover(reader)
    assert results and results[0][1] == "富士山"
    assert results[0][0] == "https://ja.wikipedia.org/?curid=12345"
    assert ("html.duckduckgo.com", "web_search_challenge") in failures
    message = _fetch_failure_message(failures)
    assert "自動アクセスの確認" in message


def test_empty_steps_fall_through_to_wiby_last():
    reader = ChainReader(lambda: True, ddg="<p>no results</p>",
                         wiki=json.dumps({"query": {"pages": []}}))
    results, failures = run_discover(reader)
    assert [row[0] for row in results] == [GOOD]
    assert any(url.startswith(web.WIBY) for url in reader.seen)
    assert ("html.duckduckgo.com", "web_search_no_results") in failures
    assert ("ja.wikipedia.org", "web_search_no_results") in failures


def test_all_steps_failing_reports_each_reason():
    reader = ChainReader(lambda: True, ddg=DDG_CHALLENGE,
                         wiki=json.dumps({"query": {"pages": []}}))
    # Wiby search page returns BODY with no result links for FakeBrowser
    # only when searching; make its candidates unreadable instead.
    class ShortBody(ChainReader):
        async def document(self, url):
            if url == GOOD:
                self.seen.append(url)
                return "<main>short</main>"
            return await super().document(url)

    reader = ShortBody(lambda: True, ddg=DDG_CHALLENGE,
                       wiki=json.dumps({"query": {"pages": []}}))
    with pytest.raises(web.WebStopped, match="web_search_challenge"):
        run_discover(reader)


def test_owner_named_wiby_stays_single_frontend():
    reader = ChainReader(lambda: True)
    results, _failures = run_discover(reader, frontend=web.WIBY)
    assert [row[0] for row in results] == [GOOD]
    assert reader.seen[0].startswith(web.WIBY + "?q=")
    assert not any("duckduckgo" in url or "wikipedia" in url
                   for url in reader.seen)


def test_revocation_stops_the_chain():
    grant = True

    class Revoking(ChainReader):
        async def document(self, url):
            nonlocal grant
            grant = False
            return DDG_CHALLENGE

    reader = Revoking(lambda: grant)
    with pytest.raises(PermissionError):
        run_discover(reader, permitted=lambda: grant)
    assert not any("wikipedia" in url for url in reader.seen)
