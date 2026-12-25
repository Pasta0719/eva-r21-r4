"""Search like a person: official page first, keep reading.

Measured on the real machine 2026-12-25: asked for くら寿司の営業時間,
EVA read only the Wikipedia company article and could not answer.
The hours live on the operator's own store page.  A person opens
the official/store page before the encyclopedia, keeps opening
candidates while none carries the asked-for attribute, tries the
next search source when one step's pages do not answer, and puts
公式 in the first search shape for an operational question --
only the first shape reaches Bing inside the Edge gate's interval.
These tests pin that flow with fixtures; what Bing returns from
the owner's line stays a real-machine check.
"""
import asyncio
import json

from eva.cognition import dialogue_web as lookup
from eva.research import browser_web as web, edge_search as edge

QUERY = "くら寿司 営業時間"
WIKI = ("https://ja.wikipedia.org/wiki/くら寿司", "くら寿司 - Wikipedia")
OFFICIAL = ("https://www.example-sushi.co.jp/shop/",
            "店舗情報 | くら寿司【公式】")
NO_HOURS = "くら寿司は回転寿司チェーンを運営する会社です。" * 4
HOURS = "くら寿司の営業時間は午前11時から午後11時までです。" * 4


def test_operational_query_ranks_operator_page_before_encyclopedia():
    links = [WIKI,
             ("https://example.net/kurasushi", "くら寿司の評判"),
             OFFICIAL]
    ranked = edge.rank_candidates(links, QUERY)
    assert ranked[0] == OFFICIAL
    assert ranked[-1] == WIKI


def test_plain_fact_query_keeps_encyclopedia_reachable():
    links = [("https://ja.wikipedia.org/wiki/富士山", "富士山 高さ - Wikipedia"),
             ("https://example.net/fuji", "富士山の写真")]
    ranked = edge.rank_candidates(links, "富士山 高さ")
    assert ranked[0][0].endswith("wikipedia.org/wiki/富士山")


def test_search_variants_official_first_for_operational():
    variants = lookup._search_variants(QUERY)
    assert variants[0] == "くら寿司 営業時間 公式"
    assert "くら寿司 営業時間" in variants
    assert "くら寿司 店舗情報" in variants


def test_search_variants_plain_first_for_general():
    variants = lookup._search_variants("富士山 高さ")
    assert variants[0] == "富士山 高さ"
    assert variants[-1] == "富士山 高さ 公式"


def test_search_variants_current_unchanged():
    variants = lookup._search_variants(
        "今日のニュース 見出し 2026年12月25日", current=True)
    assert variants[0].startswith("今日のニュース")
    assert all("公式" not in variant for variant in variants)


class _Response:
    status = 200


class _Page:
    """url -> (markup, title, excerpt), as in test_edge_web_search."""

    def __init__(self, pages):
        self.pages = pages
        self.url = "about:blank"
        self.visited = []
        self._current = None

    async def goto(self, url, **_kwargs):
        self.visited.append(url)
        markup, title, excerpt = self.pages[url]
        self.url = url
        self._current = (markup, title, excerpt)
        return _Response()

    async def wait_for_selector(self, _selector, **_kwargs):
        if "b_algo" not in self._current[0]:
            raise TimeoutError("no results")

    async def content(self):
        return self._current[0]

    async def evaluate(self, _script):
        return [self._current[1], self._current[2]]


class _Context:
    def __init__(self, page):
        self.pages = [page]

    async def route(self, _pattern, _handler):
        pass

    async def new_page(self):
        return self.pages[0]

    async def close(self):
        pass


def test_edge_search_reads_past_cap_until_attribute_found():
    # Six distinct hosts; only the fifth read page carries hours.
    # The old cap stopped at four readable pages and never reached
    # it.  Titles carry no attribute word, so ranking keeps Bing
    # order and the reading itself has to continue.
    hosts = [f"https://host{i}.example.jp/page" for i in range(6)]
    items = "".join(
        f'<li class="b_algo"><h2><a href="{url}">くら寿司 案内{i}</a></h2></li>'
        for i, url in enumerate(hosts))
    markup = f"<html><body><ol id='b_results'>{items}</ol></body></html>"
    pages = {edge.bing_search_url(QUERY): (markup, "検索", "")}
    for i, url in enumerate(hosts):
        pages[url] = ("<html><title>案内</title></html>",
                      f"くら寿司 案内{i}",
                      HOURS if i == 4 else NO_HOURS)
    page = _Page(pages)
    context = _Context(page)

    async def factory(_profile_dir):
        return context

    results = asyncio.run(edge.search(
        QUERY, lambda: True, profile_dir="/scratch/eva-edge-profile",
        gate=edge.EdgeSearchGate(min_interval=0),
        context_factory=factory))
    assert results[0][0] == hosts[4]
    assert "午前11時" in results[0][2]
    assert len(results) <= edge.MAX_RESULTS
    assert hosts[4] in page.visited


class _ChainReader:
    def __init__(self, wiki_extract):
        self.seen = []
        self.http = self
        self.wiki_extract = wiki_extract

    async def aclose(self):
        pass

    async def document(self, url):
        self.seen.append(url)
        return "<main>検索ページ</main>"

    async def get(self, url, _media, **_kwargs):
        self.seen.append(url)
        return json.dumps({"query": {"pages": [
            {"pageid": 1, "index": 1, "title": "くら寿司",
             "extract": self.wiki_extract}]}}, ensure_ascii=False)


class _WibyBrowser:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        pass

    async def read(self, markup, *, searching):
        if searching:
            return [OFFICIAL[0]]
        return [OFFICIAL[1], HOURS]


def _discover(reader, edge_results):
    async def searcher(_query, _permitted, *, profile_dir,
                       on_failure=None, engine="bing"):
        return edge_results

    failures = []
    results = asyncio.run(web.discover(
        web.DUCKDUCKGO, QUERY, lambda: True,
        reader_factory=lambda _p: reader,
        browser_factory=_WibyBrowser,
        on_failure=lambda host, code: failures.append((host, code)),
        edge_profile_dir="/scratch/eva-edge-profile",
        edge_searcher=searcher))
    return results, failures


def test_chain_continues_when_pages_lack_the_attribute():
    # Bing read only the encyclopedia article (no hours); the
    # Wikipedia step also has no hours; Wiby must still get its
    # turn, and the operator page it finds leads the results.
    reader = _ChainReader(NO_HOURS)
    results, failures = _discover(
        reader, [(WIKI[0], WIKI[1], NO_HOURS)])
    assert results[0][0] == OFFICIAL[0]
    assert any(url.startswith(web.WIBY) for url in reader.seen)
    assert ("www.bing.com", "web_no_attribute_page") in failures


def test_chain_keeps_material_when_no_step_answers():
    reader = _ChainReader(NO_HOURS)

    class EmptyBrowser(_WibyBrowser):
        async def read(self, markup, *, searching):
            return [] if searching else [OFFICIAL[1], HOURS]

    async def searcher(_query, _permitted, *, profile_dir,
                       on_failure=None, engine="bing"):
        return [(WIKI[0], WIKI[1], NO_HOURS)]

    results = asyncio.run(web.discover(
        web.DUCKDUCKGO, QUERY, lambda: True,
        reader_factory=lambda _p: reader,
        browser_factory=EmptyBrowser,
        edge_profile_dir="/scratch/eva-edge-profile",
        edge_searcher=searcher))
    # Nothing answered, but the material read is not discarded.
    assert results and results[0][0] == WIKI[0]


def test_frontend_reads_past_four_until_attribute_found():
    hosts = [f"https://host{i}.example.jp/page" for i in range(6)]

    class Reader:
        def __init__(self, _permitted):
            self.http = self

        async def aclose(self):
            pass

        async def document(self, url):
            if url.startswith(web.WIBY):
                return "<main>検索ページ</main>"
            index = hosts.index(url)
            return HOURS if index == 4 else NO_HOURS

    class Browser:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

        async def read(self, markup, *, searching):
            if searching:
                return hosts
            return ["くら寿司 案内", markup]

    results = asyncio.run(web.discover(
        web.WIBY, QUERY, lambda: True,
        reader_factory=Reader, browser_factory=Browser))
    assert results[0][0] == hosts[4]
    assert len(results) <= 4
