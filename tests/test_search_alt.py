"""Brave/Mojeek before Bing in the dedicated Edge profile.

Measured on the real machine 2026-12-25: Bing returned unrelated
results to EVA's automated browser (くら寿司 営業時間 公式 ->
Google/知乎, no official page) while answering a person normally.
Brave and Mojeek are tried first, in that order, then Bing, then
the guarded Wikipedia/Wiby chain; the first engine whose pages
carry the asked-for attribute ends the chain.  Whether Brave or
Mojeek also restrict the automated browser is a real-machine
check; these tests pin the order, parsing and pacing.
"""
import asyncio
import json

from eva.research import browser_web as web, edge_search as edge

QUERY = "くら寿司 営業時間 公式"
OFFICIAL = "https://www.example-sushi.co.jp/shop/"
HOURS = "くら寿司の営業時間は午前11時から午後11時までです。" * 4
NO_HOURS = "くら寿司は回転寿司チェーンを運営する会社です。" * 4

BRAVE_RESULTS = """
<html><body>
<div class="snippet ad"><a href="https://ads.example.jp/">広告</a></div>
<div class="snippet" data-type="web">
  <a href="https://www.example-sushi.co.jp/shop/">
    <div class="title">店舗情報 | くら寿司【公式】</div></a>
  <a href="https://www.example-sushi.co.jp/menu/">メニュー</a>
</div>
<div class="snippet" data-type="web">
  <a href="https://ja.wikipedia.org/wiki/%E3%81%8F%E3%82%89%E5%AF%BF%E5%8F%B8">
    <div class="title">くら寿司 - Wikipedia</div></a>
</div>
<a href="https://search.brave.com/search?q=next">次へ</a>
</body></html>
"""

MOJEEK_RESULTS = """
<html><body><ul class="results-standard">
<li class="r1"><a class="title" href="https://www.example-sushi.co.jp/shop/">
  <h2>店舗情報 | くら寿司【公式】</h2></a>
  <p class="s">営業時間の案内</p>
  <a href="https://www.example-sushi.co.jp/menu/">メニュー</a></li>
<li class="r2"><a class="title" href="https://ja.wikipedia.org/wiki/%E3%81%8F%E3%82%89%E5%AF%BF%E5%8F%B8">
  <h2>くら寿司 - Wikipedia</h2></a></li>
</ul><a href="https://www.mojeek.com/search?q=next">次へ</a>
</body></html>
"""


def test_brave_and_mojeek_urls_ask_for_japanese():
    brave = edge.brave_search_url(QUERY)
    assert brave.startswith("https://search.brave.com/search?")
    assert "country=jp" in brave and "search_lang=ja" in brave
    mojeek = edge.mojeek_search_url(QUERY)
    assert mojeek.startswith("https://www.mojeek.com/search?")
    assert "lb=ja" in mojeek


def test_brave_result_links_skip_ads_sitelinks_and_internal():
    links = edge.brave_result_links(BRAVE_RESULTS)
    assert [url for url, _title in links] == [
        OFFICIAL, "https://ja.wikipedia.org/wiki/%E3%81%8F%E3%82%89%E5%AF%BF%E5%8F%B8"]
    assert "公式" in links[0][1]


def test_mojeek_result_links_take_title_anchors_only():
    links = edge.mojeek_result_links(MOJEEK_RESULTS)
    assert [url for url, _title in links] == [
        OFFICIAL, "https://ja.wikipedia.org/wiki/%E3%81%8F%E3%82%89%E5%AF%BF%E5%8F%B8"]
    assert "公式" in links[0][1]


def test_gate_spacing_is_per_engine():
    now = [1000.0]
    gate = edge.EdgeSearchGate(min_interval=12, cooldown=300,
                               clock=lambda: now[0])
    assert gate.acquire("brave") is None
    assert gate.acquire("mojeek") == "web_edge_search_busy"
    gate.release(engine="brave")
    # The next engine in the chain is not blocked by Brave's
    # interval, but Brave itself is paced.
    assert gate.acquire("mojeek") is None
    gate.release("web_search_challenge", engine="mojeek")
    assert gate.acquire("brave") == "web_edge_search_pacing"
    assert gate.acquire("bing") is None
    gate.release(engine="bing")
    now[0] += 60
    assert gate.acquire("mojeek") == "web_edge_search_cooldown"
    assert gate.acquire("brave") is None
    gate.release(engine="brave")


class _Response:
    status = 200


class _Page:
    def __init__(self, pages):
        self.pages = pages
        self.url = "about:blank"
        self.visited = []
        self._current = None

    async def goto(self, url, **_kwargs):
        self.visited.append(url)
        self.url = url
        self._current = self.pages[url]
        return _Response()

    async def wait_for_selector(self, selector, **_kwargs):
        marker = {"div.snippet": "snippet", "a.title": "title",
                  "li.b_algo": "b_algo"}[selector]
        if marker not in self._current[0]:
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


def _run_engine(engine, markup):
    search_url = {"brave": edge.brave_search_url,
                  "mojeek": edge.mojeek_search_url}[engine](QUERY)
    pages = {search_url: (markup, "検索", ""),
             OFFICIAL: ("<html><title>店舗情報</title></html>",
                        "店舗情報 | くら寿司【公式】", HOURS),
             "https://ja.wikipedia.org/wiki/%E3%81%8F%E3%82%89%E5%AF%BF%E5%8F%B8":
                 ("<html><title>くら寿司</title></html>",
                  "くら寿司 - Wikipedia", NO_HOURS)}
    page = _Page(pages)

    async def factory(_profile_dir):
        return _Context(page)

    results = asyncio.run(edge.search(
        QUERY, lambda: True, profile_dir="/scratch/eva-edge-profile",
        gate=edge.EdgeSearchGate(min_interval=0),
        context_factory=factory, engine=engine))
    return results, page


def test_brave_search_reads_official_page_body():
    results, page = _run_engine("brave", BRAVE_RESULTS)
    assert results[0][0] == OFFICIAL
    assert "午前11時" in results[0][2]
    assert page.visited[0].startswith("https://search.brave.com/")


def test_mojeek_search_reads_official_page_body():
    results, page = _run_engine("mojeek", MOJEEK_RESULTS)
    assert results[0][0] == OFFICIAL
    assert "午前11時" in results[0][2]
    assert page.visited[0].startswith("https://www.mojeek.com/")


class _Reader:
    def __init__(self, _permitted):
        self.http = self
        self.seen = []

    async def aclose(self):
        pass

    async def document(self, url):
        self.seen.append(url)
        return "<main>検索ページ</main>"

    async def get(self, url, _media, **_kwargs):
        self.seen.append(url)
        return json.dumps({"query": {"pages": [
            {"pageid": 1, "index": 1, "title": "くら寿司",
             "extract": NO_HOURS}]}}, ensure_ascii=False)


def _discover(engine_results):
    tried = []
    reader = _Reader(lambda: True)

    async def searcher(_query, _permitted, *, profile_dir,
                       on_failure=None, engine="bing"):
        tried.append(engine)
        return engine_results.get(engine, [])

    failures = []
    results = asyncio.run(web.discover(
        web.DUCKDUCKGO, QUERY, lambda: True,
        reader_factory=lambda _p: reader,
        on_failure=lambda host, code: failures.append((host, code)),
        edge_profile_dir="/scratch/eva-edge-profile",
        edge_searcher=searcher))
    return results, tried, failures, reader


def test_chain_stops_at_brave_when_it_answers():
    results, tried, _failures, reader = _discover(
        {"brave": [(OFFICIAL, "店舗情報 | くら寿司【公式】", HOURS)]})
    assert results[0][0] == OFFICIAL
    assert tried == ["brave"]
    assert reader.seen == []  # Wikipedia/Wiby untouched


def test_chain_order_brave_mojeek_bing_then_guarded():
    wiki = ("https://ja.wikipedia.org/wiki/%E3%81%8F%E3%82%89%E5%AF%BF%E5%8F%B8",
            "くら寿司 - Wikipedia", NO_HOURS)
    results, tried, failures, reader = _discover(
        {"brave": [wiki], "mojeek": [],
         "bing": [(OFFICIAL, "店舗情報 | くら寿司【公式】", HOURS)]})
    assert tried == ["brave", "mojeek", "bing"]
    assert results[0][0] == OFFICIAL
    assert ("search.brave.com", "web_no_attribute_page") in failures
    assert reader.seen == []
