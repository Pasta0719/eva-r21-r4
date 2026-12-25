"""Library self-check failure, 2026-12-24 (real machine).

Question 練馬区の図書館の開館時間を教えて, answer empty, route
no_route; the trace's candidate failures were English quote sites
(brainyquote.com restricted, quoterism.com timeout) and
web_no_relevant_page.  Three general causes, pinned here:

- a search-chain step returning readable pages that never mention
  the query ended the chain, so the Japanese Wikipedia step behind
  it never ran for that variant (obtained is not relevant);
- the Bing URL pinned language/country but not the ja-JP market a
  Japanese browser sends, leaving global English ranking in play;
- 教えて about a public attribute （開館時間） was not an explicit
  investigation, so a failed lookup returned None (empty answer,
  no_route) instead of the failure reason.

Plus the municipal official-name paraphrase （練馬区立図書館） as a
search variant, the name the official page titles itself with.
"""
import asyncio
import json
from types import SimpleNamespace

from eva.cognition import dialogue_web as lookup
from eva.research import browser_web as web, edge_search as edge

LIBRARY_BODY = (
    "練馬区立図書館の開館時間は平日午前9時から午後8時までです。"
    "光が丘図書館・練馬図書館・石神井図書館は午前9時から午後8時、"
    "貫井図書館・春日町図書館は午前9時から午後9時です。") * 3
QUOTE_BODY = (
    "A library is a place where books are kept for reading. "
    "Famous quotations about libraries, reading and books, "
    "collected from authors and thinkers. ") * 4


class _WikiReader:
    def __init__(self, permitted):
        self.permitted = permitted
        self.http = self
        self.seen = []

    async def aclose(self):
        pass

    async def get(self, url, media, **_kwargs):
        self.seen.append(url)
        return json.dumps({"query": {"pages": [
            {"pageid": 999, "index": 1, "title": "練馬区立図書館",
             "extract": LIBRARY_BODY}]}}, ensure_ascii=False)


def test_irrelevant_readable_pages_do_not_end_the_chain():
    reader = _WikiReader(lambda: True)
    failures = []

    async def quote_searcher(query, permitted, *, profile_dir,
                             on_failure=None, engine="bing"):
        # The real-machine shape: readable English quote pages for
        # a Japanese facility question, plus their failures.
        if on_failure:
            on_failure("www.brainyquote.com", "web_access_restricted")
            on_failure("www.quoterism.com", "web_candidate_timeout")
        return [("https://www.quoterism.com/library-quotes",
                 "Library Quotes", QUOTE_BODY)]

    results = asyncio.run(web.discover(
        web.DUCKDUCKGO, "練馬区 図書館 開館時間", lambda: True,
        reader_factory=lambda _p: reader,
        on_failure=lambda host, code: failures.append((host, code)),
        edge_profile_dir="/scratch/eva-edge-profile",
        edge_searcher=quote_searcher))
    # The Wikipedia step behind the irrelevant step still ran, and
    # its relevant page is the result -- not the quote page.
    assert [row[1] for row in results] == ["練馬区立図書館"]
    assert any("ja.wikipedia.org" in url for url in reader.seen)
    assert ("www.bing.com", "web_no_relevant_page") in failures
    assert ("www.brainyquote.com", "web_access_restricted") in failures


def test_relevant_pages_still_end_the_chain():
    reader = _WikiReader(lambda: True)

    async def searcher(query, permitted, *, profile_dir,
                       on_failure=None, engine="bing"):
        return [("https://www.lib.example.jp/hours",
                 "利用案内 | 練馬区立図書館", LIBRARY_BODY)]

    results = asyncio.run(web.discover(
        web.DUCKDUCKGO, "練馬区 図書館 開館時間", lambda: True,
        reader_factory=lambda _p: reader,
        edge_profile_dir="/scratch/eva-edge-profile",
        edge_searcher=searcher))
    assert [row[0] for row in results] == [
        "https://www.lib.example.jp/hours"]
    assert reader.seen == []


def test_bing_url_pins_the_japanese_market():
    url = edge.bing_search_url("練馬区 図書館 開館時間")
    assert "mkt=ja-JP" in url
    assert "setlang=ja" in url and "cc=JP" in url


def _app(router=None):
    return SimpleNamespace(
        daily=SimpleNamespace(web_frontend=web.DUCKDUCKGO,
                              protected_training=None),
        router=router, scratch="/scratch", closed=False,
        store=SimpleNamespace(
            get=lambda *a, **k: {"enabled": True},
            rows=lambda *a, **k: []))


class _Trace:
    def stage(self, *args, **kwargs):
        pass


def test_official_name_variant_and_failure_reason(monkeypatch):
    searched = []

    async def discover(frontend, terms, allowed, **_kwargs):
        searched.append(terms)
        return []

    monkeypatch.setattr(lookup.browser_web, "discover", discover)
    result = asyncio.run(lookup._investigate(
        _app(), "練馬区の図書館の開館時間を教えて", "turn", _Trace(),
        lambda: True, {}, "", False))
    # The municipal official name is tried as a variant.
    assert "練馬区立図書館 開館時間" in searched
    # 教えて + 開館時間 is explicit: the failure is reported with
    # its reason, never an empty no_route answer.
    assert result is not None
    answer, route = result
    assert route == "public_lookup_unavailable"
    assert answer and "練馬区 図書館 開館時間" in answer


def test_general_teach_me_keeps_conversation_fallback(monkeypatch):
    async def discover(frontend, terms, allowed, **_kwargs):
        return []

    monkeypatch.setattr(lookup.browser_web, "discover", discover)
    result = asyncio.run(lookup._investigate(
        _app(), "富士山の高さを教えて", "turn", _Trace(),
        lambda: True, {}, "", False))
    # No public attribute: a failed lookup still falls back to the
    # conversation instead of ending in a failure notice.
    assert result is None
