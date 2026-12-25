"""Conversation search through the dedicated Edge profile (Bing).

The owner asked for a free search as broad as a person searching in
a browser: no paid API, no API key, no self-hosted SearXNG for now.
These tests pin the resulting route with fixtures only -- result
parsing (including Bing's ck/a wrappers), reading candidate page
bodies instead of snippets, stopping on human-check / login / 429,
the in-process frequency cap, and falling back to the guarded
Wikipedia/Wiby chain.  What Bing actually returns from the owner's
home line, and whether headless Edge on the dedicated profile is
challenged there, stays a real-machine check.
"""
import asyncio
import base64
import json

import pytest

from eva.cognition import dialogue_web as lookup
from eva.research import browser_web as web, edge_search as edge


def _ck(target):
    token = base64.urlsafe_b64encode(target.encode()).decode().rstrip("=")
    return f"https://www.bing.com/ck/a?!&amp;&amp;p=abc&amp;u=a1{token}&amp;ntb=1"


BING_RESULTS = f"""
<html><head><title>練馬区 図書館 開館時間 - 検索</title></head><body>
<ol id="b_results">
<li class="b_ad"><h2><a href="https://ads.example.com/click">広告</a></h2></li>
<li class="b_algo"><h2><a href="https://www.lib.example.jp/hours">練馬区立図書館 開館時間</a></h2>
  <p>検索結果の断片だけでは答えないためのスニペット。</p></li>
<li class="b_algo"><h2><a href="{_ck('https://museum.example.org/visit')}">博物館 ご案内</a></h2></li>
<li class="b_algo"><h2><a href="https://www.lib.example.jp/other">同じホストの別ページ</a></h2></li>
<li class="b_algo"><h2><a href="https://127.0.0.1/private">非公開</a></h2></li>
<li class="b_algo"><h2><a href="https://www.bing.com/search?q=related">関連検索</a></h2></li>
<li class="b_algo"><h2><a href="https://members.example.net/login">会員ログイン</a></h2></li>
<li class="b_algo"><h2><a href="https://city.example.edu/library">市の図書館案内</a></h2></li>
</ol></body></html>
"""

BODY = "開館時間は午前9時から午後8時までです。休館日は月曜日です。" * 4


class FakeResponse:
    def __init__(self, status=200):
        self.status = status


class FakePage:
    """url -> (status, final_url, markup, title, excerpt)"""

    def __init__(self, pages):
        self.pages = pages
        self.url = "about:blank"
        self.visited = []
        self._current = None

    async def goto(self, url, **_kwargs):
        self.visited.append(url)
        status, final, markup, title, excerpt = self.pages[url]
        self.url = final
        self._current = (markup, title, excerpt)
        return FakeResponse(status)

    async def wait_for_selector(self, _selector, **_kwargs):
        if "b_algo" not in self._current[0]:
            raise TimeoutError("no results")

    async def wait_for_load_state(self, *_args, **_kwargs):
        pass

    async def content(self):
        return self._current[0]

    async def evaluate(self, _script):
        return [self._current[1], self._current[2]]


class FakeContext:
    def __init__(self, page):
        self.pages = [page]
        self.route_handler = None
        self.closed = False

    async def route(self, _pattern, handler):
        self.route_handler = handler

    async def new_page(self):
        return self.pages[0]

    async def close(self):
        self.closed = True


def make_search(pages, *, gate=None):
    page = FakePage(pages)
    context = FakeContext(page)
    profiles = []

    async def factory(profile_dir):
        profiles.append(profile_dir)
        return context

    failures = []
    return page, context, profiles, failures, factory, (
        gate or edge.EdgeSearchGate(min_interval=0))


def run_search(pages, query="練馬区 図書館 開館時間", gate=None):
    page, context, profiles, failures, factory, gate = make_search(
        pages, gate=gate)
    results = asyncio.run(edge.search(
        query, lambda: True, profile_dir="/scratch/eva-edge-profile",
        on_failure=lambda host, code: failures.append((host, code)),
        gate=gate, context_factory=factory))
    return results, failures, page, context, profiles


def candidate_pages(search_markup=BING_RESULTS, search_status=200,
                    search_final=None):
    search_url = edge.bing_search_url("練馬区 図書館 開館時間")
    return {
        search_url: (search_status, search_final or search_url,
                     search_markup, "検索", ""),
        "https://www.lib.example.jp/hours": (
            200, "https://www.lib.example.jp/hours",
            "<html><title>開館時間</title><main>本文</main></html>",
            "練馬区立図書館 開館時間", BODY),
        "https://museum.example.org/visit": (
            200, "https://museum.example.org/visit",
            "<html><title>ご案内</title></html>", "博物館 ご案内", BODY),
        "https://members.example.net/login": (
            200, "https://members.example.net/login",
            "<html><title>ログイン</title>"
            "<input type='password'></html>", "ログイン", BODY),
        "https://city.example.edu/library": (
            200, "https://city.example.edu/library",
            "<html><title>図書館案内</title></html>", "市の図書館案内", BODY),
    }


def test_bing_links_unwrap_ck_and_drop_ads_private_internal():
    links = edge.bing_result_links(BING_RESULTS)
    assert [url for url, _title in links] == [
        "https://www.lib.example.jp/hours",
        "https://museum.example.org/visit",
        "https://www.lib.example.jp/other",
        "https://members.example.net/login",
        "https://city.example.edu/library",
    ]
    assert links[0][1] == "練馬区立図書館 開館時間"
    assert edge.bing_search_url("富士山 高さ").startswith(
        "https://www.bing.com/search?q=")
    assert "setlang=ja" in edge.bing_search_url("富士山 高さ")


def test_edge_search_reads_candidate_bodies_distinct_hosts():
    results, failures, page, context, profiles = run_search(candidate_pages())
    # Page bodies, not the result snippet; same-host second result
    # skipped; the login candidate skipped with its reason recorded.
    # Ranked reading order: title-matching pages ahead of a page
    # whose title never mentions the query (museum), whatever
    # order Bing listed them in.
    assert [row[0] for row in results] == [
        "https://www.lib.example.jp/hours",
        "https://city.example.edu/library",
        "https://museum.example.org/visit",
    ]
    assert all("午前9時" in row[2] for row in results)
    assert all("スニペット" not in row[2] for row in results)
    assert ("members.example.net", "web_login_required") in failures
    assert profiles == ["/scratch/eva-edge-profile"]
    assert context.closed and context.route_handler is not None
    # One Bing query for the whole investigation.
    assert sum("bing.com/search" in url for url in page.visited) == 1


def test_edge_search_stops_on_challenge_and_cools_down():
    gate = edge.EdgeSearchGate(min_interval=0)
    challenge = ("<html><title>最後のステップ</title>"
                 "Please verify you are human. captcha</html>")
    with pytest.raises(web.WebStopped, match="web_search_challenge"):
        run_search(candidate_pages(search_markup=challenge), gate=gate)
    # Stopped means stopped: the next investigation inside the
    # cooldown does not knock on Bing again.
    with pytest.raises(ValueError, match="web_edge_search_cooldown"):
        run_search(candidate_pages(), gate=gate)


def test_edge_search_stops_on_login_and_429():
    with pytest.raises(web.WebStopped, match="web_login_required"):
        run_search(candidate_pages(
            search_final="https://login.example.com/oauth2/authorize"))
    with pytest.raises(web.WebStopped, match="web_edge_rate_limited"):
        run_search(candidate_pages(search_status=429))
    with pytest.raises(web.WebStopped, match="web_access_restricted"):
        run_search(candidate_pages(search_status=403))


def test_stop_reason_ignores_pages_about_captcha_or_with_login_form():
    # A result list about CAPTCHAs is readable; so is a public page
    # that merely carries a sign-in form in its header.
    assert edge.stop_reason(
        "https://www.bing.com/search?q=captcha",
        "<title>captcha とは</title>verify you are human",
        has_results=True) is None
    assert edge.stop_reason(
        "https://shop.example.jp/item",
        "<title>商品ページ</title><input type='password'>",
        has_results=True) is None
    assert edge.stop_reason(
        "https://shop.example.jp/mypage",
        "<title>ログイン</title><input type='password'>",
        has_results=True) == "web_login_required"


def test_gate_pacing_busy_and_cooldown():
    now = [1000.0]
    gate = edge.EdgeSearchGate(min_interval=12, cooldown=300,
                               clock=lambda: now[0])
    assert gate.acquire() is None
    assert gate.acquire() == "web_edge_search_busy"
    gate.release()
    now[0] += 5  # a paraphrase variant seconds later
    assert gate.acquire() == "web_edge_search_pacing"
    now[0] += 8
    assert gate.acquire() is None
    gate.release("web_search_challenge")
    now[0] += 60
    assert gate.acquire() == "web_edge_search_cooldown"
    now[0] += 300
    assert gate.acquire() is None
    gate.release()


def test_request_guard_blocks_local_and_private():
    assert edge._request_allowed("https://www.example.jp/app.js")
    assert edge._request_allowed("data:image/png;base64,xx")
    for url in ("http://127.0.0.1/admin", "https://192.168.1.1/",
                "https://localhost/x", "https://printer.local/",
                "file:///etc/passwd", "https://[::1]/"):
        assert not edge._request_allowed(url), url


WIKI_JSON = json.dumps({"query": {"pages": [
    {"pageid": 12345, "index": 1, "title": "富士山",
     "extract": "富士山は静岡県と山梨県にまたがる活火山で、標高は3776メートル、"
                "日本で最も高い山です。山頂には浅間大社の奥宮があり、"
                "古くから信仰の対象として親しまれてきました。"}]}},
    ensure_ascii=False)


class FallbackReader:
    def __init__(self, permitted):
        self.permitted = permitted
        self.seen = []
        self.http = self

    async def aclose(self):
        pass

    async def document(self, url):
        self.seen.append(url)
        return "<main>本文です。</main>" * 10

    async def get(self, url, media, **_kwargs):
        self.seen.append(url)
        return WIKI_JSON


def run_discover(edge_searcher, frontend=web.DUCKDUCKGO):
    reader = FallbackReader(lambda: True)
    failures = []
    results = asyncio.run(web.discover(
        frontend, "富士山 高さ", lambda: True,
        reader_factory=lambda _p: reader,
        on_failure=lambda host, code: failures.append((host, code)),
        edge_profile_dir="/scratch/eva-edge-profile",
        edge_searcher=edge_searcher))
    return results, failures, reader


def test_discover_edge_is_main_route_and_skips_fallback():
    async def searcher(query, permitted, *, profile_dir, on_failure=None, engine="bing"):
        assert profile_dir == "/scratch/eva-edge-profile"
        return [("https://www.example.jp/fuji", "富士山", BODY)]

    results, failures, reader = run_discover(searcher)
    assert [row[0] for row in results] == ["https://www.example.jp/fuji"]
    assert reader.seen == []  # Wikipedia/Wiby not touched


@pytest.mark.parametrize("error,code", [
    (web.WebStopped("web_search_challenge"), "web_search_challenge"),
    (web.WebStopped("web_edge_rate_limited"), "web_edge_rate_limited"),
    (ValueError("web_edge_search_pacing"), "web_edge_search_pacing"),
    (ValueError("web_edge_profile_busy"), "web_edge_profile_busy"),
])
def test_discover_falls_back_to_wikipedia_when_edge_stops(error, code):
    async def searcher(query, permitted, *, profile_dir, on_failure=None, engine="bing"):
        raise error

    results, failures, reader = run_discover(searcher)
    assert results and results[0][1] == "富士山"
    assert ("www.bing.com", code) in failures
    assert any("ja.wikipedia.org" in url for url in reader.seen)
    # DuckDuckGo is not in the Edge chain: it bot-checks even from
    # the owner's home line, so it would only add a failure reason.
    assert not any("duckduckgo" in url for url in reader.seen)


def test_discover_owner_named_frontend_ignores_edge_profile():
    async def searcher(*_args, **_kwargs):
        raise AssertionError("edge route must not run")

    reader = FallbackReader(lambda: True)

    class FakeBrowser:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

        async def read(self, markup, *, searching):
            if searching:
                return ["https://www.iana.org/help/example-domains"]
            return ["公開ページ", markup]

    results = asyncio.run(web.discover(
        web.WIBY, "富士山 高さ", lambda: True,
        reader_factory=lambda _p: reader, browser_factory=FakeBrowser,
        edge_profile_dir="/scratch/eva-edge-profile",
        edge_searcher=searcher))
    assert results and reader.seen[0].startswith(web.WIBY)


def test_dialogue_web_passes_dedicated_profile(monkeypatch, tmp_path):
    async def run():
        seen = {}

        async def discover(frontend, terms, allowed, **kwargs):
            seen.update(kwargs)
            seen["terms"] = terms
            return [("https://www.example.jp/fuji", "富士山",
                     "富士山の高さは3776メートルです。" * 6)]

        monkeypatch.setattr(lookup.browser_web, "discover", discover)

        class Router:
            async def generate(self, request):
                return {"answer": "3776メートルです。",
                        "evidence": [{"source": 1,
                                      "quote": "富士山の高さは3776メートルです。"}]}, "model"

        class Daily:
            web_frontend = web.DUCKDUCKGO

        class App:
            daily = Daily()
            router = Router()
            scratch = tmp_path / "experiments"

        class Trace:
            def stage(self, *_args, **_kwargs):
                pass

        provenance = {}
        answer, _route = await lookup._web(
            App(), "富士山の高さは？", "富士山 高さ", "turn", Trace(),
            lambda: True, provenance, explicit=True, current=False)
        assert "3776" in answer
        assert seen["edge_profile_dir"] == str(
            tmp_path / "experiments") + "/eva-edge-profile"

    asyncio.run(run())


def test_failure_reasons_have_plain_language():
    for code in ("web_login_required", "web_edge_rate_limited",
                 "web_edge_search_pacing", "web_edge_search_busy",
                 "web_edge_search_cooldown", "web_edge_profile_busy",
                 "web_edge_start_failed", "web_edge_no_results",
                 "web_edge_timeout", "web_edge_search_failed"):
        message = lookup._fetch_failure_message([("www.bing.com", code)])
        assert "候補のページを取得できませんでした" not in message, code


def test_library_terms_and_relevance_reach_the_official_page():
    # 2026-12-24 13:13 real machine: the guessed reading was right,
    # but the answer presented 東京都立図書館 / 練馬区立美術館 /
    # 杉並区立図書館 from Wikipedia.  The compound 練馬区の図書館
    # never appears on the official 練馬区立図書館 page, so the
    # exact-phrase relevance check filtered the official page out
    # while Wikipedia bodies containing the phrase stayed.
    terms = lookup.search_terms("練馬区の図書館の開館時間を教えて欲しい。")
    assert terms == "練馬区 図書館 開館時間"
    pages = [
        ("https://www.lib.example.jp/hours", "練馬区立図書館 開館時間",
         "練馬区立図書館の開館時間は午前9時から午後8時までです。" * 4),
        ("https://ja.wikipedia.org/wiki/tokyo-lib", "東京都立図書館",
         "東京都立図書館は都立の図書館である。練馬区の図書館とも連携する。"
         "開館時間は午前10時からである。" * 2),
        ("https://ja.wikipedia.org/wiki/nerima-museum", "練馬区立美術館",
         "練馬区立美術館は練馬区の美術館である。開館時間は午前10時から。" * 2),
        ("https://ja.wikipedia.org/wiki/suginami-lib", "杉並区立図書館",
         "杉並区立図書館は杉並区の図書館である。練馬区の図書館と隣接する区にある。"
         "開館時間は午前9時からである。" * 2),
    ]
    kept = lookup._relevant_pages(pages, terms)
    assert [title for _url, title, _body in kept] == ["練馬区立図書館 開館時間"]
    # The old compound terms judge the same way.
    kept = lookup._relevant_pages(pages, "練馬区の図書館 開館時間")
    assert [title for _url, title, _body in kept] == ["練馬区立図書館 開館時間"]


def test_edge_failure_reason_is_not_pushed_out_by_fallback_reasons():
    failures = [(None, "web_no_relevant_page"),
                ("ja.wikipedia.org", "web_search_no_results"),
                ("www.bing.com", "web_edge_search_pacing"),
                (None, "web_page_too_short")]
    message = lookup._fetch_failure_message(failures)
    assert "間隔を空けています" in message


def test_edge_timeout_is_named_and_falls_back():
    class SlowPage(FakePage):
        async def goto(self, url, **_kwargs):
            raise TimeoutError("navigation timeout")

    page = SlowPage({})
    context = FakeContext(page)

    async def factory(profile_dir):
        return context

    failures = []
    with pytest.raises(ValueError, match="web_edge_timeout"):
        asyncio.run(edge.search(
            "練馬区 図書館 開館時間", lambda: True,
            profile_dir="/scratch/eva-edge-profile",
            on_failure=lambda host, code: failures.append((host, code)),
            gate=edge.EdgeSearchGate(min_interval=0),
            context_factory=factory))
    assert context.closed


def test_edge_no_results_names_the_edge_route():
    results, failures, _page, _context, _profiles = run_search(
        candidate_pages(search_markup="<html><title>検索</title></html>"))
    assert results == []
    assert ("www.bing.com", "web_edge_results_unparsed") in failures


def _pages_with(extra_links, extra_pages):
    markup = BING_RESULTS.replace(
        "</ol>", extra_links + "</ol>")
    pages = candidate_pages(search_markup=markup)
    pages.update(extra_pages)
    return pages


def test_http_official_candidate_is_read():
    # Municipal/library official pages are often HTTP-only; the
    # HTTPS-only rule silently removed them from the candidates.
    pages = _pages_with(
        '<li class="b_algo"><h2>'
        '<a href="http://www.city-lib.example.jp/guide">市立図書館</a>'
        "</h2></li>",
        {"http://www.city-lib.example.jp/guide": (
            200, "http://www.city-lib.example.jp/guide",
            "<html><title>市立図書館</title></html>",
            "市立図書館 開館時間", BODY)})
    results, _failures, _page, _context, _profiles = run_search(pages)
    assert "http://www.city-lib.example.jp/guide" in [
        row[0] for row in results]
    assert edge.candidate_url("http://127.0.0.1/admin") is None
    assert edge.candidate_url("https://user@example.jp/") is None


def test_candidate_timeout_is_named_and_next_candidate_reads():
    pages = candidate_pages()

    class FlakyPage(FakePage):
        async def goto(self, url, **kwargs):
            if "lib.example.jp" in url:
                raise TimeoutError("page.goto: Timeout 10000ms exceeded")
            return await super().goto(url, **kwargs)

    page = FlakyPage(pages)
    context = FakeContext(page)

    async def factory(profile_dir):
        return context

    failures = []
    results = asyncio.run(edge.search(
        "練馬区 図書館 開館時間", lambda: True,
        profile_dir="/scratch/eva-edge-profile",
        on_failure=lambda host, code: failures.append((host, code)),
        gate=edge.EdgeSearchGate(min_interval=0),
        context_factory=factory))
    assert ("www.lib.example.jp", "web_candidate_timeout") in failures
    assert results  # one slow candidate does not end the search


@pytest.mark.parametrize("status,code", [
    (404, "web_page_not_found"),
    (503, "web_site_error"),
    (403, "web_access_restricted"),
])
def test_candidate_http_status_is_named(status, code):
    pages = candidate_pages()
    url = "https://www.lib.example.jp/hours"
    _s, final, markup, title, excerpt = pages[url]
    pages[url] = (status, final, markup, title, excerpt)
    results, failures, _page, _context, _profiles = run_search(pages)
    assert ("www.lib.example.jp", code) in failures
    assert url not in [row[0] for row in results]
    assert results


def test_candidate_challenge_keeps_pages_already_read():
    pages = candidate_pages()
    url = "https://museum.example.org/visit"
    _s, final, _m, title, excerpt = pages[url]
    pages[url] = (200, final,
                  "<html><title>人間確認</title>captcha</html>",
                  title, excerpt)
    results, failures, _page, _context, _profiles = run_search(pages)
    # Pages read before the challenge stay read; the search stops
    # knocking instead of discarding them.  Ranked order reads the
    # title-matching city page before the museum challenge page.
    assert [row[0] for row in results] == [
        "https://www.lib.example.jp/hours",
        "https://city.example.edu/library"]
    assert ("museum.example.org", "web_search_challenge") in failures


def test_same_host_extra_page_is_tried_when_first_fails():
    pages = candidate_pages()
    url = "https://www.lib.example.jp/hours"
    _s, final, markup, title, excerpt = pages[url]
    pages[url] = (404, final, markup, title, excerpt)
    pages["https://www.lib.example.jp/other"] = (
        200, "https://www.lib.example.jp/other",
        "<html><title>別ページ</title></html>",
        "練馬区立図書館 別ページ", BODY)
    results, _failures, _page, _context, _profiles = run_search(pages)
    assert "https://www.lib.example.jp/other" in [
        row[0] for row in results]


def test_candidate_reads_even_when_markup_snapshot_fails():
    pages = candidate_pages()

    class NoContentPage(FakePage):
        async def content(self):
            if "bing.com" in self.url:
                return await super().content()
            raise RuntimeError("page is navigating")

    page = NoContentPage(pages)
    context = FakeContext(page)

    async def factory(profile_dir):
        return context

    results = asyncio.run(edge.search(
        "練馬区 図書館 開館時間", lambda: True,
        profile_dir="/scratch/eva-edge-profile",
        gate=edge.EdgeSearchGate(min_interval=0),
        context_factory=factory))
    assert results


def test_frame_text_is_read_when_main_body_is_short():
    pages = candidate_pages()
    for url in list(pages):
        if "bing.com" in url:
            continue
        status, final, markup, title, _excerpt = pages[url]
        pages[url] = (status, final, markup, title, "短い")

    class Frame:
        async def evaluate(self, _script):
            return BODY

    class FramedPage(FakePage):
        @property
        def frames(self):
            return [self.main_frame, Frame()]

        main_frame = object()

    page = FramedPage(pages)
    context = FakeContext(page)

    async def factory(profile_dir):
        return context

    results = asyncio.run(edge.search(
        "練馬区 図書館 開館時間", lambda: True,
        profile_dir="/scratch/eva-edge-profile",
        gate=edge.EdgeSearchGate(min_interval=0),
        context_factory=factory))
    assert results and "午前9時" in results[0][2]


@pytest.mark.parametrize("error,code", [
    (TimeoutError("Timeout 10000ms exceeded"), "web_candidate_timeout"),
    (RuntimeError("net::ERR_NAME_NOT_RESOLVED"), "web_candidate_dns_failed"),
    (RuntimeError("net::ERR_CERT_AUTHORITY_INVALID"),
     "web_candidate_tls_failed"),
    (RuntimeError("net::ERR_CONNECTION_REFUSED"),
     "web_candidate_connection_failed"),
    (RuntimeError("Download is starting"), "web_media_refused"),
    (RuntimeError("Execution context was destroyed"),
     "web_candidate_navigation_failed"),
    (RuntimeError("something else"), "web_browser_render_failed"),
])
def test_candidate_failure_classification(error, code):
    assert edge.candidate_failure(error) == code
    message = lookup._fetch_failure_message([("example.jp", code)])
    assert "候補のページを取得できませんでした" not in message


def test_source_fallback_separates_read_from_unread():
    excerpts = {1: {"title": "広島市立図書館", "text": BODY,
                    "url": "https://www.library.example.jp/"}}
    provenance = {}
    answer, route = lookup._source_fallback(
        excerpts, provenance, "資料に答えの根拠が見つかりませんでした",
        [("www.town.example.jp", "web_candidate_timeout")])
    assert route == "public_lookup_sources"
    assert "本文まで読めた資料は「広島市立図書館」です" in answer
    assert "ほかの候補は読めませんでした" in answer
    assert "時間切れ" in answer
    # Only the read page is cited; the unread candidate is not.
    sources = provenance["dialogue_web_sources"]
    assert [row["url"] for row in sources] == [
        "https://www.library.example.jp/"]
    assert sources[0]["excerpt"] == BODY


def test_extraction_script_uses_textcontent_and_richest_root():
    # A detached clone may have no innerText; a tiny <main> must
    # not hide the body.  The script is the contract here.
    assert "textContent" in edge._EXTRACT_SCRIPT
    assert "document.body" in edge._EXTRACT_SCRIPT


def test_heading_anchor_fallback_when_b_algo_markup_changes():
    # 2026-12-24 16:39 real machine: the results page would not
    # parse and the lookup fell back to Wikipedia.  Organic h2
    # anchors outside ad blocks are the fallback candidates.
    markup = """
    <html><body><div id="b_results">
    <div class="b_ad"><h2><a href="https://ads.example.com/x">広告</a></h2></div>
    <div class="result"><h2><a href="https://www.lib.example.jp/hours">
    練馬区立図書館 開館時間</a></h2></div>
    <div class="result"><h2><a href="https://www.bing.com/search?q=x">
    関連検索</a></h2></div>
    </div></body></html>"""
    links = edge.bing_result_links(markup)
    assert links == [("https://www.lib.example.jp/hours",
                      "練馬区立図書館 開館時間")]


def test_rss_view_is_read_when_html_results_will_not_parse():
    search_url = edge.bing_search_url("練馬区 図書館 開館時間")
    rss = """<rss><channel>
    <item><title>練馬区立図書館 開館時間</title>
    <link>https://www.lib.example.jp/hours</link></item>
    </channel></rss>"""
    pages = candidate_pages(
        search_markup="<html><title>検索</title><body>読み込み中</body></html>")
    pages[search_url + "&format=rss"] = (
        200, search_url + "&format=rss", rss, "RSS", "")
    results, failures, page, _context, _profiles = run_search(pages)
    assert [row[0] for row in results] == [
        "https://www.lib.example.jp/hours"]
    assert "午前9時" in results[0][2]
    assert any("format=rss" in url for url in page.visited)


def test_unparsed_results_and_consent_wall_have_own_reasons():
    search_url = edge.bing_search_url("練馬区 図書館 開館時間")
    pages = candidate_pages(
        search_markup="<html><title>検索</title><body>読み込み中</body></html>")
    pages[search_url + "&format=rss"] = (
        200, search_url + "&format=rss",
        "<html><title>検索</title></html>", "検索", "")
    results, failures, _page, _context, _profiles = run_search(pages)
    assert results == []
    assert ("www.bing.com", "web_edge_results_unparsed") in failures
    consent = ("<html><title>同意</title>クッキーに同意して検索"
               " accept all cookies</html>")
    assert edge.stop_reason(
        "https://www.bing.com/search?q=x", consent,
        has_results=False) == "web_edge_consent_wall"
    for code in ("web_edge_results_unparsed", "web_edge_consent_wall",
                 "web_edge_dns_failed", "web_edge_connection_failed",
                 "web_edge_navigation_failed", "web_edge_tls_failed"):
        message = lookup._fetch_failure_message([("www.bing.com", code)])
        assert "候補のページを取得できませんでした" not in message, code


def test_museum_page_is_not_relevant_to_library_hours():
    # The museum body mentions 図書館 in passing; that must not
    # keep it as a source for the library question.
    pages = [
        ("https://ja.wikipedia.org/wiki/nerima-museum", "練馬区立美術館",
         "練馬区立美術館は東京都練馬区貫井にある美術館である。"
         "近くの図書館と連携する。開館時間は午前10時から。" * 2),
        ("https://www.lib.example.jp/hours", "練馬区立図書館 開館時間",
         "練馬区立図書館の開館時間は平日午前9時から午後8時までです。" * 4),
    ]
    kept = lookup._relevant_pages(pages, "練馬区 図書館 開館時間")
    assert [title for _url, title, _body in kept] == [
        "練馬区立図書館 開館時間"]


def test_name_split_across_title_and_body_is_relevant():
    # Title names Voyager, body names the Golden Record as one
    # phrase: together they are the page asked for.  Dropping it
    # sent "Voyager Golden Recordの中身は？" back to small talk.
    page = ("https://www.nasa.gov/voyager/", "NASA Voyager ASCII table",
            "The Golden Record includes sounds and images from Earth.")
    assert lookup._relevant_pages([page], "Voyager Golden Record") == [page]
    # A single remaining term mentioned once in passing still does
    # not qualify (the museum shape).
    museum = ("https://ja.wikipedia.org/wiki/nerima-museum",
              "練馬区立美術館",
              "練馬区立美術館は美術館である。近くの図書館と連携する。"
              "開館時間は午前10時から。")
    assert lookup._relevant_pages(
        [museum], "練馬区 図書館 開館時間") == []


def test_source_fallback_quotes_the_passage_touching_the_terms():
    excerpts = {
        1: {"title": "練馬区立美術館",
            "text": "練馬区立美術館は美術の森緑地にある美術館である。" * 4,
            "url": "https://ja.wikipedia.org/wiki/nerima-museum"},
        2: {"title": "練馬区立図書館",
            "text": "練馬区立図書館の開館時間は午前9時から午後8時までです。" * 4,
            "url": "https://www.lib.example.jp/hours"},
    }
    answer, _route = lookup._source_fallback(
        excerpts, {}, "資料に答えの根拠が見つかりませんでした", [],
        "練馬区 図書館 開館時間")
    assert "該当箇所は「練馬区立図書館の開館時間は" in answer
    assert "美術の森緑地" not in answer.split("該当箇所は")[1]


def test_source_fallback_quote_reaches_terms_after_long_guidance():
    # 480 chars of guidance before the hours: the 220-char quote
    # must contain the search/attribute words, not guidance only.
    guidance = "ご利用にあたってのご案内と注意事項です。" * 24
    assert len(guidance) >= 480
    text = guidance + "練馬区立図書館の開館時間は午前9時から午後8時までです。"
    excerpts = {1: {"title": "利用案内", "text": text,
                    "url": "https://www.lib.example.jp/hours"}}
    answer, _route = lookup._source_fallback(
        excerpts, {}, "資料に答えの根拠が見つかりませんでした", [],
        "練馬区 図書館 開館時間")
    quoted = answer.split("該当箇所は「")[1].split("」")[0]
    assert "開館時間" in quoted and "午前9時" in quoted
    assert "注意事項" not in quoted


def test_relevance_single_term_and_no_term_are_not_unconditional():
    museum = ("https://ja.wikipedia.org/wiki/nerima-museum",
              "練馬区立美術館",
              "練馬区立美術館は美術館である。近くの図書館と連携する。"
              "開館時間は午前10時から。")
    library = ("https://www.lib.example.jp/hours", "利用案内",
               "練馬区の図書館です。練馬区立図書館の開館時間は"
               "午前9時から午後8時までです。図書館の休館日は月曜日です。")
    # One distinctive term, mentioned once in passing: dropped.
    # The official-looking body （練馬区2回・図書館3回・開館時間）: kept.
    kept = lookup._relevant_pages([museum, library],
                                  "練馬区 図書館 開館時間")
    assert [title for _u, title, _b in kept] == ["利用案内"]
    kept = lookup._relevant_pages([museum, library], "図書館 開館時間")
    assert [title for _u, title, _b in kept] == ["利用案内"]
    # No distinctive term: not an unconditional pass.  The asked
    # attribute must be on the page; a broad headline request
    # still keeps its pages by construction.
    unrelated = ("https://example.org/x", "関係ない頁",
                 "まったく関係のない本文です。" * 3)
    assert lookup._relevant_pages([unrelated], "開館時間") == []
    assert lookup._relevant_pages([library], "開館時間") == [library]
    assert lookup._relevant_pages([unrelated], "") == []
    assert lookup._relevant_pages(
        [unrelated], "ニュース 見出し 2026年12月24日") == [unrelated]


def test_candidate_wall_pages_stop_instead_of_becoming_sources():
    # Cloudflare-style check screen as a candidate page.
    assert edge.stop_reason(
        "https://www.lib.example.jp/hours",
        "<title>Just a moment...</title>"
        "Please complete the security check. captcha",
        has_results=True, candidate=True) == "web_search_challenge"
    # Member page with a password field as a candidate page.
    assert edge.stop_reason(
        "https://www.lib.example.jp/member",
        "<title>会員ページ</title><input type='password'>",
        has_results=True, candidate=True) == "web_login_required"
    # A candidate page *about* CAPTCHAs stays readable, and a
    # public page with a header sign-in form is not a wall.
    assert edge.stop_reason(
        "https://example.jp/guide",
        "<title>captcha とは</title>captcha の仕組みを説明します。",
        has_results=True, candidate=True) is None
    assert edge.stop_reason(
        "https://shop.example.jp/item",
        "<title>商品ページ</title><input type='password'>",
        has_results=True, candidate=True) is None


def test_http_source_is_shown_in_gui_not_dropped():
    paragraph, link = edge.source_paragraph_html({
        "url": "http://www.lib.example.jp/hours",
        "title": "利用案内", "source_name": "www.lib.example.jp"})
    assert link == "http://www.lib.example.jp/hours"
    assert 'href="http://www.lib.example.jp/hours"' in paragraph
    assert "出典" in paragraph
    # A URL that cannot be linked still shows title and host.
    paragraph, link = edge.source_paragraph_html({
        "url": "http://127.0.0.1/private", "title": "利用案内"})
    assert link is None
    assert "利用案内" in paragraph and "127.0.0.1" in paragraph
