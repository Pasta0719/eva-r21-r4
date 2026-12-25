"""Longer lookup budget; video pages behind operator pages.

2026-12-25 real machine: a facility-hours lookup read a YouTube
page whose title carried the facility's exact name while the
official candidates timed out unread (nine or more in that one
lookup, at a 60s whole budget, 20/14/14s per engine and a 12s
candidate display allowance).  The owner said to lengthen the
budget (「伸ばそう！」): a lookup that can answer returns early
anyway, so only giving up gets later.  Video pages are also
demoted for opening-hours questions, and their playback
positions (0:00, 4:23, 40:45) no longer count as clock times
that end the search.
"""
import asyncio
import json

from eva.cognition import dialogue_web as lookup
from eva.research import browser_web as web, edge_search as edge

QUERY = "青空図書館 開館時間"
VIDEO = ("https://www.youtube.com/watch?v=example",
         "青空図書館 開館時間について")
WIKI = ("https://ja.wikipedia.org/wiki/青空図書館", "青空図書館")
OFFICIAL = ("https://www.lib.example.tokyo.jp/guide",
            "利用案内 | 青空図書館 公式ホームページ")
GENERIC = ("https://example.net/aoyama", "青空図書館 案内")
PLAYBACK = "0:00 4:23 40:45 チャンネル登録 登録済み 518回視聴 " * 4
NO_HOURS = "青空図書館は地域の公共施設です。行事の案内があります。" * 4
HOURS = "青空図書館の開館時間は午前9時から午後8時までです。" * 4


def test_video_ranks_behind_operator_and_encyclopedia_for_hours():
    ranked = edge.rank_candidates([VIDEO, WIKI, GENERIC, OFFICIAL],
                                  QUERY)
    assert ranked[0] == OFFICIAL
    assert ranked[-1] == VIDEO
    assert ranked.index(WIKI) < ranked.index(VIDEO)


def test_video_path_on_any_site_is_demoted_for_hours():
    own_video = ("https://www.lib.example.tokyo.jp/video/intro",
                 "青空図書館 開館時間について")
    ranked = edge.rank_candidates([own_video, GENERIC], QUERY)
    assert ranked[0] == GENERIC
    assert ranked[-1] == own_video


def test_video_not_demoted_for_other_questions():
    video = ("https://www.youtube.com/watch?v=example",
             "青空図書館 動画について")
    ranked = edge.rank_candidates([GENERIC, video], "青空図書館 動画")
    assert ranked[0] == video


def test_playback_positions_are_not_opening_hours():
    video = [(VIDEO[0], VIDEO[1], PLAYBACK)]
    # The shared judgement: Edge route, guarded chain and the
    # conversation caller all ask the same function.
    assert not web.attribute_satisfied(video, QUERY)
    assert not edge._attribute_satisfied(video, QUERY)
    assert not lookup._attribute_satisfied(video, QUERY)
    # A chapter list naming the word is still only positions.
    chapters = [(VIDEO[0], "青空図書館",
                 "開館時間 0:00 4:23 40:45 " * 4)]
    assert not web.attribute_satisfied(chapters, QUERY)
    # A duration is not a clock time either.
    duration = [(VIDEO[0], VIDEO[1], "開館時間は3時間です。" + PLAYBACK)]
    assert not web.attribute_satisfied(duration, QUERY)


def test_video_stating_hours_still_counts():
    ranged = [(VIDEO[0], VIDEO[1],
               "開館時間は9:00～20:00です。" + PLAYBACK)]
    assert web.attribute_satisfied(ranged, QUERY)
    japanese = [("https://www.youtube.com/watch?v=shop",
                 "くら寿司 営業時間",
                 "営業時間は午前11時から午後11時までです。" + PLAYBACK)]
    assert web.attribute_satisfied(japanese, "くら寿司 営業時間")


def test_official_page_after_video_still_satisfies():
    rows = [(VIDEO[0], VIDEO[1], PLAYBACK),
            (OFFICIAL[0], OFFICIAL[1], HOURS)]
    assert web.attribute_satisfied(rows, QUERY)


def test_non_video_clock_time_still_counts():
    rows = [(OFFICIAL[0], "利用案内", "9:00から20:00まで開館しています。" * 4)]
    assert web.attribute_satisfied(rows, QUERY)


class _Response:
    status = 200
    headers = {"content-type": "text/html"}


class _Page:
    def __init__(self, pages):
        self.pages = pages
        self.url = "about:blank"
        self.visited = []
        self.timeouts = []
        self._current = None

    async def goto(self, url, **kwargs):
        self.visited.append(url)
        self.timeouts.append(kwargs.get("timeout"))
        self.url = url
        self._current = self.pages[url]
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


def test_edge_reads_operator_before_video_with_longer_display():
    generics = [(f"https://host{i}.example.jp/page",
                 f"青空図書館 案内{i}") for i in range(3)]
    links = [VIDEO, OFFICIAL, *generics]
    items = "".join(
        f'<li class="b_algo"><h2><a href="{url}">{title}</a></h2></li>'
        for url, title in links)
    markup = f"<html><body><ol id='b_results'>{items}</ol></body></html>"
    pages = {edge.bing_search_url(QUERY): (markup, "検索", "")}
    for url, title in links:
        pages[url] = ("<html><title>案内</title></html>", title,
                      HOURS if url == OFFICIAL[0]
                      else PLAYBACK if url == VIDEO[0] else NO_HOURS)
    page = _Page(pages)

    async def factory(_profile_dir):
        return _Context(page)

    results = asyncio.run(edge.search(
        QUERY, lambda: True, profile_dir="/scratch/eva-edge-profile",
        gate=edge.EdgeSearchGate(min_interval=0),
        context_factory=factory))
    # The operator page is read first, four readable pages with
    # the hours in hand end the reading, and the video -- first
    # in the index's own order -- is never opened.
    assert results[0][0] == OFFICIAL[0]
    assert page.visited[1] == OFFICIAL[0]
    assert VIDEO[0] not in page.visited
    # Candidate display allowance is the widened 25 seconds.
    assert page.timeouts[1] == 25000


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
            {"pageid": 1, "index": 1, "title": "青空図書館",
             "extract": NO_HOURS}]}}, ensure_ascii=False)


class _WibyBrowser:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        pass

    async def read(self, _markup, *, searching):
        if searching:
            return [OFFICIAL[0]]
        return [OFFICIAL[1], HOURS]


def test_chain_continues_past_video_playback_positions():
    reader = _Reader(lambda: True)
    tried = []

    async def searcher(_query, _permitted, *, profile_dir,
                       on_failure=None, engine="bing"):
        tried.append(engine)
        if engine == "brave":
            return [(VIDEO[0], VIDEO[1], PLAYBACK)]
        return []

    results = asyncio.run(web.discover(
        web.DUCKDUCKGO, QUERY, lambda: True,
        reader_factory=lambda _p: reader,
        browser_factory=_WibyBrowser,
        edge_profile_dir="/scratch/eva-edge-profile",
        edge_searcher=searcher))
    # The video did not end the chain: every engine and the
    # guarded fallback got their turn, and the operator page
    # the fallback found leads.
    assert tried == ["brave", "mojeek", "bing"]
    assert any(url.startswith(web.WIBY) for url in reader.seen)
    assert results[0][0] == OFFICIAL[0]
