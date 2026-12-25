"""Visible browser window for the conversation lookup search.

Measured on the real machine 2026-12-25: Bing returned unrelated
results to EVA's hidden automated browser and Brave/Mojeek
restricted it, while a person searching on screen in the same
house got the official page first.  The owner asked for the
human form: open the browser on screen, read the result text.
So the conversation lookup (the owner asked, and is waiting)
opens the dedicated Edge profile as a visible window; it is
still never the owner's everyday signed-in browser, and
background searches keep the hidden form so nothing appears on
screen unasked.  ``EVA_VISIBLE_SEARCH=0`` turns the window off.
"""
import asyncio
import json
import os

from eva.research import browser_web as web, edge_search as edge

QUERY = "くら寿司 営業時間 公式"
OFFICIAL = "https://www.example-sushi.co.jp/shop/"
HOURS = "くら寿司の営業時間は午前11時から午後11時までです。" * 4


class _FakeChromium:
    def __init__(self):
        self.calls = []

    async def launch_persistent_context(self, profile_dir, **kwargs):
        self.calls.append((profile_dir, kwargs))
        return object()


class _FakePlaywright:
    def __init__(self):
        self.chromium = _FakeChromium()


def test_launch_is_headless_by_default_and_visible_when_asked():
    driver = _FakePlaywright()
    asyncio.run(edge._launch_context(driver, "/scratch/eva-edge-profile"))
    assert driver.chromium.calls[0][1]["headless"] is True
    asyncio.run(edge._launch_context(
        driver, "/scratch/eva-edge-profile", visible=True))
    assert driver.chromium.calls[1][1]["headless"] is False
    # The dedicated profile either way: never the everyday browser.
    assert {call[0] for call in driver.chromium.calls} == {
        "/scratch/eva-edge-profile"}
    # Downloads and permissions stay off in the visible window too.
    assert driver.chromium.calls[1][1]["accept_downloads"] is False
    assert driver.chromium.calls[1][1]["permissions"] == []


def test_visible_search_opt_out_env(monkeypatch):
    monkeypatch.delenv("EVA_VISIBLE_SEARCH", raising=False)
    assert edge.visible_search_enabled() is True
    monkeypatch.setenv("EVA_VISIBLE_SEARCH", "0")
    assert edge.visible_search_enabled() is False


class _Reader:
    def __init__(self, _permitted):
        self.http = self

    async def aclose(self):
        pass

    async def get(self, _url, _media, **_kwargs):
        return json.dumps({"query": {"pages": []}})


def _discover(edge_visible):
    seen = []

    async def searcher(_query, _permitted, *, profile_dir,
                       on_failure=None, engine="bing", visible=False):
        seen.append((engine, visible))
        return [(OFFICIAL, "店舗情報 | くら寿司【公式】", HOURS)]

    reader = _Reader(lambda: True)
    results = asyncio.run(web.discover(
        web.DUCKDUCKGO, QUERY, lambda: True,
        reader_factory=lambda _p: reader,
        edge_profile_dir="/scratch/eva-edge-profile",
        edge_searcher=searcher, edge_visible=edge_visible))
    return results, seen


def test_discover_passes_visible_only_when_asked():
    results, seen = _discover(True)
    assert results[0][0] == OFFICIAL
    assert seen == [("brave", True)]
    _results, seen = _discover(False)
    assert seen == [("brave", False)]


def test_dialogue_lookup_asks_for_visible_and_learning_does_not():
    # The conversation lookup is the only visible caller; the
    # public lane (background, nobody asked) passes no profile at
    # all and keeps the guarded hidden chain.
    root = os.path.join(os.path.dirname(__file__), "..", "work", "EVA",
                        "eva")
    dialogue = open(os.path.join(
        root, "cognition", "dialogue_web.py"), encoding="utf-8").read()
    assert '"edge_visible": True' in dialogue
    # The startup self-check travels the same route unasked, so
    # its turns must stay hidden.
    assert 'startswith("selfcheck:")' in dialogue
    lane = open(os.path.join(
        root, "research", "public_lane.py"), encoding="utf-8").read()
    assert "edge_visible" not in lane
