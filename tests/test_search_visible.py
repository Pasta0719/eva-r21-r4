"""Visible, immediately minimized browser window for every EVA search.

Measured on the real machine 2026-12-25: Bing returned unrelated
results to EVA's hidden automated browser and Brave/Mojeek
restricted it, while a person searching on screen in the same
house got the official page first.  The owner first asked for the
human form in conversation (open the browser on screen, read the
result text), then decided on 2026-12-27 that every EVA search --
conversation, learning/public lane, and the startup self-check --
takes that form, with the window minimized immediately after
opening so it does not cover the owner's work.  It is still never
the owner's everyday signed-in browser: conversation/self-check
and the learning lane each use their own dedicated profile.
``EVA_VISIBLE_SEARCH=0`` turns the window off (headless).
"""
import asyncio
import json
import os

from eva.research import browser_web as web, edge_search as edge
from eva.research import public_lane as lane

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


def test_launch_is_headless_by_default_and_visible_minimized_when_asked():
    driver = _FakePlaywright()
    asyncio.run(edge._launch_context(driver, "/scratch/eva-edge-profile"))
    assert driver.chromium.calls[0][1]["headless"] is True
    assert "--start-minimized" not in driver.chromium.calls[0][1]["args"]
    asyncio.run(edge._launch_context(
        driver, "/scratch/eva-edge-profile", visible=True))
    assert driver.chromium.calls[1][1]["headless"] is False
    # Visible, but minimized from the start.
    assert "--start-minimized" in driver.chromium.calls[1][1]["args"]
    # The dedicated profile either way: never the everyday browser.
    assert {call[0] for call in driver.chromium.calls} == {
        "/scratch/eva-edge-profile"}
    # Downloads and permissions stay off in the visible window too.
    assert driver.chromium.calls[1][1]["accept_downloads"] is False
    assert driver.chromium.calls[1][1]["permissions"] == []


class _FakeCdpSession:
    def __init__(self):
        self.sent = []
        self.detached = False

    async def send(self, method, params=None):
        self.sent.append((method, params))
        if method == "Browser.getWindowForTarget":
            return {"windowId": 7}
        return {}

    async def detach(self):
        self.detached = True


class _FakeContext:
    def __init__(self, session):
        self.session = session

    async def new_cdp_session(self, _page):
        return self.session


def test_minimize_window_requests_minimized_state_over_cdp():
    session = _FakeCdpSession()
    assert asyncio.run(edge._minimize_window(
        _FakeContext(session), object())) is True
    assert session.sent == [
        ("Browser.getWindowForTarget", None),
        ("Browser.setWindowBounds",
         {"windowId": 7, "bounds": {"windowState": "minimized"}})]
    assert session.detached is True


def test_minimize_window_failure_never_stops_the_search():
    class _Broken:
        async def new_cdp_session(self, _page):
            raise RuntimeError("no cdp")

    assert asyncio.run(edge._minimize_window(_Broken(), object())) is False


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


def test_every_search_caller_asks_for_visible_minimized():
    # Conversation and the startup self-check travel dialogue_web;
    # the learning/public lane travels public_lane with its own
    # dedicated profile, spawned by daily with that profile path.
    root = os.path.join(os.path.dirname(__file__), "..", "work", "EVA",
                        "eva")
    dialogue = open(os.path.join(
        root, "cognition", "dialogue_web.py"), encoding="utf-8").read()
    assert "edge_visible=True" in dialogue
    # No self-check exception any more: its turns are visible
    # (minimized) like conversation turns.
    assert 'startswith("selfcheck:")' not in dialogue.split(
        "edge_visible=True")[0].rsplit("browser_web.discover(", 1)[-1]
    lane_source = open(os.path.join(
        root, "research", "public_lane.py"), encoding="utf-8").read()
    assert "edge_visible=bool(edge_profile_dir)" in lane_source
    daily = open(os.path.join(root, "daily.py"), encoding="utf-8").read()
    assert "eva-edge-profile-learning" in daily


def test_public_lane_step_searches_visible_with_dedicated_profile(
        tmp_path, monkeypatch):
    seen = {}

    async def discover(frontend, query, permitted, **kwargs):
        seen.update(kwargs)
        seen["query"] = query
        return []

    monkeypatch.setattr(lane.browser_web, "discover", discover)
    lane.publish(tmp_path / "permission.json",
                 {"epoch": "e", "providers": ["Crossref", "Web"]})
    lane.publish(lane.provider_state(tmp_path, "Web"), {
        "epoch": "e", "batches": [], "next": 0,
        "frontier": [{"title": "ocean circulation dynamics study"}],
        "attempted_queries": []})
    asyncio.run(lane.step(
        tmp_path, None, "e", provider="Web", clock=lambda: 1000,
        web_frontend=web.DUCKDUCKGO,
        edge_profile_dir="/scratch/eva-edge-profile-learning"))
    assert seen["edge_profile_dir"] == \
        "/scratch/eva-edge-profile-learning"
    assert seen["edge_visible"] is True
    assert seen["query"]
