"""Web lane reseeds from sibling channels when its own material
cannot form a query (2026-12-27: two leftover single-term titles
parked the channel in waiting_public_query for days)."""
import asyncio

import httpx

from eva.research import browser_web as web, public_lane as lane

EPOCH = "e"
PROVIDERS = ["Crossref", "Wikipedia", "arXiv", "Web"]


def _row(title, url):
    return {"title": title, "url": url, "body": title,
            "provider": "Wikipedia", "reference": "ja:1"}


def _setup(root, frontier, seeded_titles):
    lane.publish(root / "permission.json",
                 {"epoch": EPOCH, "providers": PROVIDERS})
    lane.publish(lane.provider_state(root, "Web"),
                 {"epoch": EPOCH, "frontier": frontier,
                  "attempted_queries": [], "batches": []})
    lane.publish(lane.provider_state(root, "Wikipedia"),
                 {"epoch": EPOCH, "batches": [
                     {"epoch": EPOCH, "sources": [
                         _row(title, f"https://ja.wikipedia.org/?curid={i}")
                         for i, title in enumerate(seeded_titles, 1)]}]})


def _run(root, monkeypatch):
    calls = []

    async def discover(frontend, query, permitted, **_kwargs):
        calls.append(query)
        return [("https://www.iana.org/help/example-domains",
                 "Example domains", "Public text about example domains.")]

    monkeypatch.setattr(web, "discover", discover)

    async def go():
        async with httpx.AsyncClient(
                transport=httpx.MockTransport(
                    lambda req: httpx.Response(200, json={}))) as http:
            await lane.step(root, http, EPOCH, provider="Web",
                            clock=lambda: 1000)

    asyncio.run(go())
    return calls


def test_stuck_frontier_reseeds_from_wikipedia(tmp_path, monkeypatch):
    # The real stuck shape: leftover titles yield one term each, so
    # choose() can never pair terms into a query.
    frontier = [_row("ロサンゼルス", "https://example.org/a"),
                _row("1984年ロサンゼルスオリンピック",
                     "https://example.org/b")]
    assert not lane.choose(frontier, [])
    _setup(tmp_path, frontier,
           ["半導体 量子ドット 研究", "量子ドット 発光 素子"])
    calls = _run(tmp_path, monkeypatch)
    assert calls and "量子ドット" in calls[0]
    state = lane.read(lane.provider_state(tmp_path, "Web"))
    assert state["status"] == "read"


def test_all_phrases_tried_also_reseeds(tmp_path, monkeypatch):
    frontier = [_row("ocean circulation patterns",
                     "https://example.org/a")]
    tried = lane.choose(frontier, [])
    assert tried
    _setup(tmp_path, frontier, ["volcanic island formation geology"])
    state = lane.read(lane.provider_state(tmp_path, "Web"))
    state["attempted_queries"] = [tried]
    lane.publish(lane.provider_state(tmp_path, "Web"), state)
    calls = _run(tmp_path, monkeypatch)
    assert calls and calls[0] != tried


def test_no_seed_still_waits_without_searching(tmp_path, monkeypatch):
    frontier = [_row("ロサンゼルス", "https://example.org/a")]
    _setup(tmp_path, frontier, ["単独"])
    calls = _run(tmp_path, monkeypatch)
    assert not calls
    state = lane.read(lane.provider_state(tmp_path, "Web"))
    assert state["status"] == "waiting_public_query"


def test_working_frontier_is_not_reseeded(tmp_path, monkeypatch):
    frontier = [_row("ocean circulation patterns",
                     "https://example.org/a")]
    _setup(tmp_path, frontier,
           ["volcanic island formation", "volcanic island geology",
            "volcanic island eruption"])
    calls = _run(tmp_path, monkeypatch)
    assert calls == [lane.choose(frontier, [])]
