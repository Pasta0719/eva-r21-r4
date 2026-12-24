"""Library self-check, second failure, 2026-12-24 19:23 (real machine).

fx/weather/news passed; library still failed.  Answer: no grounded
answer, the only page read was the Wikipedia branch-library page
(no hours).  Candidate failures were office-supply shopping sites
(askul.co.jp login_required, solution.soloel.com and
spc.askul.co.jp timeouts): Bing ranked commerce first for the
spaced terms, candidates were tried in raw Bing order until the
budget burned, the official lib.nerima.tokyo.jp page was never
reached, and the relevant-but-hourless Wikipedia page then ended
the variant loop before the official-name variant ran.

General fixes pinned here, no Nerima hardcoding:

- candidates are read in ranked order (public-sector domain and
  title match ahead of commerce/login), with more results listed
  and more candidates tried inside the same budget;
- the municipal official-name variant goes first, because only
  the first variant queries Bing (gate interval);
- relevant pages without the asked-for attribute do not end the
  variant loop, and attribute-carrying pages lead the excerpts.
"""
import asyncio
from types import SimpleNamespace

from eva.cognition import dialogue_web as lookup
from eva.research import browser_web as web, edge_search as edge

QUERY = "練馬区立図書館 開館時間"
LINKS = [
    ("https://www.askul.co.jp/p/123", "図書館用品 カタログ 通販"),
    ("https://solution.soloel.com/item", "図書館 家具 価格"),
    ("https://ja.wikipedia.org/wiki/x", "練馬区立平和台図書館"),
    ("https://www.lib.nerima.tokyo.jp/guide",
     "利用案内 | 練馬区立図書館 公式ホームページ"),
    ("https://www.city.example.lg.jp/lib", "市立図書館 開館時間"),
]


def test_official_candidates_rank_ahead_of_commerce():
    ranked = edge.rank_candidates(LINKS, QUERY)
    hosts = [url.split("/")[2] for url, _t in ranked]
    assert hosts[0] == "www.lib.nerima.tokyo.jp"
    assert hosts[1] == "www.city.example.lg.jp"
    assert hosts[-1] in {"www.askul.co.jp", "solution.soloel.com"}
    assert hosts.index("ja.wikipedia.org") > 1


def test_ranking_is_stable_for_equal_scores():
    links = [("https://a.example.jp/x", "富士山"),
             ("https://b.example.jp/y", "富士山")]
    assert edge.rank_candidates(links, "富士山 高さ") == links


def test_bing_asks_for_more_results():
    assert "count=20" in edge.bing_search_url(QUERY)
    assert edge.MAX_CANDIDATES_TRIED >= 10


def _app():
    return SimpleNamespace(
        daily=SimpleNamespace(web_frontend=web.DUCKDUCKGO,
                              protected_training=None),
        router=None, scratch="/scratch", closed=False,
        store=SimpleNamespace(
            get=lambda *a, **k: {"enabled": True},
            rows=lambda *a, **k: []))


class _Trace:
    def stage(self, *args, **kwargs):
        pass


def test_official_name_variant_is_searched_first(monkeypatch):
    searched = []

    async def discover(frontend, terms, allowed, **_kwargs):
        searched.append(terms)
        return []

    monkeypatch.setattr(lookup.browser_web, "discover", discover)
    asyncio.run(lookup._investigate(
        _app(), "練馬区の図書館の開館時間を教えて", "turn", _Trace(),
        lambda: True, {}, "", False))
    assert searched[0] == "練馬区立図書館 開館時間"


def test_hourless_relevant_page_does_not_end_variant_loop(monkeypatch):
    searched = []
    wiki = ("https://ja.wikipedia.org/wiki/x", "練馬区立平和台図書館",
            "練馬区立平和台図書館は東京都練馬区にある公共図書館です。"
            "平和台体育館に隣接しています。" * 3)
    official = ("https://www.lib.nerima.tokyo.jp/guide",
                "利用案内 | 練馬区立図書館 公式ホームページ",
                "練馬区立図書館の開館時間は午前9時から午後8時までです。"
                "休館日は月曜日です。" * 3)

    async def discover(frontend, terms, allowed, **_kwargs):
        searched.append(terms)
        return [wiki] if len(searched) == 1 else [official]

    monkeypatch.setattr(lookup.browser_web, "discover", discover)
    app = _app()

    class _Router:
        async def generate(self, request):
            raise lookup.InferenceUnavailable("test")

    app.router = _Router()
    answer, route = asyncio.run(lookup._web(
        app, "練馬区の図書館の開館時間を教えて",
        "練馬区 図書館 開館時間", "turn", _Trace(),
        lambda: True, {}, explicit=True))
    # The hourless page did not stop the search; the official page
    # was found by a later variant and leads the presented material.
    assert len(searched) >= 2
    assert "午前9時" in answer
    assert route in {"public_lookup_sources", "public_lookup_read"} \
        or "開館時間" in answer


def test_attribute_satisfied_shapes():
    wiki = [("https://ja.wikipedia.org/wiki/x", "平和台図書館",
             "練馬区にある公共図書館です。")]
    official = [("https://www.lib.nerima.tokyo.jp/guide", "利用案内",
                 "午前9時から午後8時まで開館しています。")]
    assert not lookup._attribute_satisfied(wiki, "練馬区 図書館 開館時間")
    assert lookup._attribute_satisfied(official, "練馬区 図書館 開館時間")
    # No attribute named: relevance alone satisfies.
    assert lookup._attribute_satisfied(wiki, "富士山 高さ")
