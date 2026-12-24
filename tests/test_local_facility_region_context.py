"""A bare facility question uses the conversation's region.

"図書館の開館時間を教えて" searched nationwide returned Hiroshima's
library to a Nerima resident, right after Nerima's library had been
the topic and with Nerima as the weather region.  A facility kind is
not a place: the region already in context travels into the search
terms, and with no region in context EVA asks which one instead of
presenting another region's facility.
"""
import asyncio
from types import SimpleNamespace

from eva.cognition import dialogue_recall, dialogue_web as lookup


class Trace:
    def stage(self, *args, **kwargs):
        pass


class FakeStore:
    def __init__(self, weather=None):
        self.weather = weather or {}

    def get(self, section, key, default=None):
        if section == "operational" and key == "dialogue-weather":
            return self.weather
        return default if default is not None else {}

    def rows(self, *args, **kwargs):
        return []


def investigate(monkeypatch, query, *, history=(), weather=None):
    monkeypatch.setattr(dialogue_recall, "recent",
                        lambda store, turn: list(history))
    searched = []

    async def fake_web(app, question, terms, turn, trace, allowed,
                       provenance, *, explicit, current):
        searched.append(terms)
        return "開館時間は9時からです。", "public_lookup_read"

    monkeypatch.setattr(lookup, "_web", fake_web)
    app = SimpleNamespace(store=FakeStore(weather))
    result = asyncio.run(lookup._investigate(
        app, query, "turn", Trace(), lambda: True, {}, "", False))
    return result, searched


def test_bare_facility_uses_recent_conversation_region(monkeypatch):
    history = [
        {"role": "user", "text": "練馬区の図書館の開館時間を教えて"},
        {"role": "assistant", "text": "調べました。"},
    ]
    result, searched = investigate(
        monkeypatch, "図書館の開館時間を教えて", history=history)
    assert searched == ["練馬区 図書館 開館時間"]
    assert result[0].startswith("練馬区の図書館のこととして調べました。")


def test_bare_facility_uses_weather_region(monkeypatch):
    weather = {"place": "練馬区", "need_place": False,
               "at": "2999-01-01T00:00:00+09:00"}
    result, searched = investigate(
        monkeypatch, "病院の営業時間は？", weather=weather)
    assert searched == ["練馬区 病院 営業時間"]
    assert result[0].startswith("練馬区の病院のこととして調べました。")


def test_bare_facility_without_region_asks_instead_of_searching(monkeypatch):
    result, searched = investigate(monkeypatch, "図書館の開館時間を教えて")
    assert searched == []
    assert result == ("どこの図書館ですか？地域名を教えてください。",
                      "public_lookup_clarification")


def test_named_or_regional_facility_is_searched_as_asked(monkeypatch):
    for query in ("練馬区の図書館の開館時間を教えて",
                  "上野動物園の開館時間を教えて",
                  "図書館の司書の資格を調べて"):
        terms = lookup.search_terms(query)
        assert lookup._local_facility(query, terms) is None


def test_region_extraction_prefers_municipality():
    assert lookup._region_from_text("東京都練馬区に住んでいます") == "練馬区"
    assert lookup._region_from_text("練馬区立図書館") == "練馬区"
    assert lookup._region_from_text("京都市の図書館") == "京都市"
