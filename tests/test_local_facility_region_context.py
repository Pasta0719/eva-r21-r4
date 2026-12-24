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


def investigate(monkeypatch, query, *, history=(), weather=None,
                voice=False):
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
        app, query, "turn", Trace(), lambda: True, {}, "", False,
        voice=voice))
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


def test_newest_region_wins_between_turns(monkeypatch):
    # Several regions in the recent context, in separate turns: the
    # conversation has moved on, so the newest one is the referent.
    history = [
        {"role": "user", "text": "練馬区の図書館の開館時間を教えて"},
        {"role": "assistant", "text": "調べました。"},
        {"role": "user", "text": "杉並区の図書館はどうですか"},
        {"role": "assistant", "text": "調べました。"},
    ]
    result, searched = investigate(
        monkeypatch, "図書館の開館時間を教えて", history=history)
    assert searched == ["杉並区 図書館 開館時間"]
    assert result[0].startswith("杉並区の図書館のこととして調べました。")


def test_several_regions_in_one_turn_asks_instead_of_guessing(monkeypatch):
    # One turn naming two regions leaves the referent ambiguous:
    # EVA asks which one instead of silently taking the last named.
    history = [
        {"role": "user", "text": "練馬区と杉並区の図書館を比べたい"},
        {"role": "assistant", "text": "分かりました。"},
    ]
    result, searched = investigate(
        monkeypatch, "図書館の開館時間を教えて", history=history)
    assert searched == []
    assert result == ("どこの図書館ですか？練馬区と杉並区のどちらですか？",
                      "public_lookup_clarification")


def test_misheard_modifier_with_several_regions_asks(monkeypatch):
    history = [
        {"role": "user", "text": "練馬区と杉並区の図書館を比べたい"},
        {"role": "assistant", "text": "分かりました。"},
    ]
    result, searched = investigate(
        monkeypatch, "リノックの図書館、開館時間について調べて",
        history=history, voice=True)
    assert searched == []
    assert result == ("どこの図書館ですか？練馬区と杉並区のどちらですか？",
                      "public_lookup_clarification")


def test_weather_region_breaks_a_same_turn_tie(monkeypatch):
    history = [
        {"role": "user", "text": "練馬区と杉並区の図書館を比べたい"},
        {"role": "assistant", "text": "分かりました。"},
    ]
    weather = {"place": "練馬区", "need_place": False,
               "at": "2999-01-01T00:00:00+09:00"}
    result, searched = investigate(
        monkeypatch, "図書館の開館時間を教えて",
        history=history, weather=weather)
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


def test_misheard_kana_modifier_uses_context_region(monkeypatch):
    # 2026-12-24 16:22, real machine: "リノックの図書館、開館時間に
    # ついて調べて" searched "リノック 図書館 開館時間" and found
    # nothing relevant.  No suspicion signal fires for a four-char
    # katakana run with clean terms, and the kana token counted as a
    # distinctive word, so the conversation's region never entered
    # the search and the official page was never a candidate.
    history = [
        {"role": "user", "text": "練馬区の図書館の開館時間を教えて"},
        {"role": "assistant", "text": "調べました。"},
    ]
    for query in ("リノックの図書館、開館時間について調べて",
                  "ネリマックの図書館の開館時間について教えて",
                  "ネリマクの図書館の開館時間を教えて欲しい。"):
        result, searched = investigate(monkeypatch, query, history=history,
                                       voice=True)
        assert searched == ["練馬区 図書館 開館時間"], query
        assert result[0].startswith(
            "練馬区の図書館のこととして調べました。"), query


def test_misheard_kana_modifier_uses_weather_region(monkeypatch):
    weather = {"place": "練馬区", "need_place": False,
               "at": "2999-01-01T00:00:00+09:00"}
    result, searched = investigate(
        monkeypatch, "リノックの図書館、開館時間について調べて",
        weather=weather, voice=True)
    assert searched == ["練馬区 図書館 開館時間"]
    assert result[0].startswith("練馬区の図書館のこととして調べました。")


def test_kana_modifier_without_context_region_searched_as_asked(monkeypatch):
    # With no region in context there is nothing to interpret the
    # kana modifier as; the hearing is searched as asked rather than
    # guessing a region.
    _result, searched = investigate(
        monkeypatch, "リノックの図書館、開館時間について調べて")
    assert searched == ["リノック 図書館 開館時間"]


def test_named_facility_with_kana_modifier_is_not_rewritten(monkeypatch):
    # A distinctive kanji topic beside the facility is a specific
    # facility/topic, not a misheard region.
    history = [{"role": "user", "text": "練馬区の天気は？"}]
    _result, searched = investigate(
        monkeypatch, "中央図書館の開館時間を調べて", history=history)
    assert searched and "練馬区" not in searched[0]


def test_official_nerima_library_page_is_relevant_and_readable():
    # The official page (lib.nerima.tokyo.jp 利用案内, checked
    # 2026-12-24) names 練馬区立図書館 in its title and lists
    # 開館時間 in a table: 平日 午前9時～午後8時, 土・日・祝休日
    # 午前9時～午後7時 for most branches.  Relevance and passage
    # selection must keep it for the context-region terms.
    body = ("利用案内 開館時間 施設 平日 土・日・祝休日 "
            "光が丘図書館・練馬図書館・石神井図書館 "
            "午前9時～午後8時 午前9時～午後7時 "
            "貫井図書館・春日町図書館 午前9時～午後9時 "
            "午前9時～午後9時 休館日 月曜日")
    page = ("https://www.lib.nerima.tokyo.jp/viewer/info.html?id=11",
            "利用案内 | 練馬区立図書館 公式ホームページ", body * 4)
    kept = lookup._relevant_pages([page], "練馬区 図書館 開館時間")
    assert kept == [page]
    passage = lookup._passage(page[2], "練馬区 図書館 開館時間")
    assert "午前9時～午後8時" in passage


def test_failure_message_names_search_terms():
    message = lookup._fetch_failure_message(
        [(None, "web_no_relevant_page")], "練馬区 図書館 開館時間")
    assert "質問に関係する資料が見つかりませんでした" in message
    assert "検索語は「練馬区 図書館 開館時間」でした" in message


def test_region_extraction_prefers_municipality():
    assert lookup._region_from_text("東京都練馬区に住んでいます") == "練馬区"
    assert lookup._region_from_text("練馬区立図書館") == "練馬区"
    assert lookup._region_from_text("京都市の図書館") == "京都市"
