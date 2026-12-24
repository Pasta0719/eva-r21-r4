"""Conversation routing across everyday phrasing variants.

2026-12-24 sweep: the owner asked whether these small phrasing
stalls could be enumerated together instead of found one at a time
on the real machine.  Each route (broad news, current information,
general investigation, weather, local facility, follow-up,
confirmation affirmation, self records) was probed with preamble /
polite / casual / time-of-day / summary-style variants; the
combinations that fell out are pinned here.  The fix is one
request-shape normalisation shared by the routes, not a pattern
per utterance.
"""
import re
import unicodedata
from datetime import date, datetime, timedelta, timezone

from eva.cognition import dialogue_web as lookup

TODAY = date(2026, 12, 24)
NOW = datetime(2026, 12, 24, 15, 0,
               tzinfo=timezone(timedelta(hours=9)))
HEADLINES = "ニュース 見出し 2026年12月24日"


class _Store:
    def __init__(self, state=None):
        self.state = state or {}

    def get(self, *args, **kwargs):
        if args[:2] == ("operational", "dialogue-weather"):
            return self.state
        return {}

    def rows(self, *args, **kwargs):
        return []


class _App:
    def __init__(self, state=None):
        self.store = _Store(state)


def test_broad_news_phrasing_never_becomes_a_topic():
    for question in (
            "最近のニュース教えて", "今のニュースどうなってる？",
            "夜のニュースまとめてくれる？", "何か面白いニュースないかな",
            "今日のニュースを簡単に教えて", "ニュースをざっくり教えて",
            "今日のニュースを箇条書きで教えて", "時事ネタある？",
            "ニュースある？", "面白いニュースない？"):
        terms = lookup.search_terms(question, today=TODAY)
        assert terms == HEADLINES, question
        assert lookup._broad_news_terms(terms), question
    # A named topic stays topical in the same shapes.
    assert lookup.search_terms(
        "野球のニュースをざっくり教えて", today=TODAY) == \
        "野球 ニュース 見出し 2026年12月24日"


def test_current_information_synonyms_enter_the_route():
    cases = {
        "日経どう？": "株価 2026年12月24日",
        "昨日の試合どうだった？": "試合結果 2026年12月23日",
        "新しいiPhone出た？": "iPhone 新製品 発売 2026年12月24日",
        "電車遅れてる？": "電車 運行状況 2026年12月24日",
        "ドル円どうなってる？": "ドル円 為替 2026年12月24日",
        "株価どうなってる？": "株価 2026年12月24日",
    }
    for question, expected in cases.items():
        assert lookup.current_info_request(question), question
        assert lookup.search_terms(question, today=TODAY) == expected, \
            question


def test_request_shape_is_not_a_search_topic():
    for question in (
            "富士山の高さについて教えて", "富士山の高さをまとめて教えて",
            "富士山の高さ教えてくれない？",
            "すみません、富士山の高さを教えていただけますか",
            "ねえねえ、富士山の高さって知ってる？"):
        assert lookup.search_terms(question, today=TODAY) == \
            "富士山 高さ", question
    assert lookup.search_terms(
        "最新のPythonのバージョン教えて", today=TODAY) == \
        "Python latest version"
    assert lookup.search_terms(
        "確定申告の期限いつ？", today=TODAY) == "確定申告 期限"
    assert lookup.search_terms(
        "東京駅から新宿駅までどう行くの？", today=TODAY) == \
        "東京駅 新宿駅"


def test_weather_route_phrasing_and_news_topic():
    app = _App()
    # News whose topic is weather goes to headlines, not forecast,
    # and request shape never becomes a place name.
    for question in ("天気のニュース教えて", "天気予報のニュースある？",
                     "雨のニュース教えて"):
        assert lookup.weather_request(app, question, "t", TODAY, NOW) \
            is None, question
    for question, day in (("明日の天気をまとめて教えて", date(2026, 12, 25)),
                          ("天気どうなってる？", TODAY),
                          ("天気予報見せて", TODAY),
                          ("明日は雨？", date(2026, 12, 25)),
                          ("週末晴れる？", date(2026, 12, 26)),
                          ("雪積もる？", TODAY),
                          ("洗濯物干せる？", TODAY),
                          ("外の天気見てきて", TODAY)):
        found = lookup.weather_request(app, question, "t", TODAY, NOW)
        assert found is not None, question
        assert found[0] == (), (question, found)
        assert found[1] == day, (question, found)


def test_bare_facility_in_glued_phrasing_asks_region():
    for question in ("図書館何時から？", "近くの薬局どこ？",
                     "薬局どこにある？", "駅どこ？",
                     "コンビニ近くにある？", "図書館の場所教えて"):
        terms = lookup.search_terms(question, today=TODAY)
        assert terms, question
        assert lookup._local_facility(question, terms), \
            (question, terms)
    # A general topic about libraries is not the local library.
    terms = lookup.search_terms("図書館司書の資格を調べて", today=TODAY)
    assert lookup._local_facility("図書館司書の資格を調べて", terms) \
        is None


def test_topicless_followups_are_not_searches():
    for question in ("それはなぜ？", "もっと詳しく教えて", "続きを教えて",
                     "具体的には？", "それで？"):
        assert lookup.search_terms(question, today=TODAY) is None, \
            question


def test_confirmation_affirmation_shapes():
    for reply in ("うん", "その意味で", "そうです、それです", "はい、お願い"):
        assert lookup._AFFIRMATION.fullmatch(
            unicodedata.normalize("NFKC", reply).strip()), reply
    for reply in ("違います", "練馬区のことです"):
        assert not lookup._AFFIRMATION.fullmatch(reply), reply


def test_ordinary_conversation_stays_conversational():
    for question in ("こんにちは", "ありがとう", "元気？",
                     "おすすめの映画教えて", "どう思う？",
                     "この文章を要約して", "今何時？"):
        assert lookup.search_terms(question, today=TODAY) is None, \
            question
        assert not lookup.current_info_request(question), question
