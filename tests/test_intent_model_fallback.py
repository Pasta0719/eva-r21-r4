"""Intent classification for phrasings no enumeration covers.

2026-12-24: after a sweep of ~130 everyday phrasings the owner asked
whether the 131st phrasing would simply not work.  Deterministic
routing stays first (weather / current-information wording, clean
noun-phrase terms); only a turn it cannot place confidently -- terms
missing or carrying predicate fragments -- goes to EVA's model, which
classifies the intent and rewrites it as a plain question for the
same guarded routes.  The phrasings below are deliberately not in the
routing sweep's enumeration.
"""
import asyncio
import json
from types import SimpleNamespace

from eva.cognition import dialogue_web as lookup


class Trace:
    def stage(self, *args, **kwargs):
        pass


class FakeStore:
    def __init__(self):
        self.db = SimpleNamespace(execute=lambda *a, **k: [])

    def get(self, section, key, default=None):
        if section == "operational" and key == "dialogue-weather":
            return {}
        if section == "permissions" and key == "web":
            return {"enabled": True}
        return default if default is not None else {}

    def rows(self, *args, **kwargs):
        return []


# Novel phrasings: indirect weather, FX, news, facility, general fact.
NOVEL = {
    "外に出たら濡れちゃう感じ？":
        ("weather", "今日の天気を教えて", "天気", ""),
    "財布に優しい円の動きになってる？":
        ("current", "ドル円相場を教えて", "ドル円相場", ""),
    "世間は今何で騒いでるの":
        ("current", "今日のニュースを教えて", "ニュース", ""),
    "近所で本借りられるところ、まだ開いてる？":
        ("investigate", "図書館の開館時間を教えて", "図書館", ""),
    "富士山って結局何メートルなのさ":
        ("investigate", "富士山の高さを教えて", "富士山", ""),
    "電車止まってたりしない？":
        ("current", "電車の運行状況を教えて", "運行状況", ""),
    "今日の世の中の動き、ざっと掴みたい":
        ("current", "今日のニュースを教えて", "ニュース", ""),
}


def run_respond(monkeypatch, query, *, intent=None, scopes=(),
                fail=False):
    """respond() with Web, weather and the model faked at their seams."""
    intent_calls, web_calls, weather_calls = [], [], []

    async def generate(request):
        assert request.local_only
        assert request.request_id.endswith(":intent-classify")
        packet = json.loads(request.messages[-1]["content"])
        intent_calls.append(packet["発話"])
        if fail:
            raise lookup.InferenceUnavailable("fixture")
        route, rewritten, topic, region = intent
        return {"route": route, "query": rewritten,
                "topic": topic, "region": region}, "fixture"

    async def fake_web(app, question, terms, turn, trace, allowed,
                       provenance, explicit=True, current=False):
        web_calls.append((question, terms, current))
        return f"{terms}について調べた答えです。", "public_lookup_web"

    async def fake_weather(app, question, turn, trace, allowed,
                           provenance, instant):
        weather_calls.append(question)
        if "天気" in question and "教えて" in question:
            return "今日は晴れです。", "public_lookup_weather"
        return None

    monkeypatch.setattr(lookup, "_web", fake_web)
    monkeypatch.setattr(lookup, "_weather", fake_weather)
    app = SimpleNamespace(
        daily=SimpleNamespace(web_frontend="https://example.invalid",
                              protected_training=None),
        closed=False, store=FakeStore(),
        router=SimpleNamespace(generate=generate))
    bundle = SimpleNamespace(query=query, scopes=set(scopes), issues=[],
                             public_research_status=False, rows=[],
                             provenance={})
    answer = asyncio.run(lookup.respond(app, bundle, "turn", Trace()))
    return answer, intent_calls, web_calls, weather_calls, bundle


def test_novel_phrasings_are_ambiguous_to_deterministic_routing():
    for question in NOVEL:
        assert lookup._intent_ambiguous(question), question


def test_clear_turns_never_pay_a_model_call():
    for question in (
            "明日の天気を教えて", "現時点のドル円相場を調べて教えて",
            "今日、お昼のニュースについてまとめて教えて",
            "練馬区の図書館の開館時間を教えて", "富士山の高さは？",
            "最新のPythonのバージョン教えて"):
        assert not lookup._intent_ambiguous(question), question
    # Ordinary conversation stays conversational, unclassified.
    for question in (
            "こんにちは", "ありがとう", "元気？", "どう思う？",
            "おすすめの映画教えて", "猫と犬どっちが好き？",
            "この文章を要約して", "もっと詳しく教えて", "それはなぜ？"):
        assert not lookup._intent_ambiguous(question), question


def test_novel_phrasings_route_by_model_intent(monkeypatch):
    for question, intent in NOVEL.items():
        answer, calls, web, weather, bundle = run_respond(
            monkeypatch, question, intent=intent)
        assert calls == [question], question
        assert answer is not None, question
        assert bundle.provenance["intent_classification"]["route"] \
            == intent[0], question
        if intent[0] == "weather":
            assert weather[-1] == intent[1], question
            assert answer[1] == "public_lookup_weather", question
        elif "図書館" in intent[1]:
            # Bare facility with no region in context: the rewritten
            # question reaches the facility route, which asks the
            # region instead of searching nationwide.
            assert "どこの図書館ですか" in answer[0], question
        else:
            # The rewritten plain question is what gets investigated,
            # with clean terms, never the original fragments.
            assert web and web[-1][0] == intent[1], (question, web)
            assert lookup.search_terms(intent[1]) == web[-1][1], question


def test_conversation_intent_returns_to_dialogue(monkeypatch):
    answer, calls, web, _weather, _bundle = run_respond(
        monkeypatch, "最近なんか面白いことあった？",
        intent=("conversation", "", "", ""))
    assert calls and answer is None and not web


def test_classifier_failure_keeps_deterministic_result(monkeypatch):
    # Model down: the turn still investigates with deterministic terms
    # instead of failing or refusing.
    answer, calls, web, _weather, _bundle = run_respond(
        monkeypatch, "富士山って結局何メートルなのさ", fail=True)
    assert calls and answer is not None and web


def test_invented_numbers_and_private_rewrites_are_rejected():
    original = "あの山って結局何メートルなのさ"
    assert lookup._valid_intent(original, {
        "route": "investigate", "query": "富士山の高さは3776メートルですか",
        "topic": "富士山", "region": ""}) is None
    assert lookup._valid_intent(original, {
        "route": "investigate",
        "query": "私の友達の田中さんの住所を教えて",
        "topic": "", "region": ""}) is None
    assert lookup._valid_intent(original, {
        "route": "investigate", "query": "富士山の高さを教えて",
        "topic": "富士山", "region": ""})[0] == "investigate"


def test_ambiguous_turn_misread_as_self_reaches_classifier(monkeypatch):
    # A novel external request carrying a self scope is not vetoed
    # before classification; a confirmed external intent investigates.
    answer, calls, web, _weather, _bundle = run_respond(
        monkeypatch, "世間は今何で騒いでるの",
        intent=NOVEL["世間は今何で騒いでるの"], scopes={"self"})
    assert calls and answer is not None and web
    # Unconfirmed (classifier down), the self route keeps the turn.
    answer, calls, web, _weather, _bundle = run_respond(
        monkeypatch, "世間は今何で騒いでるの", scopes={"self"},
        fail=True)
    assert calls and answer is None and not web
