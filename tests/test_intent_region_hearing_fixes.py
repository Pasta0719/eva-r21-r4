"""Audit fixes: intent region/topic use, model-failure fallback,
and the voice-only kana facility modifier.

2026-12-24 audit probes:
- The intent classifier's region/topic were validated, recorded in
  provenance, and then dropped: region=練馬区 still ended in
  "どこの図書館ですか？" when the deterministic context lookup found
  no region, and the rewrite carried no interpretation note.  A
  fabricated proper noun （あの店 -> スターバックス新宿店) passed
  validation.
- _classify_intent / _reinterpret_hearing caught only
  Timeout/OSError/InferenceUnavailable/ValueError, so a RuntimeError
  from the model killed the whole turn (respond.py had no guard).
- The kana facility-modifier replacement fired on typed text and on
  real kana place names （サッポロの図書館）, and missed compound
  attributes （休館日と開館時間）.
"""
import asyncio
from types import SimpleNamespace

from eva.cognition import dialogue_recall, dialogue_web as lookup
from eva.cognition import respond as respond_module


class Trace:
    def stage(self, *args, **kwargs):
        pass


class FakeStore:
    def get(self, section, key, default=None):
        if section == "operational" and key == "dialogue-weather":
            return {}
        if section == "permissions" and key == "web":
            return {"enabled": True}
        return default if default is not None else {}

    def rows(self, *args, **kwargs):
        return []


def run_respond(monkeypatch, query, *, intent, history=()):
    web_calls = []

    async def generate(request):
        route, rewritten, topic, region = intent
        return {"route": route, "query": rewritten,
                "topic": topic, "region": region}, "fixture"

    async def fake_web(app, question, terms, turn, trace, allowed,
                       provenance, explicit=True, current=False):
        web_calls.append((question, terms))
        return f"{terms}について調べた答えです。", "public_lookup_web"

    async def fake_weather(app, question, turn, trace, allowed,
                           provenance, instant):
        return None

    monkeypatch.setattr(lookup, "_web", fake_web)
    monkeypatch.setattr(lookup, "_weather", fake_weather)
    monkeypatch.setattr(
        dialogue_recall, "recent",
        lambda store, turn, max_turns=8: list(history))
    app = SimpleNamespace(
        daily=SimpleNamespace(web_frontend="https://example.invalid",
                              protected_training=None),
        closed=False, store=FakeStore(),
        router=SimpleNamespace(generate=generate))
    bundle = SimpleNamespace(query=query, scopes=set(), issues=[],
                             public_research_status=False, rows=[],
                             provenance={})
    answer = asyncio.run(lookup.respond(app, bundle, "turn", Trace()))
    return answer, web_calls, bundle


def test_intent_region_from_context_steers_facility_search(monkeypatch):
    # The context names 練馬 without the 区 suffix, so the
    # deterministic region lookup finds nothing; the classifier's
    # region (grounded in that context) must be used instead of
    # asking which library.
    history = [{"role": "user", "text": "練馬に住んでるんだ"},
               {"role": "assistant", "text": "そうなんですね。"}]
    answer, web, bundle = run_respond(
        monkeypatch, "近所で本借りられるところ、まだ開いてる？",
        intent=("investigate", "図書館の開館時間を教えて",
                "図書館", "練馬区"),
        history=history)
    assert web and "練馬区" in web[-1][1] and "図書館" in web[-1][1]
    assert "どこの図書館ですか" not in answer[0]
    # The interpretation is named in the reply.
    assert answer[0].startswith("練馬区の図書館のこととして調べました。")
    assert bundle.provenance["intent_classification"]["region"] == "練馬区"


def test_intent_rewrite_names_its_interpretation(monkeypatch):
    answer, web, _bundle = run_respond(
        monkeypatch, "富士山って結局何メートルなのさ",
        intent=("investigate", "富士山の高さを教えて", "富士山", ""))
    assert web
    assert answer[0].startswith("富士山のこととして調べました。")


def test_fabricated_proper_noun_rewrite_is_rejected():
    original = "あの店の営業時間はどうなってる？"
    assert lookup._valid_intent(original, {
        "route": "investigate",
        "query": "スターバックス新宿店の営業時間を教えて",
        "topic": "スターバックス新宿店", "region": "新宿区"}) is None
    assert lookup._valid_intent(original, {
        "route": "investigate",
        "query": "上野動物園の開館時間を教えて",
        "topic": "上野動物園", "region": ""}) is None
    # The same name is fine when the conversation actually named it.
    assert lookup._valid_intent(original, {
        "route": "investigate",
        "query": "上野動物園の開館時間を教えて",
        "topic": "上野動物園", "region": ""},
        context=("上野動物園に行ったよ",)) is not None
    # Generic concepts may still be introduced by the rewrite.
    assert lookup._valid_intent("近所で本借りられるところ、まだ開いてる？", {
        "route": "investigate", "query": "図書館の開館時間を教えて",
        "topic": "図書館", "region": ""}) is not None


def test_ungrounded_region_is_dropped_not_used():
    # A region nothing in the utterance/context supports must not
    # steer the search; the rewrite itself stays usable.
    valid = lookup._valid_intent("近所で本借りられるところ、まだ開いてる？", {
        "route": "investigate", "query": "図書館の開館時間を教えて",
        "topic": "図書館", "region": "練馬区"})
    assert valid is not None and valid[3] == ""
    valid = lookup._valid_intent("近所で本借りられるところ、まだ開いてる？", {
        "route": "investigate", "query": "図書館の開館時間を教えて",
        "topic": "図書館", "region": "練馬区"},
        context=("練馬に住んでるんだ",))
    assert valid is not None and valid[3] == "練馬区"


def _failing_app(error):
    async def generate(request):
        raise error
    return SimpleNamespace(
        store=FakeStore(), router=SimpleNamespace(generate=generate))


def test_classifier_runtime_error_leaves_deterministic_routing():
    app = _failing_app(RuntimeError("fixture"))
    result = asyncio.run(lookup._classify_intent(
        app, "富士山って結局何メートルなのさ", "turn", Trace()))
    assert result is None


def test_reinterpretation_runtime_error_keeps_original_hearing():
    app = _failing_app(RuntimeError("fixture"))
    result = asyncio.run(lookup._reinterpret_hearing(
        app, "ネリマクの図書館の開館時間を教えて", "turn", Trace(),
        reasons=("search_empty",)))
    assert result is None


def test_dialogue_web_failure_falls_back_to_dialogue(monkeypatch):
    async def broken_respond(app, bundle, turn, trace):
        raise RuntimeError("fixture")

    async def fake_content(app, bundle, turn, trace):
        return "通常の会話の答えです。", "dialogue"

    monkeypatch.setattr(lookup, "respond", broken_respond)
    monkeypatch.setattr(respond_module, "_synthesize_content",
                        fake_content)
    app = SimpleNamespace(daily=SimpleNamespace())
    bundle = SimpleNamespace(query="質問", public_research_status=False)
    answer = asyncio.run(
        respond_module.synthesize(app, bundle, "turn", Trace()))
    assert answer == ("通常の会話の答えです。", "dialogue")


def _investigate(monkeypatch, query, *, history=(), voice=False):
    monkeypatch.setattr(dialogue_recall, "recent",
                        lambda store, turn, max_turns=8: list(history))
    searched = []

    async def fake_web(app, question, terms, turn, trace, allowed,
                       provenance, *, explicit, current):
        searched.append(terms)
        return "開館時間は9時からです。", "public_lookup_read"

    monkeypatch.setattr(lookup, "_web", fake_web)
    app = SimpleNamespace(store=FakeStore())
    result = asyncio.run(lookup._investigate(
        app, query, "turn", Trace(), lambda: True, {}, "", False,
        voice=voice))
    return result, searched


_NERIMA_HISTORY = [
    {"role": "user", "text": "練馬区の図書館の開館時間を教えて"},
    {"role": "assistant", "text": "調べました。"},
]


def test_kana_modifier_not_replaced_for_typed_text(monkeypatch):
    _result, searched = _investigate(
        monkeypatch, "リノックの図書館、開館時間について調べて",
        history=_NERIMA_HISTORY, voice=False)
    assert searched == ["リノック 図書館 開館時間"]


def test_real_kana_place_name_is_searched_as_asked(monkeypatch):
    for voice in (False, True):
        _result, searched = _investigate(
            monkeypatch, "サッポロの図書館の開館時間を教えて",
            history=_NERIMA_HISTORY, voice=voice)
        assert searched == ["サッポロ 図書館 開館時間"], voice


def test_misheard_modifier_compound_attribute(monkeypatch):
    for query in ("リノックの図書館の休館日と開館時間を教えて",
                  "リノックの図書館の開館時間と休館日を教えて"):
        result, searched = _investigate(
            monkeypatch, query, history=_NERIMA_HISTORY, voice=True)
        assert searched and searched[0].startswith("練馬区 図書館"), \
            (query, searched)
        assert result[0].startswith(
            "練馬区の図書館のこととして調べました。"), query
