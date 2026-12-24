"""General mishearing reinterpretation beyond the canonical phrases.

Voice recognition garbles proper nouns (上野動物園 -> ウエノドーブツエン),
kanji (開館時間 -> 快感時間) and general questions (住民票の写し ->
住民票の牛), not only ドル円相場.  A suspicious voice turn is
reinterpreted by the local model and investigated under the guessed
reading, named in the reply; a meaningful question (トルエンの毒性は？)
and typed input are never reinterpreted.
"""
import asyncio
import json
import sys
from types import ModuleType, SimpleNamespace
from threading import Lock

from eva.cognition import dialogue_web as lookup
import eva.perception as perception


class Trace:
    def stage(self, *args, **kwargs):
        pass


class FakeStore:
    def __init__(self, episode=None, voice_last=None):
        self.episode = episode or {}
        self.voice_last = voice_last or {}
        self.db = SimpleNamespace(execute=lambda *a, **k: [])

    def get(self, section, key, default=None):
        if section == "episodes":
            return self.episode
        if section == "operational" and key == "voice-last":
            return self.voice_last
        if section == "operational" and key == "dialogue-weather":
            return {}
        if section == "permissions" and key == "web":
            return {"enabled": True}
        return default if default is not None else {}

    def rows(self, *args, **kwargs):
        return []


def run_respond(monkeypatch, query, *, voice=True, confidence=None,
                guesses=None, web_results=None):
    """respond() with the Web lookup and model faked at their seams."""
    guesses = guesses or {}
    hearing_calls, web_calls = [], []
    results = list(web_results or [])

    async def generate(request):
        assert request.local_only
        assert request.request_id.endswith(":hearing-reinterpret")
        packet = json.loads(request.messages[-1]["content"])
        hearing_calls.append(packet)
        guess = guesses.get(packet["聞き取った文"])
        if isinstance(guess, list):
            guess = guess.pop(0) if guess else None
        if guess is None:
            return {"changed": False, "text": packet["聞き取った文"],
                    "label": ""}, "fixture"
        return guess, "fixture"

    async def fake_web(app, question, terms, turn, trace, allowed,
                       provenance, explicit=True, current=False):
        web_calls.append((question, terms))
        if results:
            return results.pop(0)
        return f"{terms}について調べた答えです。", "public_lookup_web"

    async def no_weather(*args, **kwargs):
        return None

    monkeypatch.setattr(lookup, "_web", fake_web)
    monkeypatch.setattr(lookup, "_weather", no_weather)
    provenance = {"voice_transcribed": True} if voice else {}
    if confidence:
        provenance["voice_confidence"] = confidence
    app = SimpleNamespace(
        daily=SimpleNamespace(web_frontend="https://example.invalid",
                              protected_training=None),
        closed=False,
        store=FakeStore(episode={"text": query, "provenance": provenance}),
        router=SimpleNamespace(generate=generate))
    bundle = SimpleNamespace(query=query, scopes=set(), issues=[],
                             public_research_status=False, rows=[],
                             provenance={})
    answer = asyncio.run(lookup.respond(app, bundle, "turn", Trace()))
    return answer, hearing_calls, web_calls, bundle


def test_misheard_proper_noun_is_reinterpreted_and_investigated(monkeypatch):
    heard = "ウエノドーブツエンのカイカンジカンを教えて"
    answer, hearing, web, bundle = run_respond(
        monkeypatch, heard,
        guesses={heard: {"changed": True,
                         "text": "上野動物園の開館時間を教えて",
                         "label": "上野動物園の開館時間"}})
    assert answer[0].startswith("上野動物園の開館時間のこととして調べました。")
    assert web and web[0][0] == "上野動物園の開館時間を教えて"
    assert "上野動物園" in web[0][1] and "開館時間" in web[0][1]
    assert bundle.provenance["hearing_reinterpretation"]["heard"] == heard
    assert "long_katakana_run" in hearing[0]["聞き違いを疑う理由"]


def test_kanji_misconversion_with_low_confidence(monkeypatch):
    heard = "上野動物園の快感時間は？"
    answer, hearing, web, _ = run_respond(
        monkeypatch, heard,
        confidence={"avg_logprob": -0.92, "min_avg_logprob": -1.1,
                    "no_speech_prob": 0.05, "score": 0.4},
        guesses={heard: {"changed": True,
                         "text": "上野動物園の開館時間は？",
                         "label": "上野動物園の開館時間"}})
    assert answer[0].startswith("上野動物園の開館時間のこととして調べました。")
    assert web[0][0] == "上野動物園の開館時間は？"
    assert hearing[0]["聞き違いを疑う理由"] == ["low_confidence"]


def test_misheard_product_name(monkeypatch):
    heard = "アイフォーンのサイシンキシュを教えて"
    answer, _hearing, web, _ = run_respond(
        monkeypatch, heard,
        guesses={heard: {"changed": True,
                         "text": "iPhoneの最新機種を教えて",
                         "label": "iPhoneの最新機種"}})
    assert answer[0].startswith("iPhoneの最新機種のこととして調べました。")
    assert "iPhone" in web[0][1]


def test_search_empty_reinterprets_general_question(monkeypatch):
    # No surface suspicion and solid confidence: the empty search is
    # the evidence, and the guessed reading is searched again.
    heard = "住民票の牛の取り方を教えて"
    answer, hearing, web, _ = run_respond(
        monkeypatch, heard,
        confidence={"avg_logprob": -0.15, "score": 0.86},
        guesses={heard: {"changed": True,
                         "text": "住民票の写しの取り方を教えて",
                         "label": "住民票の写しの取り方"}},
        web_results=[("公開情報を確認できませんでした。",
                      "public_lookup_unavailable"),
                     ("住民票の写しは市区町村の窓口で取れます。",
                      "public_lookup_web")])
    assert [call[0] for call in web] == [
        heard, "住民票の写しの取り方を教えて"]
    assert answer[0].startswith("住民票の写しの取り方のこととして調べました。")
    assert "search_empty" in hearing[0]["聞き違いを疑う理由"]


def test_search_empty_retries_after_model_kept_original(monkeypatch):
    # A pre-search reinterpretation that kept the hearing used to
    # block the search-empty retry entirely.  The empty search is
    # new evidence, so the model is asked again with it.
    heard = "ウエノドーブツエンのカイカンジカンを教えて"
    answer, hearing, web, _ = run_respond(
        monkeypatch, heard,
        guesses={heard: [None,
                         {"changed": True,
                          "text": "上野動物園の開館時間を教えて",
                          "label": "上野動物園の開館時間"}]},
        web_results=[("公開情報を確認できませんでした。",
                      "public_lookup_unavailable"),
                     ("上野動物園は9時30分に開きます。",
                      "public_lookup_web")])
    assert len(hearing) == 2
    assert "search_empty" in hearing[1]["聞き違いを疑う理由"]
    assert [call[0] for call in web] == [
        heard, "上野動物園の開館時間を教えて"]
    assert answer[0].startswith("上野動物園の開館時間のこととして調べました。")


def test_meaningful_questions_are_never_reinterpreted(monkeypatch):
    for query in ("トルエンの毒性は？", "上野動物園の開館時間は？",
                  "富士山の高さは？", "今のトルエン価格はどうですか"):
        answer, hearing, web, _ = run_respond(
            monkeypatch, query,
            confidence={"avg_logprob": -0.12, "score": 0.89})
        assert hearing == [], query
        assert web and web[0][0] == query, query
        assert "こととして調べました" not in answer[0], query


def test_typed_input_is_never_reinterpreted(monkeypatch):
    heard = "ウエノドーブツエンのカイカンジカンを教えて"
    answer, hearing, web, _ = run_respond(monkeypatch, heard, voice=False)
    assert hearing == []
    assert web and web[0][0] == heard


def test_model_keeping_original_leaves_hearing_alone(monkeypatch):
    heard = "ウエノドーブツエンのカイカンジカンを教えて"
    answer, hearing, web, _ = run_respond(monkeypatch, heard)
    assert len(hearing) == 1
    assert web and web[0][0] == heard
    assert "こととして調べました" not in answer[0]


def test_suspicion_signals_and_validation_guards():
    solid = {"avg_logprob": -0.1, "score": 0.9}
    assert lookup.hearing_suspicion("トルエンの毒性は？", solid,
                                    "トルエン 毒性") == ()
    assert "low_confidence" in lookup.hearing_suspicion(
        "上野動物園の快感時間は？", {"avg_logprob": -0.9}, "上野動物園")
    assert "no_search_terms" in lookup.hearing_suspicion(
        "あれはどうなっていますか？", solid, None)
    # Guesses that invent numbers, carry private material, balloon in
    # length or cannot be searched are rejected, whatever the model says.
    assert lookup._valid_reinterpretation(
        "カイカンジカンは？", "開館時間は9時からですか？") is None
    assert lookup._valid_reinterpretation(
        "タナカサンノデンワバンゴウを教えて",
        "田中さんの電話番号を教えて") is None
    assert lookup._valid_reinterpretation(
        "カブカは？", "株価" + "の話" * 40 + "を教えて") is None
    assert lookup._valid_reinterpretation(
        "ウエノドーブツエンのカイカンジカンを教えて",
        "上野動物園の開館時間を教えて") == "上野動物園の開館時間を教えて"


def test_voice_hearing_episode_is_authoritative():
    # A typed turn identical to the last voice transcript is still typed.
    app = SimpleNamespace(store=FakeStore(
        episode={"text": "株価は？", "provenance": {}},
        voice_last={"text": "株価は？",
                    "confidence": {"avg_logprob": -0.9}}))
    assert lookup._voice_hearing(app, "t", "株価は？") == (False, None)
    app.store.episode = {"text": "株価は？", "provenance": {
        "voice_transcribed": True,
        "voice_confidence": {"avg_logprob": -0.2}}}
    voice, confidence = lookup._voice_hearing(app, "t", "株価は？")
    assert voice and confidence["avg_logprob"] == -0.2


def test_noun_words_and_hotwords_bias_recognition():
    words = perception.noun_like_words([
        "上野動物園の開館時間を調べました",
        "練馬区の天気予報は晴れです",
        "上野動物園は9時30分に開きます",
    ])
    assert "上野動物園" in words and "開館時間" in words
    assert "練馬区" in words
    hotwords = perception.voice_hotwords(words)
    assert hotwords.startswith(words[0])
    assert "ドル円相場" in hotwords and "開館時間" in hotwords


def _fake_whisper(monkeypatch, transcribe_fn):
    class Whisper:
        def __init__(self, path, **options):
            pass
        transcribe = transcribe_fn
    module = ModuleType("faster_whisper")
    module.WhisperModel = Whisper
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    return SimpleNamespace(whisper_lock=Lock(), whisper_path=None,
                           last_voice_confidence=None)


def _segment(text, logprob, silence=0.02):
    return SimpleNamespace(start=0.0, end=1.0, text=text,
                           avg_logprob=logprob, no_speech_prob=silence)


def test_transcribe_passes_hotwords_and_records_confidence(monkeypatch):
    calls = []
    def transcribe(self, audio, **options):
        calls.append(options)
        return iter([_segment("上野動物園の開館時間は", -0.8)]), None
    worker = _fake_whisper(monkeypatch, transcribe)
    text = perception.Perception._transcribe(
        worker, "fixture", [], "ja", conversation=True, segmented=True,
        hint="会話の話題：上野動物園。", hotwords="上野動物園 開館時間 ドル円相場")
    assert "上野動物園" in text
    assert calls[0]["hotwords"] == "上野動物園 開館時間 ドル円相場"
    # Hotwords and the initial prompt are not stacked: prompt text is
    # what Whisper continues out of noise, so doubling the recent
    # topic bias manufactures context fragments.
    assert "initial_prompt" not in calls[0]
    confidence = worker.last_voice_confidence
    assert confidence["avg_logprob"] == -0.8
    assert 0.44 < confidence["score"] < 0.46


def test_transcribe_without_hotwords_support_does_not_break(monkeypatch):
    seen = {}
    def transcribe(self, audio, language=None, beam_size=None,
                   vad_filter=None, temperature=None,
                   condition_on_previous_text=None, initial_prompt=None):
        seen["initial_prompt"] = initial_prompt
        return iter([_segment("株価は", -0.1)]), None
    worker = _fake_whisper(monkeypatch, transcribe)
    text = perception.Perception._transcribe(
        worker, "fixture", [], "ja", conversation=True, segmented=True,
        hint="会話の話題：株価。", hotwords="株価 ドル円相場")
    assert "株価は" in text
    # Without hotwords support the prompt form is the fallback bias.
    assert seen["initial_prompt"] == "会話の話題：株価。"
    assert worker.last_voice_confidence["score"] > 0.9


def test_voice_last_carries_confidence():
    stored = {}
    worker = SimpleNamespace(
        last_voice_events=[], last_voice_event="",
        last_voice_truncated="",
        last_voice_confidence={"avg_logprob": -0.8, "score": 0.45},
        store=SimpleNamespace(
            put=lambda section, key, payload: stored.update(payload)))
    payload = perception.Perception._record_voice_last(worker, "株価は")
    assert payload["confidence"]["avg_logprob"] == -0.8
    assert stored["text"] == "株価は"
