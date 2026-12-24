"""Context-fragment hallucinations must not enter as user speech.

2026-12-24 16:48 real machine: while EVA was not speaking, a user
utterance appeared made of the recent news headlines and the library
answer ("練馬区立美術館の開館時間 C・イーストウッドさん 死因判明
見出し ルフィ 広域強盗事件 ...").  The recogniser is biased toward
recent proper nouns, so noise can come back as those very words.
Suspect hearings are re-heard without the bias and only kept when
the unbiased hearing recognisably agrees.
"""
import asyncio
from types import SimpleNamespace

import numpy as np

import eva.perception as perception
from eva.perception import live_audio

REFERENCES = [
    "いまの見出しです。「“ルフィ”広域強盗事件 渡邉被告 死刑判決を"
    "不服として控訴」（NHK）、「名古屋 強盗事件の逃走車両を運転か "
    "偽造ナンバー容疑 1人逮捕」（NHK）、「C・イーストウッドさん "
    "死因判明」（Yahoo!ニュース）。",
    "練馬区の図書館の開館時間のこととして調べました。本文まで読めた"
    "資料は「練馬区立美術館」、「練馬区立平和台図書館」です。",
]

HALLUCINATED = (
    "練馬区立美術館の開館時間 C・イーストウッドさん 死因判明 見出し "
    "ルフィ 広域強盗事件 逃走車両 運転か 偽造 名古屋 強盗事件 "
    "逃走車両 運転か 偽造 名古屋 強盗事件")


def test_headline_fragments_are_suspect_even_with_strong_acoustics():
    coverage, matched = perception.context_overlap(
        HALLUCINATED, REFERENCES)
    assert coverage >= .60 and matched >= 3
    # Strong segment acoustics do not clear a fragment string: game
    # or room noise is real sound, it just is not the owner speaking.
    assert perception.context_hallucination_suspect(
        HALLUCINATED, REFERENCES,
        {"no_speech_prob": 0.02, "avg_logprob": -0.1,
         "min_avg_logprob": -0.2},
        speech_bounds=(0.0, 8.0))


def test_legitimate_topic_question_is_not_suspect():
    assert not perception.context_hallucination_suspect(
        "練馬区立美術館の開館時間を教えて", REFERENCES,
        {"no_speech_prob": 0.02, "avg_logprob": -0.1},
        speech_bounds=(0.0, 2.5))
    assert not perception.context_hallucination_suspect(
        "名古屋の強盗事件の続きはどうなったの？", REFERENCES,
        {"no_speech_prob": 0.02, "avg_logprob": -0.1},
        speech_bounds=(0.0, 2.5))


def test_clear_sentence_repeating_recent_words_is_not_suspect():
    assert not perception.context_hallucination_suspect(
        "ルフィ広域強盗事件と名古屋強盗事件の見出しをもう一度読んでください",
        REFERENCES,
        {"no_speech_prob": 0.02, "avg_logprob": -0.1,
         "min_avg_logprob": -0.2},
        speech_bounds=(0.0, 6.0))


def test_weak_acoustics_make_heavy_overlap_suspect():
    assert perception.context_hallucination_suspect(
        "練馬区立美術館の開館時間と名古屋強盗事件を教えて", REFERENCES,
        {"no_speech_prob": 0.5, "avg_logprob": -0.2},
        speech_bounds=(0.0, 4.0))


class _Store:
    def __init__(self):
        self.values = {}
        self.path = SimpleNamespace(parent=None)

    def get(self, _kind, key, default=None):
        return self.values.get(key, {} if default is None else default)

    def put(self, _kind, key, value):
        self.values[key] = value

    def rows(self, _table, _limit, **filters):
        if filters.get("kind") == "assistant":
            return [(str(index), {"text": text})
                    for index, text in enumerate(REFERENCES)]
        return []


def _tool(monkeypatch, hearings):
    store = _Store()
    tool = perception.Perception(
        store, None, None,
        SimpleNamespace(storage_available=lambda: True))
    monkeypatch.setattr(tool, "_local_voice_model",
                        lambda config: SimpleNamespace(name="model"))
    clip = live_audio.Utterance(
        np.zeros(16000 * 8, dtype=np.float32), 0, 16000 * 8)
    monkeypatch.setattr(tool, "_microphone_utterance",
                        lambda device, stop, on_event=None: clip)
    calls = []

    async def transcribe(audio, **kwargs):
        calls.append(kwargs)
        tool.last_voice_confidence = {
            "no_speech_prob": 0.02, "avg_logprob": -0.1}
        return hearings.pop(0)
    monkeypatch.setattr(tool, "transcribe", transcribe)
    return tool, store, calls


def test_suspect_hearing_dropped_when_unbiased_rehear_disagrees(monkeypatch):
    tool, store, calls = _tool(monkeypatch, [
        f"[0.0-8.0 秒] {HALLUCINATED}",
        "[0.0-8.0 秒] あー",
    ])
    assert asyncio.run(tool.voice_input(conversation=True)) == ""
    # First hearing is biased, the verification hearing is not.
    assert calls[0].get("hotwords")
    assert not calls[1].get("hotwords") and not calls[1].get("hint")
    heard = store.values["voice-last"]
    assert heard["text"] == ""
    assert heard["event"] == "context_hallucination"
    assert "取り込みませんでした" in heard["message"]


def test_suspect_hearing_kept_when_unbiased_rehear_agrees(monkeypatch):
    # The owner really reading the fragments aloud (or interrupting
    # with them) survives: the unbiased hearing recognises the same
    # words, and that unbiased text is what enters the conversation.
    tool, store, calls = _tool(monkeypatch, [
        f"[0.0-8.0 秒] {HALLUCINATED}",
        f"[0.0-8.0 秒] {HALLUCINATED}",
    ])
    assert asyncio.run(tool.voice_input(conversation=True)) == HALLUCINATED
    assert len(calls) == 2
    assert store.values["voice-last"]["text"] == HALLUCINATED


def test_ordinary_hearing_is_not_reheard(monkeypatch):
    tool, store, calls = _tool(monkeypatch, [
        "[0.0-2.0 秒] 練馬区立美術館の開館時間を教えて",
    ])
    assert asyncio.run(tool.voice_input(conversation=True)) == \
        "練馬区立美術館の開館時間を教えて"
    assert len(calls) == 1


def test_say_records_spoken_text_for_echo_checks(monkeypatch):
    monkeypatch.delenv("EVA_DESKTOP_SPEECH", raising=False)
    store = _Store()
    tool = perception.Perception(
        store, None, None,
        SimpleNamespace(storage_available=lambda: True))
    monkeypatch.setattr(perception, "_sapi",
                        lambda text, stop=None, on_play=None: None)
    asyncio.run(tool.say("名古屋 強盗事件の見出しです"))
    assert "名古屋 強盗事件の見出しです" in tool._recent_reference_texts()
