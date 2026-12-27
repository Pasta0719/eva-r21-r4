"""Pre-learning model-alone baseline.

Definition: 「モデルが元からできない範囲」 is a task the bare model,
measured before learning, cannot solve stably.  These tests pin the
measurement (model alone, unseen inputs, several rounds, aggregate
only), the classification thresholds, and the claim rule: only a low
baseline plus an adopted high unseen score is a new capability; a
high baseline is recorded as already within the model.
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "work", "EVA"))
from eva.learning import Task
from eva.learning.model_baseline import (
    capability_claim, cached_measure, classify, exact_match, measure)


def _task(holdout=None):
    return Task(
        "experience:test", "各文字列の文字数→数列の合計 [lens]",
        "texts", "num",
        [(["a"], 1), (["ab", "c"], 3), (["abc"], 3), (["d", "ef"], 3)],
        holdout or [(["abcd"], 4), (["e", "fg"], 3),
                    (["hij", "k"], 4), (["lmno", "p"], 5)])


class FakeDeliberation:
    """Answers from a script; records every packet it was shown."""

    def __init__(self, rounds):
        self.rounds = list(rounds)
        self.packets = []

    async def infer(self, name, instructions, packet, schema, **kw):
        self.packets.append(packet)
        answers = self.rounds.pop(0)
        if isinstance(answers, Exception):
            raise answers
        return {"answers": answers}, "fake-model"


def test_classify_thresholds():
    assert classify(0.0) == "beyond_model"
    assert classify(0.5) == "beyond_model"
    assert classify(0.51) == "unstable"
    assert classify(0.79) == "unstable"
    assert classify(0.8) == "already_capable"
    assert classify(1.0) == "already_capable"
    assert classify(None) == "unmeasured"


def test_exact_match_types():
    assert exact_match(5, 5.0)
    assert not exact_match(5, 6)
    assert exact_match([1, 2], [1.0, 2])
    assert not exact_match([1], [1, 2])
    assert exact_match(["a"], ["a"])
    assert not exact_match("a", ["a"])
    assert exact_match(True, True)
    assert not exact_match(1, True)
    assert exact_match({"a": ["b"]}, {"a": ["b"]})
    assert not exact_match({"a": ["c"]}, {"a": ["b"]})


def test_measure_model_alone_unseen_inputs_aggregate_only():
    fake = FakeDeliberation([[4, 3, 4, 5]] * 3)
    record = asyncio.run(measure(fake, _task()))
    assert record["status"] == "measured"
    assert record["exact_rate"] == 1.0
    assert record["classification"] == "already_capable"
    assert record["trials"] == 12 and record["rounds"] == 3
    # The packet carried the task statement and unseen inputs only:
    # no training examples, no expected answers, no skills.
    for packet in fake.packets:
        assert set(packet) == {"current_eva", "task", "input_type",
                               "output_type", "inputs"}
        assert packet["current_eva"] == {"status": "baseline_measurement"}
        assert packet["inputs"] == [["abcd"], ["e", "fg"],
                                     ["hij", "k"], ["lmno", "p"]]
    # The stored record is an aggregate: no inputs, no answers.
    assert "inputs" not in record and "answers" not in record


def test_measure_low_rate_is_beyond_model():
    fake = FakeDeliberation([[0, 0, 0, 0], [4, 0, 0, 0], [0, 3, 0, 0]])
    record = asyncio.run(measure(fake, _task()))
    assert record["exact_rate"] == round(2 / 12, 4)
    assert record["classification"] == "beyond_model"


def test_measure_unstable_between_thresholds():
    fake = FakeDeliberation([[4, 3, 4, 0]] * 3)
    record = asyncio.run(measure(fake, _task()))
    assert record["exact_rate"] == 0.75
    assert record["classification"] == "unstable"


def test_measure_failure_is_unmeasured_not_zero():
    fake = FakeDeliberation([RuntimeError("down")] * 3)
    record = asyncio.run(measure(fake, _task()))
    assert record["status"] == "unmeasured"
    assert record["exact_rate"] is None
    assert record["classification"] == "unmeasured"


def test_measure_missing_answers_are_format_mismatch():
    # Three of four answers missing in every round: the zero is
    # mostly unreadable form, not evidence about the task, so the
    # measurement is unmeasured instead of beyond_model.
    # The format failure is retried once with the form stated
    # explicitly; still unreadable, so still unmeasured -- with
    # the retry and the recheck condition on the record.
    fake = FakeDeliberation([[4], [4], [4], [4], [4], [4]])
    record = asyncio.run(measure(fake, _task()))
    assert record["status"] == "unmeasured"
    assert record["reason"] == "format_mismatch"
    assert record["classification"] == "unmeasured"
    assert record["format_mismatch"] == 9
    assert record["content_rate"] == 1.0
    assert record["measurement_attempts"] == 2
    assert record["remeasured_after"] == "format_mismatch"
    assert record["retryable"] is True
    assert record["recheck_condition"]


def test_measure_normalises_representation_only_differences():
    fake = FakeDeliberation([["4", " 3 ", 4.0, "5"]] * 3)
    record = asyncio.run(measure(fake, _task()))
    assert record["status"] == "measured"
    assert record["exact_rate"] == 1.0
    assert record["format_normalised"] == 9
    assert record["format_mismatch"] == 0
    assert record["model_id"] == "fake-model"


def test_measure_mixed_models_is_unmeasured():
    class Swapping(FakeDeliberation):
        async def infer(self, name, instructions, packet, schema,
                        **kw):
            answers = self.rounds.pop(0)
            model = "model-a" if len(self.rounds) % 2 else "model-b"
            return {"answers": answers}, model

    fake = Swapping([[4, 3, 4, 5]] * 6)
    record = asyncio.run(measure(fake, _task()))
    assert record["status"] == "unmeasured"
    assert record["reason"] == "mixed_models"
    assert record["models"] == ["model-a", "model-b"]
    assert record["measurement_attempts"] == 2


def test_cached_baseline_without_model_name_is_remeasured():
    store = FakeStore()
    from eva.learning.model_baseline import cache_key
    store.put("operational", cache_key(_task()), {
        "status": "measured", "exact_rate": 0.0,
        "classification": "beyond_model", "model": "deadbeef"})
    fake = FakeDeliberation([[4, 3, 4, 5]] * 3)
    record = asyncio.run(cached_measure(store, fake, _task()))
    assert record["exact_rate"] == 1.0
    assert record["model_id"] == "fake-model"
    assert "reused" not in record


def test_claim_rules():
    low = {"exact_rate": 0.1, "classification": "beyond_model"}
    high = {"exact_rate": 0.95, "classification": "already_capable"}
    mid = {"exact_rate": 0.65, "classification": "unstable"}
    assert capability_claim(low, 1.0, True)["claim"] == "new_capability"
    assert capability_claim(high, 1.0, True)["claim"] == \
        "already_within_model"
    assert capability_claim(mid, 1.0, True)["claim"] == "inconclusive"
    assert capability_claim(None, 1.0, True)["claim"] == "inconclusive"
    assert capability_claim(low, 0.4, True)["claim"] == "inconclusive"
    assert capability_claim(low, 1.0, False)["claim"] == "not_adopted"
    claim = capability_claim(low, 1.0, True)
    assert claim["baseline_exact_rate"] == 0.1
    assert claim["post_holdout_score"] == 1.0


class FakeStore:
    def __init__(self):
        self.data = {}

    def get(self, table, key, default=None):
        return self.data.get((table, key), default if default is not None else {})

    def put(self, table, key, value):
        self.data[(table, key)] = value

    def local_experience(self, *a, **kw):
        from contextlib import nullcontext
        return nullcontext()


def test_cached_measure_reuses_and_keeps_unmeasured_pending():
    store = FakeStore()
    fake = FakeDeliberation([[0, 0, 0, 0]] * 3)
    first = asyncio.run(cached_measure(store, fake, _task()))
    assert first["classification"] == "beyond_model"
    # Second call: no further inference, same pre-learning record.
    second = asyncio.run(cached_measure(store, FakeDeliberation([]), _task()))
    assert second["exact_rate"] == first["exact_rate"]
    assert second["reused"] is True

    store2 = FakeStore()
    down = FakeDeliberation([RuntimeError("down")] * 3)
    assert asyncio.run(cached_measure(store2, down, _task()))["status"] \
        == "unmeasured"
    # Kept as a pending re-measurement, not as a result: visible
    # with its attempt count, and the next call measures again
    # instead of reusing it.
    pending = list(store2.data.values())[0]
    assert pending["status"] == "unmeasured"
    assert pending["pending_attempts"] == 1
    assert pending["recheck_condition"]
    back = FakeDeliberation([[4, 3, 4, 5]] * 3)
    record = asyncio.run(cached_measure(store2, back, _task()))
    assert record["status"] == "measured"
    assert record["exact_rate"] == 1.0


def test_evolution_records_baseline_and_claim_on_adoption(tmp_path):
    """Whole path: baseline measured before learning, claim recorded
    beside the post-learning unseen score on the adopted record."""
    from eva.evolution import Evolution
    from eva.memory import Store

    async def run():
        store = Store(tmp_path / "eva.db")
        evolution = Evolution(store, tmp_path / "scratch")
        measured = []

        async def fake_measure(task):
            measured.append(task.key)
            return {"status": "measured", "exact_rate": 0.0,
                    "correct": 0, "trials": 12, "rounds": 3,
                    "examples": 4, "classification": "beyond_model",
                    "model": "fake-model", "at": "2026-12-27T00:00:00Z"}

        evolution.model_baseline_measure = fake_measure
        examples = [(x, 1.75 * x * x + 11) for x in range(-8, 8)]
        task = Task("baseline:quadratic", "二次式の出力推定 [q]",
                    "num", "num", examples[::2], examples[1::2])
        result = await evolution.improve(task)
        assert measured == ["baseline:quadratic"]
        assert result["status"] == "adopted", result
        assert result["model_baseline"]["classification"] == "beyond_model"
        assert result["capability_claim"]["claim"] == "new_capability"
        assert result["capability_claim"]["baseline_exact_rate"] == 0.0
        assert result["capability_claim"]["post_holdout_score"] == 1.0
        store.close()

    asyncio.run(run())


def test_evolution_without_measure_hook_records_no_baseline(tmp_path):
    from eva.evolution import Evolution
    from eva.memory import Store

    async def run():
        store = Store(tmp_path / "eva.db")
        evolution = Evolution(store, tmp_path / "scratch")
        examples = [(x, 1.75 * x * x + 11) for x in range(-8, 8)]
        task = Task("baseline:none", "二次式の出力推定 [q]",
                    "num", "num", examples[::2], examples[1::2])
        result = await evolution.improve(task)
        assert result["status"] == "adopted", result
        assert "model_baseline" not in result
        store.close()

    asyncio.run(run())
