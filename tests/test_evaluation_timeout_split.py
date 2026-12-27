"""A slow evaluation worker must still finish the evaluation.

Timeouts are evaluator-side slowness, not a candidate verdict: the batch
splits and retries, a single execution retries with a growing allowance,
and every event is recorded with its stage and batch size.
"""
import asyncio

import pytest

from eva import laboratory
from eva.laboratory import EvaluationTimeout, collect_worker_diagnostics, evaluate_worker


def _program(marker):
    return {"input_type": "num", "output_type": "num",
            "ast": {"op": "const", "type": "num", "value": marker}}


def test_timeout_splits_batch_and_completes(monkeypatch, tmp_path):
    calls = []

    async def fake_once(programs, inputs, skills, scratch, **kwargs):
        calls.append((len(programs), len(inputs), kwargs.get("timeout")))
        if len(programs) * len(inputs) > 1:
            raise TimeoutError
        return [{"outputs": [programs[0]["ast"]["value"] + inputs[0]],
                 "steps": [1]}]

    monkeypatch.setattr(laboratory, "_evaluate_worker_once", fake_once)
    diagnostics = []
    result = asyncio.run(evaluate_worker(
        [_program(10), _program(20)], [1, 2], {}, tmp_path,
        stage="existing_skill_equivalence", diagnostics=diagnostics))
    assert [entry["outputs"] for entry in result] == [[11, 12], [21, 22]]
    assert diagnostics
    assert diagnostics[0]["stage"] == "existing_skill_equivalence"
    assert diagnostics[0]["action"] == "timeout_split_batch"
    assert diagnostics[0]["programs"] == 2 and diagnostics[0]["inputs"] == 2
    assert diagnostics[0]["executions"] == 4
    assert diagnostics[0]["timeout_s"] == laboratory.WORKER_TIMEOUT_SECONDS


def test_input_split_merges_outputs_steps_and_calls(monkeypatch, tmp_path):
    async def fake_once(programs, inputs, skills, scratch, **kwargs):
        if len(inputs) > 1:
            raise TimeoutError
        return [{"outputs": [inputs[0] * 2], "steps": [3],
                 "called_skills": [["skill-a"]]}]

    monkeypatch.setattr(laboratory, "_evaluate_worker_once", fake_once)
    result = asyncio.run(evaluate_worker(
        [_program(0)], [1, 2, 3], {}, tmp_path, record_calls=True))
    assert result == [{"outputs": [2, 4, 6], "steps": [3, 3, 3],
                       "called_skills": [["skill-a"]] * 3}]


def test_single_execution_retries_with_growing_allowance(monkeypatch, tmp_path):
    allowances = []

    async def fake_once(programs, inputs, skills, scratch, **kwargs):
        allowances.append(kwargs.get("timeout"))
        if len(allowances) < 3:
            raise TimeoutError
        return [{"outputs": [7], "steps": [1]}]

    monkeypatch.setattr(laboratory, "_evaluate_worker_once", fake_once)
    diagnostics = []
    result = asyncio.run(evaluate_worker(
        [_program(0)], [1], {}, tmp_path, stage="independent_evaluation",
        diagnostics=diagnostics))
    assert result[0]["outputs"] == [7]
    assert allowances == [laboratory.WORKER_TIMEOUT_SECONDS,
                          *laboratory.WORKER_TIMEOUT_ESCALATION[:2]]
    assert [event["action"] for event in diagnostics] == [
        "timeout_retry_single_execution"] * 2


def test_exhausted_single_execution_raises_with_diagnostics(monkeypatch, tmp_path):
    async def fake_once(programs, inputs, skills, scratch, **kwargs):
        raise TimeoutError

    monkeypatch.setattr(laboratory, "_evaluate_worker_once", fake_once)
    monkeypatch.setattr(laboratory, "WORKER_TIMEOUT_ESCALATION", (30,))
    with pytest.raises(EvaluationTimeout) as caught:
        asyncio.run(evaluate_worker(
            [_program(0)], [1], {}, tmp_path, stage="regression_check"))
    assert caught.value.diagnostics[-1]["action"] == \
        "timeout_exhausted_single_execution"
    assert caught.value.diagnostics[-1]["stage"] == "regression_check"


def test_oversized_packet_splits_instead_of_failing(monkeypatch, tmp_path):
    async def fake_once(programs, inputs, skills, scratch, **kwargs):
        if len(programs) > 1:
            raise ValueError("実験データの容量上限")
        return [{"outputs": [programs[0]["ast"]["value"]], "steps": [1]}]

    monkeypatch.setattr(laboratory, "_evaluate_worker_once", fake_once)
    result = asyncio.run(evaluate_worker(
        [_program(1), _program(2)], [0], {}, tmp_path))
    assert [entry["outputs"] for entry in result] == [[1], [2]]


def test_batch_over_worker_caps_splits_first(monkeypatch, tmp_path):
    seen = []

    async def fake_once(programs, inputs, skills, scratch, **kwargs):
        seen.append((len(programs), len(inputs)))
        assert len(programs) <= 12 and len(inputs) <= 120
        assert len(programs) * len(inputs) <= laboratory.MAX_BATCH_EXECUTIONS
        return [{"outputs": [0] * len(inputs), "steps": [1] * len(inputs)}
                for _ in programs]

    monkeypatch.setattr(laboratory, "_evaluate_worker_once", fake_once)
    result = asyncio.run(evaluate_worker(
        [_program(i) for i in range(13)], list(range(30)), {}, tmp_path))
    assert len(result) == 13
    assert all(len(entry["outputs"]) == 30 for entry in result)
    assert seen


def test_diagnostics_collected_from_ambient_scope(monkeypatch, tmp_path):
    async def fake_once(programs, inputs, skills, scratch, **kwargs):
        if len(programs) > 1:
            raise TimeoutError
        return [{"outputs": [1], "steps": [1]}]

    monkeypatch.setattr(laboratory, "_evaluate_worker_once", fake_once)

    async def run():
        with collect_worker_diagnostics() as events:
            await evaluate_worker([_program(1), _program(2)], [0], {},
                                  tmp_path, stage="skill_precheck")
            return events

    events = asyncio.run(run())
    assert events and events[0]["stage"] == "skill_precheck"


def test_real_worker_still_evaluates(tmp_path):
    result = asyncio.run(evaluate_worker(
        [{"input_type": "num", "output_type": "num",
          "ast": {"op": "input", "type": "num"}}], [41], {}, tmp_path))
    assert result[0]["outputs"] == [41]
