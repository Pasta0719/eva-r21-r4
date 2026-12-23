"""EVA-written learning methods, compared and adopted on evidence."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "work" / "EVA"))

from eva.learning import Task, record_method, select_method, select_strategy
from eva.learning.method_evidence import (
    parse_method_spec, register_proposed_method, refresh_method_status)
from eva.memory import Store


def _task(key="t1", inp="nums", out="num"):
    return Task(key, "課題", inp, out,
                [([1], 1), ([2], 2), ([3], 3), ([4], 4)],
                [([5], 5), ([6], 6), ([7], 7), ([8], 8)])


def _store(tmp_path):
    return Store(tmp_path / "eva.db")


def test_parse_and_register_proposed_method(tmp_path):
    store = _store(tmp_path)
    spec = parse_method_spec("method/1:stages=novelty>compose;recipes=off;budget=80")
    assert spec and not spec["builtin"] and spec["budget"] == 80
    assert parse_method_spec("method/1:stages=reuse>compose;recipes=on;budget=40")["id"] == "reuse"
    assert parse_method_spec("好きなやり方") is None
    assert parse_method_spec("method/1:stages=reuse>reuse") is None
    method_id = register_proposed_method(
        store, "method/1:stages=novelty>compose;recipes=off;budget=80", "nums>num")
    assert method_id.startswith("method:")
    row = store.get("operational", "proposed_learning_method:" + method_id)
    assert row["status"] == "candidate"  # claim alone does not adopt


def test_selection_compares_all_methods_on_evidence(tmp_path):
    store = _store(tmp_path)
    task = _task()
    # Reuse keeps failing, compose keeps succeeding: compose must win even
    # though the old fixed rule would have picked reuse at >=45% or compose
    # only by elimination. Novelty evidence is also counted, not ignored.
    for _ in range(6):
        record_method(store, task, "reuse", False, 40, {})
        record_method(store, task, "compose", True, 10, {})
        record_method(store, task, "novelty", False, 40, {})
    chosen, spec, receipt = select_method(store, task, True)
    assert chosen == "compose"
    assert receipt["reason"] == "highest_evidence_score"
    assert set(receipt["methods"]) >= {"reuse", "compose", "novelty"}
    assert receipt["methods"]["novelty"]["trials"] == 6
    assert select_strategy(store, task, True) == "compose"


def test_proposed_method_can_win_and_be_adopted_across_shapes(tmp_path):
    store = _store(tmp_path)
    method_id = register_proposed_method(
        store, "method/1:stages=compose>novelty;recipes=on;budget=60", "nums>num")
    task = _task()
    other = _task("t2", "text", "num")
    for _ in range(4):
        record_method(store, task, method_id, True, 8, {})
        record_method(store, other, method_id, True, 8, {})
        record_method(store, task, "compose", False, 40, {})
    assert refresh_method_status(store, method_id) == "adopted"
    chosen, spec, receipt = select_method(store, task, True)
    assert chosen == method_id
    assert spec["stages"] == ["compose", "novelty"]


def test_candidate_not_adopted_without_cross_shape_evidence(tmp_path):
    store = _store(tmp_path)
    method_id = register_proposed_method(
        store, "method/1:stages=novelty>reuse;recipes=on;budget=60", "nums>num")
    task = _task()
    for _ in range(5):
        record_method(store, task, method_id, True, 8, {})
    # One shape only: still a candidate, however good it looks there.
    assert refresh_method_status(store, method_id) == "candidate"


def test_stagnation_override_is_recorded(tmp_path):
    store = _store(tmp_path)
    chosen, spec, receipt = select_method(store, _task(), True, stagnant=True)
    assert chosen == "novelty" and receipt["reason"] == "stagnation_override"


def test_quality_beats_speed_and_low_quality_not_adopted(tmp_path):
    store = _store(tmp_path)
    task = _task()
    other = _task("t2", "text", "num")
    fast_poor = register_proposed_method(
        store, "method/1:stages=novelty>compose;recipes=off;budget=20", "nums>num")
    for _ in range(4):
        # Fast but inaccurate on unseen cases.
        record_method(store, task, fast_poor, False, 5, {"holdout_score": 0.2})
        record_method(store, other, fast_poor, False, 5, {"holdout_score": 0.2})
        # Slower but accurate.
        record_method(store, task, "compose", True, 60, {"holdout_score": 1.0})
    assert refresh_method_status(store, fast_poor) == "candidate"
    chosen, spec, receipt = select_method(store, task, True)
    assert chosen == "compose"
    assert receipt["methods"][fast_poor]["quality"] == 0.2
