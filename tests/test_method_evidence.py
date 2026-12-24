"""EVA-written learning methods, compared and adopted on evidence."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "work" / "EVA"))

from eva.learning import Task, record_method, select_method, select_strategy
from eva.learning.method_evidence import (
    parse_method_spec, plan_fingerprint, register_proposed_method,
    refresh_method_status)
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
    # Free prose and repeated/unknown stages are written in, not dropped.
    assert parse_method_spec("好きなやり方")["declaration"] == "好きなやり方"
    assert parse_method_spec("method/1:stages=reuse>reuse")["stages"] == ["reuse", "reuse"]
    assert parse_method_spec("") is None
    assert parse_method_spec("   ") is None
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


def test_stagnation_bonus_is_recorded(tmp_path):
    store = _store(tmp_path)
    chosen, spec, receipt = select_method(store, _task(), True, stagnant=True)
    assert receipt["reason"] == "stagnation_exploration_bonus"
    assert chosen in receipt["methods"]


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


def test_any_declaration_is_registered_and_executable(tmp_path):
    from eva.learning import synthesize
    store = _store(tmp_path)
    declarations = [
        "まず身につけた能力を試し、だめなら合計を優先して200回まで探索する",
        "method/1:stages=観察>仮説>反証;recipes=off;budget=9999;focus=対照実験",
        '{"steps": ["失敗例を集める", "共通点を抜く"], "budget": 120}',
        "まったく新しいやり方：答えの形から逆向きに候補を絞る",
        "reuse>reuse>compose>novelty>compose",
    ]
    ids = [register_proposed_method(store, text, "nums>num") for text in declarations]
    assert all(ids) and len(set(ids)) == len(ids)
    for method_id in ids:
        row = store.get("operational", "proposed_learning_method:" + method_id)
        assert row["status"] == "candidate" and row["declaration"]
    spec = parse_method_spec(declarations[0])
    assert spec["stages"][0] == "reuse" and spec["budget"] == 200
    assert "sum" in spec["directives"]["preferred_ops"]
    capped = parse_method_spec(declarations[1])
    assert capped["requested_budget"] == 9999 and capped["budget"] <= 400
    assert capped["stage_labels"] == ["観察", "仮説", "反証"]
    assert capped["recipes"] is False
    # A written method actually runs: preferred op ordering reaches a
    # correct candidate for a sum task, measured like any other method.
    task = Task("sum-task", "合計", "nums", "num",
                [([1, 2], 3), ([3, 4], 7), ([5], 5), ([2, 2, 2], 6)],
                [([4, 4], 8), ([1, 1], 2), ([9], 9), ([3, 3], 6)])
    finalists, attempts = synthesize(task, {}, "compose", spec["budget"], (),
                                    method_spec=spec)
    assert finalists and attempts >= 1


def test_written_method_not_excluded_without_skills(tmp_path):
    store = _store(tmp_path)
    method_id = register_proposed_method(
        store, "既存能力を先に試してから探索する", "nums>num")
    chosen, spec, receipt = select_method(store, _task(), False)
    assert method_id in receipt["methods"]


def test_excluded_ops_are_not_tried(tmp_path):
    from eva.learning import synthesize
    spec = parse_method_spec("合計を使わないで平均から試す")
    assert "sum" in spec["directives"]["excluded_ops"]
    task = Task("mean-task", "平均", "nums", "num",
                [([1, 3], 2), ([2, 4], 3), ([5, 5], 5), ([0, 4], 2)],
                [([4, 4], 4), ([1, 1], 1), ([9, 3], 6), ([3, 3], 3)])
    finalists, _ = synthesize(task, {}, "compose", 40, (), method_spec=spec)
    assert finalists


def test_unrecognised_method_runs_its_own_plan_not_the_default(tmp_path):
    from eva.dsl import node
    from eva.learning import _method_ordered
    # No stage, operation, ordering or budget keyword anywhere: the
    # old interpreter collapsed this into the default plan.
    spec = parse_method_spec("境界の振る舞いを眺めてから不変量でふるいにかける")
    default = parse_method_spec("compose")
    assert spec["plan_fingerprint"] != plan_fingerprint(default)
    assert spec["directives"]["focus_terms"]
    assert spec["directives"]["phases"]
    stream = [node("const", "num", value=index) for index in range(16)]
    ordered = _method_ordered(iter(stream), spec, 40)
    assert sorted(item["value"] for item in ordered) == list(range(16))
    # The executed candidate order differs from the default stream
    # order, and is deterministic for the same declaration.
    assert ordered != stream
    assert _method_ordered(iter(stream), spec, 40) == ordered


def test_different_unrecognised_methods_are_different_candidates(tmp_path):
    store = _store(tmp_path)
    first = register_proposed_method(
        store, "境界の振る舞いを眺めてから不変量でふるいにかける", "nums>num")
    second = register_proposed_method(
        store, "周期性に注目して位相のずれから当たりを付ける", "nums>num")
    assert first != second
    # Both survive as separate candidates in selection, each with
    # its own trial slot, instead of one bundled default candidate.
    _chosen, _spec, receipt = select_method(store, _task(), True)
    assert first in receipt["methods"] and second in receipt["methods"]
    assert set(receipt["exploration_candidates"]) >= {first, second}


def test_declared_steps_become_phases_in_order():
    spec = parse_method_spec(
        "まず失敗例を集めて共通点を抜く。次に仮説を立てる。"
        "最後に反例で確かめる")
    phases = spec["directives"]["phases"]
    assert [phase["mode"] for phase in phases] == [
        "observe", "hypothesise", "verify"]
    # Reordering the steps is a different executable plan.
    reordered = parse_method_spec(
        "まず反例で確かめる。次に仮説を立てる。"
        "最後に失敗例を集めて共通点を抜く")
    assert reordered["plan_fingerprint"] != spec["plan_fingerprint"]
    assert reordered["id"] != spec["id"]
