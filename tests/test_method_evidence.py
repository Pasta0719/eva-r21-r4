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
        record_method(store, task, method_id, True, 8,
                      {"prior_capabilities_preserved": True})
        record_method(store, other, method_id, True, 8,
                      {"prior_capabilities_preserved": True})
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


def _good(store, task, method_id):
    record_method(store, task, method_id, True, 8,
                  {"holdout_score": 1.0,
                   "prior_capabilities_preserved": True})


def test_alias_evidence_counts_for_adoption(tmp_path):
    store = _store(tmp_path)
    method_id = register_proposed_method(
        store, "境界の振る舞いを眺めてから不変量でふるいにかける", "nums>num")
    row = store.get("operational", "proposed_learning_method:" + method_id)
    # Same executable plan registered under an old id.
    store.put("operational", "proposed_learning_method:method:alias1",
              {**row, "id": "method:alias1"})
    for target in (_task(), _task("t2", "text", "num"), _task()):
        _good(store, target, "method:alias1")
    # Adoption sees the alias trials whichever id is asked about, and
    # both rows end in the same state.
    assert refresh_method_status(store, method_id) == "adopted"
    assert store.get(
        "operational", "proposed_learning_method:" + method_id)["status"] == "adopted"
    assert store.get(
        "operational", "proposed_learning_method:method:alias1")["status"] == "adopted"


def test_evidence_beyond_200_rows_still_counts(tmp_path):
    store = _store(tmp_path)
    method_id = register_proposed_method(
        store, "周期性に注目して位相のずれから当たりを付ける", "nums>num")
    for target in (_task(), _task("t2", "text", "num"), _task()):
        _good(store, target, method_id)
    for index in range(205):
        store.put("improvement_methods", f"filler{index}", {
            "features": "x>y", "strategy": f"filler{index}",
            "evaluation_results": [{"success": True, "attempts": 1,
                                    "holdout_score": 1.0}]})
    from eva.learning.method_evidence import method_evidence
    assert method_evidence(store, "nums>num")[method_id]["raw_trials"] == 3
    assert refresh_method_status(store, method_id) == "adopted"


def test_poor_candidate_earns_bounded_recovery_slot(tmp_path):
    store = _store(tmp_path)
    poor = register_proposed_method(
        store, "周期性に注目して位相のずれから当たりを付ける", "nums>num")
    for target in (_task(), _task("t2", "text", "num"),
                   _task(), _task("t2", "text", "num")):
        record_method(store, target, poor, False, 8, {"holdout_score": 0.2})
    for _ in range(6):
        _good(store, _task(), "compose")
    chosen = [select_method(store, _task(), True)[0] for _ in range(8)]
    # Not frozen out, and not taking over: exactly the bounded slot.
    assert chosen.count(poor) == 1
    assert chosen[-1] == poor


def test_partly_measured_candidate_not_starved_by_new_ones(tmp_path):
    store = _store(tmp_path)
    old = register_proposed_method(
        store, "対称性を使って候補を減らす方法", "nums>num")
    _good(store, _task(), old)
    _good(store, _task(), old)
    new = register_proposed_method(
        store, "単調性に注目して外挿する方法", "nums>num")
    chosen, _spec, _receipt = select_method(store, _task(), True)
    assert chosen == old
    # Once the partial evidence completes, the fresh candidate follows.
    _good(store, _task("t2", "text", "num"), old)
    chosen, _spec, _receipt = select_method(store, _task(), True)
    assert chosen == new


def test_adoption_requires_recorded_no_degradation(tmp_path):
    store = _store(tmp_path)
    method_id = register_proposed_method(
        store, "method/1:stages=compose>novelty;recipes=on;budget=60",
        "nums>num")
    for target in (_task(), _task("t2", "text", "num"), _task()):
        # Accurate across shapes, but no regression-gate confirmation
        # on any trial record: still a candidate.
        record_method(store, target, method_id, True, 8,
                      {"holdout_score": 1.0})
    assert refresh_method_status(store, method_id) == "candidate"
    _good(store, _task("t2", "text", "num"), method_id)
    assert refresh_method_status(store, method_id) == "adopted"
    # A success recorded despite a degradation failure blocks adoption.
    other_id = register_proposed_method(
        store, "method/1:stages=novelty>compose;recipes=off;budget=60",
        "nums>num")
    for target in (_task(), _task("t2", "text", "num"), _task()):
        _good(store, target, other_id)
    record_method(store, _task(), other_id, True, 8,
                  {"holdout_score": 1.0,
                   "prior_capabilities_preserved": False})
    assert refresh_method_status(store, other_id) == "candidate"


def test_pending_verdict_counts_for_allocation_not_adoption(tmp_path):
    store = _store(tmp_path)
    method_id = register_proposed_method(
        store, "単調性に注目して外挿する方法", "nums>num")
    for index in range(3):
        store.put("operational", f"daily-protected-nomination:{index}", {
            "kind": "daily-protected-nomination",
            "status": "pending_evaluation",
            "ordinary_training": {"method": method_id},
            "nomination": {"input_type": "nums", "output_type": "num"}})
    from eva.learning.method_evidence import method_evidence
    entry = method_evidence(store, "nums>num")[method_id]
    assert entry["pending_trials"] == 3 and entry["raw_trials"] == 0
    # Pending trials are not adoption evidence.
    assert refresh_method_status(store, method_id) == "candidate"
    # And allocation does not keep handing it initial-evidence slots
    # on this shape while verdicts are outstanding.
    _chosen, _spec, receipt = select_method(store, _task(), True)
    assert receipt["methods"][method_id]["pending_trials"] == 3
    assert method_id not in receipt["exploration_candidates"]
