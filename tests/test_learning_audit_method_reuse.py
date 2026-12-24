"""Learning-path audit fixes: trial slots, reuse evidence, one record.

Adoption conditions and independent evaluation are unchanged; these
tests pin allocation and recording, not weaker standards.
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "work" / "EVA"))

from eva.dsl import node
from eva.evolution import Evolution
from eva.learning import Task, _method_ordered, record_method, select_method, synthesize
from eva.learning.method_evidence import (
    method_evidence, parse_method_spec, register_proposed_method,
    refresh_method_status)
from eva.memory import Store


def _task(key="t1", inp="nums", out="num"):
    return Task(key, "課題", inp, out,
                [([1], 1), ([2], 2), ([3], 3), ([4], 4)],
                [([5], 5), ([6], 6), ([7], 7), ([8], 8)])


def _store(tmp_path):
    return Store(tmp_path / "eva.db")


def test_untried_candidate_gets_trial_slot_over_successful_incumbent(tmp_path):
    store = _store(tmp_path)
    task = _task()
    for _ in range(20):
        record_method(store, task, "compose", True, 10,
                      {"holdout_score": 1.0})
    method_id = register_proposed_method(
        store, "method/1:stages=novelty>compose;recipes=off;budget=60",
        "nums>num")
    chosen, _spec, receipt = select_method(store, task, True)
    assert chosen == method_id
    assert receipt["reason"] == "exploration_trial_slot"
    # Three trials on this shape end the guaranteed slot here...
    for _ in range(3):
        record_method(store, task, method_id, False, 40,
                      {"holdout_score": 0.0})
    chosen, _spec, receipt = select_method(store, task, True)
    assert chosen == "compose"
    assert receipt["exploration_candidates"] == []
    # ...but a shape the candidate has never tried earns one again,
    # which is what cross-shape adoption evidence needs.
    other = _task("t2", "text", "num")
    chosen, _spec, receipt = select_method(store, other, True)
    assert chosen == method_id
    assert receipt["reason"] == "exploration_trial_slot"


def test_reuse_stage_skipped_without_compatible_skills(tmp_path):
    store = _store(tmp_path)
    method_id = register_proposed_method(
        store, "既存能力を先に試してから組み合わせる", "nums>num")
    chosen, spec, receipt = select_method(store, _task(), False)
    assert chosen == method_id
    assert spec["declared_stages"][0] == "reuse"
    assert "reuse" not in spec["stages"]
    assert spec["skipped_stages"] == ["reuse"]
    # The built-in reuse plan is not run (and credited) as compose.
    assert receipt["methods"]["reuse"]["eligible"] is False
    assert receipt["has_skills"] is False


def test_training_no_fit_is_failed_trial_with_unmeasured_quality(tmp_path):
    store = _store(tmp_path)
    task = _task()
    other = _task("t2", "text", "num")
    method_id = register_proposed_method(
        store, "method/1:stages=compose>novelty;recipes=on;budget=60",
        "nums>num")
    for target in (task, other, task):
        record_method(store, target, method_id, True, 8,
                      {"holdout_score": 1.0,
                       "prior_capabilities_preserved": True})
    record_method(store, task, method_id, False, 40,
                  {"outcome_kind": "training_no_fit",
                   "holdout_score": None, "quality_measured": False,
                   "used_skills": []})
    entry = method_evidence(store, task.features)[method_id]
    assert entry["raw_trials"] == 4
    assert entry["successes"] == 2.5  # other-shape success at half weight
    # Quality average covers measured outcomes only.
    assert entry["quality"] / entry["quality_trials"] == 1.0
    assert refresh_method_status(store, method_id) == "adopted"


def test_already_covered_is_reuse_evidence_not_a_trial(tmp_path):
    store = _store(tmp_path)
    task = _task()
    method_id = register_proposed_method(
        store, "method/1:stages=reuse>compose;recipes=on;budget=60",
        "nums>num")
    for _ in range(3):
        record_method(store, task, method_id, False, 5,
                      {"outcome_kind": "already_covered",
                       "holdout_score": 1.0, "used_skills": ["skill-1"]})
    entry = method_evidence(store, task.features)[method_id]
    assert entry["raw_trials"] == 0
    assert entry["successes"] == 0
    assert entry["reuse_successes"] == 3
    assert entry["reuse_skill_ids"] == {"skill-1"}
    # Coverage alone never adopts a method.
    assert refresh_method_status(store, method_id) == "candidate"


def test_skill_candidate_first_on_training_tie():
    mean_skill = {"input_type": "nums", "output_type": "num",
                  "ast": node("mean", "num", node("input", "nums"))}
    rows = [([1, 3], 4), ([2, 4], 6), ([5, 5], 10), ([0, 4], 4),
            ([3, 7], 10), ([6, 2], 8)]
    task = Task("tie", "合計", "nums", "num", rows, rows[:4])

    def uses_call(ast):
        return ast.get("op") == "call" or any(
            uses_call(child) for child in ast.get("args", []))

    finalists, _attempts = synthesize(
        task, {"mean-skill": mean_skill}, "compose", 40)
    assert finalists[0]["train_score"] >= 0.999999
    assert uses_call(finalists[0]["program"]["ast"])


def test_seed_shuffle_only_when_diverse_declared():
    stream = [node("const", "num", value=index) for index in range(12)]
    plain = {"directives": {"preferred_ops": [], "excluded_ops": [],
                            "ordering": None, "max_depth": None,
                            "seed": "abc123"}}
    assert _method_ordered(iter(stream), plain, 40) == stream
    diverse = {"directives": {**plain["directives"],
                              "ordering": "diverse"}}
    shuffled = _method_ordered(iter(stream), diverse, 40)
    assert sorted(item["value"] for item in shuffled) == list(range(12))
    assert shuffled != stream


def test_negated_stage_mention_does_not_run_first():
    spec = parse_method_spec("既存能力を使わないで探索する")
    assert "reuse" not in spec["stages"]
    assert spec["stages"][0] == "novelty"
    assert spec["interpretation"]["excluded_stages"] == ["reuse"]
    spec = parse_method_spec("既存能力を使ってから探索する")
    assert spec["stages"][0] == "reuse"
    assert spec["interpretation"]["excluded_stages"] == []


def test_different_methods_are_not_one_candidate(tmp_path):
    store = _store(tmp_path)
    first = register_proposed_method(
        store, "まったく新しいやり方で候補を絞る", "nums>num")
    second = register_proposed_method(
        store, "別の言い回しだが実行計画は同じ", "nums>num")
    # Different steps/focus run different searches, so they stay
    # different candidates instead of bundling into the default plan.
    assert first != second
    assert parse_method_spec("何かしらの方法")["id"] not in (first, second)
    # The same declaration again is the same candidate, and its
    # evidence accumulates in one place.
    assert register_proposed_method(
        store, "まったく新しいやり方で候補を絞る", "nums>num") == first
    # A legacy row written before phases/focus entered the plan keeps
    # its id and evidence, and is rebuilt from its declaration.
    store.put("operational", "proposed_learning_method:method:legacy", {
        "kind": "proposed_learning_method", "id": "method:legacy",
        "stages": ["compose", "novelty"], "recipes": True, "budget": 40,
        "declaration": "昔の言い回し", "status": "candidate"})
    for _ in range(3):
        record_method(store, _task(), "method:legacy", True, 8,
                      {"holdout_score": 1.0})
    _chosen, _spec, receipt = select_method(store, _task(), True)
    assert receipt["methods"]["method:legacy"]["raw_trials"] == 3
    assert receipt["methods"][first]["raw_trials"] == 0


def _sum_task(key, offset):
    rows = [([offset + i, i], offset + 2 * i) for i in range(1, 9)]
    return Task(key, "合計", "nums", "num", rows[:4], rows[4:])


def test_already_covered_records_skill_and_leaves_representation(tmp_path):
    async def run():
        store = _store(tmp_path)
        evolution = Evolution(store, tmp_path / "scratch")
        result = await evolution.improve(_sum_task("audit:sum", 0))
        assert result["status"] == "adopted", result
        skill_id = store.genome()["inherited_skill_ids"][0]
        second = _sum_task("experience:audit-sum-again", 100)
        evolution.register_task(second)
        result = await evolution.improve(second)
        assert result["reason"] == "already_covered_by_inherited_skill"
        assert result["used_skills"] == [skill_id]
        learned = store.get("operational", "learned:" + second.key, {})
        assert learned["status"] == "already_covered"
        assert learned["attempts"] == 0
        assert evolution.next_task(explore=True, key=second.key) is None
        rows = [row for _, row in store.rows("learning_results", 20)
                if row.get("task") == second.key]
        assert len(rows) == 1
        assert rows[0]["status"] == "already_covered"
        assert rows[0]["used_skills"] == [skill_id]
        entry = method_evidence(store, second.features)[rows[0]["method"]]
        assert entry["reuse_successes"] == 1
        assert skill_id in entry["reuse_skill_ids"]
    asyncio.run(run())


def test_one_task_one_method_record_and_outcome_pair(tmp_path):
    async def run():
        store = _store(tmp_path)
        evolution = Evolution(store, tmp_path / "scratch")
        mean_rows = [([float(i), float(i + 2)], float(i + 1))
                     for i in range(1, 9)]
        adopted = await evolution.improve(Task(
            "audit:mean", "平均", "nums", "num",
            mean_rows[:4], mean_rows[4:]))
        assert adopted["status"] == "adopted", adopted
        skill_id = store.genome()["inherited_skill_ids"][0]
        before = sum(len(row.get("evaluation_results", []))
                     for _, row in store.rows("improvement_methods", 50))
        # Training lists have length 2, so 2*mean (the inherited
        # skill) and sum tie exactly; holdout lists have length 3
        # and mostly follow 2*mean, so the skill candidate scores
        # best but still fails on the outliers.
        training = [([1.0, 3.0], 4.0), ([2.0, 4.0], 6.0),
                    ([5.0, 5.0], 10.0), ([0.0, 4.0], 4.0),
                    ([3.0, 7.0], 10.0), ([6.0, 2.0], 8.0)]
        holdout = [([1.0, 2.0, 3.0], 4.0), ([2.0, 4.0, 6.0], 8.0),
                   ([0.0, 3.0, 6.0], 6.0), ([5.0, 5.0, 5.0], 10.0),
                   ([1.0, 1.0, 4.0], 4.0), ([9.0, 9.0, 9.0], 999.0),
                   ([3.0, 3.0, 3.0], 6.0), ([8.0, 8.0, 8.0], 999.0)]
        task = Task("audit:pair", "二倍の平均", "nums", "num",
                    training, holdout)
        result = await evolution.improve(task)
        assert result["status"] == "rejected", result
        after = sum(len(row.get("evaluation_results", []))
                    for _, row in store.rows("improvement_methods", 50))
        assert after - before == 1
        rows = [row for _, row in store.rows("learning_results", 20)
                if row.get("task") == task.key]
        assert len(rows) == 1
        # The recorded score and skills come from the same candidate:
        # the inherited-skill candidate, not a later weaker one.
        assert rows[0]["used_skills"] == [skill_id]
        assert rows[0]["holdout_score"] > 0
    asyncio.run(run())
