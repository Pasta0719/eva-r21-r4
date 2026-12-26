"""Pre-learning inherited-skill check.

Before candidate search, one inherited skill is actually run on
probe cases generated on the spot (answers computed by the
supply-side mechanism, disjoint from holdout), or on the training
material when no generator covers the kind.  All-exact returns the
task as already covered; partial matches and two-skill combinations
never do.  Independent evaluation criteria are unchanged.
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "work" / "EVA"))

from eva.evolution import Evolution
from eva.learning import Task
from eva.learning.method_evidence import method_evidence
from eva.learning.skill_precheck import covered_by, probe_pairs
from eva.memory import Store


def _sum_task(key, offset, description="数列の合計"):
    rows = [([offset + i, i], offset + 2 * i) for i in range(1, 9)]
    return Task(key, description, "nums", "num", rows[:4], rows[4:])


def test_document_probe_is_generated_and_disjoint():
    training = [(["資料Aの温度は30である。"], ["温度=30"])] * 4
    holdout = [(["資料Bの温度は40である。"], ["温度=40"])] * 4
    task = Task("experience:doc", "不足情報の特定→資料間の矛盾の特定 [x_docs]",
                "texts", "texts", training, holdout)
    pairs, source = probe_pairs(task)
    assert source.startswith("generated_document_probe:")
    assert len(pairs) >= 4
    supplied = {repr(pair[0]) for pair in training + holdout}
    assert all(repr(pair[0]) not in supplied for pair in pairs)
    # Expected answers are the act chain applied to the probe input,
    # computed supply-side, not copied from any supplied split.
    from eva.dsl import OPERATIONS
    for value, expected in pairs:
        stage = OPERATIONS["general_missing"](value)
        assert OPERATIONS["general_contradict"](stage) == expected


def test_composition_probe_is_generated_and_disjoint():
    task = _sum_task("experience:sum", 0)
    pairs, source = probe_pairs(task)
    assert source.startswith("generated_composition_probe:")
    supplied = {repr(pair[0]) for pair in task.training + task.holdout}
    assert all(repr(pair[0]) not in supplied for pair in pairs)
    assert all(sum(value) == expected for value, expected in pairs)


def test_paraphrase_and_plan_wording_still_generate_probes():
    task = _sum_task("experience:sum-words", 0, description="合計を求める")
    pairs, source = probe_pairs(task)
    assert source.startswith("generated_composition_probe:")
    assert all(sum(value) == expected for value, expected in pairs)
    training = [(["資料Aの温度は30である。"], ["温度=30"])] * 4
    holdout = [(["資料Bの温度は40である。"], ["温度=40"])] * 4
    planned = Task("experience:planned", "plan/1:missing [x_docs]",
                   "texts", "texts", training, holdout)
    pairs, source = probe_pairs(planned)
    assert source == "generated_document_probe:missing"
    assert len(pairs) >= 4


def test_unknown_kind_falls_back_to_training_material():
    task = _sum_task("experience:unknown", 0, description="何かの課題")
    pairs, source = probe_pairs(task)
    assert source == "training_material_probe"
    assert pairs == task.training


def test_partial_match_is_not_covered():
    assert covered_by([("a", [1, 2, 99])], [1, 2, 3]) == []
    assert covered_by([("a", [1, 2, 3]), ("b", [1, 2, 99])],
                      [1, 2, 3]) == ["a"]
    assert covered_by([("a", None)], [1]) == []


def test_precheck_returns_covered_before_search(tmp_path):
    async def run():
        store = Store(tmp_path / "eva.db")
        evolution = Evolution(store, tmp_path / "scratch")
        result = await evolution.improve(_sum_task("audit:sum", 0))
        assert result["status"] == "adopted", result
        skill_id = store.genome()["inherited_skill_ids"][0]
        second = _sum_task("experience:sum-again", 100)
        evolution.register_task(second)
        result = await evolution.improve(second)
        assert result["reason"] == "already_covered_by_inherited_skill"
        assert result["used_skills"] == [skill_id]
        assert result["attempts"] == 0
        assert result["holdout_score"] is None
        precheck = result["skill_precheck"]
        assert precheck["status"] == "already_covered"
        assert precheck["probe_source"].startswith(
            "generated_composition_probe:")
        assert precheck["covered_by"] == [skill_id]
        # EVA is told which skill solved it and shown a different form.
        assert result["covered_skill_names"]
        assert result["covered_skill_names"][0] in result["summary"]
        assert "違う形" in result["summary"]
        learned = store.get("operational", "learned:" + second.key, {})
        assert learned["status"] == "already_covered"
        assert learned["attempts"] == 0
        assert evolution.next_task(explore=True, key=second.key) is None
        rows = [row for _, row in store.rows("learning_results", 20)
                if row.get("task") == second.key]
        assert len(rows) == 1
        assert rows[0]["status"] == "already_covered"
        assert rows[0]["skill_precheck"]["status"] == "already_covered"
        entry = method_evidence(store, second.features)[rows[0]["method"]]
        assert entry["reuse_successes"] == 1
        assert skill_id in entry["reuse_skill_ids"]
    asyncio.run(run())


def test_precheck_does_not_return_two_skill_composite(tmp_path):
    async def run():
        store = Store(tmp_path / "eva.db")
        evolution = Evolution(store, tmp_path / "scratch")
        lengths = [([f"s{i}" * (i % 3 + 1), "ab"], [len(f"s{i}" * (i % 3 + 1)), 2])
                   for i in range(1, 9)]
        first = await evolution.improve(Task(
            "audit:lengths", "各文字列の文字数", "texts", "nums",
            lengths[:4], lengths[4:]))
        assert first["status"] == "adopted", first
        second = await evolution.improve(_sum_task("audit:sum", 0))
        assert second["status"] == "adopted", second
        rows = [([f"t{i}" * (i % 4 + 1), "xyz"],
                 len(f"t{i}" * (i % 4 + 1)) + 3) for i in range(1, 9)]
        composite = Task(
            "experience:lengths-sum", "各文字列の文字数→数列の合計",
            "texts", "num", rows[:4], rows[4:])
        evolution.register_task(composite)
        result = await evolution.improve(composite)
        # Neither inherited skill alone has this input/output shape,
        # so the precheck must not return it as already covered.
        assert result.get("reason") != "already_covered_by_inherited_skill", result
        assert result["status"] == "adopted", result
    asyncio.run(run())


def test_precheck_partial_skill_proceeds_to_learning(tmp_path):
    async def run():
        store = Store(tmp_path / "eva.db")
        evolution = Evolution(store, tmp_path / "scratch")
        result = await evolution.improve(_sum_task("audit:sum", 0))
        assert result["status"] == "adopted", result
        # Mean task: the sum skill matches no probe case exactly in
        # general, so learning proceeds instead of being returned.
        rows = [([float(i), float(i + 2)], float(i + 1))
                for i in range(1, 9)]
        task = Task("experience:mean", "算術平均", "nums", "num",
                    rows[:4], rows[4:])
        evolution.register_task(task)
        result = await evolution.improve(task)
        assert result.get("reason") != "already_covered_by_inherited_skill", result
        assert result["status"] == "adopted", result
        assert result.get("skill_precheck", {}).get("status") in (
            None, "not_covered", "unmeasured")
    asyncio.run(run())
