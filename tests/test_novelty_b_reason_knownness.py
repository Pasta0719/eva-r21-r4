"""担当B: old-parts reason burden, single-burden decay, knownness.

- A known x known composite whose parts are all generation-<=6
  skills must explain why that combination is necessary; a
  generation->=7 part or a not-yet-owned act is exempt.
- The single-reason escalation decays when recent adoptions are
  composite (using a newer part); old-parts-only adoption records
  do not count, so the burden is not a one-way ratchet.
- Behavioural knownness: chaining inherited skill pairs on probe
  inputs measures how much they already reproduce.  It feeds
  candidate presentation order and reason-burden strength, never
  returns a task (the skill_precheck return condition is
  unchanged), and only aggregates are recorded.
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "work", "EVA"))
from eva.cognition import learning_flow as lf
from eva.cognition import session_prompt
from eva.learning.skill_precheck import (
    combination_knownness, knownness, record as precheck_record)

ROW = {"id": "a", "journal": []}

SKILLS = {
    "s2": {"task": "experience:missing", "input_type": "texts",
           "output_type": "texts", "description": "不足情報の特定",
           "generation_acquired": 2},
    "s5": {"task": "experience:compare", "input_type": "texts",
           "output_type": "texts",
           "description": "資料間の条件一致・分岐の列挙",
           "generation_acquired": 5},
    "s4": {"task": "experience:select", "input_type": "texts",
           "output_type": "texts",
           "description": "条件を満たす対象の抽出と順序付け",
           "generation_acquired": 4},
    "s7": {"task": "docs7", "input_type": "texts",
           "output_type": "texts",
           "description": "不足情報の特定→資料間の条件一致・分岐の列挙",
           "generation_acquired": 7},
    "s9": {"task": "experience:contradict", "input_type": "texts",
           "output_type": "texts", "description": "資料間の矛盾の特定",
           "generation_acquired": 9},
}

OLD_KNOWN = {
    "dataset": "some_docs",
    "operation": "既存スキル「不足情報の特定」の後に"
                 "「条件を満たす対象の抽出と順序付け」を組み合わせ、"
                 "前段の出力を後段の入力にして課題を解く",
    "criterion": "不足情報の特定→条件を満たす対象の抽出と順序付け",
    "input_type": "texts", "output_type": "texts",
    "part_skill_ids": ["s2", "s4"],
}
REASON = "不足情報の特定の後に抽出と順序付けが必要で、新しい行為では届かないため"
LONG_REASON = ("不足情報の特定で欠けた条件を先に確定しなければならない。"
               "条件を満たす対象の抽出と順序付けはその条件なしでは"
               "判定できず、世代7以降の部品では順序の根拠が失われるため")


class Store:
    def __init__(self, skills=None, sessions=None, results=None):
        self._skills = SKILLS if skills is None else skills
        self._sessions = sessions or []
        self._results = results or []

    def get(self, table, key, default=None):
        skill = self._skills.get(key, default)
        # Fixture skills stand for certified capabilities (parts).
        return ({**skill, "certification": {"status": "certified", "generation_counted": True}}
                if isinstance(skill, dict) and table == "skills"
                and "certification" not in skill else skill)

    def genome(self):
        return {"inherited_skill_ids": list(self._skills)}

    def rows(self, table, limit=100, **filters):
        if table == "learning_results":
            return [(str(i), r) for i, r in enumerate(self._results)]
        return [(s["id"], s) for s in self._sessions]


def test_old_known_combination_needs_reason():
    store = Store()
    acceptance = session_prompt.criterion_acceptance(OLD_KNOWN)
    assert acceptance["status"] == "criterion_triple_authorized"
    covered = lf.single_skill_covered(store, OLD_KNOWN, acceptance)
    assert covered["old_known_combination"] is True
    assert covered["part_skill_ids"] == ["s2", "s4"]
    assert covered["part_generations"] == [2, 4]
    # No reason / generic reason does not pass; a necessity reason
    # naming a part does.  The combination itself is not banned.
    assert not lf.old_known_reason_check(OLD_KNOWN, covered, store, ROW)
    generic = {**OLD_KNOWN, "single_reason": "この組み合わせがよいと思うため"}
    assert not lf.old_known_reason_check(generic, covered, store, ROW)
    reasoned = {**OLD_KNOWN, "single_reason": REASON}
    assert lf.old_known_reason_check(reasoned, covered, store, ROW)
    fb = lf.old_known_return_feedback(store, ROW, OLD_KNOWN, covered)
    assert "世代2" in fb["detail"] and "世代4" in fb["detail"]
    assert "なぜ既知の組み合わせでなければならないか" in fb["detail"]
    assert "理由は要らない" in fb["detail"]
    assert "禁止ではない" in fb["detail"]
    assert len(fb["summary"]) <= 320


def test_newer_part_and_new_act_are_exempt():
    store = Store()
    newer = {**OLD_KNOWN,
             "criterion": "不足情報の特定→資料間の矛盾の特定",
             "part_skill_ids": ["s2", "s9"]}
    assert lf.old_known_combination(store, newer) is None
    assert lf.single_skill_covered(store, newer) is None
    new_act = {**OLD_KNOWN,
               "criterion": "不足情報の特定→根拠付き事実の列挙",
               "part_skill_ids": ["s2"]}
    assert lf.old_known_combination(store, new_act) is None
    assert lf.single_skill_covered(store, new_act) is None
    # Naming a generation-7 part (as presented in candidates)
    # exempts the same act form.
    named_newer = {**OLD_KNOWN, "part_skill_ids": ["s7", "s4"]}
    assert lf.old_known_combination(store, named_newer) is None
    # Unrecorded generation is not positively old: no burden.
    skills = {k: {kk: vv for kk, vv in v.items()
                  if kk != "generation_acquired"}
              for k, v in SKILLS.items()}
    assert lf.old_known_combination(Store(skills), OLD_KNOWN) is None


def test_candidates_annotate_burden_and_order_exempt_first():
    candidates = lf.composite_candidates(Store(), limit=80)
    burdened = [c for c in candidates if c.get("reason_burden")]
    assert burdened
    assert all(all(gen <= 6 for gen in c["part_generations"])
               for c in burdened)
    assert all(not c.get("new_act") for c in burdened)
    exempt = [c for c in candidates if not c.get("reason_burden")]
    assert exempt
    # Every supplyable exempt candidate is presented before any
    # supplyable burdened one.
    supplyable = [c for c in candidates if c.get("criterion_form")]
    first_burdened = next(
        i for i, c in enumerate(supplyable) if c.get("reason_burden"))
    assert all(not c.get("reason_burden")
               for c in supplyable[:first_burdened])
    assert any(c.get("reason_burden") for c in supplyable[first_burdened:])


def test_knownness_orders_candidates_and_strengthens_reason():
    results = [{"status": "adopted", "used_skills": ["s7", "s2"],
                "skill_precheck": {"behavioral_knownness": {
                    "pair_rates": [["s2", "s9", 1.0],
                                   ["s9", "s2", 0.0],
                                   ["s2", "s4", 1.0]]}}}]
    store = Store(results=results)
    assert lf.pair_knownness_rates(store)[("s2", "s4")] == 1.0
    candidates = lf.composite_candidates(store, limit=80)
    by_pair = {tuple(c["skill_ids"]): c for c in candidates
               if len(c["skill_ids"]) == 2}
    assert by_pair[("s2", "s9")]["knownness_rate"] == 1.0
    assert by_pair[("s9", "s2")]["knownness_rate"] == 0.0
    forms = [tuple(c["skill_ids"]) for c in candidates
             if c.get("criterion_form")]
    # Behaviourally already-reproduced pair goes behind the
    # not-yet-reproduced exempt pair.
    assert forms.index(("s9", "s2")) < forms.index(("s2", "s9"))
    # Knownness 1.0 for the old pair: short reason no longer
    # suffices, a specific two-point reason does.
    covered = lf.old_known_combination(store, OLD_KNOWN)
    assert covered["knownness_rate"] == 1.0
    short = "不足情報の特定が必要なため"
    assert lf.old_known_reason_check(
        {**OLD_KNOWN, "single_reason": short},
        {**covered, "knownness_rate": None}, Store(), ROW)
    assert not lf.old_known_reason_check(
        {**OLD_KNOWN, "single_reason": short}, covered, store, ROW)
    assert lf.old_known_reason_check(
        {**OLD_KNOWN, "single_reason": LONG_REASON}, covered, store, ROW)
    fb = lf.old_known_return_feedback(store, ROW, OLD_KNOWN, covered)
    assert "100%" in fb["detail"]


def test_single_burden_decays_with_recent_composite_adoption():
    short = {"dataset": "x", "operation": "単体の課題",
             "criterion": "資料の要約（事実の網羅と根拠）",
             "input_type": "texts", "output_type": "texts",
             "single_reason": "不足情報の特定の複合では解けないため"}
    plain = Store()
    assert lf.single_burden_decay(plain) == 0
    assert not lf.single_reason_check(short, 2, plain, ROW)
    recent = Store(results=[
        {"status": "adopted", "used_skills": ["s7", "s2"]},
        {"status": "adopted", "used_skills": ["s9", "s7"]}])
    assert lf.single_burden_decay(recent) == 2
    assert lf.effective_single_attempt(4, recent) == 2
    assert lf.single_reason_check(short, 2, recent, ROW)
    # Old-parts-only adoption records do not count as cumulative
    # growth and do not decay the burden.
    old_only = Store(results=[
        {"status": "adopted", "used_skills": ["s2", "s5"]},
        {"status": "adopted", "used_skills": ["s2"]}])
    assert lf.single_burden_decay(old_only) == 0
    assert not lf.single_reason_check(short, 2, old_only, ROW)


def test_old_known_attempts_do_not_escalate_single_burden():
    journal = [
        {"status": "already_covered_by_inherited_skill",
         "return_kind": "old_known_combination"},
        {"kind": "learning_preparation",
         "task": {**OLD_KNOWN, "single_reason": REASON}},
        {"status": "already_covered_by_inherited_skill"},
    ]
    row = {"id": "a", "journal": journal}
    assert lf.single_attempt_count(Store(), row, OLD_KNOWN) == 1


def test_knownness_measurement_is_aggregate_only():
    expected = [1, 2, 3, 4]
    assert knownness([("a", [1, 2, 0, 0]), ("b", None)], expected) == 0.5
    combo = combination_knownness(
        [(("a", "b"), [1, 2, 3, 4]), (("b", "a"), [1, 0, 0, 0])],
        expected)
    assert combo["combination_best_rate"] == 1.0
    assert combo["combination_exact_pairs"] == [["a", "b"]]
    assert combo["pair_rates"] == [["a", "b", 1.0], ["b", "a", 0.25]]
    row = precheck_record("src", 4, [], 2, knownness_record={
        "single_best_rate": 0.5, **combo})
    # Exact combination does not change the return status.
    assert row["status"] == "not_covered"
    assert "behavioral_knownness" in row


def test_precheck_measures_combination_without_returning_it(tmp_path):
    from eva.evolution import Evolution
    from eva.learning import Task
    from eva.memory import Store as RealStore

    async def run():
        store = RealStore(tmp_path / "eva.db")
        evolution = Evolution(store, tmp_path / "scratch")
        lengths = [([f"s{i}" * (i % 3 + 1), "ab"],
                    [len(f"s{i}" * (i % 3 + 1)), 2])
                   for i in range(1, 9)]
        first = await evolution.improve(Task(
            "audit:lengths", "各文字列の文字数", "texts", "nums",
            lengths[:4], lengths[4:]))
        assert first["status"] == "adopted", first
        rows = [([i, i + 1], 2 * i + 1) for i in range(1, 9)]
        second = await evolution.improve(Task(
            "audit:sum", "数列の合計", "nums", "num",
            rows[:4], rows[4:]))
        assert second["status"] == "adopted", second
        combo_rows = [([f"t{i}" * (i % 4 + 1), "xyz"],
                       len(f"t{i}" * (i % 4 + 1)) + 3)
                      for i in range(1, 9)]
        composite = Task(
            "experience:lengths-sum", "各文字列の文字数→数列の合計",
            "texts", "num", combo_rows[:4], combo_rows[4:])
        evolution.register_task(composite)
        result = await evolution.improve(composite)
        # Two skills together reproduce it exactly, and that is
        # measured -- but not returned: learning proceeds.
        assert result.get("reason") != (
            "already_covered_by_inherited_skill"), result
        assert result["status"] == "adopted", result
        precheck = result["skill_precheck"]
        assert precheck["status"] == "not_covered"
        known = precheck["behavioral_knownness"]
        assert known["combination_best_rate"] == 1.0
        assert known["combination_exact_pairs"]
        assert known["pairs_checked"] >= 1
        # Aggregates only: no probe inputs/answers in the record.
        assert "Zq" not in repr(precheck)
    asyncio.run(run())
