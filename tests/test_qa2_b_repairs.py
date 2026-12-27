"""QA2-B repairs: probe worlds / chain cap, witness supply,
exploration-budget retry, whole-learning evaluation deadline, and
adoption-failure classification + regression-repair reader.

Each test pins the exit that was missing, not a relaxed criterion:
the degeneracy standard, diversity standard, independent-evaluation
gate and regression gate are all unchanged.
"""
import itertools
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "work" / "EVA", ROOT / "work" / "operator",
              ROOT / "work"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from eva.cognition.criterion_general import (  # noqa: E402
    DOCUMENT_ACTS, MAX_CHAIN_ACTS, chain_from_wording,
    chain_nondegenerate, chain_two_valued, chain_witness_worlds)
from eva.dsl import MAX_DEPTH  # noqa: E402


# --- 1. probe worlds and the chain cap -----------------------------

def test_chains_held_by_four_probe_worlds_are_nondegenerate():
    # Both look reproduced by a single act on the four native probe
    # worlds and differ from every single act on rich worlds.
    assert chain_nondegenerate(["infer", "contradict"])
    assert chain_nondegenerate(["select", "claims", "select"])


def test_genuinely_degenerate_chains_stay_degenerate():
    assert not chain_nondegenerate(["missing", "compare", "infer"])
    assert not chain_nondegenerate(["claims", "summarize"])
    assert not chain_nondegenerate(["contradict", "claims", "contradict"])
    # A type-mismatched chain is not a chain at all.
    assert not chain_nondegenerate(["translate", "claims"])
    assert chain_from_wording("general/1:translate+claims") == (
        None, "composite_type_mismatch")


def test_chain_cap_is_the_dsl_depth_cap_with_a_named_exit():
    assert MAX_CHAIN_ACTS == MAX_DEPTH == 16
    eight = ["claims", "missing", "compare", "extract",
             "missing", "compare", "dialogue", "table"]
    acts, error = chain_from_wording("general/1:" + "+".join(eight))
    assert error is None and acts == eight
    sixteen = ["claims", "missing", "compare", "extract"] * 4
    acts, error = chain_from_wording("general/1:" + "+".join(sixteen))
    assert error is None and acts == sixteen
    seventeen = sixteen + ["missing"]
    assert chain_from_wording("general/1:" + "+".join(seventeen)) == (
        None, "composite_too_many_steps")
    assert chain_from_wording("general/1:claims+nosuchact") == (
        None, "composite_unknown_step")
    assert chain_from_wording("general/1:claims+claims") == (
        None, "composite_adjacent_identical_step")


def test_held_reason_names_the_split_exit_for_too_many_steps():
    from eva.cognition.session_prompt import criterion_acceptance
    seventeen = "+".join(["claims", "missing", "compare", "extract"] * 4
                         + ["missing"])
    held = criterion_acceptance({
        "criterion": "general/1:" + seventeen,
        "input_type": "texts", "output_type": "texts"})
    assert held["general_mapping"] == "composite_too_many_steps"
    assert "16" in held["reason"] and "部分鎖" in held["reason"]


# --- 2. witness-constructed supply ---------------------------------

def _fresh(seed=7):
    rng = random.Random(seed)

    def token():
        return "Z" + "".join(
            rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(8))

    def number():
        return str(rng.randrange(10000, 100000))

    return token, number


def _witness_split(acts, atoms_before=frozenset()):
    import daily_evaluation_supply as supply
    from daily_material_author import answers_diverse
    ref = "general/1:" + "+".join(acts)
    token, number = _fresh()
    built = supply.witness_rows(ref, acts, set(atoms_before),
                                token, number)
    assert built is not None, acts
    values, answers, atoms = built
    assert len(values) == 8
    assert answers_diverse(ref, answers), (acts, answers)
    assert not (set(atoms_before) & (atoms - set(atoms_before)))
    return values, answers, atoms


def test_witness_supply_for_long_and_two_valued_chains():
    # 7-step, 8-step, 16-step and two-valued chains all construct
    # diverse splits from witness shapes; atoms stay disjoint
    # across splits.
    atoms = frozenset()
    for acts in (
            ["claims", "missing", "compare", "extract", "missing",
             "compare", "dialogue"],
            ["explain", "missing", "compare", "extract", "missing",
             "compare", "dialogue", "table"],
            ["claims", "missing", "compare", "extract"] * 4,
            ["infer", "compare"],
            ["select", "claims", "select"],
            ["infer", "contradict"]):
        _values, _answers, atoms = _witness_split(acts, atoms)


def test_every_accepted_chain_has_witness_answers():
    # Structural half of the guarantee: every accepted two-step
    # chain, and a deterministic stride sample of three-step
    # chains, has at least two witness answers -- three unless
    # measured two-valued.  Longer chains share the same shape
    # space; enumerating all of them is the opt-in
    # EVA_SUPPLY_ENUMERATION run, and the 7/8/16-step constructions
    # above cover the long end directly.
    def type_valid(length):
        return [list(chain) for chain in
                itertools.product(DOCUMENT_ACTS, repeat=length)
                if all(a != b for a, b in zip(chain, chain[1:]))
                and all(DOCUMENT_ACTS[a][2] == DOCUMENT_ACTS[b][1]
                        for a, b in zip(chain, chain[1:]))]

    checked = 0
    for acts in type_valid(2) + type_valid(3)[::29]:
        if not chain_nondegenerate(acts):
            continue
        classes = chain_witness_worlds(acts)
        assert len(classes) >= 2, acts
        if len(classes) == 2:
            assert chain_two_valued(acts), acts
        checked += 1
    assert checked > 150


# --- 3/4/5. evolution-level exits ----------------------------------
# The EvolutionCase harness lives in test_adoption_system_failures;
# reuse it so these run against the real improve() path.

from test_adoption_system_failures import (  # noqa: E402
    EvolutionCase, HOLD, HOLD2, ROWS, ROWS2, sort_task)


class ExplorationRetryTest(EvolutionCase):
    def test_budget_exhaustion_retries_with_doubled_budget(self):
        # A one-unit budget cannot reach a candidate; the retry
        # route doubles it (recorded in exploration) instead of
        # repeating the same exhausted search next time.
        import eva.evolution as evolution_module
        real_select = evolution_module.select_method

        def tiny_budget(store, task, reusable, explore):
            name, spec, receipt = real_select(
                store, task, reusable, explore)
            return name, {**spec, "budget": 1}, receipt

        evolution_module.select_method = tiny_budget
        try:
            result = self.improve(sort_task("sort-test", ROWS, HOLD))
        finally:
            evolution_module.select_method = real_select
        exploration = result.get("exploration") or {}
        self.assertGreaterEqual(len(exploration.get("budget_retries") or []), 1,
                                result)
        self.assertEqual(exploration.get("initial_budget"), 1)
        self.assertGreater(exploration.get("budget", 0), 1)
        self.assertEqual(result["status"], "adopted", result)


class LearningDeadlineTest(EvolutionCase):
    def test_whole_learning_deadline_blocks_without_counting_attempt(self):
        # A near-zero whole-learning budget: evaluation arms share
        # one deadline, the stop is named as the deadline (system
        # side), and the bounded task attempts are not consumed.
        self.evolution.learning_evaluation_limit_seconds = 0.001
        result = self.improve(sort_task("sort-test", ROWS, HOLD))
        self.assertNotEqual(result["status"], "adopted", result)
        self.assertEqual(result["reason"],
                         "learning_evaluation_deadline_exceeded", result)
        self.assertTrue(result.get("deadline_blocked"), result)
        self.assertEqual(result.get("failure_side"), "system")
        learned = self.learned("sort-test")
        self.assertEqual(learned["attempts"], 0, learned)
        self.assertEqual(learned["failure_side"], "system")


class ClassificationTest(EvolutionCase):
    def test_every_named_reason_is_classified(self):
        from eva.evolution import (
            ADOPTION_FAILURE_KINDS, adoption_failure_kind)
        for reason in (
                "protected_assessment_required",
                "independent_recipe_unverified",
                "independent_recipe_overlap",
                "automatic_teacher_authority_unavailable",
                "automatic_teacher_fit_replay_unavailable",
                "automatic_teacher_fit_receipt_changed",
                "automatic_teacher_foreign_replay_unavailable",
                "automatic_teacher_no_candidate_reproduces_fit_labels",
                "automatic_teacher_prior_capability_regression",
                "automatic_teacher_frozen_candidate_failed_foreign_gate",
                "learning_evaluation_deadline_exceeded",
                "regression_cases_missing:skill",
                "exploration_budget_exhausted"):
            side, _counts = adoption_failure_kind(reason)
            self.assertNotEqual(side, "unknown", reason)
        # An unlisted reason is visibly unclassified, never silently
        # system-side, and does not consume attempts.
        self.assertEqual(
            adoption_failure_kind("some_future_reason"),
            ("unknown", False))
        self.assertTrue(ADOPTION_FAILURE_KINDS)


class RegressionRepairReaderTest(EvolutionCase):
    def test_protected_target_is_marked_awaiting_evaluator(self):
        skill_id = self.adopt_sort()
        skill = self.store.get("skills", skill_id)
        skill["protected_regression_ref"] = "protected-ref"
        self.store.put("skills", skill_id, skill)
        result = self.improve(sort_task("sort-test-2", ROWS2, HOLD2))
        self.assertEqual(result["status"], "rejected", result)
        repair = self.store.get(
            "operational", "regression-repair:" + skill_id, {})
        self.assertEqual(repair["status"], "awaiting_evaluator", repair)
        # The learner side must not fabricate protected cases.
        skill = self.store.get("skills", skill_id)
        self.assertEqual(skill["protected_regression_ref"],
                         "protected-ref")
