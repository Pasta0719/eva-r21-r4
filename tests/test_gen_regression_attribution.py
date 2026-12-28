"""Regression-gate attribution (2026-12-28).

Real machine: a holdout-1.0 candidate was stopped because an
existing skill (b2e5e88e) already reproduced only 6/8 of its own
regression cases before the candidate was installed -- its cases
went stale after an empty-answer semantics change, and the gate
re-ran existing skills only, so the candidate could not have
caused the mismatch.  The gate's ruler is degradation caused by
adoption: pre-existing breakage is a repair target on the
existing skill/case set and does not stop the candidate, while a
case that reproduced before installation and fails with the
candidate installed (or a reproduced-count drop) is
candidate-caused and stops adoption as before.  Certification
criteria are unchanged.
"""
import asyncio
import copy
import tempfile
import unittest
from pathlib import Path

from eva.evolution import Evolution
from eva.learning import Task
from eva.memory import Store

ROWS = [(["b", "a", "c"], ["a", "b", "c"]), (["z", "y"], ["y", "z"]),
        (["m", "a", "z", "b"], ["a", "b", "m", "z"]),
        (["d", "c", "b", "a"], ["a", "b", "c", "d"])]
HOLD = [(["q", "p"], ["p", "q"]), (["f", "e", "d"], ["d", "e", "f"]),
        (["k", "j"], ["j", "k"]), (["s", "r", "q"], ["q", "r", "s"])]
ROWS2 = [(["c", "b"], ["b", "c"]), (["y", "x", "w"], ["w", "x", "y"]),
         (["n", "m"], ["m", "n"]), (["g", "f", "e"], ["e", "f", "g"])]
HOLD2 = [(["t", "s"], ["s", "t"]), (["i", "h"], ["h", "i"]),
         (["o", "n", "m"], ["m", "n", "o"]), (["v", "u"], ["u", "v"])]


def sort_task(key, rows=ROWS, hold=HOLD):
    return Task(key, "並べ替える", "texts", "texts", rows, hold)


class AttributionCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        root = Path(self.dir.name)
        self.store = Store(root / "eva.db")
        self.evolution = Evolution(self.store, root / "scratch")

    def tearDown(self):
        self.store.close()
        self.dir.cleanup()

    def improve(self, task, **kw):
        return asyncio.run(self.evolution.improve(task, **kw))

    def adopt_sort(self):
        result = self.improve(sort_task("sort-test"))
        self.assertEqual(result["status"], "adopted", result)
        return self.store.genome()["inherited_skill_ids"][0]

    def corrupt_cases(self, skill_id, broken):
        """Make ``broken`` of the recorded cases unreproducible,
        with no recorded evidence that restores a reproducing
        set (the stale-case shape from the real machine)."""
        skill = self.store.get("skills", skill_id)
        outputs = [list(row) for row in skill["regression_outputs"]]
        for index in range(broken):
            outputs[index] = ["zzz"]
        skill["regression_outputs"] = outputs
        skill["evaluation_results"] = []
        skill["training_examples"] = [
            [row[0], ["zzz"]] for row in skill["training_examples"]]
        self.store.put("skills", skill_id, skill)
        return skill

    def broken_program(self, skill_id):
        program = copy.deepcopy(
            self.store.get("skills", skill_id)
            ["executable_representation"])
        # Reverse the sorted output: every case with more than
        # one distinct element now fails.
        program["ast"] = {"op": "reverse", "args": [program["ast"]]}
        return program


class PreExistingMismatchTest(AttributionCase):
    def test_partial_preexisting_mismatch_does_not_block(self):
        # 3 of 4 cases still reproduce (the 6/8 shape): the
        # candidate is adopted, the existing skill is recorded
        # as the repair target with its reproduced count.
        skill_id = self.adopt_sort()
        self.corrupt_cases(skill_id, broken=1)
        result = self.improve(sort_task("sort-test-2", ROWS2, HOLD2))
        self.assertEqual(result["status"], "adopted", result)
        pre = result["regression_gate"]["preexisting"]
        self.assertEqual(len(pre), 1)
        self.assertEqual(pre[0]["skill_id"], skill_id)
        self.assertEqual(pre[0]["reproduced"], 3)
        self.assertEqual(pre[0]["cases"], 4)
        repair = self.store.get(
            "operational", "regression-repair:" + skill_id, {})
        self.assertEqual(repair["attribution"], "pre_existing")
        self.assertEqual(repair["reproduced"], 3)
        self.assertEqual(
            repair["relearn_candidate"]["status"],
            "awaiting_fresh_material")
        self.assertEqual(
            repair["relearn_candidate"]["task"], "sort-test")

    def test_healthy_skill_adoption_has_no_repair_noise(self):
        self.adopt_sort()
        result = self.improve(sort_task("sort-test-2", ROWS2, HOLD2))
        self.assertEqual(result["status"], "adopted", result)
        self.assertNotIn("regression_gate", result)


class CandidateCausedMismatchTest(AttributionCase):
    def gate(self, skill_id, candidate):
        genome = self.store.genome()
        skills = self.evolution.inherited()
        return asyncio.run(self.evolution._regression(
            genome, skills, candidate=candidate))

    def test_candidate_shadowing_breaks_reproducing_skill(self):
        # Installing the candidate replaces the existing skill's
        # program (same id): cases that reproduced before fail
        # after, so adoption stops as before.
        skill_id = self.adopt_sort()
        candidate = {"skill_id": skill_id,
                     "program": self.broken_program(skill_id)}
        self.assertFalse(self.gate(skill_id, candidate))
        self.assertEqual(
            self.evolution._regression_reason,
            "regression_mismatch:" + skill_id)
        attribution = self.evolution._regression_attribution
        self.assertEqual(
            attribution["attribution"], "candidate_caused")
        self.assertEqual(attribution["reproduced_before"], 4)
        self.assertLess(attribution["reproduced_after"], 4)
        self.assertTrue(attribution["newly_broken_cases"])
        self.assertEqual(
            self.evolution._regression_preexisting, [])

    def test_candidate_worsening_preexisting_mismatch_blocks(self):
        # Already 3/4 before installation; the candidate makes
        # it worse.  The pre-existing part is not the
        # candidate's fault, the worsening is: stop.
        skill_id = self.adopt_sort()
        self.corrupt_cases(skill_id, broken=1)
        candidate = {"skill_id": skill_id,
                     "program": self.broken_program(skill_id)}
        self.assertFalse(self.gate(skill_id, candidate))
        self.assertEqual(
            self.evolution._regression_reason,
            "regression_mismatch:" + skill_id)
        attribution = self.evolution._regression_attribution
        self.assertEqual(attribution["reproduced_before"], 3)
        self.assertLess(attribution["reproduced_after"], 3)

    def test_unrelated_candidate_passes_preexisting_mismatch(self):
        skill_id = self.adopt_sort()
        self.corrupt_cases(skill_id, broken=2)
        candidate = {"skill_id": "brand-new-skill",
                     "program": self.broken_program(skill_id)}
        self.assertTrue(self.gate(skill_id, candidate))
        pre = self.evolution._regression_preexisting
        self.assertEqual(len(pre), 1)
        self.assertEqual(pre[0]["reproduced"], 2)
        self.assertEqual(pre[0]["cases"], 4)

    def test_missing_cases_still_block(self):
        # Without cases degradation cannot be measured; unknown
        # is not pre-existing, so the gate still stops.
        skill_id = self.adopt_sort()
        skill = self.store.get("skills", skill_id)
        skill["regression_inputs"] = None
        skill["regression_outputs"] = None
        skill["evaluation_results"] = []
        skill["training_examples"] = []
        self.store.put("skills", skill_id, skill)
        self.assertFalse(self.gate(skill_id, None))
        self.assertTrue(
            self.evolution._regression_reason.startswith(
                "regression_cases_missing:"))


if __name__ == "__main__":
    unittest.main()
