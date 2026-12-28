"""Adoption-interval system-side failures (audit D2/D3/D4/D6/D8/I1).

A candidate that passed independent holdout but cannot be adopted
because an existing skill's regression cases are missing/unresolved,
or whose evaluation worker failed, has not received a verdict: the
run must not consume the bounded task attempts or seal the task, the
missing cases must be recorded as a repair target, and EVA must see
part_binding / holdout_score / the system-side reason in the result.
A regression mismatch that already exists before the candidate
is installed is attributed to the existing skill/case set: it
creates a repair target and does not stop the candidate (the
gate's ruler is degradation caused by adoption).  A mismatch the
candidate itself causes -- a case that reproduced before
installation fails with the candidate installed -- still stops
adoption, system-side, without counting as the candidate's
attempt or sealing the task.
Post-adoption bookkeeping failures must not turn an adopted skill
into a failed run.  Adoption criteria are unchanged throughout:
nothing here lets a candidate through a gate it did not pass.
"""
import asyncio
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

from eva.cognition.experience_learning import ExperienceLearning, task_key
from eva.cognition.session import _learning_details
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


class EvolutionCase(unittest.TestCase):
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

    def learned(self, key):
        return self.store.get("operational", "learned:" + key, {})


class RegressionSystemBlockTest(EvolutionCase):
    def test_missing_cases_are_repaired_from_recorded_experiment(self):
        # The repair record used to have no reader: missing cases
        # blocked every later adoption forever.  Now the reader
        # restores the exact recorded experiment cases (verified
        # against the skill) and the gate runs again -- criteria
        # are not relaxed, the cases are the original ones.
        skill_id = self.adopt_sort()
        skill = self.store.get("skills", skill_id)
        saved = (skill["regression_inputs"], skill["regression_outputs"])
        skill["regression_inputs"] = None
        skill["regression_outputs"] = None
        self.store.put("skills", skill_id, skill)
        result = self.improve(sort_task("sort-test-2", ROWS2, HOLD2))
        self.assertEqual(result["status"], "adopted", result)
        skill = self.store.get("skills", skill_id)
        self.assertEqual(
            (skill["regression_inputs"], skill["regression_outputs"]),
            saved)

    def test_missing_cases_without_recorded_evidence_block_system_side(self):
        skill_id = self.adopt_sort()
        skill = self.store.get("skills", skill_id)
        skill["regression_inputs"] = None
        skill["regression_outputs"] = None
        skill["evaluation_results"] = []
        skill["training_examples"] = []
        self.store.put("skills", skill_id, skill)
        for _ in range(3):
            result = self.improve(sort_task("sort-test-2", ROWS2, HOLD2))
            self.assertEqual(result["status"], "rejected", result)
            self.assertTrue(
                result["reason"].startswith("regression_cases_missing:"),
                result)
            self.assertTrue(result["system_blocked"])
            self.assertEqual(result["failure_side"], "system")
            self.assertEqual(
                result["regression_repair"][0]["skill_id"], skill_id)
            # Three system-side stops must not seal the task.
            self.assertEqual(self.learned("sort-test-2")["attempts"], 0)
        repair = self.store.get(
            "operational", "regression-repair:" + skill_id, {})
        self.assertEqual(repair["kind"], "regression_repair")
        # The reader ran and marked the terminal state visibly
        # instead of leaving a pending record nobody acts on.
        self.assertEqual(repair["status"],
                         "unrepairable_no_recorded_cases")

    def test_protected_unresolved_does_not_count_attempts(self):
        skill_id = self.adopt_sort()
        skill = self.store.get("skills", skill_id)
        skill["protected_regression_ref"] = "protected-ref"
        self.store.put("skills", skill_id, skill)
        result = self.improve(sort_task("sort-test-2", ROWS2, HOLD2))
        self.assertEqual(result["status"], "rejected", result)
        self.assertTrue(
            result["reason"].startswith("protected_regression_unresolved:"),
            result)
        self.assertTrue(result["system_blocked"])
        self.assertEqual(self.learned("sort-test-2")["attempts"], 0)
        self.assertEqual(
            result["regression_repair"][0]["kind"],
            "protected_regression_unresolved")

    def test_preexisting_regression_mismatch_repairs_not_blocks(self):
        # The existing skill no longer reproduces its recorded
        # cases before the candidate is installed, and no
        # recorded evidence restores a reproducing set.  That
        # breakage predates the candidate, so it is recorded as
        # a repair target (with a relearn candidate) and the
        # holdout-passing candidate is adopted; the broken skill
        # is not silently fixed or hidden.
        skill_id = self.adopt_sort()
        skill = self.store.get("skills", skill_id)
        skill["regression_outputs"] = [["zzz"]] * len(
            skill["regression_outputs"])
        skill["evaluation_results"] = []
        skill["training_examples"] = [
            [row[0], ["zzz"]] for row in skill["training_examples"]]
        self.store.put("skills", skill_id, skill)
        result = self.improve(sort_task("sort-test-2", ROWS2, HOLD2))
        self.assertEqual(result["status"], "adopted", result)
        self.assertEqual(result["holdout_score"], 1.0)
        gate = result["regression_gate"]
        self.assertEqual(
            gate["status"], "passed_with_preexisting_mismatch")
        self.assertEqual(len(gate["preexisting"]), 1)
        pre = gate["preexisting"][0]
        self.assertEqual(pre["skill_id"], skill_id)
        self.assertEqual(pre["attribution"], "pre_existing")
        self.assertEqual(pre["reproduced"], 0)
        self.assertGreater(pre["cases"], 0)
        repair = self.store.get(
            "operational", "regression-repair:" + skill_id, {})
        self.assertEqual(repair["kind"], "regression_repair")
        self.assertEqual(repair["attribution"], "pre_existing")
        self.assertEqual(
            repair["status"], "unrepairable_cases_unverified")
        self.assertEqual(
            repair["relearn_candidate"]["skill_id"], skill_id)
        self.assertEqual(
            repair["relearn_candidate"]["status"],
            "awaiting_fresh_material")
        # The broken skill's cases were not rewritten to match.
        skill = self.store.get("skills", skill_id)
        self.assertEqual(
            skill["regression_outputs"],
            [["zzz"]] * len(skill["regression_outputs"]))


class EvaluationWorkerErrorTest(EvolutionCase):
    def test_one_candidate_worker_error_does_not_abort_the_rest(self):
        original = self.evolution.lab.evaluate
        calls = {"n": 0}

        async def flaky(*args, **kw):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("worker down")
            return await original(*args, **kw)

        self.evolution.lab.evaluate = flaky
        result = self.improve(sort_task("sort-test"))
        # The first (perfect) candidate's worker failed; the remaining
        # candidates were still evaluated and rejected on merit, so
        # the verdict is holdout_failed, not the worker error, and
        # the genuine verdicts do count as an attempt.
        self.assertEqual(result["status"], "rejected", result)
        self.assertEqual(result["reason"], "holdout_failed", result)
        self.assertGreaterEqual(calls["n"], 2)
        self.assertEqual(len(result["evaluation_errors"]), 1)
        self.assertEqual(
            result["evaluation_errors"][0]["error_type"], "RuntimeError")
        self.assertEqual(self.learned("sort-test")["attempts"], 1)

    def test_all_candidates_worker_error_records_reason_no_attempt(self):
        original = self.evolution.lab.evaluate

        async def down(*args, **kw):
            raise ValueError("worker down")

        self.evolution.lab.evaluate = down
        result = self.improve(sort_task("sort-test"))
        self.assertEqual(result["status"], "rejected", result)
        self.assertEqual(result["reason"], "evaluation_worker_error:ValueError")
        self.assertTrue(result["evaluation_errors"])
        self.assertEqual(self.learned("sort-test")["attempts"], 0)
        # Retryable once the worker is back; nothing was sealed.
        self.evolution.lab.evaluate = original
        result = self.improve(sort_task("sort-test"))
        self.assertEqual(result["status"], "adopted", result)


class PartBindingVisibilityTest(EvolutionCase):
    def test_dropped_named_parts_are_reported_not_silent(self):
        skill_id = self.adopt_sort()  # provisional, not certified
        result = self.improve(
            sort_task("sort-test-2", ROWS2, HOLD2),
            part_skill_ids=["missing-part", skill_id])
        self.assertEqual(result["status"], "adopted", result)
        binding = result["part_binding"]
        self.assertFalse(binding["bound"])
        self.assertEqual(binding["part_skill_ids"], [])
        dropped = {row["skill_id"]: row["reason"]
                   for row in binding["dropped_parts"]}
        self.assertEqual(dropped, {"missing-part": "not_inherited",
                                   skill_id: "not_certified"})
        self.assertEqual(binding["reason"], "all_named_parts_dropped")
        self.assertEqual(result["holdout_score"], 1.0)

    def test_bound_part_scores_returned_on_rejection(self):
        skill_id = self.adopt_sort()
        skill = self.store.get("skills", skill_id)
        skill["certification"] = {"status": "certified"}
        self.store.put("skills", skill_id, skill)
        # Training fits sorting through the named part, but holdout
        # demands the reverse: a genuine rejection whose result must
        # still carry the part-binding detail and the holdout score.
        inconsistent = Task(
            "sort-reverse-test", "並べ替える", "texts", "texts",
            ROWS2,
            [(["t", "s"], ["t", "s"]), (["i", "h"], ["i", "h"]),
             (["o", "n", "m"], ["o", "n", "m"]),
             (["v", "u"], ["v", "u"])])
        result = self.improve(inconsistent, part_skill_ids=[skill_id])
        self.assertEqual(result["status"], "rejected", result)
        binding = result["part_binding"]
        self.assertTrue(binding["bound"])
        self.assertEqual(binding["part_skill_ids"], [skill_id])
        self.assertEqual(binding["dropped_parts"], [])
        self.assertIn("best_named_train_score", binding)
        self.assertIn("best_ignoring_train_score", binding)
        self.assertIn("holdout_score", result)


class FakeStore:
    def __init__(self):
        self.data = {}

    def get(self, table, key, default=None):
        return self.data.get((table, key), default)

    def put(self, table, key, value):
        self.data[(table, key)] = value

    def delete(self, table, key):
        self.data.pop((table, key), None)

    def rows(self, table, limit, **kw):
        return []

    @contextmanager
    def transaction(self):
        yield

    @contextmanager
    def local_experience(self, *args):
        yield

    def genome(self):
        return {"inherited_skill_ids": ["skill1"]}


def experience_run(evolution):
    store = FakeStore()
    group = {
        "spec": {"input_type": "texts", "output_type": "texts",
                 "context": "ctx", "criterion": "sort"},
        "training": [("doc-t", "sha-t", ROWS)],
        "holdout": [("doc-h", "sha-h", HOLD)],
        "replay": [("doc-r", "sha-r", HOLD2)],
        "_source_bindings": {"doc-t": 1, "doc-h": 1, "doc-r": 1},
    }
    entries = {"training": ROWS, "holdout": HOLD, "replay": HOLD2}
    key = task_key(group, entries)
    store.put("skills", "skill1", {"id": "skill1", "task": key})
    store.put("operational", "origin1", {"id": "origin1"})
    learning = ExperienceLearning(store, None, evolution, asyncio.Lock())
    learning.require_sources = lambda group: None
    row = {"id": "exp1", "origin_table": "operational",
           "origin_id": "origin1", "question": "q"}
    diagnosis = ({"gap": "capability", "dataset": "D1",
                  "task": "sort", "reason": "r"}, "model", "req1")
    return asyncio.run(learning.run(
        (row, {"aim": "sort"}, {"D1": ("ident", group)}),
        diagnosis=diagnosis))


class PostAdoptionFailureTest(unittest.TestCase):
    def test_replay_failure_after_adoption_is_not_a_failed_run(self):
        class EvolutionStub:
            async def improve(self, task, **kw):
                return {"status": "adopted", "holdout_score": 1.0,
                        "part_binding": {"bound": True,
                                         "part_skill_ids": ["p1"],
                                         "dropped_parts": []}}

            def apply(self, skill_id, value):
                raise RuntimeError("replay worker down")

            def inherited(self):
                return {}

        row = experience_run(EvolutionStub())
        self.assertEqual(row["state"], "adopted", row)
        self.assertEqual(row["reason"], "adopted_post_processing_failed")
        self.assertEqual(row["holdout_score"], 1.0)
        self.assertEqual(row["part_binding"]["part_skill_ids"], ["p1"])
        self.assertEqual(row["post_adoption_errors"][0]["stage"], "replay")
        self.assertEqual(
            row["post_adoption_errors"][0]["error_type"], "RuntimeError")

    def test_system_block_and_part_binding_reach_experience_row(self):
        class EvolutionStub:
            async def improve(self, task, **kw):
                return {"status": "rejected",
                        "reason": "regression_cases_missing:skill0",
                        "holdout_score": 1.0, "system_blocked": True,
                        "regression_repair": [{"skill_id": "skill0"}],
                        "part_binding": {"bound": False,
                                         "dropped_parts": [
                                             {"skill_id": "p9",
                                              "reason": "not_certified"}]}}

            def inherited(self):
                return {}

        row = experience_run(EvolutionStub())
        self.assertEqual(row["state"], "rejected", row)
        self.assertEqual(row["holdout_score"], 1.0)
        self.assertTrue(row["system_blocked"])
        self.assertEqual(row["regression_repair"][0]["skill_id"], "skill0")
        self.assertEqual(
            row["part_binding"]["dropped_parts"][0]["reason"],
            "not_certified")

    def test_session_learning_details_carry_the_fields(self):
        learned = {"holdout_score": 0.75,
                   "part_binding": {"bound": True},
                   "part_claim": {"part_skill_ids": ["p1"]},
                   "evaluation_errors": [{"error_type": "ValueError"}],
                   "system_blocked": True,
                   "regression_repair": [{"skill_id": "s0"}],
                   "post_adoption_errors": [{"stage": "replay"}]}
        details = _learning_details(learned)
        for key, value in learned.items():
            self.assertEqual(details[key], value)


if __name__ == "__main__":
    unittest.main()
