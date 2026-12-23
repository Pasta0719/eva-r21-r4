"""Tests for the A-E experiment arm builder (synthetic donor, stdlib only)."""
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "work" / "EVA" / "eva")
               if (Path(__file__).resolve().parents[1] / "work").exists()
               else str(Path(__file__).parent))
import ae_experiment as ae  # noqa: E402


class ArmConstruction(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.donor = self.root / "donor.db"
        ae.make_synthetic_donor(self.donor)
        self.arms = {arm: ae.build_arm(self.donor, self.root / arm / "eva.db", arm)
                     for arm in "ABCDE"}
        self.manifest = {"arms": list(self.arms.values())}

    def tearDown(self):
        self.tmp.cleanup()

    def test_audit_clean(self):
        self.assertEqual(ae.audit_arms(self.manifest), [])

    def test_skill_matching_by_identity(self):
        self.assertEqual(self.arms["D"]["inherited_skill_ids"],
                         self.arms["E"]["inherited_skill_ids"])
        self.assertEqual(self.arms["A"]["inherited_skill_ids"], [])
        self.assertEqual(self.arms["B"]["inherited_skill_ids"], [])

    def test_method_leak_closed(self):
        for arm in "ABCE":
            self.assertEqual(
                self.arms[arm]["counts_after"]["improvement_methods"], 0)
            self.assertEqual(self.arms[arm]["learning_policy"], {})
        self.assertEqual(self.arms["D"]["counts_after"]["improvement_methods"], 2)

    def test_memory_only_in_b_to_e(self):
        self.assertEqual(self.arms["A"]["counts_after"]["episodes"], 0)
        for arm in "BCDE":
            self.assertEqual(self.arms[arm]["counts_after"]["episodes"], 3)

    def test_genome_integrity_and_identity(self):
        for arm in "ABCDE":
            db = sqlite3.connect(self.root / arm / "eva.db")
            identity, genome = ae.load_genome(db)  # raises on digest mismatch
            db.close()
            self.assertEqual(identity["id"], "synthetic-eva")
            self.assertEqual(genome["generation"], 9)

    def test_tampered_arm_detected(self):
        self.arms["E"]["counts_after"]["improvement_methods"] = 1
        self.assertTrue(ae.audit_arms(self.manifest))


class TaskPackAndAnalysis(unittest.TestCase):
    def test_train_holdout_disjoint(self):
        for task in ae.task_pack(42):
            train = {ae.canonical(x) for x, _ in task["training"]}
            hold = {ae.canonical(x) for x, _ in task["holdout"]}
            self.assertFalse(train & hold)

    def test_mock_contrasts_recover_truth_signs(self):
        rows = ae.mock_run(replicates=12)
        c = ae.paired_contrasts(rows, bootstraps=1000)
        self.assertGreater(c["B-A memory"]["mean_diff"], 0)
        self.assertGreater(c["C-B skills"]["mean_diff"], 0)
        self.assertGreater(c["D-E ablation"]["mean_diff"], 0)
        self.assertLess(abs(c["C-E null check"]["mean_diff"]), 0.05)


if __name__ == "__main__":
    unittest.main()
