import json
import subprocess
import sys
import tempfile
from pathlib import Path
import unittest

from benchmark import Method, targets, learn, domain, SIZE, space
from experiment import candidates, aggregate, gate_method, validate_rank
from meta_challenge import compare
from source_revisions import execution, source, GOAL

HERE = Path(__file__).resolve().parent


class ProtocolTest(unittest.TestCase):
    def test_sets_and_right_roles(self):
        cases = [("window", "rank_dev"), ("window", "rank_gate"), ("boundary", "second_dev"),
                 ("boundary", "second_gate"), ("reverse_boundary", "replay")]
        all_targets = set()
        for family, case in cases:
            rows = set(targets(family, case))
            self.assertTrue(rows)
            self.assertFalse(rows & all_targets)
            all_targets.update(rows)
        with self.assertRaises(ValueError):
            targets("boundary", "rank_gate")

    def test_order_only_not_search_space(self):
        for seed in range(12):
            self.assertEqual(set(candidates(2, seed=seed)),
                             set(candidates(2, ["split", "scan", "reverse", "shuffle"], seed)))
            self.assertEqual(set(candidates(2, seed=seed)), set(space(True)))

    def test_method_cannot_grant_authority(self):
        with self.assertRaises(ValueError):
            Method("file", 4)
        with self.assertRaises(ValueError):
            Method("split", 999)
        with self.assertRaises(ValueError):
            source(["split", "x", "scan", "reverse"], 3)
        self.assertEqual(execution(bias=3)["GOAL"], GOAL)
        self.assertNotIn("open", execution()["__builtins__"])

    def test_no_holdout_oracle_in_learner(self):
        seen = []
        def label(x):
            seen.append(x)
            return int(x >= 7)
        answer, probes = learn(Method("split",4), domain("boundary"), label, [1]*SIZE, 5)
        self.assertEqual(tuple(seen), probes)
        self.assertLessEqual(len(seen), 4)
        self.assertEqual(len(seen), len(set(seen)))
        self.assertEqual(len(answer), SIZE)

    def test_tie_and_regression_rejected(self):
        old = Method("split", 9)
        tie = gate_method(old, old, "boundary", "second_gate")
        self.assertEqual(tie["candidate"], tie["baseline"])
        self.assertFalse(tie["accept"])
        self.assertFalse(gate_method(old, Method("scan",4), "boundary", "second_gate")["accept"])
        self.assertFalse(compare(execution(), execution())["accept"])
        self.assertFalse(validate_rank(["split","scan","reverse","shuffle"], 1)["accept"])

    def test_malformed_and_tampered_source_not_executed(self):
        with tempfile.TemporaryDirectory() as scratch:
            f = Path(scratch) / "candidate.py"
            f.write_text('raise AssertionError("executed")\n')
            with self.assertRaisesRegex(ValueError, "source_revision_mismatch"):
                execution(revision=f)


class WholeCycleTest(unittest.TestCase):
    def test_cold_process_and_negative_mutations(self):
        with tempfile.TemporaryDirectory() as scratch:
            out = Path(scratch) / "evidence"
            subprocess.run([sys.executable, "-B", "experiment.py", "all", str(out)], cwd=HERE, check=True)
            get = lambda n: json.loads((out / n).read_bytes())
            b = get("second-evidence.json")
            self.assertTrue(b["positive_rank_contribution"])
            self.assertTrue(b["heldout"]["accept"])
            self.assertTrue(get("cold-replay.json")["accept"])
            self.assertTrue(get("next-meta-cycle.json")["accept"])
            # Reject loss of ancestry before writing new results.
            for n in ("cold-replay.json", "next-meta-cycle.json"):
                (out / n).unlink()
            rev = out / "revision-b.py"
            original = rev.read_bytes()
            rev.write_bytes(original + b"# unexpected change\n")
            cmd = [sys.executable, "-B", "experiment.py", "c", str(out)]
            refused = subprocess.run(cmd,cwd=HERE,capture_output=True,text=True)
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("source_revision_mismatch", refused.stderr)
            self.assertFalse((out / "cold-replay.json").exists())
            rev.write_bytes(original)
            state = get("adopted-b.json")
            state["inherits_rank"] = state["inherits_rank"][::-1]
            (out / "adopted-b.json").write_text(json.dumps(state))
            refused = subprocess.run(cmd,cwd=HERE,capture_output=True,text=True)
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("invalid_successor", refused.stderr)


if __name__ == "__main__":
    unittest.main()
