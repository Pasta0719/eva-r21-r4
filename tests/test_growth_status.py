import unittest
from growth_status import Milestone, VerifiedObservation, project


class Projection(unittest.TestCase):
    run_id="a"*64

    def check(self, items, current=lambda _: True):
        return project(run=self.run_id, read_verified=lambda _: items, current=current)

    def test_only_literal_statuses(self):
        out=self.check((VerifiedObservation(self.run_id,Milestone.COMPARISON,"negative"),))
        self.assertEqual(out,{"same_b_comparison":"negative"})
        self.assertEqual(self.check(()), {})

    def test_other_run_duplicates_unknown_unstructured_and_private_values(self):
        valid=VerifiedObservation(self.run_id,Milestone.A,"verified")
        for items in ((VerifiedObservation("b"*64,Milestone.A,"verified"),),
                      (valid,valid), ({"prompt":"private"},), [valid],
                      (VerifiedObservation(self.run_id,Milestone.B,"private"),)):
            with self.assertRaisesRegex(PermissionError,"bad_observation"):
                self.check(items)

    def test_lease_brackets_read(self):
        calls=[]
        with self.assertRaisesRegex(PermissionError,"not_current"):
            project(run=self.run_id,read_verified=lambda _:calls.append("read"),current=lambda _:False)
        self.assertEqual(calls,[])
        live=iter((True,False))
        with self.assertRaisesRegex(PermissionError,"not_current"):
            self.check((),lambda _:next(live))

    def test_new_typed_method_distinguishes_rejection_adoption_and_reopen(self):
        statuses = ("measured_declined", "measured_not_qualified", "adopted_verified", "both_reopened_verified")
        for status in statuses:
            item = VerifiedObservation(self.run_id, Milestone.SECOND_TYPED_METHOD, status)
            self.assertEqual(self.check((item,)), {"second_typed_method": status})
        self.assertEqual(self.check((VerifiedObservation(self.run_id, Milestone.B, "verified"),)),
                         {"b_inherited_acquisition": "verified"})
        with self.assertRaisesRegex(PermissionError, "bad_observation"):
            self.check((VerifiedObservation(self.run_id, Milestone.SECOND_TYPED_METHOD, "verified"),))
    def test_projection_has_no_profile_or_model_access(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        # Disposable sentinels only; this does not test native WSL mounts/UIDs.
        with TemporaryDirectory() as directory:
            owner=Path(directory)/"existing-eva.sqlite"
            lamq=Path(directory)/"lamq-config"
            files=(owner,lamq)
            for i,file in enumerate(files):
                file.write_bytes(bytes([i]))
            def state(file):
                s=file.stat()
                return s.st_dev,s.st_ino,s.st_mode,s.st_size,s.st_mtime_ns,file.read_bytes()
            before=tuple(map(state,files))
            with (patch("builtins.open", side_effect=AssertionError("open")),
                  patch("os.open", side_effect=AssertionError("os.open")),
                  patch("sqlite3.connect", side_effect=AssertionError("profile")),
                  patch("socket.socket", side_effect=AssertionError("network"))):
                self.assertEqual(self.check((VerifiedObservation(self.run_id,Milestone.A,"verified"),)),
                                 {"a_protected_adoption":"verified"})
            self.assertEqual(tuple(map(state,files)),before)
