"""Learning drive: backlog makes prepare_learning the default next action.

Steering, not forcing: another action only needs its reason stated,
daily thinking is not stopped, and what to learn stays EVA's decision.
"""
import unittest

from eva.cognition import signal_adapter as sa


class FakeStore:
    def __init__(self, rows):
        self._rows = rows

    def rows(self, table, limit, kind=None, **filters):
        return [(r["id"], r) for r in self._rows
                if kind is None or r.get("kind") == kind][:limit]


def candidate(cid, state="pending", signal_type="failure"):
    return {"id": cid, "kind": "signal_candidate",
            "signal_type": signal_type, "state": state, "score": 5.0,
            "cluster_key": f"failure:x:{cid}", "label": cid,
            "evidence": {"count": 8, "sessions": 4}}


class LearnDriveTest(unittest.TestCase):
    def test_below_threshold_no_default(self):
        store = FakeStore([candidate(f"c{i}") for i in range(3)])
        backlog = sa.learning_backlog(store)
        self.assertEqual(backlog["pending_candidates"], 3)
        self.assertIsNone(backlog["default_next_action"])
        self.assertEqual(sa.learning_drive_guide(backlog), "")

    def test_backlog_makes_prepare_learning_default(self):
        store = FakeStore([candidate(f"c{i}") for i in range(81)])
        backlog = sa.learning_backlog(store)
        self.assertEqual(backlog["pending_candidates"], 81)
        self.assertEqual(backlog["default_next_action"], "prepare_learning")
        guide = sa.learning_drive_guide(backlog)
        self.assertIn("81件", guide)
        self.assertIn("既定の次行動はprepare_learning", guide)
        # Steering, not forcing; content stays EVA's decision.
        self.assertIn("命令ではなく", guide)
        self.assertIn("自分で決める", guide)
        self.assertIn("なぜ今学ぶよりそれが先か", guide)

    def test_only_pending_learning_types_count(self):
        rows = [candidate(f"c{i}") for i in range(9)]
        rows += [candidate("done", state="finished"),
                 candidate("curio", signal_type="curiosity")]
        backlog = sa.learning_backlog(FakeStore(rows))
        self.assertEqual(backlog["pending_candidates"], 9)
        self.assertIsNone(backlog["default_next_action"])

    def test_candidates_still_presented_top3(self):
        store = FakeStore([candidate(f"c{i}") for i in range(20)])
        self.assertEqual(len(sa.learning_task_candidates(store)), 3)


if __name__ == "__main__":
    unittest.main()


def test_third_repeat_search_costs_more(tmp_path):
    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "work", "EVA"))
    from eva.pc_operation import Broker, SearchWebRequest
    (tmp_path / "out").mkdir(exist_ok=True)
    b = Broker(launcher=lambda a: None, output_dir=str(tmp_path / "out"),
               allowed_roots=(str(tmp_path),),
               dedicated_profile_dir=str(tmp_path / "profile"),
               clock=lambda: 1700000000.0,
               public_fetcher=lambda url: (200, url, "text/plain", b"result"))
    for _ in range(2):
        b.search_web(SearchWebRequest("bankruptcy prediction model comparison"))
    r = b.search_web(SearchWebRequest("bankruptcy prediction model"))
    assert r.status == "done"  # search itself is never prohibited
    assert "3回目" in r.content
    assert "調べるだけでは不足は減ら" in r.content
    assert "既定の次行動" in r.content
