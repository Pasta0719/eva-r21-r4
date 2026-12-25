"""Repeated failures presented as choosable learning-task candidates.

Evidence only: counts/kind/draft hint, never task content, never forced.
Infrastructure failures are never mined, so they cannot be presented.
"""
import unittest
from datetime import datetime, timedelta, timezone

from eva.cognition import signal_adapter as sa

NOW = datetime(2026, 12, 24, tzinfo=timezone.utc)


def entry(kind, status=None, days_ago=1, action=None):
    return {"kind": kind, "status": status, "action": action,
            "at": (NOW - timedelta(days=days_ago)).isoformat()}


def session(sid, journal):
    return {"id": sid, "seed": {"table": "research_followup",
                                "record": sid, "label": "x",
                                "experience": "", "refs": [], "depth": 0,
                                "content": "c"},
            "journal": journal, "state": "paused",
            "reason_calls": 4, "action_calls": 3, "failed_intents": []}


class FakeStore:
    def __init__(self, rows):
        self._rows = rows

    def rows(self, table, limit, kind=None, **filters):
        return [(r["id"], r) for r in self._rows
                if kind is None or r.get("kind") == kind][:limit]


def candidate(cid, signal_type="failure", state="pending", score=5.0,
              cluster=None, count=8):
    return {"id": cid, "kind": "signal_candidate",
            "signal_type": signal_type, "state": state, "score": score,
            "cluster_key": cluster or f"failure:method_failure:x:{cid}",
            "label": f"繰り返す失敗の型 ({cid})", "experience": "集計",
            "evidence": {"count": count, "sessions": 4,
                         "failure_rate": 0.5, "unresolved_ratio": 1.0,
                         "window_days": 14, "evidence_bucket": count // 3,
                         "session_ids": ["s1"]}}


class LearningTaskCandidatesTest(unittest.TestCase):
    def test_pending_failure_presented_with_evidence_and_draft_hint(self):
        store = FakeStore([candidate("c1")])
        out = sa.learning_task_candidates(store)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["evidence"]["count"], 8)
        self.assertEqual(out[0]["evidence"]["sessions"], 4)
        self.assertIn("prepare_learning", out[0]["draft_hint"])
        self.assertIn("自分で決める", out[0]["draft_hint"])
        self.assertEqual(out[0]["choice"], "optional_not_mandatory")
        # No task content is handed over: no criterion/operation fields.
        self.assertNotIn("criterion", out[0])
        self.assertNotIn("operation", out[0])
        self.assertNotIn("learning_task", out[0])

    def test_only_pending_failure_types_sorted_by_score_limited(self):
        store = FakeStore([
            candidate("low", score=3.0),
            candidate("high", score=9.0),
            candidate("mid", score=6.0),
            candidate("extra", score=4.0),
            candidate("done", state="finished", score=99.0),
            candidate("curious", signal_type="curiosity", score=99.0),
            candidate("comp", signal_type="compression", score=99.0),
        ])
        out = sa.learning_task_candidates(store)
        self.assertEqual([c["candidate_id"] for c in out],
                         ["high", "mid", "extra"])

    def test_superseded_bucket_and_excluded_id_not_presented(self):
        old = candidate("old", cluster="failure:a:b:c", count=6)
        new = candidate("new", cluster="failure:a:b:c", count=9)
        store = FakeStore([old, new])
        out = sa.learning_task_candidates(store)
        self.assertEqual([c["candidate_id"] for c in out], ["new"])
        self.assertEqual(
            sa.learning_task_candidates(store, exclude_id="new"), [])

    def test_infra_failures_never_become_candidates(self):
        sessions = [session(f"s{i}", [entry("format_failure",
                                            "structured_response_failure"),
                                      entry("technical_failure",
                                            "generation_incomplete")])
                    for i in range(6)]
        result = sa.scan(sessions, moment=NOW)
        self.assertEqual(
            [c for c in result["candidates"]
             if c["signal_type"] == "failure"], [])

    def test_repeated_method_failure_mined_and_presented(self):
        sessions = [session(f"s{i}", [entry("method_failure",
                                            "operation_type_mismatch",
                                            action="recall")] * 2)
                    for i in range(4)]
        result = sa.scan(sessions, moment=NOW)
        failures = [c for c in result["candidates"]
                    if c["signal_type"] == "failure"]
        self.assertTrue(failures)
        store = FakeStore(failures)
        out = sa.learning_task_candidates(store)
        self.assertEqual(out[0]["evidence"]["count"], 8)
        self.assertIn("operation_type_mismatch", out[0]["cluster_key"])

    def test_seed_and_presentation_carry_counts(self):
        cand = candidate("c1")
        seed = sa.seed_for(cand)
        self.assertEqual(seed["evidence_summary"]["count"], 8)
        shown = sa.presentation(seed)
        self.assertEqual(shown["evidence"]["count"], 8)
        self.assertIn("prepare_learning", shown["draft_hint"])

    def test_guide_says_optional_and_no_conclusion(self):
        self.assertIn("命令ではない", sa.LEARNING_CANDIDATE_GUIDE)
        self.assertIn("強制するものではない", sa.LEARNING_CANDIDATE_GUIDE)
        self.assertIn("自分で決める", sa.LEARNING_CANDIDATE_GUIDE)


if __name__ == "__main__":
    unittest.main()
