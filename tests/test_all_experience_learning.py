"""Everything EVA experiences is learning material.

Dialogue, search, success, failure and daily activity all enter the
experience pool; nothing is discarded at the entrance. Clustering and
priority bound presentation only. Web information confirmed correct
later becomes learning material at confirmation. Adoption still needs
independent evaluation -- this pool never adopts anything.
"""
import unittest
from datetime import datetime, timedelta, timezone

from eva.cognition import signal_adapter as sa

NOW = datetime(2026, 12, 25, tzinfo=timezone.utc)


def at(days_ago=1):
    return (NOW - timedelta(days=days_ago)).isoformat()


class FakeStore:
    def __init__(self, rows):
        self._rows = rows

    def rows(self, table, limit, kind=None, **filters):
        return [(r["id"], r) for r in self._rows
                if kind is None or r.get("kind") == kind][:limit]


class ExperiencePoolTest(unittest.TestCase):
    def test_everything_enters_pool_nothing_discarded(self):
        experiences = {
            "episodes": [{"kind": "dialogue", "timestamp": at(),
                          "text": "private wording"},
                         {"kind": "assistant", "timestamp": at(),
                          "reply_failed": True}],
            "events": [{"event_type": "observation", "status": "processed",
                        "at": at()}],
            "thoughts": [{"kind": "reflection", "status": "candidate",
                          "at": at()}],
            "research_sources": [{"kind": "web", "status": "done",
                                  "at": at()}],
        }
        result = sa.scan([], experiences=experiences, moment=NOW)
        pool = result["summary"]["experience_pool"]
        self.assertEqual(pool["total"], 5)
        self.assertEqual(pool["by_source"]["episodes"], 2)
        self.assertEqual(pool["by_outcome"]["unanswered"], 1)
        # Free text never leaks into candidates.
        for cand in result["candidates"]:
            self.assertNotIn("private wording", cand["label"])
            self.assertNotIn("private wording", cand["experience"])

    def test_unanswered_dialogue_prioritised_over_success(self):
        experiences = {
            "episodes": (
                [{"kind": "assistant", "reply_failed": True,
                  "timestamp": at()} for _ in range(3)]
                + [{"kind": "assistant", "timestamp": at(),
                    "provenance": {"model": "glimmer"}}
                   for _ in range(10)]),
        }
        result = sa.scan([], experiences=experiences, moment=NOW)
        cands = [c for c in result["candidates"]
                 if c["signal_type"] == "experience"]
        self.assertTrue(cands)
        self.assertEqual(cands[0]["evidence"]["outcome"], "unanswered")
        store = FakeStore(cands)
        shown = sa.learning_task_candidates(store)
        self.assertEqual(shown[0]["evidence"]["outcome"], "unanswered")
        self.assertEqual(shown[0]["choice"], "optional_not_mandatory")

    def test_verified_web_information_becomes_material_on_confirmation(self):
        # One confirmation is enough: the confirmation is the event
        # that turns stored information into learning material.
        experiences = {"episodes": [{
            "kind": "assistant", "timestamp": at(),
            "provenance": {"citations": [{"url": "https://example.org"}]}}]}
        result = sa.scan([], experiences=experiences, moment=NOW)
        verified = [c for c in result["candidates"]
                    if c["evidence"].get("outcome") == "verified"]
        self.assertEqual(len(verified), 1)
        self.assertIn("正しいと確認できた", verified[0]["label"])

    def test_repeated_search_success_and_daily_activity_clustered(self):
        experiences = {
            "research_sources": [{"kind": "web_search", "status": "done",
                                  "provider": "bing", "at": at()}
                                 for _ in range(20)],
            "thoughts": [{"kind": "reflection", "status": "candidate",
                          "at": at()} for _ in range(5)],
        }
        result = sa.scan([], experiences=experiences, moment=NOW)
        cands = [c for c in result["candidates"]
                 if c["signal_type"] == "experience"]
        # 25 records deduplicate to 2 clusters, not 25 candidates.
        self.assertEqual(len(cands), 2)
        counts = sorted(c["evidence"]["count"] for c in cands)
        self.assertEqual(counts, [5, 20])

    def test_below_threshold_stays_in_pool_not_presented(self):
        experiences = {"thoughts": [{"kind": "reflection",
                                     "status": "candidate", "at": at()}]}
        result = sa.scan([], experiences=experiences, moment=NOW)
        self.assertEqual(result["summary"]["experience_pool"]["total"], 1)
        self.assertEqual([c for c in result["candidates"]
                          if c["signal_type"] == "experience"], [])

    def test_session_journal_also_enters_pool(self):
        session = {"id": "s1", "seed": {"table": "x"}, "state": "paused",
                   "reason_calls": 1, "action_calls": 1,
                   "failed_intents": [],
                   "journal": [{"kind": "pc_operation", "status": "done",
                                "capability": "pc.search_web",
                                "at": at()} for _ in range(4)]}
        result = sa.scan([session], moment=NOW)
        pool = result["summary"]["experience_pool"]
        self.assertEqual(pool["by_source"]["session_journal"], 4)
        self.assertEqual(pool["by_outcome"]["success"], 4)

    def test_guide_covers_all_experience_and_stays_optional(self):
        self.assertIn("全経験", sa.LEARNING_CANDIDATE_GUIDE)
        self.assertIn("強制するものではない", sa.LEARNING_CANDIDATE_GUIDE)


if __name__ == "__main__":
    unittest.main()
