"""Candidate queue digestion: link, rotation, cross-reference, flow.

Pending candidates used to only accumulate: ordinary-session learning
had no candidate-id field, the top three never rotated, the same event
sat as both a failure and an experience candidate, and superseded
history could push old pending rows out of the newest-first read page.
"""
import unittest
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone

from eva.cognition import signal_adapter as sa

NOW = datetime(2026, 12, 27, tzinfo=timezone.utc)


def at(days_ago=0):
    return (NOW - timedelta(days=days_ago)).isoformat()


class FakeStore:
    """Store double with real rows() semantics: filters + newest first."""

    def __init__(self, rows=()):
        self._rows = {}
        self._seq = {}
        self._tick = 0
        for row in rows:
            self.put("operational", row["id"], row)

    def put(self, table, key, item):
        self._tick += 1
        self._rows[key] = dict(item)
        self._seq[key] = self._tick

    def get(self, table, key, default=None):
        row = self._rows.get(key)
        return dict(row) if isinstance(row, dict) else default

    def rows(self, table, limit, kind=None, **filters):
        rows = [r for r in self._rows.values()
                if kind is None or r.get("kind") == kind]
        for name, value in filters.items():
            rows = [r for r in rows if r.get(name) == value]
        rows.sort(key=lambda r: -self._seq[r["id"]])
        return [(r["id"], dict(r)) for r in rows[:limit]]

    def transaction(self):
        return nullcontext()

    def local_experience(self):
        return nullcontext()


def candidate(cid, signal_type="failure", score=5.0, days_old=1,
              state="pending", cluster=None, evidence=None, **extra):
    return {"id": cid, "kind": "signal_candidate",
            "signal_type": signal_type, "state": state, "score": score,
            "cluster_key": cluster or f"{signal_type}:x:{cid}",
            "label": cid, "created_at": at(days_old),
            "evidence": evidence or {"count": 8, "sessions": 4}, **extra}


class RotationTest(unittest.TestCase):
    def test_top3_rotates_and_coverage_is_measurable(self):
        rows = [candidate(f"c{i}", score=6.0 - i * 0.1, days_old=2)
                for i in range(9)]
        store = FakeStore(rows)
        first = sa.learning_task_candidates(store, session_id="s1", moment=NOW)
        self.assertEqual(len(first), 3)
        # Same session rebuild: same set, no second presentation recorded.
        again = sa.learning_task_candidates(store, session_id="s1", moment=NOW)
        self.assertEqual({c["candidate_id"] for c in first},
                         {c["candidate_id"] for c in again})
        for shown in first:
            row = store.get("operational", shown["candidate_id"])
            self.assertEqual(row["presentation_count"], 1)
            self.assertEqual(row["last_presented_at"], NOW.isoformat())
        backlog = sa.learning_backlog(store, moment=NOW)
        self.assertEqual(backlog["pending_presented"], 3)
        self.assertAlmostEqual(backlog["pending_presentation_coverage"], 1 / 3, places=3)
        # Next session: shown-but-not-chosen candidates step aside.
        second = sa.learning_task_candidates(store, session_id="s2", moment=NOW)
        self.assertTrue({c["candidate_id"] for c in first}.isdisjoint(
            {c["candidate_id"] for c in second}))
        third = sa.learning_task_candidates(store, session_id="s3", moment=NOW)
        shown_ids = {c["candidate_id"] for c in first + second + third}
        self.assertEqual(len(shown_ids), 9)
        backlog = sa.learning_backlog(store, moment=NOW)
        self.assertEqual(backlog["pending_presentation_coverage"], 1.0)

    def test_oldest_pending_and_other_kinds_get_slots(self):
        rows = [candidate(f"f{i}", score=7.0, days_old=1) for i in range(5)]
        rows.append(candidate("old-exp", signal_type="experience",
                              score=2.0, days_old=20))
        rows.append(candidate("costly", signal_type="costly_success",
                              score=2.5, days_old=3))
        store = FakeStore(rows)
        shown = sa.learning_task_candidates(store, session_id="s1", moment=NOW)
        ids = [c["candidate_id"] for c in shown]
        self.assertIn("old-exp", ids)  # longest-waiting slot
        types = {c["signal_type"] for c in shown}
        self.assertGreater(len(types), 1)  # kind slot
        oldest = next(c for c in shown if c["candidate_id"] == "old-exp")
        self.assertEqual(oldest["age_days"], 20.0)

    def test_old_pending_not_pushed_out_by_superseded_history(self):
        rows = [candidate("old-pending", days_old=30)]
        rows += [candidate(f"stale{i}", state="superseded", days_old=1)
                 for i in range(1500)]
        store = FakeStore(rows)
        shown = sa.learning_task_candidates(store, session_id="s1", moment=NOW)
        self.assertEqual([c["candidate_id"] for c in shown], ["old-pending"])
        backlog = sa.learning_backlog(store, moment=NOW)
        self.assertEqual(backlog["pending_candidates"], 1)
        self.assertEqual(backlog["oldest_pending_age_days"], 30.0)


class LinkTest(unittest.TestCase):
    def _pair_store(self):
        failure = candidate(
            "fail1", cluster="failure:retrieval:no_local_match:action:recall")
        experience = candidate(
            "exp1", signal_type="experience",
            cluster="experience:session_journal:retrieval:no_local_match::failure",
            evidence={"count": 8, "kind": "retrieval",
                      "status": "no_local_match", "outcome": "failure"})
        other = candidate("other", score=4.0)
        return FakeStore([failure, experience, other])

    def test_declared_candidate_moves_to_learning_and_closes_both(self):
        store = self._pair_store()
        store.put("operational", "s1", {
            "id": "s1", "kind": "cognition_session", "state": "waiting",
            "reason": "pending_independent_material", "journal": []})
        shown = sa.learning_task_candidates(store, session_id="s1", moment=NOW)
        shown_ids = [c["candidate_id"] for c in shown]
        self.assertIn("fail1", shown_ids)
        # Unpresented / unknown ids are stripped, never linked.
        valid, rejected = sa.validate_candidate_ids(
            store, ["fail1", "nope"], session_id="s1")
        self.assertEqual(valid, ["fail1"])
        self.assertEqual(rejected[0]["reason"], "unknown_candidate")
        # Proposal accepted: declared + cross-referenced both learning.
        sa.append_candidate_result(store, valid, "proposal_accepted",
                                   session_id="s1", moment=NOW)
        for cid in ("fail1", "exp1"):
            row = store.get("operational", cid)
            self.assertEqual(row["state"], "learning", cid)
            self.assertEqual(row["learning_results"][-1]["result"],
                             "proposal_accepted")
        via = store.get("operational", "exp1")["learning_results"][-1]
        self.assertEqual(via["via_cross_reference"], "fail1")
        backlog = sa.learning_backlog(store, moment=NOW)
        self.assertEqual(backlog["learning_candidates"], 2)
        self.assertEqual(backlog["pending_candidates"], 1)
        # Supply waiting, then adopted: both close as learned.
        sa.append_candidate_result(store, valid, "supply_waiting",
                                   session_id="s1", moment=NOW)
        session_row = {"id": "s1", "seed": {"table": "research_followup"},
                       "learning_preparation": {"candidate_ids": valid}}
        updated = sa.record_learning_result_for_session(
            store, session_row, "skill_result", "adopted",
            {"learning_id": "L1"})
        self.assertEqual(set(updated), {"fail1", "exp1"})
        for cid in ("fail1", "exp1"):
            row = store.get("operational", cid)
            self.assertEqual(row["state"], "finished", cid)
            self.assertEqual(row["closure_kind"], "adopted")
            results = [e["result"] for e in row["learning_results"]]
            self.assertEqual(results, ["proposal_accepted", "supply_waiting",
                                       "adopted"])
        backlog = sa.learning_backlog(store, moment=NOW)
        self.assertEqual(backlog["learning_candidates"], 0)

    def test_rejected_returns_to_pending_already_covered_closes(self):
        store = self._pair_store()
        sa.learning_task_candidates(store, session_id="s1", moment=NOW)
        sa.append_candidate_result(store, ["fail1"], "proposal_accepted",
                                   session_id="s1", moment=NOW)
        session_row = {"id": "s1", "seed": {"table": "x"},
                       "learning_preparation": {"candidate_ids": ["fail1"]}}
        sa.record_learning_result_for_session(
            store, session_row, "evaluation_failure", "below_threshold",
            {"learning_id": "L1"})
        row = store.get("operational", "fail1")
        self.assertEqual(row["state"], "pending")
        self.assertEqual(row["return_reason"], "rejected")
        sa.append_candidate_result(store, ["fail1"], "already_covered",
                                   session_id="s2", moment=NOW)
        for cid in ("fail1", "exp1"):
            row = store.get("operational", cid)
            self.assertEqual(row["state"], "finished", cid)
            self.assertEqual(row["closure_kind"], "already_covered")

    def test_unpresented_candidate_cannot_be_declared(self):
        store = FakeStore([candidate(f"c{i}", score=6.0 - i) for i in range(6)])
        shown = sa.learning_task_candidates(store, session_id="s1", moment=NOW)
        hidden = [f"c{i}" for i in range(6)
                  if f"c{i}" not in {c["candidate_id"] for c in shown}]
        valid, rejected = sa.validate_candidate_ids(store, hidden[:1])
        self.assertEqual(valid, [])
        self.assertEqual(rejected[0]["reason"], "not_presented")


class CrossReferenceScanTest(unittest.TestCase):
    def test_scan_cross_references_failure_and_experience(self):
        def entry(days_ago):
            return {"kind": "retrieval", "status": "no_local_match",
                    "action": "recall", "at": at(days_ago)}
        sessions = [{"id": f"s{i}", "seed": {"table": "research_followup"},
                     "state": "paused", "reason_calls": 4, "action_calls": 3,
                     "failed_intents": [],
                     "journal": [entry(1), entry(2)]} for i in range(4)]
        result = sa.scan(sessions, moment=NOW)
        failures = [c for c in result["candidates"]
                    if c["signal_type"] == "failure"]
        experiences = [c for c in result["candidates"]
                       if c["signal_type"] == "experience"
                       and c["evidence"].get("status") == "no_local_match"]
        self.assertEqual(len(failures), 1)
        self.assertTrue(experiences)
        self.assertIn(experiences[0]["id"],
                      failures[0].get("related_candidate_ids") or [])
        self.assertIn(failures[0]["id"],
                      experiences[0].get("related_candidate_ids") or [])

    def test_coarse_bucket_mints_fewer_candidates(self):
        def scan_count(n, known=()):
            experiences = {"episodes": [
                {"kind": "assistant", "reply_failed": True,
                 "timestamp": at(1)} for _ in range(n)]}
            return sa.scan([], experiences=experiences, moment=NOW,
                           known_candidate_ids=set(known))
        first = [c for c in scan_count(8)["candidates"]
                 if c["signal_type"] == "experience"]
        self.assertEqual(len(first), 1)
        known = {c["id"] for c in first}
        # +3 records used to mint a new bucket/id; now it does not.
        grown = [c for c in scan_count(11, known)["candidates"]
                 if c["signal_type"] == "experience"]
        self.assertEqual(grown, [])
        # Material growth still re-mines the cluster.
        grown = [c for c in scan_count(25, known)["candidates"]
                 if c["signal_type"] == "experience"]
        self.assertEqual(len(grown), 1)


class ReconcileTest(unittest.TestCase):
    def test_admitted_with_missing_session_returns_to_pending(self):
        stuck = candidate("stuck", state="admitted", days_old=4,
                          admitted_at=at(4), admitted_session_id="gone")
        store = FakeStore([stuck])
        updated = sa.reconcile_stale_candidates(store, moment=NOW)
        self.assertIn("stuck", updated)
        row = store.get("operational", "stuck")
        self.assertEqual(row["state"], "pending")
        self.assertEqual(row["return_reason"], "admitted_session_missing")

    def test_admitted_with_terminal_session_closes_with_outcome(self):
        stuck = candidate("stuck", state="admitted", days_old=4,
                          admitted_at=at(4), admitted_session_id="sess1")
        store = FakeStore([stuck])
        store.put("operational", "sess1", {
            "id": "sess1", "kind": "cognition_session", "state": "finished",
            "reason": "wait", "journal": []})
        sa.reconcile_stale_candidates(store, moment=NOW)
        row = store.get("operational", "stuck")
        self.assertEqual(row["state"], "finished")
        self.assertEqual(row["last_outcome"], "no_candidate")
        self.assertEqual(row["outcomes"][-1]["source"], "reconcile")

    def test_learning_with_finished_session_returns_to_pending(self):
        row = candidate("learn1", state="learning", days_old=2,
                        learning_session_id="sess1", learning_since=at(2))
        store = FakeStore([row])
        store.put("operational", "sess1", {
            "id": "sess1", "kind": "cognition_session", "state": "finished",
            "reason": "finish", "journal": []})
        sa.reconcile_stale_candidates(store, moment=NOW)
        self.assertEqual(store.get("operational", "learn1")["state"], "pending")


class FlowSummaryTest(unittest.TestCase):
    def test_inflow_and_digestion_separated_from_churn(self):
        rows = [
            candidate("new1", days_old=2, cluster="failure:a:b:f"),
            candidate("new1b", days_old=1, cluster="failure:a:b:f",
                      state="superseded", superseded_at=at(1),
                      closed_at=at(1), closure_kind="superseded"),
            candidate("learned", days_old=10, state="finished",
                      closed_at=at(1), closure_kind="adopted"),
            candidate("fp", days_old=10, state="finished",
                      closed_at=at(2), closure_kind="false_positive"),
            candidate("covered", days_old=10, state="finished",
                      closed_at=at(1), closure_kind="already_covered"),
            candidate("inv", days_old=10, state="invalidated",
                      closed_at=at(1), closure_kind="invalidated"),
            candidate("old-pending", days_old=20, cluster="failure:c:d:g"),
        ]
        flow = sa.candidate_flow_summary(rows, moment=NOW, days=7)
        self.assertEqual(flow["inflow_new_clusters"], 1)
        self.assertEqual(flow["inflow_new_records"], 2)
        self.assertEqual(flow["digested_learned_closed"], 1)
        self.assertEqual(flow["digested_false_positive"], 1)
        self.assertEqual(flow["digested_total"], 2)
        self.assertEqual(flow["already_covered_closed"], 1)
        self.assertEqual(flow["superseded"], 1)
        self.assertEqual(flow["invalidated"], 1)
        self.assertEqual(flow["pending_candidates"], 2)
        self.assertEqual(flow["oldest_pending_age_days"], 20.0)

    def test_oldest_pending_age_falls_when_oldest_is_digested(self):
        rows = [candidate("oldest", days_old=20),
                candidate("newer", days_old=3)]
        store = FakeStore(rows)
        before = sa.learning_backlog(store, moment=NOW)
        self.assertEqual(before["oldest_pending_age_days"], 20.0)
        sa.learning_task_candidates(store, session_id="s1", moment=NOW)
        sa.append_candidate_result(store, ["oldest"], "proposal_accepted",
                                   session_id="s1", moment=NOW)
        sa.append_candidate_result(store, ["oldest"], "adopted",
                                   session_id="s1", moment=NOW)
        after = sa.learning_backlog(store, moment=NOW)
        self.assertEqual(after["oldest_pending_age_days"], 3.0)


class WiringTest(unittest.TestCase):
    def test_learning_brief_has_optional_candidate_ids(self):
        from eva.cognition.session import LEARNING_BRIEF
        self.assertIn("candidate_ids", LEARNING_BRIEF["properties"])
        self.assertNotIn("candidate_ids", LEARNING_BRIEF["required"])

    def test_prefill_keeps_declared_candidate_ids(self):
        from eva.cognition.learning_prefill import draft_learning_task
        task, _ = draft_learning_task(
            "不足", {"criterion": "数える", "candidate_ids": ["cand-1"]})
        self.assertEqual(task["candidate_ids"], ["cand-1"])
        task, _ = draft_learning_task(
            "不足", {"criterion": "数える", "candidate_ids": "cand-1"})
        self.assertNotIn("candidate_ids", task)

    def test_guide_names_candidate_ids_as_optional(self):
        self.assertIn("candidate_ids", sa.LEARNING_CANDIDATE_GUIDE)
        self.assertIn("任意", sa.LEARNING_CANDIDATE_GUIDE)
        self.assertIn("強制するものではない", sa.LEARNING_CANDIDATE_GUIDE)


if __name__ == "__main__":
    unittest.main()
