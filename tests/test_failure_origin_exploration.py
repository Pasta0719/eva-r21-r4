"""Failure-origin candidates and the exploration lane (担当C).

Three shortfalls start learning candidates with the same weight as
document-derived material: practical-verification misses, dialogue
that could not be answered, and search failures.  EVA gets a field
(prevention_action) to write which act would have prevented the
failure; no conclusion is supplied.  One of the (max 3) parallel
learning lanes is reserved for exploration proposals whose
evaluability is unknown, and supply refusal reasons come back in
plain language.
"""
import os
import sys
import unittest
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "work", "EVA"))
from eva.cognition import learning_parallel as lp
from eva.cognition import signal_adapter as sa
from eva.cognition.independent_material import supply_reason_text
from eva.cognition.learning_prefill import draft_learning_task

NOW = datetime(2026, 12, 27, tzinfo=timezone.utc)


def at(days_ago=1):
    return (NOW - timedelta(days=days_ago)).isoformat()


class FakeStore:
    def __init__(self, rows):
        self._rows = rows

    def rows(self, table, limit, kind=None, **filters):
        return [(r["id"], r) for r in self._rows
                if kind is None or r.get("kind") == kind][:limit]


def candidate(cid, score=5.0, origin=None, signal_type="experience"):
    row = {"id": cid, "kind": "signal_candidate",
           "signal_type": signal_type, "state": "pending",
           "score": score, "cluster_key": f"experience:x:{cid}",
           "label": cid, "experience": "集計",
           "evidence": {"count": 1, "outcome": "verified"}}
    if origin:
        row["failure_origin"] = origin
        row["evidence"] = {"count": 1, "origin": origin,
                           "outcome": "search_failure"}
    return row


class FailureOriginPoolTest(unittest.TestCase):
    def test_single_search_failure_from_trace_becomes_candidate(self):
        experiences = {"dialogue_traces": [{
            "turn_id": "t1", "at": at(),
            "phases": {
                "retrieval": {"status": "web_candidate_failures",
                              "candidate_failures":
                                  [["example.org", "web_no_relevant_page"]]},
                "response": {"status": "rendered"}}}]}
        result = sa.scan([], experiences=experiences, moment=NOW)
        cands = [c for c in result["candidates"]
                 if c.get("failure_origin") == "search_failure"]
        self.assertEqual(len(cands), 1)
        # Same weight as a verified document (3.0 + 1/10), one record.
        self.assertEqual(cands[0]["score"], 3.1)
        self.assertEqual(cands[0]["evidence"]["origin"], "search_failure")
        self.assertEqual(
            cands[0]["prevention_reflection"]["field"],
            "prevention_action")
        self.assertFalse(cands[0]["prevention_reflection"]["required"])
        # Host wording never leaks.
        self.assertNotIn("example.org", cands[0]["label"])
        self.assertNotIn("example.org", cands[0]["experience"])

    def test_single_unanswered_dialogue_becomes_candidate(self):
        experiences = {"dialogue_traces": [{
            "turn_id": "t2", "at": at(),
            "phases": {
                "retrieval": {"status": "public_lookup_read",
                              "answer_support": "no_supported_answer"},
                "response": {"status": "clarification"}}}]}
        result = sa.scan([], experiences=experiences, moment=NOW)
        origins = {c.get("failure_origin") for c in result["candidates"]}
        self.assertIn("dialogue_unanswered", origins)
        cand = next(c for c in result["candidates"]
                    if c.get("failure_origin") == "dialogue_unanswered")
        self.assertEqual(cand["score"],
                         sa.DOCUMENT_WEIGHT + min(
                             cand["evidence"]["count"], 30) / 10)

    def test_infra_trace_and_reply_failed_are_not_origins(self):
        experiences = {
            "dialogue_traces": [{
                "turn_id": "t3", "at": at(),
                "phases": {"response": {"status": "generation_limit"}}}],
            "episodes": [{"kind": "assistant", "reply_failed": True,
                          "timestamp": at()}]}
        result = sa.scan([], experiences=experiences, moment=NOW)
        self.assertEqual(
            [c for c in result["candidates"]
             if c.get("failure_origin")], [])
        # Both still entered the pool (counted, not discarded).
        self.assertEqual(result["summary"]["experience_pool"]["total"], 2)

    def test_session_journal_retrieval_failure_is_search_origin(self):
        session = {"id": "s1", "seed": {"table": "x"}, "state": "paused",
                   "reason_calls": 1, "action_calls": 1,
                   "failed_intents": [],
                   "journal": [{"kind": "retrieval",
                                "status": "web_no_attribute_page",
                                "at": at()}]}
        result = sa.scan([session], moment=NOW)
        self.assertTrue(any(
            c.get("failure_origin") == "search_failure"
            for c in result["candidates"]))

    def test_presentation_round_robin_gives_each_origin_a_slot(self):
        rows = ([candidate(f"doc{i}", score=9.0 - i) for i in range(5)]
                + [candidate("practical", score=3.1,
                             origin="practical_miss"),
                   candidate("dialogue", score=3.1,
                              origin="dialogue_unanswered"),
                   candidate("search", score=3.1,
                             origin="search_failure")])
        shown = sa.learning_task_candidates(FakeStore(rows), limit=4)
        self.assertEqual(
            [c["candidate_id"] for c in shown],
            ["practical", "dialogue", "search", "doc0"])
        for shown_cand in shown[:3]:
            self.assertIn("failure_origin", shown_cand)
            self.assertEqual(
                shown_cand["prevention_reflection"]["field"],
                "prevention_action")
            self.assertIn("どの行為があれば",
                          shown_cand["prevention_reflection"]["prompt"])
            # No task content / conclusion is handed over.
            self.assertNotIn("criterion", shown_cand)
            self.assertNotIn("operation", shown_cand)
        self.assertNotIn("failure_origin", shown[3])

    def test_practical_miss_presentation_and_seed(self):
        cand = candidate("pm", score=3.1, origin="practical_miss")
        cand["cluster_key"] = "practical_miss:skill-1"
        cand["evidence"] = {"count": 1, "kind": "practical_miss",
                            "origin": "practical_miss",
                            "outcome": "missed_on_real_data",
                            "skill_id": "skill-1", "passed": 1,
                            "cases": 4, "score": 0.25}
        shown = sa.candidate_presentation(cand)
        self.assertEqual(shown["failure_origin"], "practical_miss")
        self.assertEqual(shown["evidence"]["passed"], 1)
        self.assertEqual(shown["evidence"]["cases"], 4)
        seed = sa.seed_for(cand)
        self.assertEqual(seed["failure_origin"], "practical_miss")
        self.assertEqual(
            sa.presentation(seed)["prevention_reflection"]["field"],
            "prevention_action")

    def test_guide_names_origins_and_field_stays_optional(self):
        self.assertIn("failure_origin", sa.LEARNING_CANDIDATE_GUIDE)
        self.assertIn("prevention_action", sa.LEARNING_CANDIDATE_GUIDE)
        self.assertIn("結論は与えられていない",
                      sa.LEARNING_CANDIDATE_GUIDE)
        self.assertIn("強制するものではない",
                      sa.LEARNING_CANDIDATE_GUIDE)

    def test_prevention_action_survives_draft(self):
        task, _filled = draft_learning_task(
            "", {"criterion": "資料間の矛盾の特定",
                 "prevention_action": "答える前に資料同士を照合する"})
        self.assertEqual(task["prevention_action"],
                         "答える前に資料同士を照合する")


def lane_row(rid, dataset, exploration=False, acceptance=None):
    row = {"id": rid, "state": "ready",
           "learning_preparation": {"dataset": dataset,
                                    "input_type": "docs",
                                    "output_type": "table"},
           "journal": [],
           "seed": {"table": "signal_candidate",
                    "track": "exploration"} if exploration
           else {"table": "research_followup"}}
    if acceptance:
        row["learning_task_acceptance"] = {"status": acceptance}
    return row


class ExplorationLaneTest(unittest.TestCase):
    def test_unknown_evaluability_is_exploration(self):
        self.assertTrue(lp.is_exploration_session(
            lane_row("a", "ds", exploration=True)))
        self.assertTrue(lp.is_exploration_session(lane_row(
            "b", "ds",
            acceptance="criterion_triple_outside_approved_references")))
        self.assertFalse(lp.is_exploration_session(lane_row(
            "c", "ds", acceptance="criterion_triple_authorized")))
        self.assertFalse(lp.is_exploration_session(
            lane_row("d", "ds")))

    def test_reserved_slot_kept_for_waiting_exploration(self):
        # Primary (ordinary) + one ordinary extra already running:
        # the last of 3 slots goes to exploration even though an
        # ordinary session is listed first.
        rows = [lane_row("ord", "ds_a"),
                lane_row("exp", "ds_b", exploration=True)]
        picked = lp.pick_lane_session(
            rows, {"primary", "extra"}, set(), limit=3,
            running_total=2, running_exploration=0)
        self.assertEqual(picked["id"], "exp")

    def test_no_exploration_waiting_ordinary_uses_all_lanes(self):
        rows = [lane_row("ord", "ds_a")]
        picked = lp.pick_lane_session(
            rows, {"primary", "extra"}, set(), limit=3,
            running_total=2, running_exploration=0)
        self.assertEqual(picked["id"], "ord")

    def test_exploration_capped_at_reserved_lane(self):
        rows = [lane_row("exp2", "ds_b", exploration=True),
                lane_row("ord", "ds_a")]
        picked = lp.pick_lane_session(
            rows, {"primary"}, set(), limit=3,
            running_total=2, running_exploration=1)
        self.assertEqual(picked["id"], "ord")

    def test_failure_shrink_still_caps_total(self):
        # limit=2 (failure guard): extra lane is the reserved one.
        rows = [lane_row("ord", "ds_a"),
                lane_row("exp", "ds_b", exploration=True)]
        picked = lp.pick_lane_session(
            rows, {"primary"}, set(), limit=2,
            running_total=1, running_exploration=0)
        self.assertEqual(picked["id"], "exp")
        self.assertEqual(lp.lane_limit(["format_failure"] * 10
                                       + ["interpretation"] * 10), 1)
        self.assertEqual(lp.MAX_LANES, 3)


class SupplyReasonTest(unittest.TestCase):
    def test_reason_returned_in_plain_language(self):
        text = supply_reason_text(
            "criterion_triple_outside_approved_references")
        self.assertIn("供給できない", text)
        self.assertIn("再提案", text)
        self.assertIn("評価基準が緩んだわけではない", text)

    def test_unknown_code_still_returns_reason(self):
        text = supply_reason_text("some_new_code")
        self.assertIn("some_new_code", text)
        self.assertIn("供給できない", text)


if __name__ == "__main__":
    unittest.main()
