"""Signal adapter: deterministic signals, firing quota, outcome rules.

Runnable under pytest (repository convention) and unittest.
PYTHONPATH must include work/EVA (repository layout).
"""
import unittest
from datetime import datetime, timedelta, timezone

try:
    from eva.cognition import signal_adapter as sa
except ImportError:  # draft tree without the full eva package
    import importlib.util
    from pathlib import Path
    _path = (Path(__file__).resolve().parent.parent
             / "work/EVA/eva/cognition/signal_adapter.py")
    _spec = importlib.util.spec_from_file_location("signal_adapter", _path)
    sa = importlib.util.module_from_spec(_spec)
    import sys
    sys.modules[_spec.name] = sa
    _spec.loader.exec_module(sa)

NOW = datetime(2026, 12, 23, tzinfo=timezone.utc)


def entry(kind, status=None, days_ago=1, action=None, **extra):
    return {"kind": kind, "status": status, "action": action,
            "at": (NOW - timedelta(days=days_ago)).isoformat(), **extra}


def session(sid, journal, seed_table="research_followup", **extra):
    return {"id": sid, "seed": {"table": seed_table, "record": sid,
                                "label": "x", "experience": "", "refs": [],
                                "depth": 0, "content": "c"},
            "journal": journal, "state": "paused",
            "reason_calls": 4, "action_calls": 3, "failed_intents": [],
            **extra}


def failure_sessions(n_sessions=4, per_session=2, resolved=False):
    out = []
    for i in range(n_sessions):
        journal = [entry("retrieval", "no_local_match", days_ago=1 + j,
                         action="recall") for j in range(per_session)]
        if resolved:
            journal.append(entry("skill_result", "adopted", days_ago=0))
        out.append(session(f"s{i}", journal))
    return out


class FailureMining(unittest.TestCase):
    def test_repeated_failure_cluster_fires(self):
        result = sa.scan(failure_sessions(), moment=NOW)
        failures = [c for c in result["candidates"]
                    if c["signal_type"] == "failure"]
        self.assertEqual(len(failures), 1)
        ev = failures[0]["evidence"]
        self.assertEqual(ev["count"], 8)
        self.assertEqual(ev["sessions"], 4)
        self.assertEqual(ev["unresolved_ratio"], 1.0)

    def test_below_min_count_does_not_fire(self):
        result = sa.scan(failure_sessions(n_sessions=2, per_session=2),
                         moment=NOW)
        self.assertEqual([c for c in result["candidates"]
                          if c["signal_type"] == "failure"], [])

    def test_single_session_repetition_does_not_fire(self):
        # Same session retrying is not cross-experience commonality.
        result = sa.scan(failure_sessions(n_sessions=1, per_session=9),
                         moment=NOW)
        self.assertEqual([c for c in result["candidates"]
                          if c["signal_type"] == "failure"], [])

    def test_infra_failures_are_never_mined(self):
        sessions = [session(f"s{i}", [
            entry("technical_failure", "generation_incomplete", days_ago=1),
            entry("technical_failure", "prompt_budget_exceeded", days_ago=1),
        ]) for i in range(6)]
        result = sa.scan(sessions, moment=NOW)
        self.assertEqual(result["candidates"], [])
        self.assertEqual(result["summary"]["infra_failures_in_window"], 12)

    def test_old_failures_outside_window_ignored(self):
        sessions = failure_sessions()
        for s in sessions:
            for e in s["journal"]:
                e["at"] = (NOW - timedelta(days=40)).isoformat()
        result = sa.scan(sessions, moment=NOW)
        self.assertEqual([c for c in result["candidates"]
                          if c["signal_type"] == "failure"], [])

    def test_free_text_never_enters_candidate(self):
        sessions = failure_sessions()
        for s in sessions:
            s["journal"][0]["quote"] = "秘密の原文テキスト"
            s["journal"][0]["question"] = "私的な疑問"
        result = sa.scan(sessions, moment=NOW)
        blob = str(result["candidates"])
        self.assertNotIn("秘密の原文テキスト", blob)
        self.assertNotIn("私的な疑問", blob)


class CostlySuccess(unittest.TestCase):
    def test_costly_resolved_sessions_fire(self):
        sessions = []
        for i in range(3):
            sessions.append(session(
                f"s{i}",
                [entry("retrieval", "no_local_match", action="recall"),
                 entry("skill_result", "adopted", days_ago=0)],
                reason_calls=7, action_calls=5))
        result = sa.scan(sessions, moment=NOW)
        costly = [c for c in result["candidates"]
                  if c["signal_type"] == "costly_success"]
        self.assertEqual(len(costly), 1)
        self.assertEqual(costly[0]["evidence"]["mean_cost_calls"], 12.0)


def skill(ast, input_type="nums", output_type="num", dependencies=()):
    return {"executable_representation": {"input_type": input_type,
                                          "output_type": output_type,
                                          "ast": ast},
            "input_type": input_type, "output_type": output_type,
            "dependencies": list(dependencies)}


def node(op, kind, *args):
    return {"op": op, "type": kind, "args": list(args)}


class Compression(unittest.TestCase):
    def test_repeated_subtree_across_skills_fires(self):
        shared = node("div", "num",
                      node("sum", "num", node("input", "nums")),
                      node("list_len", "num",
                           node("reverse", "nums", node("input", "nums"))))
        # list_len expects texts in the real DSL; shape only here.
        skills = {
            "a": skill(node("abs", "num", shared)),
            "b": skill(node("sqrt", "num", shared)),
            "c": skill(node("clip01", "num", shared)),
        }
        result = sa.scan([], skills, moment=NOW)
        comp = [c for c in result["candidates"]
                if c["signal_type"] == "compression"]
        self.assertTrue(comp)
        self.assertGreaterEqual(comp[0]["evidence"]["saving_nodes"], 8)
        self.assertEqual(comp[0]["evidence"]["occurrences"], 3)

    def test_no_skills_no_compression(self):
        self.assertEqual(sa.compression_candidates({}, sa.Config()), [])


class LearningProgress(unittest.TestCase):
    def _family_sessions(self, recent_ok, recent_fail, prior_ok, prior_fail):
        journal = []
        journal += [entry("skill_result", "adopted", days_ago=2,
                          action="learn")] * recent_ok
        journal += [entry("method_failure", "x", days_ago=2,
                          action="learn")] * recent_fail
        journal += [entry("skill_result", "adopted", days_ago=20,
                          action="learn")] * prior_ok
        journal += [entry("method_failure", "x", days_ago=20,
                          action="learn")] * prior_fail
        return [session("s0", journal)]

    def test_rising_middle_band_fires(self):
        sessions = self._family_sessions(5, 5, 2, 8)  # 20% -> 50%
        result = sa.scan(sessions, moment=NOW)
        progress = [c for c in result["candidates"]
                    if c["signal_type"] == "learning_progress"]
        self.assertEqual(len(progress), 1)
        self.assertAlmostEqual(progress[0]["evidence"]["delta"], 0.3)

    def test_mastered_family_does_not_fire(self):
        sessions = self._family_sessions(10, 0, 5, 5)  # 50% -> 100%
        result = sa.scan(sessions, moment=NOW)
        self.assertEqual([c for c in result["candidates"]
                          if c["signal_type"] == "learning_progress"], [])

    def test_too_few_attempts_does_not_fire(self):
        sessions = self._family_sessions(2, 1, 0, 3)
        result = sa.scan(sessions, moment=NOW)
        self.assertEqual([c for c in result["candidates"]
                          if c["signal_type"] == "learning_progress"], [])


class CuriosityChannel(unittest.TestCase):
    def test_stale_uncertain_interest_fires(self):
        interests = {"i1": {"uncertainty": 0.9, "strength": 0.8,
                            "last_activity": (NOW - timedelta(days=30)
                                              ).isoformat(),
                            "recent_information_gain": None}}
        result = sa.scan([], interests=interests, moment=NOW)
        curiosity = [c for c in result["candidates"]
                     if c["signal_type"] == "curiosity"]
        self.assertEqual(len(curiosity), 1)

    def test_unmeasured_interest_does_not_fire(self):
        # interest_record normalises unmeasured fractions to None; the
        # adapter must not invent a value for them.
        interests = {"i1": {"uncertainty": None, "strength": None,
                            "last_activity": None}}
        result = sa.scan([], interests=interests, moment=NOW)
        self.assertEqual(result["candidates"], [])

    def test_contradiction_fires(self):
        claims = {"c1": {"contradictions": ["c2"]}}
        result = sa.scan([], claims=claims, moment=NOW)
        self.assertEqual(len(result["candidates"]), 1)
        self.assertTrue(result["candidates"][0]["diversity"]["contradiction"])

    def test_untried_combination_fires_once(self):
        skills = {"a": skill(node("input", "nums"), "nums", "num"),
                  "b": skill(node("input", "num"), "num", "bool")}
        result = sa.scan([], skills, moment=NOW)
        combos = [c for c in result["candidates"]
                  if "combination" in c["cluster_key"]]
        self.assertEqual(len(combos), 1)


class Admission(unittest.TestCase):
    def _candidate(self, signal_type, key, score=3.0, days_old=0):
        return {"id": "signal-candidate:" + key, "kind": "signal_candidate",
                "signal_type": signal_type, "cluster_key": key,
                "score": score, "threshold": 1.0, "evidence": {},
                "label": key, "experience": "", "state": "pending",
                "created_at": (NOW - timedelta(days=days_old)).isoformat()}

    def test_cooldown_blocks_admission(self):
        state = {"admissions_total": 1,
                 "last_admission_at": (NOW - timedelta(hours=1)).isoformat()}
        chosen, _ = sa.choose_next(
            [self._candidate("failure", "f1")], state, NOW)
        self.assertIsNone(chosen)

    def test_curiosity_quota_reserved(self):
        pending = [self._candidate("failure", "f1", score=6.0),
                   self._candidate("curiosity", "c1", score=1.0)]
        state = {"admissions_total": 3, "last_admission_at": None}
        chosen, new_state = sa.choose_next(pending, state, NOW)
        self.assertEqual(chosen["signal_type"], "curiosity")
        self.assertEqual(new_state["admissions_total"], 4)

    def test_aging_prevents_starvation(self):
        pending = [self._candidate("failure", "new", score=3.5, days_old=0),
                   self._candidate("failure", "old", score=3.0, days_old=20)]
        chosen, _ = sa.choose_next(pending, {}, NOW)
        self.assertEqual(chosen["cluster_key"], "old")

    def test_seed_has_no_fabricated_provenance(self):
        result = sa.scan(failure_sessions(), moment=NOW)
        seed = sa.seed_for(result["candidates"][0])
        self.assertEqual(seed["table"], "signal_candidate")
        self.assertNotIn("origin_source_ids", seed)
        self.assertEqual(seed["refs"], [])
        for key in ("record", "content", "label", "experience", "depth"):
            self.assertIn(key, seed)

    def test_refire_requires_new_evidence_bucket(self):
        first = sa.scan(failure_sessions(), moment=NOW)["candidates"]
        known = {c["id"] for c in first}
        again = sa.scan(failure_sessions(), moment=NOW,
                        known_candidate_ids=known)
        self.assertEqual([c for c in again["candidates"]
                          if c["signal_type"] == "failure"], [])
        grown = sa.scan(failure_sessions(n_sessions=6, per_session=3),
                        moment=NOW, known_candidate_ids=known)
        self.assertTrue([c for c in grown["candidates"]
                         if c["signal_type"] == "failure"])


class OutcomesAndAdaptation(unittest.TestCase):
    def test_no_candidate_is_not_false_positive(self):
        row = session("s0", [entry("retrieval", "records_retrieved")])
        self.assertEqual(sa.classify_outcome(row), "no_candidate")

    def test_false_positive_requires_declaration(self):
        row = session("s0", [entry("signal_review", "false_positive")])
        self.assertEqual(sa.classify_outcome(row), "false_positive")

    def test_candidate_produced_from_learning_preparation(self):
        row = session("s0", [entry("learning_preparation",
                                   "proposed_not_evaluated")])
        self.assertEqual(sa.classify_outcome(row), "candidate_produced")

    def test_threshold_rises_on_false_positives_only(self):
        config = sa.Config()
        outcomes = [{"signal_type": "failure",
                     "outcome": "false_positive"}] * 6 + \
                   [{"signal_type": "failure",
                     "outcome": "no_candidate"}] * 4
        new_config, changes = sa.adapt_thresholds(config, outcomes)
        self.assertEqual(len(changes), 1)
        self.assertGreater(new_config.multipliers["failure"], 1.0)

    def test_no_candidate_never_raises_threshold(self):
        config = sa.Config()
        outcomes = [{"signal_type": "failure",
                     "outcome": "no_candidate"}] * 12
        new_config, changes = sa.adapt_thresholds(config, outcomes)
        # Low FP rate may lower the threshold; it must never raise it.
        self.assertLessEqual(new_config.multipliers.get("failure", 1.0), 1.0)

    def test_curiosity_exempt_from_adaptation(self):
        config = sa.Config()
        outcomes = [{"signal_type": "curiosity",
                     "outcome": "false_positive"}] * 12
        _, changes = sa.adapt_thresholds(config, outcomes)
        self.assertEqual(changes, [])

    def test_multiplier_bounded(self):
        config = sa.Config(multipliers={"failure": 3.9})
        outcomes = [{"signal_type": "failure",
                     "outcome": "false_positive"}] * 12
        new_config, _ = sa.adapt_thresholds(config, outcomes)
        self.assertLessEqual(new_config.multipliers["failure"], 4.0)


class ScanGating(unittest.TestCase):
    def test_first_scan_always_runs(self):
        self.assertTrue(sa.should_scan({}, 0, NOW))

    def test_interval_and_watermark(self):
        state = {"last_scan_at": (NOW - timedelta(minutes=5)).isoformat(),
                 "journal_entries_seen": 100}
        self.assertFalse(sa.should_scan(state, 500, NOW))
        state["last_scan_at"] = (NOW - timedelta(hours=2)).isoformat()
        self.assertFalse(sa.should_scan(state, 110, NOW))
        self.assertTrue(sa.should_scan(state, 200, NOW))

    def test_scan_is_deterministic(self):
        sessions = failure_sessions()
        first = sa.scan(sessions, moment=NOW)
        second = sa.scan(sessions, moment=NOW)
        strip = lambda r: [{k: v for k, v in c.items()
                            if k != "created_at"} for c in r["candidates"]]
        self.assertEqual(strip(first), strip(second))


if __name__ == "__main__":
    unittest.main()


class OutcomeClassificationTest(unittest.TestCase):
    """Only outcomes that actually happened count as success."""

    def test_pc_presented_and_unknown_are_not_success(self):
        self.assertEqual(sa.classify_entry(
            {"kind": "pc_operation", "status": "done"}), "success")
        for status in ("presented", "something_new", None):
            self.assertEqual(sa.classify_entry(
                {"kind": "pc_operation", "status": status}), "neutral",
                status)
        for status in ("refused", "launch_failed",
                       "pc_operation_not_offered"):
            self.assertEqual(sa.classify_entry(
                {"kind": "pc_operation", "status": status}), "failure",
                status)

    def test_self_rewrite_proposed_pending_are_not_success(self):
        self.assertEqual(sa.classify_entry(
            {"kind": "self_rewrite_proposal", "status": "adopted"}),
            "success")
        for status in ("proposed", "pending_external_review",
                       "ready_to_adopt", "unknown_status"):
            self.assertEqual(sa.classify_entry(
                {"kind": "self_rewrite_proposal", "status": status}),
                "neutral", status)
        self.assertEqual(sa.classify_entry(
            {"kind": "self_rewrite_proposal", "status": "rejected"}),
            "failure")

    def test_proposed_not_evaluated_is_not_success(self):
        self.assertEqual(sa.classify_entry(
            {"kind": "learning_preparation",
             "status": "proposed_not_evaluated"}), "neutral")

    def test_superseded_pending_keeps_only_newest_bucket(self):
        def cand(ident, bucket, state="pending", cluster="c1"):
            return {"id": ident, "cluster_key": cluster, "state": state,
                    "evidence": {"evidence_bucket": bucket},
                    "created_at": NOW.isoformat()}
        stale = sa.superseded_pending(
            [cand("old", 1), cand("new", 2), cand("other", 1, cluster="c2")])
        self.assertEqual([c["id"] for c in stale], ["old"])
        # A pending bucket older than an already-finished newer
        # bucket is stale; a newer pending bucket may still refire.
        stale = sa.superseded_pending(
            [cand("old", 1), cand("done", 2, state="finished")])
        self.assertEqual([c["id"] for c in stale], ["old"])
        self.assertEqual(sa.superseded_pending(
            [cand("done", 1, state="finished"), cand("new", 2)]), [])
