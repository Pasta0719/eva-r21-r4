"""Signal adapter live admission: firing circuit, flow control, outcome
recording, threshold calibration, and presentation to EVA.

The store double mirrors the Store protocol used by
signal_adapter.admit_next/record_outcome (get/put/rows/transaction/
local_experience) and create_session mirrors session.new() deduplication
(same table/record/content returns the existing row). Wiring into
session.py/app.py is asserted from source so this file also runs in an
environment without the full eva dependency set.
"""
import copy
import unittest
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

try:
    from eva.cognition import signal_adapter as sa
except ImportError:
    import importlib.util
    import sys
    _path = (Path(__file__).resolve().parent.parent
             / "work/EVA/eva/cognition/signal_adapter.py")
    _spec = importlib.util.spec_from_file_location("signal_adapter", _path)
    sa = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = sa
    _spec.loader.exec_module(sa)

NOW = datetime(2026, 12, 23, tzinfo=timezone.utc)
ROOT = Path(__file__).resolve().parent.parent


class FakeStore:
    def __init__(self):
        self.tables = {"operational": {}}

    def get(self, table, key, default=None):
        row = self.tables[table].get(key)
        return copy.deepcopy(row) if row is not None else default

    def put(self, table, key, item):
        self.tables[table][key] = copy.deepcopy(item)

    def rows(self, table, limit=100, **filters):
        out = []
        for key, row in self.tables[table].items():
            if all(row.get(name) == value for name, value in filters.items()):
                out.append((key, copy.deepcopy(row)))
        return out[:limit]

    @contextmanager
    def transaction(self):
        yield

    @contextmanager
    def local_experience(self, private=True):
        yield


def candidate(key="f1", signal_type="failure", score=4.0, days_old=0):
    return {"id": "signal-candidate:" + key, "kind": "signal_candidate",
            "mode": sa.MODE, "signal_type": signal_type,
            "cluster_key": key, "score": score, "threshold": 3.0,
            "evidence": {"count": 8, "evidence_bucket": 1},
            "label": "繰り返す失敗の型 " + key,
            "experience": "信号アダプタの集計。未判定。",
            "state": "pending",
            "created_at": (NOW - timedelta(days=days_old)).isoformat()}


def make_create_session(store):
    """Mirror session.new(): deterministic id, existing row returned."""
    created = []

    def create_session(seed):
        ident = "cognition-session:" + sa.digest(
            [seed["table"], seed["record"], seed["content"]])
        existing = store.get("operational", ident)
        if existing:
            return existing
        row = {"id": ident, "kind": "cognition_session", "state": "ready",
               "seed": {k: v for k, v in seed.items() if k != "refs"},
               "refs": seed["refs"], "journal": [],
               "reason_calls": 0, "action_calls": 0, "stage": "reason",
               "failures": 0, "failed_intents": [], "completed_intents": []}
        store.put("operational", ident, row)
        created.append(seed)
        return row

    return create_session, created


class FiringCircuit(unittest.TestCase):
    def setUp(self):
        self.store = FakeStore()
        self.create, self.created = make_create_session(self.store)

    def test_mode_is_live(self):
        self.assertEqual(sa.MODE, "live")

    def test_candidate_fires_into_ready_session_seed(self):
        self.store.put("operational", "signal-candidate:f1", candidate())
        row = sa.admit_next(self.store, self.create, moment=NOW)
        self.assertIsNotNone(row)
        self.assertEqual(row["state"], "ready")
        seed = row["seed"]
        self.assertEqual(seed["table"], "signal_candidate")
        self.assertEqual(seed["record"], "signal-candidate:f1")
        self.assertEqual(seed["track"], "exploration")
        # Provenance is never fabricated: no independent-material route.
        self.assertNotIn("origin_source_ids", seed)
        self.assertEqual(row["refs"], [])
        stored = self.store.get("operational", "signal-candidate:f1")
        self.assertEqual(stored["state"], "admitted")
        self.assertEqual(stored["admitted_session_id"], row["id"])
        state = self.store.get("operational", "signal-adapter-state")
        self.assertEqual(state["admissions_total"], 1)
        self.assertEqual(state["last_admission_at"], NOW.isoformat())
        self.assertEqual(state["mode"], "live")

    def test_no_pending_candidate_falls_through(self):
        self.assertIsNone(sa.admit_next(self.store, self.create, moment=NOW))
        self.assertEqual(self.created, [])

    def test_cooldown_blocks_second_admission(self):
        self.store.put("operational", "signal-candidate:f1", candidate("f1"))
        self.store.put("operational", "signal-candidate:f2", candidate("f2"))
        first = sa.admit_next(self.store, self.create, moment=NOW)
        self.assertIsNotNone(first)
        # Session finished an hour later; cooldown (6h) still blocks.
        done = {**first, "state": "finished"}
        self.store.put("operational", first["id"], done)
        self.assertIsNone(sa.admit_next(
            self.store, self.create, moment=NOW + timedelta(hours=1)))
        # After the cooldown the next candidate may fire.
        second = sa.admit_next(
            self.store, self.create, moment=NOW + timedelta(hours=7))
        self.assertIsNotNone(second)
        self.assertEqual(second["seed"]["record"], "signal-candidate:f2")

    def test_ready_signal_session_blocks_admission(self):
        self.store.put("operational", "signal-candidate:f1", candidate("f1"))
        self.store.put("operational", "signal-candidate:f2", candidate("f2"))
        first = sa.admit_next(self.store, self.create, moment=NOW)
        self.assertEqual(first["state"], "ready")
        # Even past the cooldown, one ready signal session is the limit.
        self.assertIsNone(sa.admit_next(
            self.store, self.create, moment=NOW + timedelta(hours=7)))

    def test_curiosity_quota_and_aging_through_admission(self):
        self.store.put("operational", "signal-adapter-state",
                       {"kind": "signal_adapter_state",
                        "admissions_total": 3, "last_admission_at": None})
        self.store.put("operational", "signal-candidate:f1",
                       candidate("f1", score=6.0))
        self.store.put("operational", "signal-candidate:c1",
                       candidate("c1", signal_type="curiosity", score=1.0))
        row = sa.admit_next(self.store, self.create, moment=NOW)
        self.assertEqual(row["seed"]["signal_type"], "curiosity")

    def test_already_stopped_seed_closes_candidate_without_cooldown(self):
        # Same seed already ran (e.g. admitted before a crash): the
        # candidate is closed with its outcome and the next candidate
        # fires in the same call, cooldown not consumed by the duplicate.
        stale = candidate("f1", score=6.0)
        self.store.put("operational", stale["id"], stale)
        seed = sa.seed_for(stale)
        ident = "cognition-session:" + sa.digest(
            [seed["table"], seed["record"], seed["content"]])
        self.store.put("operational", ident, {
            "id": ident, "kind": "cognition_session", "state": "finished",
            "reason": "session_budget_used",
            "seed": {k: v for k, v in seed.items() if k != "refs"},
            "refs": [], "journal": [], "reason_calls": 8,
            "action_calls": 5})
        self.store.put("operational", "signal-candidate:f2",
                       candidate("f2", score=3.0))
        row = sa.admit_next(self.store, self.create, moment=NOW)
        self.assertIsNotNone(row)
        self.assertEqual(row["seed"]["record"], "signal-candidate:f2")
        closed = self.store.get("operational", "signal-candidate:f1")
        self.assertEqual(closed["state"], "finished")
        self.assertEqual(closed["last_outcome"], "no_candidate")
        state = self.store.get("operational", "signal-adapter-state")
        self.assertEqual(state["admissions_total"], 1)


class OutcomeRecording(unittest.TestCase):
    def setUp(self):
        self.store = FakeStore()
        self.create, _ = make_create_session(self.store)
        self.store.put("operational", "signal-candidate:f1", candidate())
        self.row = sa.admit_next(self.store, self.create, moment=NOW)

    def _stop(self, journal=(), reason="finished_by_model", **extra):
        row = {**self.row, "state": "finished", "journal": list(journal),
               "reason_calls": 3, "action_calls": 2, **extra}
        return sa.record_outcome(self.store, row, reason)

    def test_no_candidate_recorded_not_false_positive(self):
        outcome = self._stop()
        self.assertEqual(outcome["outcome"], "no_candidate")
        stored = self.store.get("operational", "signal-candidate:f1")
        self.assertEqual(stored["state"], "finished")
        self.assertEqual(len(stored["outcomes"]), 1)

    def test_candidate_produced_recorded(self):
        outcome = self._stop(journal=[
            {"kind": "learning_preparation",
             "status": "proposed_not_evaluated", "at": NOW.isoformat()}])
        self.assertEqual(outcome["outcome"], "candidate_produced")

    def test_false_positive_only_by_declaration(self):
        outcome = self._stop(journal=[
            {"kind": "signal_review", "status": "false_positive",
             "at": NOW.isoformat()}])
        self.assertEqual(outcome["outcome"], "false_positive")

    def test_duplicate_stop_not_double_recorded_but_resume_appends(self):
        self._stop()
        self._stop()  # identical stop again
        stored = self.store.get("operational", "signal-candidate:f1")
        self.assertEqual(len(stored["outcomes"]), 1)
        # Resumed and later produced a candidate: appended, latest wins.
        self._stop(journal=[{"kind": "skill_result", "status": "adopted",
                             "at": NOW.isoformat()}],
                   reason="session_budget_used")
        stored = self.store.get("operational", "signal-candidate:f1")
        self.assertEqual(len(stored["outcomes"]), 2)
        latest = sa.latest_outcomes([stored])
        self.assertEqual(latest[-1]["outcome"], "candidate_produced")

    def test_non_signal_session_ignored(self):
        row = {"id": "x", "seed": {"table": "research_followup",
                                   "record": "r"}, "journal": []}
        self.assertIsNone(sa.record_outcome(self.store, row, "done"))

    def test_threshold_calibration_connected_and_not_ratcheting(self):
        # Eight finished failure candidates, mostly false positives:
        # recording the eighth outcome raises the failure multiplier
        # once, with history; re-recording the same set does not.
        store = FakeStore()
        for i in range(8):
            cand = candidate(f"f{i}")
            store.put("operational", cand["id"], cand)
            seed = sa.seed_for(cand)
            row = {"id": f"s{i}", "kind": "cognition_session",
                   "state": "finished",
                   "seed": {k: v for k, v in seed.items() if k != "refs"},
                   "journal": [{"kind": "signal_review",
                                "status": "false_positive",
                                "at": NOW.isoformat()}]
                   if i < 6 else [],
                   "reason_calls": 1, "action_calls": 1}
            sa.record_outcome(store, row, "finished_by_model")
            if i == 7:
                last_row = row
        state = store.get("operational", "signal-adapter-state")
        self.assertGreater(state["multipliers"]["failure"], 1.0)
        self.assertEqual(len(state["threshold_history"]), 1)
        self.assertEqual(state["threshold_history"][0]["signal_type"],
                         "failure")
        multiplier = state["multipliers"]["failure"]
        sa.record_outcome(store, last_row, "finished_by_model")
        state = store.get("operational", "signal-adapter-state")
        self.assertEqual(state["multipliers"]["failure"], multiplier)
        self.assertEqual(len(state["threshold_history"]), 1)


class Presentation(unittest.TestCase):
    def test_presentation_states_choice_and_exploration_track(self):
        seed = sa.seed_for(candidate())
        view = sa.presentation(seed)
        self.assertEqual(view["track"], "exploration")
        self.assertEqual(view["provenance"],
                         "own_structured_logs_not_a_public_source")
        self.assertEqual(view["independent_material_request"],
                         "available_via_prepare_learning")
        guide = view["choice"]
        for phrase in ("命令ではない", "人を助け、ともに歩む", "断る",
                       "必須ではなく", "false_positive", "探索トラック",
                       "独立資料要求"):
            self.assertIn(phrase, guide)

    def test_wiring_in_session_and_app(self):
        session_src = (ROOT / "work/EVA/eva/cognition/session.py"
                       ).read_text(encoding="utf-8")
        app_src = (ROOT / "work/EVA/eva/app.py").read_text(encoding="utf-8")
        prompt_src = (ROOT / "work/EVA/eva/cognition/session_prompt.py"
                      ).read_text(encoding="utf-8")
        # Admission position: after local public evidence, before center.
        admit = session_src[session_src.index("def _admit(app):"):]
        self.assertLess(admit.index("local_public_evidence.pending"),
                        admit.index("_admit_signal(app)"))
        self.assertLess(admit.index("_admit_signal(app)"),
                        admit.index("center._seed(app)"))
        # Seed enters through the ordinary new() path.
        self.assertIn("signal_adapter.admit_next(\n            app.store, lambda seed: new(app, seed))",
                      session_src)
        # Outcome recording on stop, presentation in packet + guides,
        # explicit false-positive declaration field.
        self.assertIn("signal_adapter.record_outcome(store,row,reason)",
                      session_src)
        self.assertIn('"signal_context":signal_adapter.presentation(seed)',
                      session_src)
        self.assertIn('schema["properties"]["signal_review"]', session_src)
        self.assertIn('record(store,row,"signal_review",status="false_positive"',
                      session_src)
        self.assertGreaterEqual(session_src.count("SIGNAL_GUIDE"), 2)
        self.assertIn("SIGNAL_GUIDE", prompt_src)
        # Live scan in the ordinary tick; no shadow gate remains.
        self.assertIn("self._signal_scan()", app_src)
        self.assertNotIn('_signal_scan_shadow', app_src)
        self.assertNotIn('MODE != "shadow"', app_src)


if __name__ == "__main__":
    unittest.main()


class StaleBucketSupersedeTest(unittest.TestCase):
    """Old + new bucket of one cluster must not both fire."""

    def setUp(self):
        self.store = FakeStore()
        self.create, self.created = make_create_session(self.store)

    def _put(self, key, cluster, bucket, state="pending", score=4.0):
        row = candidate(key, score=score)
        row["cluster_key"] = cluster
        row["evidence"] = {"evidence_bucket": bucket}
        row["state"] = state
        self.store.put("operational", row["id"], row)
        return row

    def test_admit_closes_old_bucket_and_fires_newest_once(self):
        self._put("old", "curiosity:interest:i1", 100, score=9.0)
        self._put("new", "curiosity:interest:i1", 101, score=1.0)
        row = sa.admit_next(self.store, self.create, moment=NOW)
        self.assertIsNotNone(row)
        self.assertEqual(row["seed"]["record"], "signal-candidate:new")
        old = self.store.get("operational", "signal-candidate:old")
        self.assertEqual(old["state"], "superseded")
        self.assertEqual(old["superseded_by"], "signal-candidate:new")
        # After the new bucket finishes and cooldown passes, the old
        # bucket does not fire back-to-back.
        self.store.put("operational", row["id"],
                       {**row, "state": "finished"})
        self.assertIsNone(sa.admit_next(
            self.store, self.create, moment=NOW + timedelta(hours=7)))
        self.assertEqual(len(self.created), 1)

    def test_stale_closed_even_during_cooldown(self):
        self.store.put("operational", "signal-adapter-state",
                       {"kind": "signal_adapter_state",
                        "admissions_total": 1,
                        "last_admission_at": NOW.isoformat()})
        self._put("old", "failure:x", 1)
        self._put("new", "failure:x", 2)
        self.assertIsNone(sa.admit_next(
            self.store, self.create,
            moment=NOW + timedelta(minutes=30)))
        self.assertEqual(
            self.store.get("operational",
                           "signal-candidate:old")["state"],
            "superseded")
        self.assertEqual(
            self.store.get("operational",
                           "signal-candidate:new")["state"],
            "pending")

    def test_newer_bucket_after_finished_still_refires(self):
        self._put("done", "curiosity:interest:i1", 100, state="finished")
        self._put("new", "curiosity:interest:i1", 101)
        row = sa.admit_next(self.store, self.create, moment=NOW)
        self.assertIsNotNone(row)
        self.assertEqual(row["seed"]["record"], "signal-candidate:new")
