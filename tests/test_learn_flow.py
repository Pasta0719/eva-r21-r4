"""Learning flow: duplicates bundled, covered returned early, learn default."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "work", "EVA"))
from eva.cognition import learning_flow as lf

TASK = {"dataset": "retrieval_assessment_docs", "input_type": "texts",
        "output_type": "text", "operation": "assess", "criterion": "match"}


class FakeStore:
    def __init__(self, sessions=(), skills=None):
        self._sessions = list(sessions)
        self._skills = skills or {}

    def rows(self, table, limit, kind=None, **filters):
        out = []
        for r in self._sessions:
            if kind is not None and r.get("kind") != kind:
                continue
            if any(r.get(k) != v for k, v in filters.items()):
                continue
            out.append((r["id"], r))
        return out[:limit]

    def get(self, table, key, default=None):
        return self._skills.get(key, default)

    def genome(self):
        return {"inherited_skill_ids": list(self._skills)}


def session(sid, state="waiting", prep=None, journal=()):
    return {"id": sid, "kind": "cognition_session", "state": state,
            "learning_preparation": prep, "journal": list(journal)}


def test_duplicate_proposals_bundled():
    store = FakeStore([session("a", prep=dict(TASK)),
                       session("b", state="ready", prep=dict(TASK)),
                       session("c", prep={**TASK, "dataset": "other_docs"})])
    dup = lf.duplicate_proposal(store, {"id": "me"}, TASK, "cognition_session")
    assert dup == {"session": "a", "count": 2}


def test_duplicate_ignores_self_finished_and_learned():
    store = FakeStore([
        session("me", prep=dict(TASK)),
        session("done", state="finished", prep=dict(TASK)),
        session("learned", prep=dict(TASK),
                journal=[{"kind": "skill_result"}]),
    ])
    assert lf.duplicate_proposal(
        store, {"id": "me"}, TASK, "cognition_session") is None


def test_already_covered_same_shape_only():
    store = FakeStore(skills={"s1": {"task": "retrieval_assessment_docs",
                                     "input_type": "texts",
                                     "output_type": "text",
                                     "description": "手順の点検"}})
    covered = lf.already_covered(store, TASK)
    assert covered["skill_id"] == "s1"
    # Different shape on the same dataset may be cumulative growth.
    assert lf.already_covered(store, {**TASK, "output_type": "bool"}) is None
    assert lf.already_covered(store, {**TASK, "dataset": "new_docs"}) is None


def test_learn_ready_default_and_guide():
    packet = lf.learn_ready_packet({"retrieval_assessment_docs"})
    assert packet["default_next_action"] == "learn"
    guide = lf.learn_ready_guide(packet)
    assert "既定の次行動はlearn" in guide
    assert "なぜ今学ぶよりそれが先か" in guide
    assert "命令ではなく" in guide
    assert lf.learn_ready_packet(set()) is None
    assert lf.learn_ready_guide(None) == ""


def test_resume_cap_is_bounded_and_above_one():
    assert 1 < lf.MAX_RESUMES_PER_SCAN <= 40
