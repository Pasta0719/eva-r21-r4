"""Wiring: selfcheck scenes seal into the human-learning ledger,
and daily status exposes ledger counts without breaking on error."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "work" / "EVA"))

from eva import human_learning  # noqa: E402
from eva.daily import _human_learning_counts  # noqa: E402


class FakeStore:
    def __init__(self):
        self.data = {}

    def put(self, table, row_id, body):
        self.data[(table, row_id)] = body

    def get(self, table, row_id, default=None):
        return self.data.get((table, row_id), default)

    def rows(self, table, limit=None):
        rows = [(rid, body) for (t, rid), body in self.data.items()
                if t == table]
        return rows[:limit] if limit else rows


def test_status_counts_empty_store():
    counts = _human_learning_counts(FakeStore())
    assert counts["scenes"] == 0
    assert counts["chain_ok"] is True


def test_status_counts_broken_store_is_exception_safe():
    class Broken:
        def rows(self, table, limit=None):
            raise RuntimeError("boom")
    counts = _human_learning_counts(Broken())
    assert "error" in counts


def test_selfcheck_style_scene_is_exposed_learning_material():
    store = FakeStore()
    scene_id = human_learning.record_scene(
        store, "selfcheck:weather", {"question": "天気は？"},
        "晴れです", bundle_id="selfcheck:test",
        exposed_at="2026-12-28T21:00:00+09:00")
    assert scene_id is not None
    human_learning.record_outcome(
        store, scene_id, {"ok": True, "reason": "一致"}, 1,
        "2026-12-28T21:00:01+09:00", "selfcheck:direct")
    counts = human_learning.status_counts(store)
    assert counts["scenes"] == 1
    assert counts["exposed"] == 1
    # Exposed scenes never enter a certification batch.
    human_learning.fix_claim(
        store, "c1", "天気に答える", "一致", "不一致",
        ["selfcheck:weather"], at="2026-12-28T20:00:00+09:00")
    assert human_learning.select_batch(store, "c1") == []
