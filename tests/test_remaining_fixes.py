"""Remaining fixes: calibration persistence, signal anchor, 57 kinds."""
from types import SimpleNamespace

from eva.cognition import independent_material, signal_adapter
from eva.intelligence.backends import InferenceBackend
from eva.intelligence.prompt_budget import LocalUsage
from daily_evaluation_supply import matching_reference
from daily_material_author import REFERENCES, reference


class FakeStore:
    def __init__(self):
        self.rows = {}
    def get(self, table, key, default=None):
        return self.rows.get((table, key), default)
    def put(self, table, key, item):
        self.rows[(table, key)] = item
    def identity(self):
        return {"id": "identity-1"}


def _req():
    return SimpleNamespace(adaptive_budget=True, context_length=8192,
                           modality="text", response_schema=None, packet=None)


def test_calibration_samples_survive_backend_recreation():
    store = FakeStore()
    backend = InferenceBackend("compatible", "http://127.0.0.1:8000")
    backend.attach_calibration(store, "local", ["compatible",
                                                "http://127.0.0.1:8000",
                                                "json_schema"])
    req = _req()
    backend._observe_usage("qwen", req, {"structured": True},
                           {"input_wire_utf8": 9000, "prompt_tokens": 3300,
                            "input_estimate_cold": 6000})
    backend._observe_usage("qwen", req, {"structured": True},
                           {"input_wire_utf8": 9750, "prompt_tokens": 3575,
                            "input_estimate_cold": 6500})
    # A fresh backend (restart / rotated token) restores the samples.
    fresh = InferenceBackend("compatible", "http://127.0.0.1:8000")
    fresh.attach_calibration(store, "local", ["compatible",
                                              "http://127.0.0.1:8000",
                                              "json_schema"])
    profile = fresh._profile("qwen", req, True)
    assert profile.multiplier(6200, 9300) is not None
    # A different model does not inherit them.
    other = fresh._profile("other-model", req, True)
    assert other.multiplier(6200, 9300) is None


def test_calibration_restore_revalidates_and_keeps_disabled():
    usage = LocalUsage().restore([[6000, 3300], ["bad", 1], [6500, 99999]],
                                 True, 8192)
    # Pre-multiplier samples carry no cold estimate and cannot
    # engage calibration; the disabled flag survives regardless.
    assert usage.samples == [(6000, 3300, None)]
    assert usage.disabled and usage.multiplier(6200, 6200) is None


def test_signal_presentation_offers_prepare_learning():
    seed = signal_adapter.seed_for({
        "id": "cand-1", "cluster_key": "failure:x", "label": "l",
        "experience": {}, "signal_type": "failure",
        "evidence": {"evidence_bucket": 2}})
    shown = signal_adapter.presentation(seed)
    assert shown["independent_material_request"] == \
        "available_via_prepare_learning"
    assert "prepare_learning" in signal_adapter.SIGNAL_GUIDE


def test_signal_anchor_request_requires_real_candidate():
    store = FakeStore()
    store.put("operational", "cand-1",
              {"kind": "signal_candidate", "id": "cand-1",
               "cluster_key": "failure:x",
               "evidence": {"evidence_bucket": 2}})
    row = {"id": "session-1",
           "seed": {"signal_candidate_id": "cand-1",
                    "cluster_key": "failure:x", "label": "l"},
           "reasoning": {"question": "q"}}
    task = {"dataset": "d", "criterion": "二倍", "operation": "二倍",
            "collection": "c", "input_type": "num", "output_type": "num"}
    anchor = {"candidate_id": "cand-1", "cluster_key": "failure:x",
              "evidence_bucket": 2}
    ident = independent_material.request(store, row, task, "missing",
                                         signal_anchor=anchor)
    assert ident
    saved = store.get("operational",
                      independent_material.REQUEST + ":" + ident)
    assert saved["sources"] == [] and len(saved["signal_anchor"]) == 64
    # A fabricated candidate is refused.
    assert independent_material.request(
        store, row, task, "missing",
        signal_anchor={"candidate_id": "nope",
                       "cluster_key": "failure:x"}) is None


def test_signal_request_supply_acceptance_is_standing_only():
    row = {"task": {"criterion": "二倍", "input_type": "num",
                    "output_type": "num", "operation": "二倍"},
           "sources": [], "signal_anchor": "a" * 64}
    standing = {"scope": "standing-domain/1", "references": ["double/1"]}
    legacy = {"scope": "legacy", "references": ["double/1"],
              "operations": ["二倍"], "approved_sources": []}
    assert matching_reference(standing, row) == "double/1"
    assert matching_reference(legacy, row) is None
    # No anchor and no sources: still refused.
    assert matching_reference(standing, {**row, "signal_anchor": None}) is None
    # Paraphrase still refused.
    bad = {"task": {**row["task"], "criterion": "2倍にする"},
           "sources": [], "signal_anchor": "a" * 64}
    assert matching_reference(standing, bad) is None


def test_new_meaning_kinds_oracle_agrees():
    assert len(REFERENCES) == 64
    assert reference(21000, "double/1") == 42000
    assert reference([30000, 10000, 40000], "first/1") == 30000
    assert reference([30000, 10000, 40000], "last/1") == 40000
    assert reference([30000, -10000], "double-list/1") == [60000, -20000]
    assert reference(" Ab ", "concat-self/1") == " Ab  Ab "
    assert reference(["a", "b", "c", "d"], "count-over-3/1") is True
    assert reference(["a", "b"], "count-over-3/1") is False
