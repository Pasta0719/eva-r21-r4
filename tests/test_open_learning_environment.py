"""System-side blockers: results return to EVA, dialogue PC trace,
experience dedup, method allocation ratio, correction receiver."""
from eva.cognition.evaluation import TurnTrace
from eva.cognition.signal_adapter import normalise_experiences


class _Store:
    def __init__(self):
        self.rows_data = {}

    def put(self, table, key, row):
        self.rows_data[(table, key)] = row


def test_dialogue_pc_action_stage_is_recorded():
    store = _Store()
    trace = TurnTrace(store, "turn-1")
    trace.stage("action", "dialogue_pc_operation", capability="pc.launch_app")
    trace.finish()
    phases = store.rows_data[("dialogue_traces", "turn-1")]["phases"]
    assert phases["action"]["status"] == "dialogue_pc_operation"


def test_same_document_counted_once_across_tables():
    rows = {
        "research_sources": [{"id": "doc1", "kind": "research_source"}],
        "episodes": [{"kind": "research_source", "document_id": "doc1"}],
        "knowledge_claims": [{"kind": "fact", "document_id": "doc1"}],
        "dialogue_traces": [],
    }
    out = normalise_experiences(rows)
    assert len(out) == 1


def test_design_finding_schema_accepts_free_text():
    from eva.cognition.design_findings import schema
    props = schema()["properties"]
    assert props["target"]["type"] == "string"
    assert "hypothesis" in props and "next_action" in props
