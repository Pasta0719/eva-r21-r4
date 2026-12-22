"""Capability-menu fixtures test reachability, not skill acquisition/adoption."""
from copy import deepcopy

from eva.cognition.ability_catalogue import for_operands
from eva.dsl import node
from eva.learning.skill_identity import identifier


class Library:
    def __init__(self):
        self.rows = {}
        self.ids = []

    def genome(self):
        return {"inherited_skill_ids": self.ids}

    def get(self, table, key, fallback=None):
        assert table == "skills"
        return deepcopy(self.rows.get(key, fallback))

    def add(self, task, ins, out, ast, deps=(), *, inherited=True):
        program = {"input_type": ins, "output_type": out, "ast": ast}
        key = identifier(task, program)
        self.rows[key] = {"task":task, "id":key, "description":task,
                          "input_type":ins, "output_type":out, "executable_representation":program,
                          "dependencies":list(deps), "evaluation_results":["fixture:review"]}
        if inherited:
            self.ids.append(key)
        return key


def test_filters_before_bound_and_does_not_advertise_unadopted_or_policy_entries():
    store = Library()
    first = store.add("numeric conversion", "num", "num", node("abs", "num", node("input", "num")))
    for i in range(12):
        store.add(f"graph-{i}", "graph", "graph", node("input", "graph"))
    store.add("not inherited", "num", "num", node("input", "num"), inherited=False)
    store.add("policy:activity_rank", "num", "num", node("input", "num"))
    [result] = for_operands(store, ["num"])
    assert result["id"] == first
    assert result["evaluation_refs"] == ("fixture:review",)
    assert "unseen_validity_not_inferred" in result["applicability"]


def test_typed_chain_and_dependency_integrity():
    store = Library()
    chain_input = store.add("graph to text", "graph", "text", node("const", "text", value="g"))
    apply_text = store.add("text to count", "text", "num", node("text_len", "num", node("input", "text")))
    dependent = store.add("delegates within DSL", "graph", "text",
                          node("call", "text", node("input", "graph"), skill=chain_input), (chain_input,))
    wrong_hint = store.add("inaccurate dependency record", "graph", "text",
                           node("call", "text", node("input", "graph"), skill=chain_input))
    wrong_child = store.add("nested inconsistent record", "graph", "text",
                           node("call", "text", node("input", "graph"), skill=wrong_hint), (wrong_hint,))
    found = for_operands(store, {"graph"})
    assert set(x["id"] for x in found) == {chain_input, apply_text, dependent}
    assert not {wrong_hint,wrong_child}.intersection(x["id"] for x in found)
    store.ids.remove(chain_input)
    assert not for_operands(store, {"graph"})
