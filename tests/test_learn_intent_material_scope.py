"""Learn intent dedup is scoped to arrived material, not wording alone.

Regression: a proposal's material supply and session resumption worked,
but choosing ``learn`` with the same gap wording as an earlier attempt
was rejected as a repeated intent because the fingerprint was only
action + normalized gap + refs.  The supplying request, the arrival
episodes, and the eligible dataset groups are now part of the learn
intent; an unchanged scope keeps one identity (the repeated-intent
guard and the executor's dataset execution key still apply), and no
other action's identity changes.
"""
import copy
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "work", "EVA"))
from eva.cognition import session_search as search_contract

BASE = "base-intent-hash"
PREP = {"dataset": "condition_match_docs", "criterion": "条件一致の判定",
        "input_type": "texts", "output_type": "text",
        "operation": "根拠付き事実の列挙から条件一致を判定"}


def group(key="group-a", ticket="request-1", training=("sha-t1",),
          holdout=("sha-h1",), replay=("sha-r1",), dataset="condition_match_docs"):
    return (key, {
        "spec": {"dataset": dataset, "criterion": "条件一致の判定",
                 "input_type": "texts", "output_type": "text",
                 "context": "資料間の条件一致"},
        "training": [(f"doc-{h}", h, []) for h in training],
        "holdout": [(f"doc-{h}", h, []) for h in holdout],
        "replay": [(f"doc-{h}", h, []) for h in replay],
        **({"_independent_ticket": ticket} if ticket else {}),
    })


def row(**overrides):
    base = {"refs": [], "journal": [], "learning_preparation": dict(PREP),
            "independent_request": "request-1",
            "learning_admission": True,
            "learning_admission_scope": ["group-a"],
            "registered_scope_resumptions": [],
            "failed_intents": [BASE], "completed_intents": []}
    return {**base, **overrides}


def signature(r=None, choices=None):
    return search_contract.learning_fingerprint(
        BASE, r if r is not None else row(),
        choices if choices is not None else {"D1": group()})


def test_no_eligible_material_keeps_base_identity():
    # Nothing arrived to learn from: no fresh identity is minted, so a
    # repeated choice with no material stays a repeated intent.
    assert signature(choices={}) == BASE
    assert search_contract.learning_fingerprint(BASE, row(), None) == BASE


def test_arrived_material_is_not_the_pre_supply_intent():
    # The legacy base hash recorded before supply must not block the
    # first learn choice after material arrives.
    assert signature() != BASE
    assert signature() not in row()["failed_intents"]


def test_unchanged_scope_keeps_one_identity():
    # Same request, same arrival state, same dataset groups: the guard
    # still recognises a repeat, regardless of choice order, split
    # document order, or unrelated session counters.
    choices = {"D1": group(training=("sha-t1", "sha-t2")),
               "D2": group("group-b", dataset="other_docs")}
    reordered = {"D1": group("group-b", dataset="other_docs"),
                 "D2": group(training=("sha-t2", "sha-t1"))}
    assert signature(choices=choices) == signature(
        row(reason_calls=3, action_calls=2), reordered)


def test_new_dataset_group_or_examples_make_a_new_intent():
    before = signature()
    added = {"D1": group(), "D2": group("group-b", dataset="other_docs")}
    assert signature(choices=added) != before
    # Same spec, different supplied examples (any split) is new material.
    assert signature(choices={"D1": group(training=("sha-t9",))}) != before
    assert signature(choices={"D1": group(holdout=("sha-h9",))}) != before
    assert signature(choices={"D1": group(replay=("sha-r9",))}) != before
    # Same examples re-issued under another ticket/group identity.
    assert signature(choices={"D1": group("group-a2", ticket="request-2")}) != before


def test_new_request_makes_a_new_intent_for_the_same_datasets():
    assert signature(row(independent_request="request-2")) != signature()
    assert signature(row(independent_request=None)) != signature()


def test_material_arrival_episode_makes_a_new_intent():
    before = signature()
    # Admission scope recorded when the session resumed on arrival.
    assert signature(row(learning_admission_scope=["group-a", "group-b"])) != before
    # A further arrival episode, even for the same executable set, is a
    # new opportunity; the executor key still stops re-executing a
    # dataset that already ran.
    arrived = row(journal=[{"kind": "learning_preparation",
                             "status": "eligible_evaluation_sources_arrived",
                             "datasets": ["group-a"]}])
    assert signature(arrived) != before
    arrived_twice = row(journal=[*arrived["journal"], *arrived["journal"]])
    assert signature(arrived_twice) != signature(arrived)
    # Deferred sessions resumed on a newly registered scope likewise.
    assert signature(row(registered_scope_resumptions=["scope-rev-1"])) != before


def test_revised_preparation_makes_a_new_intent():
    revised = row(learning_preparation={**PREP, "dataset": "other_docs"})
    assert signature(revised) != signature()
    # Wording-only operation prose does not mint a fresh intent.
    reworded = row(learning_preparation={**PREP, "operation": "別の言い方"})
    assert signature(reworded) == signature()


def test_other_actions_keep_their_fingerprint():
    plan = {"missing": "資料間の条件一致", "calculation_goal": ""}
    r = {"refs": [{"sha256": "sha-ref", "line": 1, "end_line": 2}]}
    for action in ("calculate", "learn"):
        assert search_contract.fingerprint(action, r, plan) == \
            search_contract.fingerprint(action, copy.deepcopy(r), dict(plan))
    # The base fingerprint itself is untouched; only the learn call
    # site rescopes it when eligible material exists.
    assert search_contract.fingerprint("calculate", r, plan) != \
        search_contract.fingerprint("learn", r, plan)
