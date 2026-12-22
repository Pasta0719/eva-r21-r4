"""A commitment verifier test, not an independent evaluation or adoption."""
from copy import deepcopy

import pytest

from eva.kernel import digest
from prospective_scope_index import DOMAIN, ScopeLeaf, resolve


OWNER = "0ef61e1a-ba46-4ef0-b700-298d24a8fdb7"


def packet():
    entry = lambda name: {k: digest([name, k]) for k in ("task_scope", "training", "blind", "reservation")}
    return {"format": DOMAIN, "owner": OWNER, "plan": digest("plan"),
            "components": [digest("skill-1"), digest("skill-2")], "entries": [entry("b"), entry("c")]}


def verify(index, proof, chosen, components=None, **kwargs):
    return resolve(index, expected_sha256=proof, owner=kwargs.get("owner", OWNER), plan=digest("plan"),
                   task_scope=chosen["task_scope"], training=chosen["training"],
                   ordered_components=(digest("skill-1"), digest("skill-2")) if components is None else components)


def test_independently_frozen_multiple_scopes_only_measure_exact_b():
    index = packet()
    b, c = index["entries"]
    proof = digest(index)
    assert verify(index, proof, b) == ScopeLeaf(**b)
    assert verify(index, proof, c) == ScopeLeaf(**c)
    assert verify(index, proof, dict(c, task_scope=digest("EVA chooses another task"))) is None
    with pytest.raises(PermissionError, match="training_scope_changed"):
        verify(index, proof, dict(b, training=c["training"]))
    assert verify(index, proof, b, tuple(reversed(index["components"]))) is None
    assert verify(index, proof, b, tuple(index["components"][:1])) is None


def test_posthoc_expansion_or_reusing_one_blind_trial_is_refused():
    index = packet()
    b, c = index["entries"]
    proof = digest(index)
    edited = deepcopy(index)
    edited["entries"].append({k: digest(["posthoc", k]) for k in b})
    with pytest.raises(PermissionError, match="not_committed"):
        verify(edited, proof, edited["entries"][-1])
    with pytest.raises(PermissionError, match="invalid"):
        verify(index, proof, b, owner="34aa5dfc-4854-4b78-b1b2-18c84095c224")
    for key in ("task_scope", "reservation", "blind"):
        edited = deepcopy(index)
        edited["entries"][1][key] = b[key]
        with pytest.raises(PermissionError, match="ambiguous"):
            verify(edited, digest(edited), c)

    edited = deepcopy(index)
    edited["entries"][0]["blind"] = "0" * 64
    with pytest.raises(PermissionError, match="leaf_invalid"):
        verify(edited, digest(edited), b)


def test_typed_nomination_uses_only_certified_post_choice_leaf():
    from types import SimpleNamespace

    from eva.learning.typed_method_inheritance import _Binding
    from prospective_scope_index import applicability_verifier

    index = packet()
    rows = [([i, i + 1], i) for i in range(4)]
    b = index["entries"][0]
    b["training"] = digest(rows)
    store = SimpleNamespace(identity=lambda: {"id": OWNER})
    binding = _Binding(digest("plan"), digest(index), digest("method A"), lambda: None)
    active = True
    verify = applicability_verifier(read_index=lambda _ref: index,
                                    checked_components=lambda *_: tuple(index["components"]),
                                    live=lambda *_: active)
    train = SimpleNamespace(training=rows)
    proof = verify(store, binding, train, b["task_scope"])
    assert proof.method_id == binding.method_id and proof.training_sha256 == digest(rows)
    assert proof.method_applicability_sha256 == binding.applicability_sha256
    assert verify(store, binding, train, digest("freely chosen outside scope")) is None
    with pytest.raises(PermissionError, match="training_scope_changed"):
        verify(store, binding, SimpleNamespace(training=rows[:-1]), b["task_scope"])

    assert "blind" not in vars(proof) and "reservation" not in vars(proof)
    index["entries"][0]["blind"] = digest("replacement")
    with pytest.raises(PermissionError, match="not_committed"):
        verify(store, binding, train, b["task_scope"])
    active = False
    with pytest.raises(PermissionError, match="authority_changed"):
        verify(store, binding, train, b["task_scope"])


def test_authority_loss_during_prospective_read_is_not_an_unmatched_choice():
    from types import SimpleNamespace

    from eva.learning.typed_method_inheritance import _Binding
    from prospective_scope_index import applicability_verifier

    answers = iter((True, False))
    binding = _Binding(digest("plan"), digest("index"), digest("method A"), lambda: None)
    verify = applicability_verifier(read_index=lambda _: None, checked_components=lambda *_: (),
                                    live=lambda *_: next(answers))
    with pytest.raises(PermissionError, match="authority_changed"):
        verify(SimpleNamespace(identity=lambda: {"id": OWNER}), binding, None, digest("task"))
