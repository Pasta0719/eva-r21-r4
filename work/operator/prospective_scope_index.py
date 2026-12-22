"""Resolve precommitted contribution scopes, never select or authorize research.

The supervisor must get expected_sha256 from an independently verified
commitment made before the A outcome, not the supplied index or the model.
This verifier opens no blind material and grants no trial or skill admission.
"""
from dataclasses import dataclass

from eva.cognition.parent_result import _uuid
from eva.kernel import digest
from eva.learning.method_lifecycle import _hex

DOMAIN = "eva-preview-prospective-scope-index/1"
MAX_ENTRIES = 32
MAX_COMPONENTS = 8


def _commitment(value):
    return _hex(value) and value != "0" * 64


@dataclass(frozen=True)
class ScopeLeaf:
    task_scope: str
    training: str
    blind: str
    reservation: str


def resolve(index, *, expected_sha256, owner, plan, task_scope, training, ordered_components):
    """Return one existing compatible leaf, None for an authenticated miss.

    Corrupt, ambiguous or unauthenticated indexes fail closed. A miss only
    describes the attribution experiment, not the viability of the EVA task.
    A newly discovered composition must be enrolled under its own commitment.
    """
    fields = {"format", "owner", "plan", "components", "entries"}
    if (type(index) is not dict or index.keys() != fields or index["format"] != DOMAIN
            or not _uuid(owner)
            or index["owner"] != owner or not _commitment(plan) or index["plan"] != plan
            or not all(map(_commitment, (expected_sha256, task_scope, training)))
            or type(index["components"]) is not list or type(ordered_components) is not tuple
            or max(len(index["components"]), len(ordered_components)) > MAX_COMPONENTS
            or not all(map(_commitment, index["components"])) or not all(map(_commitment, ordered_components))
            or type(index["entries"]) is not list or not 1 <= len(index["entries"]) <= MAX_ENTRIES):
        raise PermissionError("preview_prospective_index_invalid")
    seen_scopes, reservations, blinds = set(), set(), set()
    selected = None
    for row in index["entries"]:
        if (type(row) is not dict or row.keys() != {"task_scope", "training", "blind", "reservation"}
                or not all(map(_commitment, row.values()))):
            raise PermissionError("preview_prospective_leaf_invalid")
        key = row["task_scope"]
        if key in seen_scopes or row["reservation"] in reservations or row["blind"] in blinds:
            raise PermissionError("preview_prospective_index_ambiguous")
        seen_scopes.add(key)
        reservations.add(row["reservation"])
        blinds.add(row["blind"])
        if key == task_scope:
            selected = ScopeLeaf(**row)
    if digest(index) != expected_sha256:
        raise PermissionError("preview_prospective_index_not_committed")
    if tuple(index["components"]) != ordered_components:
        return None
    if selected is not None and selected.training != training:
        raise PermissionError("preview_prospective_training_scope_changed")
    return selected


def applicability_verifier(*, read_index, checked_components, live):
    """Use the already certified A applicability digest as the index commitment.

    This is a host-only typed nomination adapter. Callbacks read authenticated
    local material; absence is not permission and does not veto a task choice.
    No new authority to run a comparison or spend a blind reservation is given.
    """
    from eva.learning.typed_method_dispatch import Applicability, DispatchRevoked
    from eva.learning.typed_method_inheritance import _Binding

    if not all(map(callable, (read_index, checked_components, live))):
        raise TypeError("preview_prospective_verified_callbacks_required")

    def verify(store, binding, training, scope):
        if type(binding) is not _Binding or live(store, binding) is not True:
            raise DispatchRevoked("preview_prospective_authority_changed")
        owner = store.identity()["id"]
        committed = binding.applicability_sha256
        index = read_index(committed)
        if index is None:
            if live(store, binding) is not True:
                raise DispatchRevoked("preview_prospective_authority_changed")
            return None  # e.g. legacy method with no prospective index
        components = checked_components(store, binding)
        training_hash = digest(training.training)
        try:
            leaf = resolve(index, expected_sha256=committed, owner=owner, plan=binding.plan_hash,
                           task_scope=scope, training=training_hash, ordered_components=components)
        except PermissionError as exc:
            raise DispatchRevoked(str(exc)) from exc
        if live(store, binding) is not True:
            raise DispatchRevoked("preview_prospective_authority_changed")
        if leaf is None:
            return None
        return Applicability(binding.method_id, binding.plan_hash, committed, scope, training_hash,
                             digest([DOMAIN, committed, leaf.task_scope, leaf.training,
                                     leaf.blind, leaf.reservation]))

    return verify
