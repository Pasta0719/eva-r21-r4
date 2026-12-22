"""Read-only binding of a specific local method intent to a selected plan.

A binding authenticates source continuity; it is not permission, an
evaluation verdict, or authority to run, publish, learn, or adopt anything.
"""
from dataclasses import dataclass
import json

from ..kernel import canonical, digest
from . import method_lifecycle as life
from . import method_review_feedback as feedback
from . import proposal_methods


class BindingError(ValueError):
    pass


@dataclass(frozen=True)
class Selection:
    intent_key: str
    intent_hash: str
    plan_hash: str
    _plan_json: str
    _scope: tuple
    visible_training_sha256: str | None = None
    _first_catalog_json: str | None = None
    _research_submission_sha256: str | None = None

    def materialize(self, store):
        """Verify and return a detached plan. Caller still needs run authority."""
        if self._research_submission_sha256 is not None:
            if self._first_catalog_json is not None:
                raise BindingError("method_selection_conflicting_origin")
            current = bind_research(store, self.intent_key, self.plan_hash,
                                    pinned_submission_sha256=self._research_submission_sha256)
        elif self._first_catalog_json is not None:
            current = bind_first(store, self.intent_key, self.plan_hash,
                                 json.loads(self._first_catalog_json))
        else:
            current = bind(store, self.intent_key, self.plan_hash)
        if current != self:
            raise BindingError("method_selection_changed")
        return json.loads(self._plan_json)



def bind_first(store, seal, plan_hash, approved_documents):
    """Explicit origin format for a protected host; never selectable via bind()."""
    from .first_method_comparison import bind as bind_measured_setback
    try:
        catalog_json = canonical(approved_documents)
        frozen_catalog = json.loads(catalog_json)
        measured = bind_measured_setback(store, seal, plan_hash, frozen_catalog)
    except (PermissionError, ValueError, TypeError, KeyError) as exc:
        raise BindingError("method_selection_invalid_first_origin") from exc
    return Selection(seal, measured.intent_hash, plan_hash, measured.plan_json,
                     (measured.owner, measured.parent, measured.epoch, "first-method-origin/1"),
                     measured.training_hash, catalog_json)


def bind_research(store, submission_key, plan_hash, *, pinned_submission_sha256):
    """Read-only origin binding. Does not enroll or pick an evaluation cohort.

    Explicit protected entry only: the local receipt cannot choose the pin,
    set permissions, or impersonate either legacy origin.
    """
    from .research_submission import WIRE, decode, read_pending

    if not life._hex(plan_hash) or not life._hex(pinned_submission_sha256):
        raise BindingError("method_selection_research_pin_required")
    with store.transaction():
        raw = read_pending(store, submission_key)
        if raw is None or digest([WIRE,raw]) != pinned_submission_sha256:
            raise BindingError("method_selection_research_origin_changed")
        row = decode(raw)
        if digest(row["plan"]) != plan_hash:
            raise BindingError("method_selection_research_plan_changed")
        return Selection(submission_key,pinned_submission_sha256,plan_hash,canonical(row["plan"]),
                         (row["owner"],row["evaluated_parent"],row["pointer_epoch"],"ordinary-research/1"),
                         _research_submission_sha256=pinned_submission_sha256)


def bind(store, intent_key, plan_hash):
    if (type(intent_key) is not str or not intent_key.startswith(feedback.INTENT_PREFIX)
            or not life._hex(intent_key[len(feedback.INTENT_PREFIX):])
            or not life._hex(plan_hash)):
        raise BindingError("method_selection_identifier")
    with store.transaction():
        try:
            return _bind_locked(store, intent_key, plan_hash)
        except BindingError:
            raise
        except life.BAD as exc:
            raise BindingError("method_selection_invalid_evidence") from exc


def _bind_locked(store, intent_key, plan_hash):
    genome = store.genome()
    identity = store.identity()["id"]
    epoch = store.genome_pointer_epoch(identity, genome["genome_id"])
    method = life._active(store, genome)
    row = store.get("operational", intent_key, {})
    pattern = row.get("pattern")
    if (epoch is None or not life._hex(method) or not life._hex(pattern)
            or feedback._intent_key(method, pattern) != intent_key
            or row.get("kind") != feedback.INTENT_KIND
            or type(row.get("version")) is not int or row["version"] != 1
            or row.get("status") != "awaiting_independent_evaluation"
            or row.get("_local_experience") is not True
            or any(row.get(flag) is not False for flag in
                   ("ranked", "teacher_evidence", "adoption_allowed"))):
        raise BindingError("method_selection_inactive")
    method_ref = digest(["recipe-method", method])
    key = feedback._review_key(store, {"method_ref": method_ref}, pattern)
    review = store.get("operational", key, {})
    source = review.get("visible_receipt")
    if (review.get("kind") != "method_cost_review" or review.get("method_ref") != method_ref
            or row.get("method_ref") != method_ref or review.get("trigger_ref") != pattern
            or review.get("status") != "pending_shadow_evaluation" or
            row.get("review_ref") != digest([key, review]) or type(source) is not str
            or row.get("cost_ref") != digest(source)):
        raise BindingError("method_selection_review_changed")
    cost = store.get("operational", source, {})
    checked = life._verified_visible(source, cost, method)
    shape = row.get("shape")
    if checked is None or cost.get("type_shape") != shape:
        raise BindingError("method_selection_cost_missing")
    decisive = sorted(digest(fold) for fold in checked["folds"] if fold["status"] in life.NON_SUPPORT)
    if not decisive or pattern != digest(["local-visible-cost-pattern/1", method, shape, decisive]):
        raise BindingError("method_selection_cost_changed")
    plans = row.get("plans")
    if (type(plans) is not list or not 1 <= len(plans) <= proposal_methods.MAX_PLANS
            or row.get("plan_inventory_sha256") != digest(plans)):
        raise BindingError("method_selection_inventory_changed")
    # Reconstruct the deterministic bounded inventory from the verified event,
    # not from candidate-supplied payload or a second plan of the same shape.
    ins, outs = shape.split(">", 1)
    if plans != list(proposal_methods.propose(ins, outs)):
        raise BindingError("method_selection_inventory_unrecognized")
    selected = [plan for plan in plans if digest(plan) == plan_hash]
    if len(selected) != 1:
        raise BindingError("method_selection_plan_unrecognized")
    return Selection(intent_key, digest(row), plan_hash, canonical(selected[0]),
                     (identity, genome["genome_id"], epoch, method),
                     cost.get("visible_training_sha256"))
