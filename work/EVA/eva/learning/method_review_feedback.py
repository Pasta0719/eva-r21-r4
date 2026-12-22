"""Retrospective of measured method use, not an authority to train or adopt."""
from . import method_lifecycle
from ..kernel import digest, now

PREFIX = "method-cost-review:"


def _review_key(store, current, pattern):
    primary = PREFIX + current["method_ref"]
    first = store.get("operational", primary)
    if isinstance(first, dict) and first.get("trigger_ref") not in (None, pattern):
        return primary + ":" + pattern
    return primary


def reconsider(store, *, admitted):
    """Keep one pending retrospective proposal per method and verified evidence pattern.

    Do not run the comparison, invent its data, or rewrite the existing method.
    An unpaired observation can motivate a question; it cannot label a method.
    """
    with store.local_experience(), store.transaction():
        if not admitted():
            return None
        current = method_lifecycle.retrospective(store)
        review = current.get("reconsideration", {})
        trigger = review.get("trigger_ref")
        if (current.get("status") != "evidence_for_review"
                or review.get("status") != "review_partial_cost_evidence"
                or "preflight_cost_without_supporting_fold" not in review.get("signals", ())
                or not isinstance(trigger,str)):
            return None
        key = _review_key(store, current, trigger)
        existing = store.get("operational", key)
        receipt = review.get("trigger_evidence_ref")
        method = method_lifecycle._active(store, store.genome())
        if existing is not None:
            if not isinstance(existing, dict):
                return None
            if existing.get("visible_receipt") == receipt:
                _propose_revision(store, key, existing, current, admitted=admitted)
                return None
            if store.get("operational", _intent_key(method, trigger)) is not None:
                return None
        row = {
            "kind": "method_cost_review",
            "at": now(),
            "method_ref": current["method_ref"],
            "evidence_ref": current["receipt_ref"],
            "trigger_ref": trigger,
            "visible_receipt": review.get("trigger_evidence_ref"),
            "status": "pending_shadow_evaluation",
            "causal_lifecycle": "unmeasured",
            "scope": "private_offline_diagnostic_only",
            "diagnostic": {
                "question": "assess_recurring_cost_and_contribution",
                "signals": list(review["signals"]),
                "comparison": ["current_method", "incumbent_without_offer"],
                "requirements": ["fresh_comparable_tasks", "independent_exact_correctness",
                                 "inherited_capability_preservation", "qualification_cost_separate",
                                 "recurring_cost_including_abstention"],
                "changes_live_method": False,
                "grants_training_authority": False,
            },
        }
        store.put("operational", key, row)
        _propose_revision(store,key,row,current,admitted=admitted)
        return key if existing is None else None


def visible(store):
    """Read the current review only while the locally verified scope matches."""
    current = method_lifecycle.retrospective(store)
    trigger = current.get("reconsideration",{}).get("trigger_ref")
    if current.get("status") != "evidence_for_review" or not isinstance(trigger,str):
        return None
    key = _review_key(store, current, trigger)
    row = store.get("operational", key, {})
    if (not isinstance(row,dict) or row.get("kind") != "method_cost_review"
            or row.get("method_ref") != current.get("method_ref")
            or row.get("status") != "pending_shadow_evaluation"
            or not isinstance(row.get("at"),str) or not row["at"]):
        return None
    return key, row, current



INTENT_PREFIX = "method-revision-intent:"
INTENT_KIND = "method_revision_intent"


def _intent_key(method, pattern):
    return INTENT_PREFIX + digest([1, method, pattern])


def _propose_revision(store, review_key, row, current, *, admitted):
    """Generate bounded method structures from a genuine native cost event.

    No task examples, model call, evaluator, authority or adoption is inferred
    here. The independent evaluator stays a distinct next stage. A missing
    grammar shape is recorded as such, not treated as a rejection on evidence.
    """
    from . import proposal_methods
    stage = current["reconsideration"]
    method = method_lifecycle._active(store, store.genome())
    source, pattern = stage.get("trigger_evidence_ref"), stage.get("trigger_ref")
    if (not isinstance(row, dict) or row.get("kind") != "method_cost_review"
            or row.get("status") != "pending_shadow_evaluation"
            or not isinstance(row.get("at"),str) or not row["at"]
            or not method_lifecycle._hex(method) or not method_lifecycle._hex(pattern)
            or not isinstance(source, str) or row.get("visible_receipt") != source
            or row.get("trigger_ref") != pattern
            or row.get("method_ref") != digest(["recipe-method", method])):
        return None
    cost = store.get("operational", source, {})
    try:
        checked = method_lifecycle._verified_visible(source, cost, method)
    except method_lifecycle.BAD:
        return None
    if checked is None:
        return None
    decisive = sorted(digest(f) for f in checked["folds"]
                      if f["status"] in method_lifecycle.NON_SUPPORT)
    shape = cost["type_shape"]
    if not decisive or pattern != digest(["local-visible-cost-pattern/1", method, shape, decisive]):
        return None
    key = _intent_key(method, pattern)
    if store.get("operational", key) is not None:
        return None
    input_type, output_type = shape.split(">", 1)
    plans = list(proposal_methods.propose(input_type, output_type))
    if not admitted():
        return None
    store.put("operational", key, {
        "kind": INTENT_KIND, "version": 1, "_local_experience": True,
        "at": now(), "review_ref": digest([review_key, row]),
        "cost_ref": digest(source), "method_ref": row["method_ref"], "pattern": pattern,
        "shape": shape, "status": ("awaiting_independent_evaluation" if plans
                                   else "no_supported_method_structure"),
        "ranked": False, "teacher_evidence": False, "adoption_allowed": False,
        "plans": plans, "plan_inventory_sha256": digest(plans),
    })
    return key
