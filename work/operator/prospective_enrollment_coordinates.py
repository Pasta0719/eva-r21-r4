"""Detached unsigned v3 enrollment adapter, not an authority publisher."""
from collections.abc import Mapping

from prospective_scope_index import resolve


def checked_index(index, *, independently_pinned_sha256, owner, plan, retained_components):
    """Validate and reuse a custodian-pinned applicability index, opening no labels."""
    if type(index) is not dict or not isinstance(index.get("entries"), list) or not index["entries"]:
        raise PermissionError("preview_research_precommit_missing")
    row = index["entries"][0]
    if not isinstance(row, Mapping):
        raise PermissionError("preview_research_precommit_missing")
    # resolve validates the whole index, not just this structural probe.
    matched = resolve(index, expected_sha256=independently_pinned_sha256,
                      owner=owner, plan=plan, task_scope=row.get("task_scope"),
                      training=row.get("training"), ordered_components=retained_components)
    if matched is None:
        raise PermissionError("preview_research_existing_components_changed")
    return independently_pinned_sha256


def unsigned_research_coordinates(origin, cohort, *, index, independently_pinned_sha256,
                                  retained_components, phase, selection, authorization=None):
    """Use normal draft ABI; callers are responsible for isolated trusted inputs.

    No key, grant, commit, or dataset is created. The trial helper rechecks the
    current custodian signature and distinct evaluator authority. The expected
    pin and component inventory must be supplied by the protected host, not EVA.
    """
    from enrollment_drafts import _scope_state, _unsigned_research_custody, _unsigned_research_request

    if type(selection) is not dict or set(selection) != {
        "submission_key", "pinned_submission_sha256", "plan_hash", "group_description",
    }:
        raise PermissionError("preview_research_precommit_selection_shape")
    valid_auth = type(authorization) is dict and set(authorization) == {
        "attestation", "evaluator", "policy_sha256", "independent_comparison_sha256",
    }
    if not (phase == "custody" and authorization is None or phase == "trial" and valid_auth):
        raise PermissionError("preview_research_precommit_phase")
    # Bind current owner under the same transaction as ordinary draft resolution.
    with origin.transaction():
        owner, *_ = _scope_state(origin)
        pin = checked_index(index, independently_pinned_sha256=independently_pinned_sha256,
                            owner=owner, plan=selection["plan_hash"],
                            retained_components=retained_components)
        if phase == "custody":
            return _unsigned_research_custody(origin, cohort, **selection, applicability_sha256=pin)
        return _unsigned_research_request(origin, cohort, **selection, **authorization, applicability_sha256=pin)
