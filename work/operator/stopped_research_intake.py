"""Read candidate metadata as evaluator from an already protected stopped copy.

This adapter imports neither EVA-owned approval nor measurements as a
verdict. The two profiles (origin and approved assay) may be different
copies, but their exact live owner/parent/epoch still need to match.
"""
from contextlib import contextmanager

from eva.learning.external_outcome_request import (
    prepare_scoped_research_request, scoped_research_manifest,
)
from eva.learning.forward_assay_witness import _ScopedResearchOrigin
from eva.learning.protected_outcome_inspection import EvaluatorScope
from eva.learning.research_submission import coordinates, decode, read_pending
from post_cold_evidence import open_stopped_snapshot



def read_proposal_coordinates(origin, key, *, pinned_custodian, stop_lease):
    """Project an exact pending proposal from an already opened stopped copy.

    This is a data-only report for independent custody, not a selection,
    applicability declaration, trial registration or authorization. The
    submission key names the proposal; no newest/first fallback is allowed.
    """
    from eva.kernel import digest

    with _authorized_snapshot(origin, pinned_custodian, stop_lease) as (owner, parent, epoch, custodian, era):
        raw = read_pending(origin, key)
        if raw is None:
            raise PermissionError("preview_research_coordinates_missing_provenance")
        plan = digest(decode(raw)["plan"])
        submission = coordinates(raw, owner=owner, parent=parent, epoch=epoch, plan_sha256=plan)
    return {"owner": owner, "parent": parent, "epoch": epoch, "plan": plan,
            "submission_key": key, "submission_sha256": submission,
            "trust_revision": custodian.revision, "recovery_era": era}

@contextmanager
def _authorized_snapshot(origin, pinned_custodian, stop_lease):
    from enrollment_drafts import _scope_state
    from eva.learning.independent_source_custody import Authority
    from eva.learning.preview_commit_corroboration import _ClosedReadStore
    from eva.learning.qualified_method_admission import _official_recovery_era
    from eva.memory import METHOD_CUSTODY_RECOVERY_ERA

    if (type(origin) is not _ClosedReadStore or type(pinned_custodian) is not Authority
            or not callable(stop_lease) or stop_lease() is not True):
        raise PermissionError("preview_research_coordinates_need_protected_context")
    with origin.transaction():
        if not origin.db.execute("PRAGMA query_only").fetchone()[0]:
            raise PermissionError("preview_research_coordinates_need_protected_context")
        missing = object()
        marker = origin.get("operational", METHOD_CUSTODY_RECOVERY_ERA, missing)
        if marker is not missing and (type(marker) is not dict or
                set(marker) != {"era", "_local_experience"} or
                marker["_local_experience"] is not True or not _official_recovery_era(marker["era"])):
            raise PermissionError("preview_research_coordinates_bad_recovery_marker")
        scope = _scope_state(origin)
        if scope[3] != pinned_custodian:
            raise PermissionError("preview_research_coordinates_custody_changed")
        yield scope
    if stop_lease() is not True:
        raise PermissionError("preview_research_coordinates_stop_lease_lost")


def read_proposal_inventory(origin, request, *, pinned_custodian, stop_lease):
    """One stopped read transaction; never select, truncate or grant authority."""
    from eva.kernel import digest
    from eva.learning.research_submission import KIND
    from research_origin_report import INVENTORY, MAX_ITEMS, MAX_SCAN

    with _authorized_snapshot(origin, pinned_custodian, stop_lease) as (owner, parent, epoch, custody, era):
        if owner != request["owner"] or custody.revision != request["trust_revision"]:
            raise PermissionError("preview_research_inventory_origin_changed")
        rows = origin.rows("operational", MAX_SCAN+1, kind=KIND)
        if len(rows) > MAX_SCAN:
            raise PermissionError("preview_research_inventory_scan_overflow")
        items = []
        for key, _ in rows:
            raw = read_pending(origin,key)
            if raw is None:
                continue
            plan = digest(decode(raw)["plan"])
            submission = coordinates(raw, owner=owner, parent=parent, epoch=epoch, plan_sha256=plan)
            items.append({"submission_key":key, "plan":plan, "submission_sha256":submission})
            if len(items) > MAX_ITEMS:
                raise PermissionError("preview_research_inventory_result_overflow")
        items.sort(key=lambda item:item["submission_key"])
    return {"format":INVENTORY, "request_sha256":digest(request), "owner":owner, "parent":parent,
            "epoch":epoch, "trust_revision":custody.revision, "recovery_era":era, "items":items}


def _read_approved_proposal(snapshot, key, *, stop_lease, gate, approval,
                                 operator_scope, operator_policy_sha256, pinned_submission_sha256,
                                 resolve_external_evaluator):
    """Protected operator entry; caller separately holds the custody approval.

    A local row, an evaluator key alone or a digest detached from a live
    qualified approval is not sufficient. Returns the existing prospective
    request type, or None if the admissible untrusted proposal is absent.
    """
    if type(operator_scope) is not EvaluatorScope:
        return None
    with open_stopped_snapshot(snapshot,stop_lease=stop_lease) as origin:
        with origin.transaction():
            raw=read_pending(origin,key)
    # open_stopped_snapshot also checks the pin and lease on context exit.
    if raw is None or stop_lease() is not True:
        return None
    request=prepare_scoped_research_request(raw,gate,approval,operator_scope=operator_scope,
        operator_policy_sha256=operator_policy_sha256,pinned_submission_sha256=pinned_submission_sha256,
        resolve_external_evaluator=resolve_external_evaluator)
    if stop_lease() is not True:
        raise PermissionError("preview_research_intake_stop_lease_lost")
    return (request,raw) if request is not None else None


def prepare_from_stopped_profile(snapshot, key, **protected):
    """Read only: return the existing request metadata, not an authority grant."""
    result=_read_approved_proposal(snapshot,key,**protected)
    return result[0] if result is not None else None


def scoped_forward_origin(snapshot, key, *, independent_comparison_sha256, **protected):
    """Compose the exact finished-stop proposal with a protected comparison pin.

    Returns request, origin and composite manifest for protected enrollment.
    Still requires normal signer/ledger approval before any measurement.
    """
    result=_read_approved_proposal(snapshot,key,**protected)
    if result is None:
        return None
    request,raw=result
    pin=protected["pinned_submission_sha256"]
    manifest=scoped_research_manifest(request,pinned_submission_sha256=pin,
                                     comparison_manifest_sha256=independent_comparison_sha256)
    if protected["stop_lease"]() is not True:
        raise PermissionError("preview_research_intake_stop_lease_lost")
    return request,_ScopedResearchOrigin(raw,pin,independent_comparison_sha256),manifest
