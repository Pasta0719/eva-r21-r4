"""Native custody intake from the exact stopped provenance, not an injected report."""
import os
from dataclasses import dataclass
from collections.abc import Callable

from deployment_material import _data_json, _file_bytes
from enrollment_entry import _check_research_draft, _RESEARCH_V3
from eva.kernel import canonical
from research_origin_intake_host import read_stopped_report
from research_v3_custody_phase import approve_native_draft
from wsl_warm_launch import _trusted_path


@dataclass(frozen=True)
class ApprovedStoppedCandidate:
    approval: bytes
    stopped_lookup: Callable
    read_stopped_report: Callable
    pinned_custodian: object
    transferred_birth: Callable | None = None
    exposure_pin: str | None = None


def approve_stopped_candidate(cfg, warm, *, lock_fd, pinned_trust_revision, pinned_owner=None,
                              transferred_birth=None):
    """Pass the already staged independent request through readback and custody.

    No entry point derives the reference corpus, revision authorization or
    approval from the candidate. This bridge runs the isolated origin reader
    once. Rechecks compare the original stopped inode+stamp and exact public
    files, not a second process reading a mutable DB inside each callback.
    """
    from eva.learning.qualified_method_admission import _official_recovery_era
    from first_alternate_sequence import _require_existing_lock
    from wsl_preview import _check_warm_pin, _idle, _research_stopped_lease, _role_uids

    if os.getuid() != 0 or os.geteuid() != 0 or not _official_recovery_era(pinned_trust_revision):
        raise PermissionError("preview_native_approval_requires_pinned_custody")
    _require_existing_lock(cfg, lock_fd)
    stopped = _research_stopped_lease(cfg, _check_warm_pin(cfg))
    lease = stopped()
    if type(lease) is not dict or not _idle(*_role_uids(cfg)):
        raise PermissionError("preview_native_approval_requires_clean_stop")
    path = cfg["state"] / "v3-registration" / "draft" / "custody.request.json"
    pub = cfg["trust"] / "custodian.pub"

    def inputs():
        _trusted_path(path, leaf_uid=warm.evaluator_uid)
        _trusted_path(pub)
        return (_file_bytes(path, uid=warm.evaluator_uid, limit=131072, private=True),
                _file_bytes(pub, uid=0, limit=32, private=False))

    initial = inputs()
    row = _data_json(initial[0])
    if (type(row) is not dict or row.get("format") != _RESEARCH_V3
            or canonical(row).encode() != initial[0] or len(initial[1]) != 32):
        raise PermissionError("preview_native_approval_wrong_request")
    _check_research_draft("custody", row)
    if pinned_owner is not None and row["owner"] != pinned_owner:
        raise PermissionError("preview_native_approval_wrong_origin")

    def live_stop():
        _require_existing_lock(cfg, lock_fd)
        return dict(lease) if stopped() == lease and inputs() == initial else None

    report = read_stopped_report(cfg, warm, lock_fd=lock_fd, stopped_lookup=live_stop,
        owner=row["owner"], submission_key=row["submission_key"], trust_revision=pinned_trust_revision)
    if (type(report) is not dict or live_stop() != lease
            or report.get("submission_sha256") != row["pinned_submission_sha256"]
            or report.get("trust_revision") != pinned_trust_revision):
        raise PermissionError("preview_native_approval_origin_changed")

    snapshot = canonical(report).encode()
    def current():
        return _data_json(snapshot) if live_stop() == lease else None

    evidence_pin = None

    def closure(stop, stock, inventory):
        nonlocal evidence_pin
        from research_exposure_join import checked
        pin = checked(cfg, public=initial[1], birth=transferred_birth(), report=stop,
                      stopped_lookup=live_stop, stock=stock, blind_inventory=inventory)
        if evidence_pin is None:
            evidence_pin = pin
        return pin

    # The origin reader consumed its own preflight. The next role gets a
    # separate pass; neither the reader nor the keyless probe can sign.
    warm.preflight()
    approval = approve_native_draft(cfg, warm, lock_fd=lock_fd, stopped_lookup=live_stop,
                                    read_stopped_report=current,
                                    closed_exposure=closure if transferred_birth is not None else None)
    if current() is None:
        raise PermissionError("preview_native_approval_origin_changed")
    from eva.learning.independent_source_custody import Authority
    return ApprovedStoppedCandidate(approval, live_stop, current,
                                    Authority(initial[1],pinned_trust_revision), transferred_birth, evidence_pin)



def approve_transferred_candidate(cfg, warm, *, lock_fd):
    """Deployment entry for a fresh native profile with a witnessed transfer."""
    from first_alternate_sequence import _require_existing_lock
    from research_birth_report import read_transferred_birth
    from wsl_preview import _check_warm_pin, _idle, _role_uids

    _require_existing_lock(cfg, lock_fd)
    if not _idle(*_role_uids(cfg)):
        raise PermissionError("preview_native_approval_requires_clean_stop")
    def current_birth():
        _require_existing_lock(cfg, lock_fd)
        return read_transferred_birth(cfg, founder_pin=_check_warm_pin(cfg, founder=True),
                                      warm_pin=_check_warm_pin(cfg), include_transfer=True)

    birth = current_birth()
    return approve_stopped_candidate(cfg, warm, lock_fd=lock_fd,
                                     pinned_trust_revision=birth["revision"],
                                     pinned_owner=birth["owner"], transferred_birth=current_birth)
