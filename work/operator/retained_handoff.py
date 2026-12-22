"""Private cold launch handoff; verified native issuance cannot be fabricated by EVA."""
from dataclasses import asdict
from hashlib import sha256
import json
import os

from eva.kernel import canonical
from eva.learning.independent_method_outcome_receipt import (
    ExpectedOutcome, MAX_RECEIPT_BYTES, _authority_shape, _expected_shape,
)
from eva.learning.method_lifecycle import _hex
from eva.learning.preview_commit_corroboration import _publish_closed_install
from eva.learning.preview_retained_snapshot import _NAME, _load_supervised_retained_file
from evaluator_ledger import Ledger


def _publish_operator_handoff(*, ledger, coordinates, profile_fd, retained_fd,
                              pinned_file, clean_stopped, claim, review, current_evaluator,
                              resolve_coordinates=None):
    """Run under supervisor's exclusive stopped-profile lease through publication.

    The protected supervisor, not the runtime, owns and independently verifies
    lease state and supplies all coordinates/fds. Only the immutable file FD and
    its digest are returned; no key or private directory crosses into cold EVA.
    """
    if (type(ledger) is not Ledger or type(coordinates) is not tuple or len(coordinates) != 4
            or not all(_hex(v) for v in coordinates)
            or not callable(clean_stopped) or not callable(current_evaluator)):
        raise ValueError("invalid protected operator handoff")
    if clean_stopped() is not True:
        raise PermissionError("no protected stopped-profile lease")
    recorded = ledger.read_native_current(coordinates)
    if recorded is None:
        raise PermissionError("no active independent native issuance")
    projection, raw, sig = recorded
    if type(projection) is not bytes or not 1 <= len(projection) <= MAX_RECEIPT_BYTES:
        raise PermissionError("invalid native projection")
    outcome = ExpectedOutcome(**json.loads(projection))
    if (not _expected_shape(outcome) or canonical(asdict(outcome)).encode() != projection
            or outcome.comparison_evidence_manifest_sha256 != coordinates[2]):
        raise PermissionError("native projection does not match trial")

    def current(expected):
        if expected != outcome or clean_stopped() is not True or ledger.read_native_current(coordinates) != recorded:
            return None
        role = current_evaluator(expected)
        if not _authority_shape(role) or sha256(role.public_key).hexdigest() != coordinates[3]:
            return None
        return role

    if current(outcome) is None:
        raise PermissionError("independent issuance no longer current")
    pin = _publish_closed_install(
        profile_fd, retained_fd, pinned_file=pinned_file, clean_stopped=clean_stopped,
        claim=claim, review=review, expected=outcome, issued=(raw, sig),
        current_evaluator=current, resolve_coordinates=resolve_coordinates)
    file_fd = os.open(_NAME, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK,
                      dir_fd=retained_fd)
    try:
        entry = _load_supervised_retained_file(file_fd, pin, operator_uid=os.fstat(retained_fd).st_uid)
        if ((entry.expected, entry.raw, entry.signature) != (outcome, raw, sig)
                or current(outcome) is None):
            raise PermissionError("protected handoff changed after publish")
        return file_fd, pin
    except BaseException:
        os.close(file_fd)
        raise
