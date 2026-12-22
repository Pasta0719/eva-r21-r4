"""Bind existing launch trust to the operator's original prospective trial."""
import asyncio
import socket

from eva.learning.forward_assay_witness import ForwardAssayContext, _HostedAdoption, _OutcomeIntake
from protected_projection_channel import protected_intake_callbacks, serve_projection_once
from receipt_signing import _sign_current_native_outcome


def _warm_operator_context(*, request, nonce, manifest, commitment_signature,
                           authority, resolve_evaluator, signing_key, ledger, research_origin=None):
    """Only the protected operator constructs this for a pre-registered trial.

    No wire or profile-database input supplies signing key, evidence or scope.
    The raw signed outcome remains in the existing private ledger after exit.
    """
    coordinates = (nonce, request.request_sha256, manifest, request.evaluator_key_sha256)
    take_native = None
    expected_after_receive = None
    finished = False

    def authoritative():
        return resolve_evaluator(request.scope) == authority

    def capture_sink(take):
        nonlocal take_native
        if take_native is not None or not callable(take) or not authoritative():
            return False
        take_native = take
        return True

    def claim(item, challenge):
        if item is request and challenge == nonce and authoritative():
            reservation = ledger.claim(*coordinates)
            if reservation == coordinates and ledger.begin_measurement(*coordinates) and authoritative():
                return reservation
        return None

    def current(scope, challenge):
        if scope == request.scope and challenge == nonce and authoritative():
            return ledger.current(*coordinates)
        return None

    async def receive(item, challenge):
        nonlocal expected_after_receive, finished
        if (finished or item is not request or challenge != nonce or not authoritative()
                or take_native is None or ledger.current(*coordinates) != coordinates):
            return None
        finished = True
        expected = take_native()
        if expected is None:
            return None
        frame = _sign_current_native_outcome(
            request, expected, authority, signing_key, coordinates, ledger)
        if frame is None:
            return None
        left, right = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        with left, right:
            expected_from_frame, read = protected_intake_callbacks(
                left, manifest=manifest, resolve_evaluator=resolve_evaluator)
            result, _ = await asyncio.gather(read(item, challenge), asyncio.to_thread(
                serve_projection_once, right, coordinates=coordinates, ledger=ledger,
                current=lambda: authoritative() and ledger.current(*coordinates) == coordinates))
            if result != frame or expected_from_frame() != expected or not authoritative():
                return None
            expected_after_receive = expected_from_frame
            return result

    def inspected_projection():
        return expected_after_receive() if expected_after_receive is not None else None

    def complete_nonadoption(item, challenge, qualification, observation, decision):
        from eva.kernel import digest
        from eva.learning.method_lifecycle import _hex
        from eva.learning.qualified_method_admission import QUALIFICATION
        from eva.learning.prospective_method_admission import RESULT_PREFIX
        if (finished or item is not request or challenge!=nonce or not authoritative()
                or not _hex(decision) or type(qualification) is not str or type(observation) is not str
                or not qualification.startswith(QUALIFICATION) or not observation.startswith(RESULT_PREFIX)
                or not _hex(qualification.removeprefix(QUALIFICATION))
                or not _hex(observation.removeprefix(RESULT_PREFIX))):
            return False
        return ledger.complete_without_issuance(coordinates,qualification=digest(qualification),
                                               observation=digest(observation),decision=decision)

    intake = _OutcomeIntake(manifest, commitment_signature, inspected_projection, receive, 6, complete_nonadoption, research_origin)
    return ForwardAssayContext(request, nonce, resolve_evaluator, claim, current,
                               outcome_intake=intake, hosted_adoption=_HostedAdoption(request),
                               operator_capture_sink=capture_sink)


async def _run_prepared_warm(*, pin, grant, cohort, claim_key, context, deadline, verified_negative=None):
    """Start only the existing standing evaluator on the disposable profile.

    Bootstrap, process authorization and source custody precede this call.
    Returning does not authorize cold startup: the host must reap this phase
    and independently corroborate the committed descendant and signed receipt.
    """
    from dataclasses import replace
    from eva.learning.preview_start import _start_preview
    from eva.learning.standing_method_review import StandingGrant, FirstStandingGrant, ResearchStandingGrant

    if (type(grant) not in {StandingGrant,FirstStandingGrant,ResearchStandingGrant}
            or (grant.forward_assay is not context if type(grant) is ResearchStandingGrant
                else grant.forward_assay is not None)
            or type(context) is not ForwardAssayContext or cohort is None
            or type(deadline) is not int or not 1 <= deadline <= 720):
        raise PermissionError("preview_warm_not_provisioned")
    configured = replace(grant, forward_assay=context)
    app = await _start_preview(pin, standing_grant=configured, operator_cohort=cohort,
                               evaluator_claim=claim_key)
    try:
        async with asyncio.timeout(deadline):
            while True:
                state = app.store.get("operational", claim_key, {})
                if state.get("status") in {"adopted", "rejected", "interrupted", "evaluated_without_adoption"}:
                    if state.get("review") != grant.review_hash:
                        raise PermissionError("preview_warm_claim_changed")
                    if state["status"] == "evaluated_without_adoption" and verified_negative is not None:
                        verified_negative(app.store)
                        return "measured_no_adoption"
                    if state["status"] != "adopted":
                        raise PermissionError("preview_warm_no_independent_adoption")
                    return
                if getattr(app, "_standing_worker_blocked", False):
                    raise PermissionError("preview_warm_worker_attestation_refused")
                await asyncio.sleep(.2)
    finally:
        await app.close()
