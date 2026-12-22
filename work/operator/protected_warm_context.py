"""Build the inspection side of warm startup without signer or ledger custody."""
import socket
from eva.learning.external_outcome_request import PreparedRequest
from eva.learning.forward_assay_witness import ForwardAssayContext, _HostedAdoption, _OutcomeIntake
from eva.learning.independent_method_outcome_receipt import _hex
from protected_projection_channel import protected_intake_callbacks


def build_context(*, request, nonce, manifest, commitment_signature,
                  resolve_evaluator, claim_remote, current_remote, endpoint,
                  timeout_seconds):
    """The caller is a protected inspector, not the EVA model-facing process.

    Claims must be backed by the protected evaluator's live one-use ledger.
    This adapter neither runs a worker nor authorizes the pending installation.
    The socket is a single-use, inherited endpoint supplied by the supervisor.
    """
    if (type(request) is not PreparedRequest or not _hex(nonce) or not _hex(manifest)
            or type(commitment_signature) is not bytes or len(commitment_signature) != 64
            or type(timeout_seconds) is not int or not 1 <= timeout_seconds <= 60
            or type(endpoint) is not socket.socket
            or not all(callable(f) for f in (resolve_evaluator, claim_remote, current_remote))):
        raise PermissionError("preview_invalid_protected_warm_context")
    expected, read_wire = protected_intake_callbacks(endpoint, manifest=manifest,
                                                  resolve_evaluator=resolve_evaluator)

    endpoint.settimeout(timeout_seconds)

    async def receive(item, challenge):
        if item is request and challenge == nonce:
            return await read_wire(item, challenge)
        return None

    def claim(item, challenge):
        if item is request and challenge == nonce:
            return claim_remote(item, challenge)
        return None

    def current(scope, challenge):
        if scope == request.scope and challenge == nonce:
            return current_remote(scope, challenge)
        return None

    intake = _OutcomeIntake(manifest, commitment_signature, expected, receive, timeout_seconds)
    return ForwardAssayContext(request, nonce, resolve_evaluator, claim, current,
                               outcome_intake=intake, hosted_adoption=_HostedAdoption(request))
