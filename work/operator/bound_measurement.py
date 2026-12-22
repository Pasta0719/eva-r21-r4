"""One trial on a trusted, separately launched evaluator.

This is not a launcher or an authority provider. The evaluator host supplies
the frozen context and the comparator bound to its OWN source and native lab.
The inherited socket supplies only the request hash and one-time nonce.
"""
import asyncio

from outcome_channel import _query, _require_packet
from receipt_signing import _sign_current_native_outcome
from eva.learning.forward_assay_witness import _receipt_frame
from eva.learning.operator_measurement import _expected_observation


async def serve_bound_measurement(sock, *, request, coordinates, ledger, authority,
                                  resolve_evaluator, key, measurement, binding):
    """Read one request. Run one original comparison, never a caller verdict.

    The live admission claim must already exist. Starting comparison spends a
    separate durable one-shot marker, including after a failed measurement.
    """
    nonce, request_hash, manifest, authority_hash = coordinates
    if (request_hash != request.request_sha256 or
            authority_hash != request.evaluator_key_sha256):
        raise PermissionError("bound_measurement_request_changed")

    def current():
        return resolve_evaluator(request.scope) == authority

    with sock:
        _require_packet(sock)
        query = await asyncio.to_thread(sock.recv, 65)
        if query != _query(request_hash, nonce) or not current():
            return
        if not ledger.begin_measurement(*coordinates) or not current():
            return
        # The different process does not send a score or a claimed expected
        # outcome. This callback has no arguments originating from the query.
        native, references = await measurement()
        if not current() or ledger.current(*coordinates) != coordinates:
            return
        result = _expected_observation(request, manifest=manifest, native=native,
                                       references=references, **binding)
        if result is None or not current():
            return
        issued = _sign_current_native_outcome(request, result, authority, key, coordinates, ledger)
        if issued is not None and current() and ledger.read_current(coordinates) == issued:
            raw, signature = _receipt_frame(issued)
            await asyncio.to_thread(sock.sendall, raw + signature)
