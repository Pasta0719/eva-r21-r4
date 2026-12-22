"""Protected inspector-only transport; never send this frame to the model.

Neither parsing the frame nor checking its signature authorizes adoption.
The existing inspector must still reconcile the exact local qualification and
check authority/lease again in the live CAS transaction.
"""
import asyncio
from dataclasses import asdict
from hashlib import sha256
import time

from eva.kernel import digest
from eva.learning.external_outcome_request import PreparedRequest
from eva.learning.independent_method_outcome_receipt import (
    ExpectedOutcome, MAX_RECEIPT_BYTES, _authority_shape, _decode_wire,
    _expected_shape, _valid_window, _verify_signed_statement,
)
from eva.learning.protected_outcome_inspection import EvaluatorScope
from outcome_channel import _query, _require_packet

_MAGIC = b"EVAP\x01"
_LIMIT = len(_MAGIC) + 64 + 2 + 2 * MAX_RECEIPT_BYTES + 64


def _pack(coordinates, record):
    nonce, req, _, _ = coordinates
    projection, raw, sig = record
    if (type(projection) is not bytes or type(raw) is not bytes
            or not 1 <= len(projection) <= MAX_RECEIPT_BYTES
            or not 1 <= len(raw) <= MAX_RECEIPT_BYTES
            or type(sig) is not bytes or len(sig) != 64):
        raise ValueError("invalid_native_projection_frame")
    return (_MAGIC + _query(req, nonce) + len(projection).to_bytes(2, "big")
            + projection + raw + sig)


def _unpack(frame, request, nonce, *, manifest, authority):
    try:
        if (type(request) is not PreparedRequest or type(request.scope) is not EvaluatorScope
                or not _authority_shape(authority)
                or sha256(authority.public_key).hexdigest() != request.evaluator_key_sha256
                or authority.revision != request.evaluator_revision
                or request.request_sha256 != digest(["external-typed-outcome-request/1",
                    asdict(request.scope), request.evaluator_key_sha256, request.evaluator_revision])):
            return None
        prefix = _MAGIC + _query(request.request_sha256, nonce)
        if not frame.startswith(prefix) or not len(prefix)+2+64 < len(frame) <= _LIMIT:
            return None
        size = int.from_bytes(frame[len(prefix):len(prefix)+2], "big")
        if not 1 <= size <= MAX_RECEIPT_BYTES:
            return None
        body = frame[len(prefix)+2:]
        projection, raw, sig = body[:size], body[size:-64], body[-64:]
        expected = ExpectedOutcome(**_decode_wire(projection))
        if not _expected_shape(expected) or expected.comparison_evidence_manifest_sha256 != manifest:
            return None
        scope = EvaluatorScope(expected.owner, expected.evaluated_parent, expected.parent_pointer_epoch,
            expected.custody_recovery_era, expected.custodian_trust_revision, expected.study_protocol_id,
            expected.protocol_precommit, expected.evaluator_policy_sha256, expected.plan_hash,
            expected.applicability_sha256, expected.source_manifest_ref)
        if scope != request.scope:
            return None
        payload = _decode_wire(raw)
        issued, expires = payload["issued_at"], payload["expires_at"]
        if (not _valid_window(issued, expires) or not issued <= int(time.time()) < expires
                or not _verify_signed_statement(raw, sig, expected, authority, issued, expires)):
            return None
        return expected, (raw, sig)
    except (AttributeError, KeyError, ValueError, TypeError):
        return None


def serve_projection_once(sock, *, coordinates, ledger, current):
    nonce, request_hash, _, _ = coordinates
    with sock:
        _require_packet(sock)
        if sock.recv(65) != _query(request_hash, nonce) or current() is not True:
            return
        record = ledger.read_native_current(coordinates)
        if record is not None and current() is True and ledger.read_native_current(coordinates) == record:
            sock.sendall(_pack(coordinates, record))


def protected_intake_callbacks(sock, *, manifest, resolve_evaluator):
    """Callbacks for protected host's _OutcomeIntake; no ledger/key mount."""
    _require_packet(sock)
    context = None

    def expected():
        if context is None:
            return None
        scope, authority, projected = context
        return projected if resolve_evaluator(scope) == authority else None

    async def receive(request, nonce):
        nonlocal context
        context = None
        authority = resolve_evaluator(request.scope)
        if not _authority_shape(authority):
            sock.close()
            return None

        def exchange():
            with sock:
                sock.sendall(_query(request.request_sha256, nonce))
                return sock.recv(_LIMIT + 1)

        frame = await asyncio.to_thread(exchange)
        item = _unpack(frame, request, nonce, manifest=manifest, authority=authority)
        if item is None or resolve_evaluator(request.scope) != authority:
            return None
        projected, wire = item
        context = (request.scope, authority, projected)
        return wire

    return expected, receive
