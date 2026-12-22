"""One receipt over an exclusive, supervisor-inherited AF_UNIX socketpair.

Opening or authenticating an endpoint belongs to the WSL supervisor. Never
connect a caller-specified address or expose this service from a public socket.
"""
import asyncio
import socket

from eva.learning.forward_assay_witness import _receipt_frame
from eva.learning.independent_method_outcome_receipt import MAX_RECEIPT_BYTES
from eva.learning.method_lifecycle import _hex

_LIMIT = MAX_RECEIPT_BYTES + 64


def _query(request_hash, nonce):
    if not _hex(request_hash) or not _hex(nonce):
        raise ValueError("invalid_preview_receipt_query")
    return bytes.fromhex(request_hash + nonce)


def _require_packet(sock):
    if (type(sock) is not socket.socket or sock.family != socket.AF_UNIX
            or sock.getsockopt(socket.SOL_SOCKET, socket.SO_TYPE) != socket.SOCK_SEQPACKET):
        raise ValueError("preview_packet_socket_required")
    sock.getpeername()
    sock.settimeout(3)


def serve_once(sock, *, coordinates, ledger):
    nonce, request_hash, _, _ = coordinates
    with sock:
        _require_packet(sock)
        if sock.recv(65) != _query(request_hash, nonce):
            return
        frame = ledger.read_current(coordinates)
        if frame is not None:
            raw, signature = _receipt_frame(frame)
            sock.sendall(raw + signature)


def receiver(sock):
    _require_packet(sock)

    async def receive(request, nonce):
        def exchange():
            with sock:
                sock.sendall(_query(request.request_sha256, nonce))
                frame = sock.recv(_LIMIT + 1)
                if not 64 < len(frame) <= _LIMIT:
                    return None
                return _receipt_frame((frame[:-64], frame[-64:]))
        return await asyncio.to_thread(exchange)

    return receive
