"""Credential-checked lease and public result channel after evaluator READY."""
from dataclasses import dataclass
import select
import socket
import time

from eva.kernel import canonical
from eva.learning.daily_protected_receipt import COORDS, verify
from eva.learning.daily_verdict_transfer import LIMIT, pack
from first_alternate_model_channel import _receive

ENTRY = "/eva/operator/daily_assessment_entry.py"
MODE = "assess"
MAX_FRAME = LIMIT + 1024


@dataclass(frozen=True)
class Phase:
    request: str
    coordinates: dict
    verdict_key: bytes
    closed: object
    clock: object

    def live(self):
        return (callable(self.closed) and callable(self.clock)
                and self.closed() is True)


def _send(channel, raw):
    if channel.send(raw) != len(raw):
        raise PermissionError("daily_assessment_short_send")


def relay(channel, phase, *, role, pidfd, until):
    """Give no result unless the stopped lease survives every exchange."""
    if type(phase) is not Phase or not phase.live():
        raise PermissionError("daily_assessment_stop_unavailable")
    poll = select.poll()
    poll.register(pidfd, select.POLLIN)
    poll.register(channel, select.POLLIN)
    while True:
        remaining = until - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("daily_assessment_deadline")
        if not phase.live():
            raise PermissionError("daily_assessment_stop_lost")
        events = dict(poll.poll(min(200, max(1, int(remaining * 1000)))))
        if channel.fileno() not in events:
            if pidfd in events:
                raise PermissionError("daily_assessment_no_verdict")
            continue
        row = _receive(channel, role=role, until=until, maximum=MAX_FRAME)
        if not phase.live():
            raise PermissionError("daily_assessment_stop_lost")
        if row == {"op": "closed"}:
            _send(channel, b"closed")
            continue
        if (set(row) != {"op", "receipt", "signature"} or row["op"] != "verdict"
                or type(row["receipt"]) is not str or type(row["signature"]) is not str
                or len(row["signature"]) != 128):
            raise PermissionError("daily_assessment_bad_reply")
        signature = bytes.fromhex(row["signature"])
        raw = row["receipt"].encode("utf-8")
        verify(raw, signature, expected=phase.coordinates, pinned_public_key=phase.verdict_key,
               now=phase.clock())
        transfer = pack(phase.request, raw, signature)
        if len(transfer) > LIMIT or not phase.live() or time.monotonic() >= until:
            raise PermissionError("daily_assessment_release_refused")
        return transfer


class Client:
    def __init__(self, channel):
        self.channel = channel
        channel.settimeout(3)

    def closed(self, _binding):
        _send(self.channel, b'{"op":"closed"}')
        return self.channel.recv(16) == b"closed"

    def verdict(self, transfer):
        import json
        row = json.loads(transfer)
        body = canonical({"op": "verdict", "receipt": row["receipt"],
                          "signature": row["signature"]}).encode()
        if len(body) > MAX_FRAME:
            raise ValueError("daily_assessment_reply_size")
        _send(self.channel, body)
