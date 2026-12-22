"""Bounded host observation of the credential-checked LAMQ relay only."""
from hashlib import sha256

from eva.kernel import digest


MAX_CUSTODY_BYTES = 16 * 1024 * 1024


class RelayTrace:
    """Counts and hashes requests. Optional custody capture is bounded and in-memory.

    The relay's terminal message ends this channel, not the whole trial. Host
    collection must also prove phase retirement and other ingress independently.
    """
    def __init__(self, *, maximum, custody_bytes=0):
        if type(maximum) is not int or maximum <= 0:
            raise ValueError("preview_trace_request_bound")
        if type(custody_bytes) is not int or not 0 <= custody_bytes <= MAX_CUSTODY_BYTES:
            raise ValueError("preview_trace_bad_custody_bound")
        self._custody_left = custody_bytes
        self._custody = [] if custody_bytes else None
        self._raw = None
        self._custody_failed = False
        self._maximum = maximum
        self._count = 0
        self._rolling = digest(["eva-lamq-relay-trace/1"])
        self._pending = None
        self._closing = None
        self._completed_chats = 0

    def opened(self, method, path, body):
        if self._pending is not None or self._closing is not None or self._count >= self._maximum:
            raise PermissionError("preview_trace_request_sequence")
        if self._custody is not None:
            cost = len(body or b"") + 256
            if cost > self._custody_left:
                self._custody.clear()
                self._custody_failed = True
                raise PermissionError("preview_trace_custody_bound")
            self._custody_left -= cost
            self._raw = (method,path,body)
        self._count += 1
        self._pending = [self._count,method,path,len(body or b""),sha256(body or b"").hexdigest()]

    def ended(self, outcome):
        if self._pending is None or outcome not in {"not_forwarded","possibly_forwarded","completed"}:
            raise PermissionError("preview_trace_request_outcome")
        if self._custody is not None:
            self._custody.append((*self._raw,outcome))
            self._raw = None
        self._rolling = digest([self._rolling,self._pending,outcome])
        if self._pending[2] == "/v1/chat/completions" and outcome == "completed":
            self._completed_chats += 1
        self._pending = None

    def terminal(self, status):
        if self._pending is not None or self._closing is not None:
            raise PermissionError("preview_trace_request_sequence")
        self._closing = status

    def receipt(self):
        if self._custody_failed or self._pending is not None or self._closing is None:
            raise PermissionError("preview_trace_not_closed")
        return {"count":self._count,"relay_sha256":digest([self._rolling,self._count,self._closing]),
                "terminal":self._closing}

    def completed_chat(self):
        self.receipt()
        return self._completed_chats > 0

    def take_custody_records(self):
        """One-use, in-memory records for the host, never for a relay peer."""
        proof = self.receipt()
        if self._custody_failed or self._custody is None or not self.completed_chat():
            raise PermissionError("preview_trace_custody_unavailable")
        records = tuple(self._custody)
        if len(records) != proof["count"]:
            raise PermissionError("preview_trace_custody_unavailable")
        self._custody = None
        return records
