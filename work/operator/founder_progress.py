"""Bounded, categorical founder diagnostics; never evidence or authority."""
import os
import queue
import select
import socket
import struct
import sys
import threading
import time

from launch_ready import _CREDS

_CODES = {value.decode("ascii"): value for value in (
    b"reading_sources", b"waiting_for_session_evidence", b"think_length",
    b"think_retry", b"think_timeout", b"think_unavailable", b"think_validation",
    b"think_budget", b"thinking", b"think_finished", b"choosing_method",
    b"waiting_for_model", b"evidence_ready", b"evidence_not_observed",
    b"method_choice_length", b"method_choice_retry", b"method_choice_failed",
    b"session_active", b"waiting_for_resources", b"waiting_for_human",
    b"waiting_for_internal_recovery", b"learning_selecting", b"learning_running",
)}
_MAX_CODE = max(map(len,_CODES.values()))
_MAX_PACKETS = 128


class _ProgressOutput:
    """Discardable progress: an unread stdout cannot block child supervision."""

    def __init__(self, started):
        self._started = started
        self._pending = queue.Queue(maxsize=_MAX_PACKETS + 2)
        self._thread = None
        try:
            fd = os.dup(sys.stdout.fileno())
        except (AttributeError, OSError, ValueError):
            return

        def drain():
            try:
                while (line := self._pending.get()) is not None:
                    os.write(fd, line)
            except OSError:
                pass
            finally:
                os.close(fd)

        thread = threading.Thread(target=drain, daemon=True, name="founder-progress")
        try:
            thread.start()
        except (RuntimeError, OSError):
            os.close(fd)
        else:
            self._thread = thread

    def emit(self, code):
        if self._thread is not None and (code == "started" or code in _CODES):
            elapsed = max(0, int(time.monotonic() - self._started))
            try:
                self._pending.put_nowait(
                    f"EVA_PREVIEW_FOUNDER_PROGRESS {code} elapsed_s={elapsed}\n".encode("ascii"))
            except queue.Full:
                pass

    def close(self, until):
        if self._thread is not None:
            try:
                self._pending.put_nowait(None)
            except queue.Full:
                return
            self._thread.join(timeout=min(0.05, max(0., until - time.monotonic())))


def _reporter(channel):
    """Never wait for diagnostic I/O inside cognition."""
    previous = None
    channel.setblocking(False)

    def report(code):
        nonlocal previous
        raw = _CODES.get(code) if type(code) is str else None
        if raw is not None and raw != previous:
            try:
                if channel.send(raw) == len(raw):
                    previous = raw
            except OSError:
                # A missing or full diagnostic receiver has no control effect.
                pass

    return report


def _receive_progress(channel, *, role, until, emit):
    """Show only immutable codewords from the launch-authenticated role."""
    channel.setblocking(False)
    poll = select.poll()
    poll.register(channel, select.POLLIN)
    previous = None
    for _ in range(_MAX_PACKETS):
        remaining = until - time.monotonic()
        if remaining <= 0 or not poll.poll(max(1, int(remaining*1000))):
            return
        try:
            data, control, flags, _ = channel.recvmsg(_MAX_CODE + 1,
                socket.CMSG_SPACE(_CREDS.size), socket.MSG_CMSG_CLOEXEC)
        except BlockingIOError:
            continue
        for level, kind, raw in control:
            if (level,kind) == (socket.SOL_SOCKET,socket.SCM_RIGHTS):
                for (fd,) in struct.iter_unpack("=i", raw[:len(raw)//4*4]):
                    # Even malformed telemetry must not leave descriptors
                    # open under the supervisor's account.
                    os.close(fd)
        if not data:
            return
        if (flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC) or len(control) != 1
                or control[0][:2] != (socket.SOL_SOCKET,socket.SCM_CREDENTIALS)
                or len(control[0][2]) != _CREDS.size
                or _CREDS.unpack(control[0][2]) != role):
            continue
        code = next((value for value,raw in _CODES.items() if data == raw),None)
        if code is not None and code != previous:
            emit(code)
            previous = code
