"""Private operator subprocess frames, never a network listener or model tool."""
import os
from pathlib import Path
from queue import Empty, Queue
import struct
import subprocess
from threading import Thread
import time

from .daily_nomination_transfer import LIMIT as NOMINATION_LIMIT
from .daily_verdict_transfer import LIMIT as VERDICT_LIMIT

_HEADER = struct.Struct(">I")
_HELLO = b"EVA-DAILY-OPERATOR/1"
_QUERY = b"stopped?"
_OK = b"stopped"
_VERDICT = b"verdict:"
DISTRO = "EVA-Daily-Independent"
PROGRAM = "/opt/eva-daily-evaluator/work/operator/wsl_preview.py"
PYTHON = "/opt/eva-daily-runtime/bin/python3.12"
WALL_SECONDS = 330


def send(stream, body):
    if type(body) is not bytes or not 0 < len(body) <= NOMINATION_LIMIT:
        raise ValueError("daily_operator_frame_invalid")
    frame = _HEADER.pack(len(body)) + body
    if stream.write(frame) != len(frame):
        raise OSError("daily_operator_short_write")
    stream.flush()


def read(stream, maximum):
    def exactly(length):
        out = bytearray()
        while len(out) < length:
            data = stream.read(length - len(out))
            if not data:
                raise EOFError("daily_operator_pipe_closed")
            out.extend(data)
        return bytes(out)
    count, = _HEADER.unpack(exactly(_HEADER.size))
    if not 0 < count <= maximum:
        raise ValueError("daily_operator_frame_size")
    return exactly(count)


def deadline_io(operation, deadline):
    """Bound calls on redirected pipes on both Windows and Linux."""
    result = Queue(maxsize=1)
    def call():
        try:
            result.put((True, operation()))
        except Exception as exc:
            result.put((False, exc))
    if deadline <= time.monotonic():
        raise TimeoutError("daily_operator_timeout")
    Thread(target=call, daemon=True).start()
    try:
        ok, value = result.get(timeout=max(0, deadline-time.monotonic()))
    except Empty as exc:
        raise TimeoutError("daily_operator_timeout") from exc
    if not ok:
        raise value
    return value


def exchange(proc, nomination, stopped, *, deadline):
    def write(body):
        deadline_io(lambda: send(proc.stdin, body), deadline)

    def await_frame():
        return deadline_io(lambda: read(proc.stdout, VERDICT_LIMIT + len(_VERDICT)), deadline)

    if not stopped() or await_frame() != _HELLO or not stopped():
        raise PermissionError("daily_operator_unready")
    write(nomination)
    for _ in range(20000):
        if not stopped():
            raise PermissionError("daily_operator_stop_lost")
        packet = await_frame()
        if not stopped():
            raise PermissionError("daily_operator_stop_lost")
        if packet == _QUERY:
            write(_OK)
            continue
        if not packet.startswith(_VERDICT) or not packet[len(_VERDICT):]:
            raise PermissionError("daily_operator_bad_reply")
        if proc.wait(timeout=max(0, deadline-time.monotonic())) != 0 or not stopped():
            raise PermissionError("daily_operator_partner_failed")
        if deadline_io(lambda: proc.stdout.read(1), deadline):
            raise PermissionError("daily_operator_extra_output")
        return packet[len(_VERDICT):]
    raise RuntimeError("daily_operator_query_limit")


def native_wsl(nomination, stopped):
    """Owner-invoked only, against the reserved disposable evaluator distro."""
    if os.name != "nt":
        raise PermissionError("daily_operator_windows_required")
    from ctypes import create_unicode_buffer, windll
    path = create_unicode_buffer(32768)
    size = windll.kernel32.GetSystemDirectoryW(path, len(path))
    if not 0 < size < len(path):
        raise OSError("daily_operator_system_directory_unavailable")
    executable = Path(path.value) / "wsl.exe"
    argv = (str(executable), "--distribution", DISTRO, "--user", "root", "--exec",
            PYTHON, "-I", "-S", "-B", PROGRAM, "daily-evaluator-assess")
    with subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, shell=False) as proc:
        try:
            return exchange(proc, nomination, stopped, deadline=time.monotonic()+WALL_SECONDS)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=4)


def serve(reader, writer, assess):
    """Used only by the protected supervisor, after its host/custody checks."""
    send(writer, _HELLO)
    wire = deadline_io(lambda: read(reader, NOMINATION_LIMIT), time.monotonic()+10)

    def stopped():
        until = time.monotonic()+2
        try:
            def probe():
                send(writer, _QUERY)
                return read(reader, len(_OK))
            return deadline_io(probe, until) == _OK
        except (OSError, EOFError, ValueError):
            return False

    if not stopped():
        raise PermissionError("daily_operator_stop_unavailable")
    result = assess(wire, stopped)
    if len(result) > VERDICT_LIMIT or not stopped():
        raise PermissionError("daily_operator_release_refused")
    send(writer, _VERDICT + result)
