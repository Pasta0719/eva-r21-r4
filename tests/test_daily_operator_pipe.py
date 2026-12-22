"""Binary subprocess cross-boundary protocol (real pipes, no WSL assumption)."""
from io import BytesIO
from pathlib import Path
import os
import subprocess
import sys
import time

import pytest

from eva.learning import daily_operator_pipe as pipe


@pytest.mark.parametrize("mode", ["pass", "tamper", "stopped-lost", "failed", "trailing"])
def test_operator_child_protocol(mode):
    script = r"""
from eva.learning.daily_operator_pipe import serve
import sys

def assess(wire, stopped):
    assert wire == b"test-wire" * 7000
    assert stopped()
    if sys.argv[1] == "tamper":
        sys.stdout.buffer.write(b"invalid\n")
        sys.stdout.buffer.flush()
    if sys.argv[1] == "failed":
        raise SystemExit(3)
    return b"opaque"

serve(sys.stdin.buffer, sys.stdout.buffer, assess)
if sys.argv[1] == "trailing":
    sys.stdout.buffer.write(b"+")
"""
    import eva
    source = str(Path(eva.__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": source + os.pathsep + os.environ.get("PYTHONPATH", "")}
    command = [sys.executable, "-c", script, mode]
    with subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL) as child:
        checks = []
        def stop():
            checks.append(True)
            return mode != "stopped-lost" or len(checks) < 5
        try:
            kwargs = dict(deadline=time.monotonic()+12)
            if mode == "pass":
                assert pipe.exchange(child, b"test-wire" * 7000, stop, **kwargs) == b"opaque"
                assert len(checks) >= 6
            else:
                with pytest.raises((OSError, ValueError, EOFError)):
                    pipe.exchange(child, b"test-wire" * 7000, stop, **kwargs)
        finally:
            if child.poll() is None:
                child.kill()


def test_bad_frame_lengths_rejected():
    for raw in (b"", b"\0\0\0\0", b"\0\0\1\0", b"\0\0\0\x05abcd"):
        with pytest.raises((ValueError, EOFError)):
            pipe.read(BytesIO(raw), 16)
