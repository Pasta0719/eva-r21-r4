"""Actual credentialed IPC; a fixture supplies the external stop state."""
import os
from pathlib import Path
from threading import Thread
import time
from uuid import uuid4

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import pytest

from daily_assessment_channel import Client, Phase, relay
from daily_assessment_entry import run
from eva.kernel import digest
from eva.learning.daily_protected_receipt import DOMAIN, canonical_receipt
from eva.learning.daily_verdict_transfer import pack
from launch_ready import _channels


def _setup():
    signer = Ed25519PrivateKey.generate()
    now = int(time.time())
    coords = {k: digest(k) for k in ("trial", "scope", "parent", "candidate", "inventory")}
    coords.update(owner=str(uuid4()), epoch=0, baseline=None)
    body = canonical_receipt({**coords, "format": "eva-daily-protected-assessment/1",
        "experiment": str(uuid4()), "decision": "passed", "holdout_passed": True,
        "prior_capabilities_preserved": True}, coords, issued=now, expires=now+300)
    return signer, now, coords, body


@pytest.mark.skipif(not hasattr(os, "pidfd_open"), reason="Linux authenticated socket and pidfd")
@pytest.mark.parametrize("mode", ["accept", "lease-lost", "bad-signature"])
def test_native_assessment_ipc(mode):
    signer, now, coords, raw = _setup()
    request = digest("request")
    signature = signer.sign(DOMAIN + raw) if mode != "bad-signature" else bytes(64)
    wire = pack(request, raw, signature)
    observed = []
    live = [True]

    def child(socket):
        client = Client(socket)
        observed.append(client.closed(None))
        if mode == "lease-lost":
            live[0] = False
        client.verdict(wire)

    parent, peer = _channels()
    pidfd = os.pidfd_open(os.getpid())
    try:
        with parent, peer:
            thread = Thread(target=child, args=(peer,), daemon=True)
            thread.start()
            phase = Phase(request, coords, signer.public_key().public_bytes_raw(), lambda: live[0], lambda: now)
            params = dict(role=(os.getpid(), os.getuid(), os.getgid()), pidfd=pidfd, until=time.monotonic()+5)
            if mode == "accept":
                assert relay(parent, phase, **params) == wire
            else:
                with pytest.raises(PermissionError, match="stop_lost|receipt_refused"):
                    relay(parent, phase, **params)
            thread.join(4)
            assert observed == [True] and not thread.is_alive()
    finally:
        os.close(pidfd)


def test_no_private_input_is_opened_without_live_stop(monkeypatch):
    monkeypatch.setattr(Client, "__init__", lambda self, _: None)
    monkeypatch.setattr(Client, "closed", lambda self, _: False)
    def read(*_):
        pytest.fail("opened private input before checking stop lease")
    monkeypatch.setattr(Path, "open", read)
    with pytest.raises(PermissionError, match="stop_unavailable"):
        run(None, Path("/unavailable"), Path("/private"), Path("/vault"))
