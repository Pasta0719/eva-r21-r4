import os
import socket
from uuid import uuid4

import pytest
from authority_channel import _receive_pending
from eva.kernel import canonical, digest
from eva.learning.research_submission import PREFIX
from research_origin_report import checked_report, request
from time import monotonic


def packet():
    row = dict(owner=str(uuid4()), submission_key=PREFIX+digest("proposal"),
               custodian_hex=digest("public key"), trust_revision=str(uuid4()),
               lease=dict(format="eva-preview-warm-stopped/1",profile_dev=1,profile_ino=2,
                          database_dev=1,database_ino=3))
    report = {k: row[k] for k in ("owner","submission_key","trust_revision")}
    report.update(parent=digest("parent"),plan=digest("plan"),epoch=0,
                  submission_sha256=digest("submission"),recovery_era=None)
    return row, report


@pytest.mark.parametrize("case", ("ok","sender","revision","proposal","extra","noncanonical","epoch"))
def test_read_only_report_socket_is_exact(case):
    row, value = packet()
    assert request(canonical(row).encode()) == row
    if case == "revision":
        value["trust_revision"] = str(uuid4())
    elif case == "proposal":
        value["submission_key"] = PREFIX+digest("unexpected")
    elif case == "extra":
        value["approved"] = True
    elif case == "epoch":
        value["epoch"] = False
    raw = canonical(value).encode() + (b" " if case=="noncanonical" else b"")
    parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    with parent, child:
        parent.setsockopt(socket.SOL_SOCKET,socket.SO_PASSCRED,1)
        assert child.send(raw) == len(raw)
        role = (os.getpid()+int(case=="sender"),os.getuid(),os.getgid())
        if case == "ok":
            assert _receive_pending(parent,role=role,until=monotonic()+1,research=row).encode()==raw
            assert child.recv(3)==b"OK"
            assert checked_report(raw,row)==value
        else:
            with pytest.raises(PermissionError):
                _receive_pending(parent,role=role,until=monotonic()+1,research=row)
            child.setblocking(False)
            with pytest.raises(BlockingIOError):
                child.recv(3)
