import os
from pathlib import Path
import socket
import sys
from time import monotonic

import pytest

from authority_channel import _receive_pending
from eva.kernel import canonical, uid
from research_birth_report import checked_birth
from supervise_phase import _supervise_phase


@pytest.mark.parametrize("problem", ["key", "sender", "profile"])
def test_birth_channel_refuses_unbound_report(problem):
    from hashlib import sha256

    public = b"a" * 32
    row = {"owner": uid(), "revision": uid(), "public_sha256": sha256(public).hexdigest(),
           "profile": {"root": [1, 2], "db": [1, False if problem == "profile" else 3]}}
    raw = canonical(row).encode()
    if problem == "key":
        public = b"b" * 32
    parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    with parent, child:
        parent.setsockopt(socket.SOL_SOCKET, socket.SO_PASSCRED, 1)
        child.send(raw)
        with pytest.raises(PermissionError):
            _receive_pending(parent, role=(os.getpid()+int(problem=="sender"),os.getuid(),os.getgid()),
                             until=monotonic()+1, birth_public=public)


def test_fresh_initializer_preserves_initial_store_revision(tmp_path):
    import cryptography
    from eva.learning.local_custodian_trust import current_local_custodian
    from eva.memory import Store
    from research_birth_report import coordinates

    if os.getuid() <= 0 or os.getgid() <= 0:
        pytest.skip("requires existing unprivileged test role")
    root = Path(__file__).resolve().parents[1]
    profile, sources = (tmp_path / n for n in ("identity", "founder-sources"))
    profile.mkdir(mode=0o700)
    sources.mkdir(mode=0o700)
    public = b"p" * 32
    executable = str(Path(sys.executable).resolve())
    report = _supervise_phase(
        argv=(executable, "-I", "-S", "-B", str(root / "work/operator/initialize_disposable.py"),
              str(profile), str(Path(cryptography.__file__).resolve().parents[1]), str(sources), public.hex()),
        role_executable=executable, home="/", uid=os.getuid(), gid=os.getgid(),
        isolated=False, deadline=12, birth_public=public)
    assert checked_birth(canonical(report).encode(), public) == report
    assert coordinates(profile, uid=os.getuid()) == report["profile"]
    store = Store(profile / "eva.sqlite")
    try:
        with store.transaction():
            assert current_local_custodian(store).revision == report["revision"]
            assert store.identity()["id"] == report["owner"]
    finally:
        store.close()
    assert (sources / "sources.json").is_file()


@pytest.mark.parametrize("bad", ("none", "key", "founder", "destination", "receipt"))
def test_stopped_transfer_binds_exact_birth_to_destination(tmp_path, monkeypatch, bad):
    import hashlib
    import deployment_material
    import wsl_warm_launch
    from eva.kernel import digest
    from research_birth_report import read_transferred_birth

    cfg = {"state": tmp_path/"state", "trust": tmp_path/"trust"}
    for folder in cfg.values():
        folder.mkdir()
    public = bytes(range(32))
    (cfg["trust"]/"custodian.pub").write_bytes(public if bad != "key" else b"x"*32)
    source = {"root": [1, 2], "db": [1, 3]}
    target = {"root": [1, 4], "db": [1, 5]}
    birth = {"owner": uid(), "revision": uid(), "public_sha256": hashlib.sha256(public).hexdigest(),
             "profile": source}
    (cfg["state"]/"research-birth.json").write_text(canonical(birth))
    transfer = {"birth_sha256": digest(birth) if bad != "receipt" else "0"*64,
                "warm": target, "copied_sha256": "a"*64}
    (cfg["state"]/"research-birth-transfer.json").write_text(canonical(transfer))
    monkeypatch.setattr(wsl_warm_launch, "_trusted_path", lambda path: path)
    monkeypatch.setattr(deployment_material, "_file_bytes", lambda path, **_: path.read_bytes())
    if bad == "none":
        assert read_transferred_birth(cfg, founder_pin=source, warm_pin=target) == birth
    else:
        with pytest.raises(PermissionError):
            read_transferred_birth(cfg, founder_pin=target if bad=="founder" else source,
                                   warm_pin=source if bad=="destination" else target)
