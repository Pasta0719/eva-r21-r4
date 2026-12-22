"""Host-only cold launch review probes; neither WSL acceptance nor growth."""
import asyncio
import os
import socket
import subprocess
import threading
import time

import pytest

import continuation_lamq as relay
from supervise_phase import _supervise_phase


def _args(tmp_path):
    py = "/usr/bin/python3"
    return dict(argv=(py,"/eva/operator/wsl_cold_entry.py","research","{}","f"*64,"20"),
                role_executable=py,home="/",uid=65533,gid=65533,isolated=True,deadline=40,
                continuation_model=True,receipt_fd=os.open(tmp_path/"proof",os.O_RDONLY))


def test_cold_relay_requires_current_authority_and_exact_isolated_readonly_descriptor(tmp_path,monkeypatch):
    (tmp_path/"proof").write_text("not interpreted")
    args=_args(tmp_path)
    monkeypatch.setattr(subprocess,"Popen",lambda *a,**k:pytest.fail("preflight should refuse before process launch"))
    try:
        with pytest.raises(PermissionError,match="authority_required"):
            _supervise_phase(**args)
        with pytest.raises(PermissionError,match="authority_required"):
            _supervise_phase(**args,cold_live=lambda:False)
        with pytest.raises(PermissionError,match="isolated_cognition_role"):
            _supervise_phase(**{**args,"isolated":False},cold_live=lambda:True)
        with pytest.raises(PermissionError,match="isolated_cognition_role"):
            _supervise_phase(**{**args,"receipt_fd":None},cold_live=lambda:True)
        with pytest.raises(PermissionError,match="authority_required"):
            _supervise_phase(**{**args,"argv":("/usr/bin/python3","/eva/operator/wsl_evaluator_entry.py",
                              "continue-cognition","{}","20")},cold_live=lambda:True)
        with (tmp_path/"proof").open("r+") as f:
            with pytest.raises(PermissionError,match="bad_phase_file"):
                _supervise_phase(**{**args,"receipt_fd":f.fileno()},cold_live=lambda:True)
    finally:
        os.close(args["receipt_fd"])


def _use_relay(*, cold_live, frames, expected_frames, expected_failure=None):
    # Use the real credential-verifying wire with a separate thread. Source
    # death is represented by an open, non-signalling pipe (no native role).
    with _sockets() as pair:
        host,child=pair
        host.setsockopt(socket.SOL_SOCKET,socket.SO_PASSCRED,1)
        child.settimeout(3)
        r,w=os.pipe()
        result=[]
        def serve():
            try:
                result.append(relay.serve(host,role=(os.getpid(),os.getuid(),os.getgid()),
                                          pidfd=r,until=time.monotonic()+3,
                                          **({"cold_live":cold_live} if cold_live is not None else {})))
            except Exception as e:
                result.append(e)
            finally:
                host.shutdown(socket.SHUT_RDWR)
        thread=threading.Thread(target=serve)
        try:
            thread.start()
            for request, response in zip(frames,expected_frames,strict=True):
                child.sendall(request)
                assert child.recv(128)==response
            thread.join(4)
            assert not thread.is_alive()
            if expected_failure:
                assert isinstance(result[0],PermissionError)
                assert expected_failure in str(result[0])
            else:
                assert result==["matched_acquisition_stopped"]
        finally:
            os.close(w)
            os.close(r)


from contextlib import contextmanager

@contextmanager
def _sockets():
    a,b=socket.socketpair(type=socket.SOCK_SEQPACKET)
    with a,b:
        yield a,b


def test_bounded_close_and_revoked_authority_fail_closed():
    done=relay.DONE+b"matched_acquisition_stopped"
    _use_relay(cold_live=lambda:True,frames=[done],expected_frames=[relay.ACK])
    _use_relay(cold_live=lambda:False,frames=[done],
               expected_frames=[b""],expected_failure="authority_changed")
    _use_relay(cold_live=None,frames=[relay.COLD_CHECK],expected_frames=[b""],
               expected_failure="model_request_refused")



def test_live_authority_during_an_inflight_model_transport_and_revocation():
    with _sockets() as (host,child), _sockets() as (_, model):
        host.setsockopt(socket.SOL_SOCKET,socket.SO_PASSCRED,1)
        child.settimeout(2)
        read,write=os.pipe()
        permitted=True
        try:
            with relay.serve_cold_authority(host,role=(os.getpid(),os.getuid(),os.getgid()),
                    pidfd=read,until=time.monotonic()+5,lookup=lambda:permitted) as verified:
                async def ordinary_checks():
                    nonlocal permitted
                    transport=relay.Transport(model)
                    # An outstanding inference owns this lock and connection.
                    # The dedicated live-authority probe must still succeed.
                    async with transport.lock:
                        assert relay.cold_authority_current(child)
                        permitted=False
                        assert not relay.cold_authority_current(child)
                asyncio.run(ordinary_checks())
                assert not verified()
        finally:
            os.close(read)
            os.close(write)


def test_namespace_display_uid_is_never_a_substitute_for_host_descriptor_pin():
    from wsl_cold_entry import _namespace_uid
    assert _namespace_uid(1400,"1401 1401 1\n",65534)==65534
    assert _namespace_uid(1401,"1401 1401 1\n",65534)==1401
    assert _namespace_uid(0,"0 0 4294967295\n",65534)==0


def test_initial_single_method_preflight_rejects_permanently_unreachable_component_scope(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace
    import first_alternate_sequence
    import research_cold_handoff as handoff
    import supervise_phase
    import wsl_preview
    from eva.kernel import canonical,digest,uid
    from prospective_scope_index import DOMAIN

    probes=[]
    monkeypatch.setattr(first_alternate_sequence,"_require_existing_lock",lambda *_:None)
    monkeypatch.setattr(wsl_preview,"_trusted_path",lambda path:path)
    monkeypatch.setattr(wsl_preview,"_idle",lambda *_:True)
    monkeypatch.setattr(supervise_phase,"_supervise_phase",lambda **values:probes.append(values))
    warm=SimpleNamespace(_argv=lambda mode:("/usr/bin/bwrap",
                          "/eva/operator/wsl_evaluator_entry.py",mode),package_root=Path("/eva"))
    cfg=dict(cold_seconds=60,python="/usr/bin/python3",evaluator_uid=601,founder_uid=602,cold_uid=603,cold_gid=603)
    leaf=dict(task_scope=digest("real next"),training=digest("training"),
              blind=digest("isolated blind"),reservation=digest("reservation"))
    index=dict(format=DOMAIN,owner=uid(),plan=digest("candidate"),components=[digest("foreign component")],
               entries=[leaf])
    monkeypatch.setattr(handoff,"_index",lambda _:canonical(index).encode())

    def scope():
        return SimpleNamespace(owner=index["owner"],plan_sha256=index["plan"],
                               applicability_sha256=digest(index))

    with pytest.raises(PermissionError,match="requires_single_method"):
        handoff.preflight_before_a(cfg,warm,scope=scope(),live=lambda:{"stopped":True},lock_fd=9)
    index["components"]=[]
    assert handoff.preflight_before_a(cfg,warm,scope=scope(),live=lambda:{"stopped":True},lock_fd=9).index
    assert all(r["isolated"] and r["uid"]==603 and r["argv"][-1]=="research-probe" and
               "receipt_fd" not in r and "authority_lookup" not in r for r in probes)
