import asyncio
import concurrent.futures
import os
from pathlib import Path
import time

import pytest

import continuation_lamq as lamq
from launch_ready import _channels
from research_wire_trace import RelayTrace
from wsl_warm_launch import _WarmStage


def test_founder_terminal_is_credentialled_and_lane_specific():
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        sock, peer = _channels()
        with sock, peer:
            pidfd=os.pidfd_open(os.getpid())
            try:
                trace=RelayTrace(maximum=4)
                role=(os.getpid(),os.getuid(),os.getgid())
                worker=pool.submit(lamq.serve,sock,role=role,pidfd=pidfd,until=time.monotonic()+3,
                                   wire_trace=trace,founder_relay=True)
                transport=lamq.Transport(peer,founder_relay=True)
                with pytest.raises(ValueError):
                    asyncio.run(transport.finish("matched_acquisition_stopped"))
                asyncio.run(transport.finish("founder_evidence_ready"))
                assert worker.result(3)=="founder_evidence_ready"
                assert trace.receipt()["count"]==0
                with pytest.raises(ValueError):
                    asyncio.run(lamq.Transport(peer).finish("founder_evidence_ready"))
            finally:
                os.close(pidfd)


def test_new_founder_mounts_only_disposable_inputs(monkeypatch):
    stage=_WarmStage(Path("/fixed/eva"),Path("/fixed/python"),Path("/fixed/python/bin/python"),
            Path("/fixed/deps"),101,101,Path("/fixed/private"),Path("/fixed/warm"),
            Path("/fixed/trust"),120)
    monkeypatch.setattr("wsl_warm_launch._trusted_path",lambda path,**_:str(path))
    monkeypatch.setattr("eva.perception.file_access._linux_mounts",lambda _:{"fixture"})
    object.__setattr__(stage,"_passed",True)
    new=stage.founder(Path("/fixed/founder-input"),Path("/fixed/founder"),102,102,relay=True).command
    assert new[-1]=="founder-relay" and "--unshare-net" in new
    assert not {"/fixed/private","/fixed/warm","/fixed/trust","/operator-private"}.intersection(new)
    assert new[new.index("/trial")-2]=="--bind" and new[new.index("/founder")-2]=="--ro-bind"
    assert not stage._passed
    object.__setattr__(stage,"_passed",True)
    old=stage.founder(Path("/fixed/founder-input"),Path("/fixed/founder"),102,102).command
    assert old[-1]=="founder" and "--unshare-net" not in old


def test_transfer_only_uses_the_matching_provenance_branch(monkeypatch):
    from founder_runtime import _transfer_ready
    from eva.learning import research_submission
    import method_handoff

    store = object()
    monkeypatch.setattr(method_handoff, "preparation_coordinates",
                        lambda got: {"items": [{"legacy": True}]} if got is store else None)
    monkeypatch.setattr(research_submission, "has_valid_local_submission", lambda got: False)
    assert _transfer_ready(store, independent_relay=False)
    assert not _transfer_ready(store, independent_relay=True)
    monkeypatch.setattr(method_handoff, "preparation_coordinates", lambda got: {"items": []})
    monkeypatch.setattr(research_submission, "has_valid_local_submission", lambda got: got is store)
    assert not _transfer_ready(store, independent_relay=False)
    assert _transfer_ready(store, independent_relay=True)
