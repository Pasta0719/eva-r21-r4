from types import SimpleNamespace

import pytest

import continuation_lamq as relay
from eva.kernel import canonical, digest
from research_wire_trace import RelayTrace


@pytest.mark.parametrize("fault", [None, "connect", "write", "eof"])
def test_relay_observes_actual_bytes_and_never_calls_partial_write_hidden(monkeypatch,fault):
    trace=RelayTrace(maximum=2)
    body=canonical({"model":relay.MODEL,"messages":[],"max_tokens":3}).encode()
    frames=iter([relay.CHAT+body,relay.DONE+b"time_limit"])
    def next_frame(*a):
        return next(frames) if fault!="eof" else next(frames) if not seen else (_ for _ in ()).throw(
            relay.ContinuationChannelError("closed without role terminal"))
    seen=[]
    replies=[]
    class Timer:
        def __init__(self,*a): pass
        def start(self): pass
        def cancel(self): pass
        def join(self): pass
    class Client:
        sock=object()
        def __init__(self,*a,**kw): pass
        def connect(self):
            if fault=="connect": raise OSError()
        def request(self,method,path,*,body,headers):
            seen.append(body)
            if fault=="write": raise OSError()
        def getresponse(self): return SimpleNamespace(status=200,length=0,read1=lambda _:b"")
        def close(self): pass
    monkeypatch.setattr(relay,"_recv",next_frame)
    monkeypatch.setattr(relay,"_reply",lambda sock,data,until:replies.append(data))
    monkeypatch.setattr(relay.http.client,"HTTPConnection",Client)
    monkeypatch.setattr(relay.threading,"Thread",TimerWithKeywords)
    monkeypatch.setattr(relay.threading,"Timer",Timer)
    monkeypatch.setattr(relay,"frames",lambda _:2)
    if fault=="eof":
        with pytest.raises(relay.ContinuationChannelError):
            relay.serve(None,role=(1,2,3),pidfd=4,until=relay.time.monotonic()+10,wire_trace=trace)
        with pytest.raises(PermissionError,match="trace_not_closed"):
            trace.receipt()
        return
    assert relay.serve(None,role=(1,2,3),pidfd=4,until=relay.time.monotonic()+10,wire_trace=trace)=="time_limit"
    expected=RelayTrace(maximum=2)
    expected.opened("POST","/v1/chat/completions",body)
    expected.ended({None:"completed","connect":"not_forwarded","write":"possibly_forwarded"}[fault])
    expected.terminal("time_limit")
    assert trace.receipt()==expected.receipt()
    assert trace.receipt()["count"]==1 and replies[-1]==relay.ACK


class TimerWithKeywords:
    def __init__(self,*a,**kw): pass
    def start(self): pass
    def join(self): pass


def test_trace_distinguishes_token_utility_and_same_size_body():
    def result(path,body):
        x=RelayTrace(maximum=1)
        x.opened("POST",path,body)
        x.ended("completed")
        x.terminal("time_limit")
        return x.receipt()["relay_sha256"]
    assert len({result("/v1/chat/completions",b"aa"),result("/v1/chat/completions",b"ab"),
                result(relay.TOKENIZE_PATH,b"aa")})==3
