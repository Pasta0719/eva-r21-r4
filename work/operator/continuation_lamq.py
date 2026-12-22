"""Fixed local inference relay for a network-isolated, keyless cognition role."""
import asyncio
from contextlib import closing, contextmanager
import http.client
import json
import os
import select
import socket
import struct
import threading
import time

import httpx
from eva.preview_model_transport import MODEL, TEMPLATE_PATH, TOKENIZE_PATH, permitted_utility
from launch_ready import _CREDS
from continuation_limits import frames

MAX_REQUEST = 114688
MAX_RESPONSE = 1048576
GET = b"models"
CHAT = b"chat\0"
UTILITY_FRAMES = {b"template\0": TEMPLATE_PATH, b"tokenize\0": TOKENIZE_PATH}
DONE = b"closed:"
ACK = b"close-received"
COLD_CHECK = b"cold-authority"
COLD_CURRENT = b"cold-current"


class ContinuationChannelError(RuntimeError):
    """Only fixed local diagnostic codes are surfaced by the launcher."""
STOP_STATES = frozenset({"evidence_wait","human_wait","model_unavailable","technical_recovery",
                         "resource_wait","background_disabled","time_limit",
                         "valid_local_research_submission","matched_acquisition_stopped"})
FOUNDER_STOPS = frozenset({"founder_evidence_ready", "founder_evidence_not_observed"})
ENTRY = "/eva/operator/wsl_evaluator_entry.py"
MODE = "continue-cognition"


def _recv(sock, role, until, pidfd):
    poll=select.poll()
    poll.register(sock,select.POLLIN|select.POLLHUP)
    poll.register(pidfd,select.POLLIN)
    left=until-time.monotonic()
    if left<=0:
        raise TimeoutError("preview_continuation_deadline")
    events=dict(poll.poll(max(1,int(left*1000))))
    if sock.fileno() not in events:
        raise PermissionError("preview_continuation_role_stopped_without_close")
    data,controls,flags,_=sock.recvmsg(MAX_REQUEST+1,socket.CMSG_SPACE(_CREDS.size),socket.MSG_CMSG_CLOEXEC)
    for level,kind,raw in controls:
        if (level,kind)==(socket.SOL_SOCKET,socket.SCM_RIGHTS):
            for (fd,) in struct.iter_unpack("=i",raw[:len(raw)//4*4]):
                os.close(fd)
    if not data and not controls:
        raise ContinuationChannelError("role_channel_eof_without_stop")
    if (not 1<=len(data)<=MAX_REQUEST or flags&(socket.MSG_TRUNC|socket.MSG_CTRUNC)
            or len(controls)!=1 or controls[0][:2]!=(socket.SOL_SOCKET,socket.SCM_CREDENTIALS)
            or len(controls[0][2])!=_CREDS.size or _CREDS.unpack(controls[0][2])!=role):
        raise PermissionError("preview_continuation_packet_origin")
    if not data.startswith(DONE) and pidfd in events:
        raise PermissionError("preview_continuation_role_stopped")
    return data


def _request(data):
    if data==GET:
        return "GET","/v1/models",None
    if data.startswith(CHAT):
        body=data[len(CHAT):]
        obj=json.loads(body)
        if (type(obj) is dict and obj.keys()<={"model","messages","max_tokens","stream",
                "reasoning_effort","temperature","response_format","stream_options"} and obj.get("model")==MODEL
                and obj.get("reasoning_effort","low")=="low"
                and type(obj.get("messages")) is list and type(obj.get("max_tokens")) is int
                and 1<=obj["max_tokens"]<=6144):
            return "POST","/v1/chat/completions",body
    for frame,path in UTILITY_FRAMES.items():
        if data.startswith(frame):
            body=data[len(frame):]
            if permitted_utility(path,json.loads(body)):
                return "POST",path,body
            break
    raise PermissionError("preview_continuation_model_request_refused")


def _reply(sock, data, until):
    if (left:=until-time.monotonic())<=0:
        raise TimeoutError("preview_continuation_response_expired")
    sock.settimeout(left)
    try:
        sock.sendall(data)
    except (BrokenPipeError,ConnectionResetError) as exc:
        raise ContinuationChannelError("role_channel_disconnected_during_reply") from exc


def serve(sock, *, role, pidfd, until, phase_deadline=0, cold_live=None, wire_trace=None, founder_relay=False):
    if wire_trace is not None:
        from research_wire_trace import RelayTrace
        if type(wire_trace) is not RelayTrace:
            raise PermissionError("preview_trace_wrong_receiver")
    stops=FOUNDER_STOPS if founder_relay else STOP_STATES
    interrupted=False
    for _ in range(frames(phase_deadline)):
        req=_recv(sock,role,until,pidfd)
        if cold_live is not None and cold_live() is not True:
            raise PermissionError("preview_cold_research_authority_changed")
        if req.startswith(DONE):
            status = req[len(DONE):].decode("ascii")
            if status not in stops:
                raise PermissionError("preview_continuation_invalid_stop_state")
            _reply(sock,ACK,until)
            if wire_trace is not None:
                wire_trace.terminal(status)
            return status
        if interrupted:
            raise ContinuationChannelError("expected_stop_after_cancelled_relay")
        method,path,body=_request(req)
        if wire_trace is not None:
            wire_trace.opened(method,path,body)
        outcome="not_forwarded"
        limit=min(until,time.monotonic()+(240 if path=="/v1/chat/completions" else 3 if body else 8))
        # Fixed endpoint, no redirects, DNS, environment proxy or forwarded headers.
        with closing(http.client.HTTPConnection("127.0.0.1",8000,timeout=max(.001,limit-time.monotonic()))) as client:
            timer=watch=None
            finished=threading.Event()
            role_pending=threading.Event()
            try:
                client.connect()
                wire=client.sock
                def stop_read():
                    try:
                        wire.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                timer=threading.Timer(max(0,limit-time.monotonic()),stop_read)
                timer.daemon=True
                timer.start()
                def watch_stop():
                    # Only the main thread receives and validates credentials.
                    # An inbound packet during a request interrupts upstream
                    # I/O; only the authenticated terminal frame is accepted.
                    while not finished.is_set():
                        if select.select([sock],[],[],.05)[0] and not finished.is_set():
                            role_pending.set()
                            stop_read()
                            break
                watch=threading.Thread(target=watch_stop,daemon=True)
                watch.start()
                # Partial writes cannot be attested as undisclosed.
                outcome="possibly_forwarded"
                client.request(method,path,body=body,headers={"Content-Type":"application/json",
                                                               "Accept-Encoding":"identity"})
                response=client.getresponse()
                if cold_live is not None and cold_live() is not True:
                    raise PermissionError("preview_cold_research_authority_changed")
                _reply(sock,b"H"+str(response.status).encode("ascii"),limit)
                total=0
                while True:
                    if time.monotonic()>=limit:
                        raise TimeoutError
                    chunk=response.read1(32768)
                    if not chunk:
                        if getattr(response,"length",None):
                            raise http.client.IncompleteRead(b"")
                        if cold_live is not None and cold_live() is not True:
                            raise PermissionError("preview_cold_research_authority_changed")
                        _reply(sock,b"E",limit)
                        outcome="completed"
                        break
                    total+=len(chunk)
                    if total>MAX_RESPONSE:
                        raise ValueError("preview_continuation_model_response_bound")
                    _reply(sock,b"D"+chunk,limit)
            except (OSError,http.client.HTTPException,ValueError):
                # A partially received completion must not be made to appear complete.
                if not role_pending.is_set():
                    _reply(sock,b"X",until)
                else:
                    interrupted=True
            finally:
                finished.set()
                if watch is not None:
                    watch.join()
                if timer is not None:
                    timer.cancel()
                    timer.join()
                if wire_trace is not None:
                    wire_trace.ended(outcome)
    raise RuntimeError("preview_continuation_request_limit")


def cold_authority_current(sock):
    """Dedicated proof socket; it does not share locks or frames with HTTP."""
    try:
        if sock.send(COLD_CHECK) == len(COLD_CHECK):
            return sock.recv(len(COLD_CURRENT)+1) == COLD_CURRENT
    except OSError:
        pass
    return False


@contextmanager
def serve_cold_authority(sock, *, role, pidfd, until, lookup):
    """Bind every proof probe to the same already-isolated process as READY."""
    failures = []

    def run():
        try:
            for _ in range(8192):
                try:
                    data = _recv(sock,role,until,pidfd)
                except ContinuationChannelError:
                    # Genuine EOF is normal after the role closes the FD.
                    # The separate model and pidfd channels still prove stop.
                    return
                if data != COLD_CHECK or lookup() is not True:
                    raise PermissionError("preview_cold_research_authority_changed")
                _reply(sock,COLD_CURRENT,until)
            raise PermissionError("preview_cold_authority_check_limit")
        except BaseException as exc:
            failures.append(exc)
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    worker = threading.Thread(target=run,daemon=True)
    worker.start()

    def verified():
        worker.join(2)
        return not worker.is_alive() and not failures

    try:
        yield verified
    finally:
        if worker.is_alive():
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            worker.join(2)


class Transport(httpx.AsyncBaseTransport):
    def __init__(self,sock,*,founder_relay=False):
        self._stops=FOUNDER_STOPS if founder_relay else STOP_STATES
        self.sock=sock
        self.lock=asyncio.Lock()
        self.usable=True
        sock.setblocking(False)

    async def handle_async_request(self,request):
        url=request.url
        if (url.scheme,url.host,url.port,url.query)!=("http","127.0.0.1",8000,b""):
            raise httpx.RequestError("local continuation endpoint refused",request=request)
        method,path=request.method,url.path
        if (method,path)==("GET","/v1/models"):
            data=GET
        elif (method,path)==("POST","/v1/chat/completions"):
            data=CHAT+await request.aread()
        elif method=="POST" and path in UTILITY_FRAMES.values():
            frame=next(frame for frame,endpoint in UTILITY_FRAMES.items() if endpoint==path)
            data=frame+await request.aread()
        else:
            raise httpx.RequestError("local continuation operation refused",request=request)
        if len(data)>MAX_REQUEST:
            raise httpx.RequestError("local continuation request bound",request=request)
        await self.lock.acquire()
        try:
            if not self.usable:
                raise httpx.ReadError("local continuation channel unavailable",request=request)
            loop=asyncio.get_running_loop()
            await loop.sock_sendall(self.sock,data)
            header=await loop.sock_recv(self.sock,5)
            if len(header)!=4 or header[:1]!=b"H" or not header[1:].isdigit():
                if header==b"X":
                    raise httpx.ReadError("local continuation upstream unavailable",request=request)
                self.usable=False
                raise ContinuationChannelError("role_channel_header_invalid_or_disconnected")
            # Read the bounded framed response through E before exposing it to
            # httpx; LAMQ's parser may stop at SSE [DONE] before the outer EOF.
            body=bytearray()
            while True:
                record=await loop.sock_recv(self.sock,32770)
                if record==b"E":
                    return httpx.Response(int(header[1:]),content=bytes(body))
                if record==b"X":
                    raise httpx.ReadError("local continuation model response incomplete",request=request)
                if len(record)<=1 or not record.startswith(b"D") or len(body)+len(record)-1>MAX_RESPONSE:
                    self.usable=False
                    raise ContinuationChannelError("role_channel_frame_invalid_or_disconnected")
                body.extend(record[1:])
        except (BrokenPipeError,ConnectionResetError) as exc:
            self.usable=False
            raise ContinuationChannelError("role_channel_disconnected_during_request") from exc
        except BaseException as exc:
            if not isinstance(exc,httpx.ReadError):
                self.usable=False
            raise
        finally:
            self.lock.release()

    async def finish(self,status):
        if status not in self._stops:
            raise ValueError("preview_continuation_invalid_stop_state")
        loop=asyncio.get_running_loop()
        try:
            async with asyncio.timeout(10):
                await loop.sock_sendall(self.sock,DONE+status.encode("ascii"))
                # An already queued response may precede the ACK. Do not
                # expose it as a completed inference or let it grow unbounded.
                total=0
                while total<=MAX_RESPONSE+65536:
                    frame=await loop.sock_recv(self.sock,32770)
                    if frame==ACK:
                        return
                    if not frame or not (frame in (b"E",b"X") or frame[:1] in (b"H",b"D")):
                        break
                    total+=len(frame)
        except (TimeoutError,BrokenPipeError,ConnectionResetError) as exc:
            raise ContinuationChannelError("role_stop_ack_timeout_or_disconnect") from exc
        raise ContinuationChannelError("role_stop_ack_missing")
