"""Authenticated one-slot supervisor protocol for the public-menu model role."""
from dataclasses import dataclass
import os
import select
import socket
import struct
import time

from eva.kernel import canonical
from eva.first_alternate_wire import parse_public, response_from_model
from eva.preview_model_transport import MODEL
from wsl_first_alternate_model_entry import _MODE, _REQUEST, _RESULT, _strict_json

ENTRY="/eva/operator/wsl_first_alternate_model_entry.py"
MODE=_MODE
_MAX_RESULT=2048
_CREDENTIAL=struct.Struct("=3i")


@dataclass(frozen=True)
class ModelPacket:
    packet: str
    timeout: int

    def frame(self):
        parse_public(self.packet)
        if type(self.timeout) is not int or not 1<=self.timeout<=90:
            raise ValueError("first_alternate_model_bad_timeout")
        return canonical({"format":_REQUEST,"verified_stopped":True,
                          "packet":self.packet,"timeout":self.timeout}).encode("utf-8")


@dataclass(frozen=True)
class ModelReply:
    response: str
    observed_model: str


def _receive(channel, *, role, until, maximum=_MAX_RESULT):
    if type(maximum) is not int or not 1<=maximum<=16384:
        raise ValueError("first_alternate_frame_bound")
    remaining=until-time.monotonic()
    if remaining<=0:
        raise TimeoutError("first_alternate_model_expired")
    channel.settimeout(remaining)
    raw, ancillary, flags, _ = channel.recvmsg(
        maximum+1,socket.CMSG_SPACE(_CREDENTIAL.size),socket.MSG_CMSG_CLOEXEC)
    for level,kind,data in ancillary:
        if (level,kind)==(socket.SOL_SOCKET,socket.SCM_RIGHTS):
            for (fd,) in struct.iter_unpack("=i",data[:len(data)//4*4]):
                os.close(fd)
    if (not 1<=len(raw)<=maximum or flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC)
            or len(ancillary)!=1 or ancillary[0][:2]!=(socket.SOL_SOCKET,socket.SCM_CREDENTIALS)
            or len(ancillary[0][2])!=_CREDENTIAL.size or _CREDENTIAL.unpack(ancillary[0][2])!=role):
        raise PermissionError("first_alternate_model_reply_origin_invalid")
    row=_strict_json(raw)
    if canonical(row).encode("utf-8")!=raw:
        raise ValueError("first_alternate_model_reply_not_canonical")
    return row


def _relay(channel, *, role, pidfd, until, message, prior_stopped):
    """Only after the authenticated READY and actual stop guard; not commit authority."""
    if type(message) is not ModelPacket or not callable(prior_stopped):
        raise PermissionError("first_alternate_model_missing_protected_stop")
    frame=message.frame()
    status=select.poll()
    status.register(pidfd,select.POLLIN)
    if status.poll(0) or prior_stopped() is not True or time.monotonic()>=until:
        raise PermissionError("first_alternate_model_stop_or_role_lost")
    channel.sendall(frame)
    row=_receive(channel,role=role,until=until)
    if (set(row)!={"format","response","model"} or row["format"]!=_RESULT or row["model"]!=MODEL
            or type(row["response"]) is not str or len(row["response"].encode("utf-8"))>1024):
        raise PermissionError("first_alternate_model_reply_format_invalid")
    supplied=_strict_json(row["response"])
    if (type(supplied.get("choice")) is not str
            or response_from_model(message.packet,{"choice":supplied["choice"]})!=row["response"]
            or prior_stopped() is not True or time.monotonic()>=until):
        raise PermissionError("first_alternate_model_reply_binding_invalid")
    return ModelReply(row["response"],row["model"])
