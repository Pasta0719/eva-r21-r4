"""Public menu only: one bounded decision after protected supervisor READY/GO."""
import asyncio
import json
import os
from pathlib import Path
import re
import socket
import sys

_MODE = "first-alternate-model"
_REQUEST = "eva-first-alternate-model-run/1"
_RESULT = "eva-first-alternate-model-result/1"
_MAX_PACKET = 12288
_MAX_HTTP = 32768
_MAX_REPLY = 512
_CONTEXT_TOKENS = 8192
_INITIAL_TOKENS = 1536
_MAX_TOKENS = 3072


def _fd(value):
    if not re.fullmatch(r"[0-9]{1,9}",value) or int(value)<=2:
        raise PermissionError("first_alt_model_bad_descriptor")
    return int(value)


def _strict_json(raw):
    def pairs(items):
        out={}
        for k,v in items:
            if k in out:
                raise ValueError("first_alt_model_duplicate_json_key")
            out[k]=v
        return out

    def non_number(_):
        raise ValueError("first_alt_model_invalid_json_constant")

    result=json.loads(raw,object_pairs_hook=pairs,parse_constant=non_number)
    if type(result) is not dict:
        raise ValueError("first_alt_model_invalid_json")
    return result


async def infer_public(packet, timeout, *, _delegate=None):
    """No state, custom endpoint, role files, tool calls or raw output relay.

    _delegate is a test transport only; not passed or set by the entry point.
    """
    import httpx
    from eva.kernel import canonical
    from eva.intelligence.prompt_budget import wire_estimate
    from eva.first_alternate_wire import parse_public, response_from_model
    from eva.preview_model_transport import BASE, MODEL, _FixedLAMQ

    reconsidering="previous_stages" in parse_public(packet)
    if type(timeout) is not int or not 1<=timeout<=90:
        raise ValueError("first_alt_model_inference_deadline_invalid")
    request={
        "model":MODEL,"stream":False,"max_tokens":_INITIAL_TOKENS,"temperature":0,"reasoning_effort":"low",
        "messages":[
            {"role":"system","content":
                (("前の操作列（previous_stages）は独立比較を終えましたが採用されませんでした。"
                  "その経験と課題の型を踏まえ、何を変えるか検討し、構造の異なる未試験の候補を一つ選んでください。")
                 if reconsidering else
                 "独立試験では一部の結果が不正確でした。提示された未試験の操作列から次の候補を一つ選んでください。")
                +
                "情報不足なら none を選んでください。選択は検証や採用を意味しません。"
                "返せるのは厳密なJSON {\"choice\":\"P1\"} または {\"choice\":\"none\"} のみです。"
                "P1は例であり、提示された任意の選択IDを選べます。"},
            {"role":"user","content":packet}
        ]
    }
    headroom = _CONTEXT_TOKENS - wire_estimate(request["messages"])
    if headroom < _INITIAL_TOKENS:
        raise ValueError("first_alt_model_context_budget_insufficient")

    async def post(conn):
        async with conn.stream("POST",BASE+"/chat/completions",json=request,headers={"accept-encoding":"identity"}) as wire:
            if wire.status_code!=200 or "application/json" not in wire.headers.get("content-type","").lower():
                raise RuntimeError("first_alt_model_http_refused")
            # Local compressed bodies are intentionally unsupported: cap the
            # actual bytes, and don't parse/decompress arbitrarily large data.
            if wire.headers.get("content-encoding","identity").lower()!="identity":
                raise RuntimeError("first_alt_model_encoded_body_refused")
            buffer=bytearray()
            async for chunk in wire.aiter_bytes(4096):
                if len(buffer)+len(chunk)>_MAX_HTTP:
                    raise RuntimeError("first_alt_model_response_unbounded")
                buffer.extend(chunk)
        row=_strict_json(bytes(buffer))
        if row.get("model")!=MODEL or type(row.get("choices")) is not list or len(row["choices"])!=1:
            raise PermissionError("first_alt_model_provider_identity_invalid")
        choice=row["choices"][0]
        if (type(choice) is not dict or type(choice.get("index")) is not int or choice["index"]!=0
                or type(choice.get("message")) is not dict):
            raise ValueError("first_alt_model_response_incomplete")
        message=choice["message"]
        if (message.get("role")!="assistant" or message.get("tool_calls") or message.get("function_call")
                or message.get("refusal")):
            raise ValueError("first_alt_model_response_not_choice")
        return row, choice, message

    # Same scope/endpoint and one wall-clock deadline, never renew the host's
    # stop barrier. A partial response is never parsed as a choice.
    now=asyncio.get_running_loop().time
    began=now()
    async with asyncio.timeout(timeout):
        async with httpx.AsyncClient(transport=_FixedLAMQ(_delegate),follow_redirects=False,
                                    trust_env=False,timeout=timeout) as conn:
            row,choice,message=await post(conn)
            if choice.get("finish_reason")=="length":
                usage=row.get("usage")
                if type(usage) is dict:
                    prompt=usage.get("prompt_tokens")
                    if type(prompt) is int and prompt>0:
                        headroom=min(headroom,_CONTEXT_TOKENS-prompt)
                elapsed=now()-began
                larger=min(_MAX_TOKENS,headroom)
                if larger>request["max_tokens"] and timeout-elapsed>=max(5.,elapsed+2):
                    request["max_tokens"]=larger
                    row,choice,message=await post(conn)
    if choice.get("finish_reason")!="stop":
        raise ValueError("first_alt_model_response_incomplete")
    text=message.get("content")
    if type(text) is not str or not 1<=len(text.encode("utf-8"))<=_MAX_REPLY:
        raise ValueError("first_alt_model_response_not_choice")
    # Reasoning and provider metadata are deliberately not emitted.
    reply=response_from_model(packet,_strict_json(text))
    return canonical({"format":_RESULT,"response":reply,"model":row["model"]}).encode("utf-8")


def _after_go(endpoint):
    from eva.kernel import canonical
    raw, anc, flags, _ = endpoint.recvmsg(_MAX_PACKET+1,0)
    if not raw or len(raw)>_MAX_PACKET or anc or flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC):
        raise PermissionError("first_alt_model_bad_supervisor_frame")
    row=_strict_json(raw)
    if (canonical(row).encode("utf-8")!=raw or set(row)!={"format","verified_stopped","packet","timeout"}
            or row["format"]!=_REQUEST or row["verified_stopped"] is not True
            or type(row["packet"]) is not str or type(row["timeout"]) is not int or not 1<=row["timeout"]<=90):
        raise PermissionError("first_alt_model_missing_stop_or_packet")
    return row["packet"],row["timeout"]


def run_role(endpoint, *, _delegate=None):
    from launch_ready import _ready_then_wait

    # This private descriptor is inherited from the frozen supervisor
    # command; no path/endpoint arrives over the wire. In a nested WSL user
    # namespace the root peer's UID can be unmapped/overflow. Do not treat
    # either numeric value as host-root authentication. The host separately
    # authenticates this child's SCM credentials and the actual stop barrier.
    if (endpoint.family!=socket.AF_UNIX
            or endpoint.getsockopt(socket.SOL_SOCKET,socket.SO_TYPE)!=socket.SOCK_SEQPACKET):
        raise PermissionError("first_alt_model_bad_role_socket")
    _ready_then_wait(endpoint)
    packet, timeout = _after_go(endpoint)
    result=asyncio.run(infer_public(packet,timeout,_delegate=_delegate))
    endpoint.sendall(result)


def _main(argv):
    if (sys.platform!="linux" or os.geteuid()<=0 or os.geteuid()!=os.getuid() or os.getegid()!=os.getgid()
            or len(argv)!=2 or argv[0]!=_MODE):
        raise PermissionError("first_alt_model_entry_not_admitted")
    # Fixed supervisor mounts only immutable code/dependencies. No cwd,
    # environment, argument, or message can select another path or endpoint.
    here=Path(__file__).resolve().parent
    sys.path[:0]=[str(here),str(here.parent/"EVA"),"/deps"]
    with socket.socket(fileno=_fd(argv[1])) as endpoint:
        run_role(endpoint)


if __name__=="__main__":
    _main(sys.argv[1:])
