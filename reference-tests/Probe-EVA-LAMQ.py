"""Local LAMQ control experiment. Print only aggregate response metadata."""
import argparse
import json
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, ProxyHandler, build_opener

URL="http://127.0.0.1:8000/v1/chat/completions"
MODEL="qwen4-35b-a3b"
PROMPT="人間が知識を持っていることと、その知識を理解していることには、どのような違いがあると思いますか？"

def probe(effort, budget, stream, deadline=120):
    body={"model":MODEL,"messages":[{"role":"user","content":PROMPT}],
          "reasoning_effort":effort,"max_tokens":budget,"temperature":0,"stream":stream}
    if stream:
        body["stream_options"]={"include_usage":True}
    out={"mode":"stream" if stream else "json","effort":effort,"requested_max_tokens":budget,
         "finish_reason":None,"reasoning_chars":0,"final_chars":0,"done_marker":False}
    started=time.monotonic()
    def read(item):
        if item.get("error"):
            out["error"]="stream_error"
        choice=(item.get("choices") or [{}])[0]
        finish=choice.get("finish_reason")
        if finish:
            out["finish_reason"]=finish if finish in ("stop","length","tool_calls","content_filter") else "other"
        data=choice.get("delta" if stream else "message") or {}
        for dest,key in (("final_chars","content"),("reasoning_chars","reasoning_content")):
            value=data.get(key)
            if isinstance(value,str):
                out[dest]+=len(value)
        usage=item.get("usage") or {}
        for key in ("prompt_tokens","completion_tokens","total_tokens"):
            if type(usage.get(key)) is int:
                out[key]=usage[key]
        detail=usage.get("completion_tokens_details") or {}
        if type(detail.get("reasoning_tokens")) is int:
            out["reasoning_tokens"]=detail["reasoning_tokens"]
    try:
        req=Request(URL,json.dumps(body,ensure_ascii=False).encode("utf-8"),
                    headers={"Content-Type":"application/json"},method="POST")
        with build_opener(ProxyHandler({})).open(req,timeout=deadline) as response:
            if stream:
                for line in response:
                    if time.monotonic()-started>deadline:
                        raise TimeoutError()
                    if not line.startswith(b"data:"):
                        continue
                    chunk=line[5:].strip()
                    if chunk==b"[DONE]":
                        out["done_marker"]=True
                        break
                    if chunk:
                        read(json.loads(chunk))
            else:
                read(json.load(response))
    except HTTPError as err:
        out["http_status"]=err.code
    except (URLError,TimeoutError,ValueError,OSError) as err:
        out["error"]=type(err).__name__
    out["seconds"]=round(time.monotonic()-started,3)
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stream",action="store_true",help="Also compare streaming at low.")
    p.add_argument("--max-tokens",type=int,default=2048,choices=range(128,8193),metavar="128-8192")
    a=p.parse_args()
    for effort,stream in [("medium",False),("low",False)]+([("low",True)] if a.stream else []):
        row=probe(effort,a.max_tokens,stream)
        print(json.dumps(row,ensure_ascii=True),flush=True)
        if row.get("http_status") or row.get("error"):
            break
