"""Opt-in Daily routes for one dedicated, loopback-only llama.cpp router."""
import json
from pathlib import Path
from ..kernel import digest

KEY = "daily-router"
TASKS = ("chat", "think", "extract", "research")
CONFIG = Path(__file__).resolve().parents[4] / "daily-models.json"


def configure(app, path=None):
    store = app.store
    path = path or CONFIG
    old = store.get("operational", "inference", {})
    if not path.exists():
        if old.get("multi"):
            raise ValueError("daily-models.json がありません。設定を復元してください")
        return
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    mode = data["mode"]
    if mode == "legacy":
        if old.get("multi"):
            store.put("operational", "inference", old["previous"])
            for name, enabled in old["enabled"].items():
                row = store.get("intelligence_backends", name)
                if row:
                    store.put("intelligence_backends", name, {**row, "enabled":enabled})
            store.delete("intelligence_backends", KEY)
        return
    if mode not in ("A","B","C","D"):
        raise ValueError("invalid Daily mode")
    names = [data[k] for k in ("qwen","glimmer")]
    if not all(isinstance(n,str) and n.strip() and len(n)<=200 for n in names) or names[0]==names[1]:
        raise ValueError("distinct model IDs required")
    context = data["context"]
    if type(context)!=int or not 4096<=context<=65536:
        raise ValueError("invalid runtime context")
    limits = data["tokens"]
    if not isinstance(limits,list) or len(limits)!=2 or any(type(n)!=int or not 1024<=n<=min(8192,context-1024) for n in limits):
        raise ValueError("invalid generation ceiling")
    q,g = keys = [digest([KEY,n]) for n in names]
    routes = {t:g if mode=="B" or (mode=="C" and t in ("research","extract")) else q for t in TASKS}
    if mode=="D":
        routes={}
    enabled={}
    for name,row in store.rows("intelligence_backends"):
        if name!=KEY:
            enabled[name]=row["enabled"]
            store.put("intelligence_backends", name, {**row,"enabled":False})
    app.registry.configure("compatible","http://127.0.0.1:18081/v1",key=KEY,
                           schema_format="prompt",generation_tokens=max(limits),generation_timeout=240)
    for key,row in store.rows("model_registry",400,backend_id=KEY):
        store.put("model_registry",key,{**row,"availability":False})
    store.put("operational","inference",{"auto":False,"routes":routes,"multi":mode,
        "previous":old["previous"] if old.get("multi") else old,
        "enabled":old["enabled"] if old.get("multi") else enabled,
        "limits":dict(zip(keys,limits)), "context":context})


def session_model(settings,stage,packet):
    routes=settings.get("routes",{})
    if settings.get("multi")=="C" and (stage=="learn" or
            stage=="reason" and any(packet.get(k) for k in ("memories","skills","failed_actions","datasets","research_policy","training_catalogue"))):
        return routes["research"]
    return routes.get("think")
