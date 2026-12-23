"""Opt-in Daily routes for one dedicated, loopback-only llama.cpp router."""
import json
from pathlib import Path
from ..kernel import digest

KEY = "daily-router"
TASKS = ("chat", "think", "extract", "research")
CONFIG = Path(__file__).resolve().parents[4] / "daily-models.json"


def _fail(path, problem):
    # A broken daily-models.json must stop startup with the exact file
    # and field, never silently route to the wrong models -- and never
    # with a bare KeyError that gives the owner nothing to fix.
    raise ValueError(f"daily-models.json の設定が不正です（{path}）: {problem}")


def configure(app, path=None):
    store = app.store
    path = path or CONFIG
    old = store.get("operational", "inference", {})
    if not isinstance(old, dict):
        old = {}
    if not path.exists():
        if old.get("multi"):
            raise ValueError(
                f"daily-models.json がありません（{path}）。"
                "複数モデル設定が有効なままなので、設定ファイルを復元するか、"
                "mode を legacy にした daily-models.json を置いてください")
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except OSError as exc:
        _fail(path, f"読めません（{type(exc).__name__}: {exc}）")
    except ValueError as exc:
        _fail(path, f"JSONとして読めません（{exc}）")
    if not isinstance(data, dict):
        _fail(path, "最上位はオブジェクト（{...}）である必要があります")
    mode = data.get("mode")
    if mode == "legacy":
        if old.get("multi"):
            previous = old.get("previous")
            enabled = old.get("enabled")
            if not isinstance(previous, dict) or not isinstance(enabled, dict):
                _fail(path, "legacyへ戻すための以前の設定が保存記録にありません。"
                            "mode を元の値に戻すか、プロファイルを復元してください")
            store.put("operational", "inference", previous)
            for name, flag in enabled.items():
                row = store.get("intelligence_backends", name)
                if row:
                    store.put("intelligence_backends", name, {**row, "enabled": flag})
            store.delete("intelligence_backends", KEY)
        return
    if mode not in ("A", "B", "C", "D"):
        _fail(path, f"mode は A/B/C/D/legacy のいずれかです（現在: {mode!r}）")
    for field in ("qwen", "glimmer", "context", "tokens"):
        if field not in data:
            _fail(path, f"必須項目 {field} がありません")
    names = [data["qwen"], data["glimmer"]]
    if not all(isinstance(n, str) and n.strip() and len(n) <= 200 for n in names):
        _fail(path, "qwen/glimmer は空でないモデルID文字列（200文字以内）である必要があります")
    if names[0] == names[1]:
        _fail(path, "qwen と glimmer に同じモデルIDは指定できません")
    context = data["context"]
    if type(context) != int or not 4096 <= context <= 65536:
        _fail(path, f"context は4096〜65536の整数です（現在: {context!r}）")
    limits = data["tokens"]
    if (not isinstance(limits, list) or len(limits) != 2
            or any(type(n) != int or not 1024 <= n <= min(8192, context - 1024)
                   for n in limits)):
        _fail(path, f"tokens は [qwen上限, glimmer上限] の2要素で、各1024〜"
                    f"{min(8192, context - 1024)}の整数です（現在: {limits!r}）")
    q, g = keys = [digest([KEY, n]) for n in names]
    routes = {t: g if mode == "B" or (mode == "C" and t in ("research", "extract")) else q
              for t in TASKS}
    if mode == "D":
        routes = {}
    enabled = {}
    for name, row in store.rows("intelligence_backends"):
        if name != KEY and isinstance(row, dict):
            enabled[name] = row.get("enabled", False)
            store.put("intelligence_backends", name, {**row, "enabled": False})
    app.registry.configure("compatible", "http://127.0.0.1:18081/v1", key=KEY,
                           schema_format="prompt", generation_tokens=max(limits),
                           generation_timeout=240)
    for key, row in store.rows("model_registry", 400, backend_id=KEY):
        if isinstance(row, dict):
            store.put("model_registry", key, {**row, "availability": False})
    store.put("operational", "inference", {"auto": False, "routes": routes, "multi": mode,
        "previous": old["previous"] if old.get("multi") and isinstance(old.get("previous"), dict) else old,
        "enabled": old["enabled"] if old.get("multi") and isinstance(old.get("enabled"), dict) else enabled,
        "limits": dict(zip(keys, limits)), "context": context})


def session_model(settings, stage, packet):
    routes = settings.get("routes", {}) if isinstance(settings, dict) else {}
    if not isinstance(routes, dict):
        routes = {}
    if settings.get("multi") == "C" and (stage == "learn" or
            stage == "reason" and isinstance(packet, dict) and any(
                packet.get(k) for k in ("memories", "skills", "failed_actions", "datasets",
                                        "research_policy", "training_catalogue"))):
        return routes.get("research")
    return routes.get("think")
