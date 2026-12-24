from __future__ import annotations

import asyncio
import os
import secrets
import shutil
import socket
import subprocess
import time
from pathlib import Path

import httpx

from ..kernel import digest, now
from .backends import InferenceBackend, parse_endpoint

KINDS = {"llama.cpp", "ollama", "compatible"}
DISCOVERY_ERRORS = (httpx.HTTPError, ValueError, TypeError, KeyError, OSError, RuntimeError)


class Registry:
    def __init__(self, store, transports=None):
        self.store = store
        self.backends = {}
        self.processes = {}
        self.managed_keys = {}
        self.transports = transports or {}
        self.refresh_lock = asyncio.Lock()
        self.refresh_requested = asyncio.Event()
        self.report_local_recovery = False
        self.before_request = None
        # Per-backend connection state for retry scheduling and for
        # telling the owner *what* is unreachable and when the next
        # attempt happens, instead of a bare offline flag.
        self.connection = {}
        for key, kind, url in [
            ("local-llama", "llama.cpp", "http://127.0.0.1:8080"),
            ("local-ollama", "ollama", "http://127.0.0.1:11434"),
        ]:
            if not store.get("intelligence_backends", key):
                self.configure(kind, url, key=key)

    def configure(self, kind, url, *, key=None, allow_remote=False, key_env="", enabled=True, schema_format=None,
                  reasoning_effort=None, generation_timeout=None, generation_tokens=None):
        if kind not in KINDS or (key_env and not key_env.isidentifier()):
            raise ValueError("推論基盤の設定が無効です")
        is_local = parse_endpoint(url)
        if not is_local and not allow_remote:
            raise PermissionError("リモート推論基盤への接続を明示的に有効にしてください")
        key = key or digest([kind, url])[:18]
        previous = self.store.get("intelligence_backends", key, {})
        schema_format = schema_format or previous.get("schema_format", "json_schema")
        if (schema_format not in {"json_schema", "json_object", "prompt"}
                or (schema_format == "json_object" and kind == "ollama")
                or (schema_format == "prompt" and kind != "compatible")):
            raise ValueError("未対応の構造化出力形式")
        effort = previous.get("reasoning_effort", "") if reasoning_effort is None else reasoning_effort
        timeout = previous.get("generation_timeout", 0) if generation_timeout is None else int(generation_timeout or 0)
        tokens = previous.get("generation_tokens", 0) if generation_tokens is None else int(generation_tokens or 0)
        if (effort not in {"", "low", "medium", "high"} or not 0 <= timeout <= 300
                or not 0 <= tokens <= 8192 or ((effort or timeout or tokens) and (kind != "compatible" or not is_local))):
            raise ValueError("推論強度・生成待ち時間・生成枠はローカル互換API用です（待ち時間0〜300秒、生成枠0〜8192）")
        self.store.put("intelligence_backends", key, {"kind": kind, "url": url.rstrip("/"),
            "allow_remote": allow_remote, "local": is_local, "key_env": key_env,
            "enabled": enabled, "schema_format": schema_format, "reasoning_effort": effort,
            "generation_timeout": timeout, "generation_tokens": tokens, "status": previous.get("status", "unknown")})
        return key

    async def remove(self, key):
        async with self.refresh_lock:
            backend = self.backends.pop(key, None)
            self.managed_keys.pop(key, None)
            if backend:
                await backend.close()
            process = self.processes.pop(key, None)
            if process and process.returncode is None:
                process.terminate()
                await process.wait()
            self.store.delete("intelligence_backends", key)
            for row_id, model in self.store.rows("model_registry", 300, backend_id=key):
                self.store.delete("model_registry", row_id)

    async def refresh(self):
        async with self.refresh_lock:
            return await asyncio.gather(*(self._refresh_one(key, config)
                for key, config in self.store.rows("intelligence_backends", 30)))

    @staticmethod
    def _retry_delay(failures):
        return min(28., 2. * 2 ** min(max(failures - 1, 0), 4))

    def _note_connection(self, key, status, error=None):
        state = self.connection.setdefault(
            key, {"failures": 0, "error": None, "checked_at": None,
                  "next_retry_at": None})
        state["checked_at"] = time.monotonic()
        if status == "online":
            state.update(failures=0, error=None, next_retry_at=None)
        elif status == "offline":
            state["failures"] += 1
            state["error"] = str(error)[:300] if error else None
            state["next_retry_at"] = (state["checked_at"]
                                      + self._retry_delay(state["failures"]))
        else:  # disabled/unknown: no retry schedule to honour
            state["next_retry_at"] = None
        return state

    def request_refresh(self):
        """Ask the discovery loop to retry now (chat/GUI demand)."""
        self.refresh_requested.set()

    def retry_delay(self):
        """Seconds until the next scheduled retry (28 when healthy)."""
        pending = [state["next_retry_at"] for state in
                   self.connection.values() if state.get("next_retry_at")]
        if not pending:
            return 28.
        return max(0.5, min(28., min(pending) - time.monotonic()))

    def connection_status(self):
        """Enabled backends with endpoint, error and next retry, so
        'model not connected' is a state with a next step, not a
        warning that leaves the owner guessing."""
        rows = []
        for key, config in self.store.rows("intelligence_backends", 30):
            if not config.get("enabled"):
                continue
            state = self.connection.get(key, {})
            next_retry = state.get("next_retry_at")
            rows.append({
                "key": key, "kind": config.get("kind"),
                "label": ("Glimmer" if key.endswith("-glimmer") else
                          "Qwen" if key.endswith("-qwen") else None),
                "url": config.get("url"),
                "status": config.get("status", "unknown"),
                "error": state.get("error") or config.get("error"),
                "failures": state.get("failures", 0),
                "retry_in_seconds": (round(max(
                    0., next_retry - time.monotonic()), 1)
                    if next_retry else None),
            })
        return rows

    def transport_lost(self, key):
        config = self.store.get("intelligence_backends", key, {})
        if not config.get("enabled") or config.get("status") != "online":
            return
        with self.store.transaction():
            self.store.put("intelligence_backends", key, {**config, "status": "offline", "error": "transport_lost"})
            for row_id, record in self.store.rows("model_registry", 300, backend_id=key):
                self.store.put("model_registry", row_id, {**record, "availability": False, "loaded": False})
            self._transition(key, "online", "offline")
        self._note_connection(key, "offline", "transport_lost")
        self.refresh_requested.set()

    def _transition(self, key, previous, status):
        if not self.report_local_recovery or previous == status or status not in {"online", "offline"}:
            return
        name = "daily-backend-health:" + key
        row = self.store.get("operational", name, {})
        recover = status == "online" and previous == "offline"
        self.store.put("operational", name, {"at": now(), "status": status,
            "recoveries": row.get("recoveries", 0) + int(recover),
            "outages": row.get("outages", 0) + int(status == "offline"), "backend": key})

    async def _refresh_one(self, key, config):
        previous = config.get("status")
        old = self.backends.get(key)
        backend = None
        try:
            if not config["enabled"]:
                raise PermissionError("接続は無効です")
            if not config["local"] and not config["allow_remote"]:
                raise PermissionError("リモート接続の許可がありません")
            token = self.managed_keys.get(key) or (os.environ.get(config["key_env"]) if config["key_env"] else None)
            schema_format = config.get("schema_format", "json_schema")
            effort = config.get("reasoning_effort", "")
            timeout = config.get("generation_timeout", 0)
            tokens = config.get("generation_tokens", 0)
            fingerprint = (config["kind"], config["url"], token, schema_format, effort, timeout, tokens)
            if old is not None and getattr(old, "fingerprint", None) == fingerprint and old.running and previous == "online":
                # Some single-worker local servers cannot service /models while
                # generating; do not evict their active model during inference.
                self._note_connection(key, "online")
                return "online"
            if old is None or getattr(old, "fingerprint", None) != fingerprint:
                if old:
                    await old.close()
                backend = InferenceBackend(config["kind"], config["url"], token, self.transports.get(key),
                                           schema_format=schema_format, reasoning_effort=effort,
                                           generation_timeout=timeout, generation_tokens=tokens)
                if self.before_request is not None:
                    backend.http.event_hooks["request"].append(self.before_request)
                backend.fingerprint = fingerprint
                backend.attach_calibration(self.store, key, [
                    config["kind"], config["url"], schema_format])
                self.backends[key] = backend
            else:
                backend = old
            if not await backend.health():
                raise RuntimeError("ヘルスチェックに失敗しました")
            models = await backend.list_models()
            try:
                loaded = await backend.loaded()
            except DISCOVERY_ERRORS:
                loaded = None
            available = set()
            for raw in models[:60]:
                model_id = raw["id"]
                row_id = digest([key, model_id])
                existing = self.store.get("model_registry", row_id, {})
                auto = existing.get("detected_capabilities")
                if not auto or not existing.get("availability"):
                    try:
                        auto = await backend.capabilities(model_id, raw)
                    except DISCOVERY_ERRORS:
                        auto = {}
                if config["kind"]=="compatible" and type(raw.get("context_length")) is int and raw["context_length"]>0:
                    auto={**(auto or {}),"context_length":raw["context_length"]}
                if config.get("gguf", {}).get("embedding"):
                    auto = {**auto, "chat": False, "stream": False, "structured": False, "embed": True}
                if existing.get("disabled"):
                    auto = auto or {}
                capabilities = {**(auto or {}), **existing.get("overrides", {})}
                measured = loaded.get(model_id) if loaded is not None else existing.get("measured_memory")
                if measured is not None and type(measured) is not int:
                    measured = None
                record = {**existing, "model_id": model_id, "backend_id": key, "backend_kind": config["kind"],
                    "display_name": raw.get("name", model_id), "capabilities": capabilities,
                    "detected_capabilities": auto, "context_length": capabilities.get("context_length"),
                    "structured_mode":config.get("schema_format") if config["kind"]=="compatible" else None,
                    "estimated_memory": raw.get("size"), "measured_memory": measured,
                    "loaded": model_id in loaded if loaded is not None else None,
                    "availability": not existing.get("disabled", False), "local": config["local"],
                    "last_seen": now()}
                self.store.put("model_registry", row_id, record)
                available.add(row_id)
            for row_id, record in self.store.rows("model_registry", 300, backend_id=key):
                if row_id not in available:
                    self.store.put("model_registry", row_id, {**record, "availability": False, "loaded": False})
            status, error = "online", None
        except (PermissionError, *DISCOVERY_ERRORS) as exc:
            if (config["enabled"] and backend is not None and backend is old
                    and backend.running and previous == "online"):
                self._note_connection(key, "online")
                return "online"  # A request began while the health check was in flight.
            status, error = ("disabled" if not config["enabled"] else "offline"), str(exc)
            for row_id, record in self.store.rows("model_registry", 300, backend_id=key):
                self.store.put("model_registry", row_id, {**record, "availability": False, "loaded": False})
        self.store.put("intelligence_backends", key, {**config, "status": status, "error": error, "checked": now()})
        self._note_connection(key, status, error)
        self._transition(key, previous, status)
        return status

    def model_options(self, key, *, disabled=False, overrides=None):
        model = self.store.get("model_registry", key)
        if not model:
            raise ValueError("モデルが見つかりません")
        if overrides is not None and (
            set(overrides) - {"chat", "stream", "structured", "embed", "image", "thinking"}
            or any(type(value) is not bool for value in overrides.values())
        ):
            raise ValueError("能力の上書きが無効です")
        merged = overrides if overrides is not None else model.get("overrides", {})
        self.store.put("model_registry", key, {
            **model, "disabled": disabled, "availability": not disabled and model.get("availability", False),
            "overrides": merged, "capabilities": {**model.get("detected_capabilities", {}), **merged},
        })

    async def start_gguf(self, path, executable=None, *, projector=None, embedding=False, gpu_layers=0, context=4096):
        path = Path(path).resolve(strict=True)
        if not path.is_file():
            raise ValueError("既存のGGUFファイルを選択してください")
        with path.open("rb") as file:
            if file.read(4) != b"GGUF":
                raise ValueError("GGUFヘッダーが認識できません")
        executable = executable or shutil.which("llama-server")
        if not executable:
            raise FileNotFoundError("llama-server.exe の場所を指定してください")
        executable = Path(executable).resolve(strict=True)
        if executable.name.casefold() not in {"llama-server.exe", "llama-server"}:
            raise ValueError("llama-server 実行ファイルを指定してください")
        if type(gpu_layers) is not int or not 0 <= gpu_layers <= 999 or not 512 <= context <= 131072:
            raise ValueError("llama.cpp のコンテキスト長またはGPU層数が無効です")
        key = digest(["gguf", str(path)])[:18]
        previous = self.processes.get(key)
        if previous and previous.returncode is None:
            return key
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        args = ["--host", "127.0.0.1", "--port", str(port), "-m", str(path),
                "-ngl", str(gpu_layers), "-c", str(context), "--alias", path.stem, "--no-webui",
                "-t", str(max(1, min(8, (os.cpu_count() or 2) // 2)))]
        if projector:
            args.extend(["--mmproj", str(Path(projector).resolve(strict=True))])
        if embedding:
            args.append("--embedding")
        token = secrets.token_urlsafe(34)
        env = {name: value for name, value in os.environ.items() if name.upper() in {
            "PATH", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "TEMP", "TMP", "CUDA_PATH", "CUDA_VISIBLE_DEVICES",
        }}
        env["LLAMA_API_KEY"] = token
        process = await asyncio.create_subprocess_exec(str(executable), *args, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, env=env, cwd=executable.parent,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        self.processes[key] = process
        self.managed_keys[key] = token
        self.configure("llama.cpp", f"http://127.0.0.1:{port}", key=key)
        config = self.store.get("intelligence_backends", key)
        self.store.put("intelligence_backends", key, {**config, "gguf": {
            "path": str(path), "executable": str(executable), "projector": projector,
            "embedding": embedding, "gpu_layers": gpu_layers, "context": context}})
        return key

    async def restart_registered(self):
        for key, config in self.store.rows("intelligence_backends", 30):
            if config.get("gguf") and config["enabled"]:
                try:
                    await self.start_gguf(**config["gguf"])
                except (OSError, RuntimeError, ValueError) as exc:
                    self.store.put("intelligence_backends", key, {**config, "status": "offline", "error": str(exc)})

    async def close(self, *, timeout=5.):
        # Best-effort per backend/process: one stuck close must not
        # skip the rest or freeze the app's shutdown sequence.
        for backend in list(self.backends.values()):
            try:
                await asyncio.wait_for(backend.close(), timeout)
            except Exception:
                pass
        for process in list(self.processes.values()):
            if process.returncode is None:
                try:
                    process.terminate()
                    await asyncio.wait_for(process.wait(), timeout)
                except Exception:
                    try:
                        process.kill()
                        await asyncio.wait_for(process.wait(), timeout)
                    except Exception:
                        pass
