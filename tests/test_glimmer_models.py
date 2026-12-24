"""Glimmer separate-endpoint shape: Qwen stays on LAMQ, Glimmer on
its own llama-server, swapped by mode.  Without daily-models.json
the legacy Qwen route must be untouched."""
import asyncio
import json
from pathlib import Path

import httpx
import pytest

from eva.app import EVA
from eva.daily import Daily
from eva.intelligence import daily_models as dm
from eva.intelligence.backends import InferenceRequest
from test_daily_desktop import workspace

ROOT = Path(__file__).resolve().parents[1]
CONFIG = {
    "qwen": "qwen4-35b-a3b",
    "glimmer": "muse-glimmer-1.5-iq3s",
    "context": 8192,
    "contexts": [8192, 32768],
    "tokens": [6144, 6144],
    "endpoints": {
        "qwen": "http://127.0.0.1:8000/v1",
        "glimmer": "http://127.0.0.1:18082/v1",
    },
}


def _handler(model_id, posted, port):
    def handle(req):
        assert req.url.host == "127.0.0.1" and req.url.port == port
        if req.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": model_id}]})
        if req.url.path == "/v1/chat/completions":
            body = json.loads(req.content)
            posted.append(body["model"])
            return httpx.Response(200, json={"choices": [
                {"message": {"content": "ok"}, "finish_reason": "stop"}]})
        return httpx.Response(404)
    return handle


def test_separate_endpoint_modes(tmp_path, monkeypatch):
    path = workspace(tmp_path)
    cfg = tmp_path / "settings.json"
    monkeypatch.setattr(dm, "CONFIG", cfg)
    posted = []
    transports = {
        dm.BACKENDS["qwen"]: httpx.MockTransport(
            _handler("qwen4-35b-a3b", posted, 8000)),
        dm.BACKENDS["glimmer"]: httpx.MockTransport(
            _handler("muse-glimmer-1.5-iq3s", posted, 18082)),
    }

    async def run():
        for mode, expected in (
                ("A", {"chat": "qwen4-35b-a3b", "research": "qwen4-35b-a3b"}),
                ("B", {"chat": "muse-glimmer-1.5-iq3s",
                       "research": "muse-glimmer-1.5-iq3s"}),
                ("C", {"chat": "qwen4-35b-a3b",
                       "research": "muse-glimmer-1.5-iq3s"})):
            cfg.write_text(json.dumps({**CONFIG, "mode": mode}))
            daily = Daily(path)
            app = EVA(path / "eva.db", path / "experiments", daily=daily,
                      transports=transports)
            try:
                daily.configure(app)
                settings = app.store.get("operational", "inference")
                assert settings["multi"] == mode
                assert settings["endpoints"] == CONFIG["endpoints"]
                # Per-model context lengths survive into settings.
                assert sorted(settings["contexts"].values()) == [8192, 32768]
                # Mode A enables Qwen only; modes B/C also enable Qwen
                # as the automatic fallback when Glimmer is swapped
                # out, so EVA never stalls on a dead endpoint.
                enabled = {name: app.store.get("intelligence_backends", name)["enabled"]
                           for name in dm.BACKENDS.values()}
                assert enabled == {
                    dm.BACKENDS["qwen"]: True,
                    dm.BACKENDS["glimmer"]: mode in ("B", "C"),
                }
                if mode in ("B", "C"):
                    assert settings["fallback"] is not None
                await app.registry.refresh()
                for task, model_id in expected.items():
                    req = InferenceRequest(
                        task, [{"role": "user", "content": "test"}],
                        local_only=True)
                    options = app.router.ranked(req)
                    assert options[0][1]["model_id"] == model_id
                    await app.router.generate(req)
                    assert posted[-1] == model_id
            finally:
                await app.close()
        # legacy restores the Qwen LAMQ route and drops both
        # separate backends.
        cfg.write_text(json.dumps({**CONFIG, "mode": "legacy"}))
        daily = Daily(path)
        app = EVA(path / "eva.db", path / "experiments", daily=daily,
                  transports=transports)
        try:
            daily.configure(app)
            settings = app.store.get("operational", "inference")
            assert not settings.get("multi")
            assert app.store.get("intelligence_backends", "daily-lamq")["enabled"]
            for name in dm.BACKENDS.values():
                assert app.store.get("intelligence_backends", name) is None
        finally:
            await app.close()

    asyncio.run(run())


def test_mode_c_falls_back_to_qwen_when_glimmer_down(tmp_path, monkeypatch):
    path = workspace(tmp_path)
    cfg = tmp_path / "settings.json"
    monkeypatch.setattr(dm, "CONFIG", cfg)
    cfg.write_text(json.dumps({**CONFIG, "mode": "C"}))
    posted = []

    def glimmer_down(req):
        raise httpx.ConnectError("swapped out", request=req)

    transports = {
        dm.BACKENDS["qwen"]: httpx.MockTransport(
            _handler("qwen4-35b-a3b", posted, 8000)),
        dm.BACKENDS["glimmer"]: httpx.MockTransport(glimmer_down),
    }

    async def run():
        daily = Daily(path)
        app = EVA(path / "eva.db", path / "experiments", daily=daily,
                  transports=transports)
        try:
            daily.configure(app)
            await app.registry.refresh()
            settings = app.store.get("operational", "inference")
            pref = dm.session_model(settings, "learn", {})
            req = InferenceRequest(
                "research", [{"role": "user", "content": "test"}],
                model_preference=pref, local_only=True)
            options = app.router.ranked(req)
            assert [row["model_id"] for _, row in options] == ["qwen4-35b-a3b"]
            await app.router.generate(req)
            assert posted[-1] == "qwen4-35b-a3b"
        finally:
            await app.close()

    asyncio.run(run())


def test_mode_b_falls_back_to_qwen_when_glimmer_down(tmp_path, monkeypatch):
    """The efficient default (mode B, Glimmer alone) must not stall
    when Glimmer is swapped out: every task falls back to Qwen."""
    path = workspace(tmp_path)
    cfg = tmp_path / "settings.json"
    monkeypatch.setattr(dm, "CONFIG", cfg)
    cfg.write_text(json.dumps({**CONFIG, "mode": "B"}))
    posted = []

    def glimmer_down(req):
        raise httpx.ConnectError("swapped out", request=req)

    transports = {
        dm.BACKENDS["qwen"]: httpx.MockTransport(
            _handler("qwen4-35b-a3b", posted, 8000)),
        dm.BACKENDS["glimmer"]: httpx.MockTransport(glimmer_down),
    }

    async def run():
        daily = Daily(path)
        app = EVA(path / "eva.db", path / "experiments", daily=daily,
                  transports=transports)
        try:
            daily.configure(app)
            await app.registry.refresh()
            for task in ("chat", "think", "research", "extract"):
                req = InferenceRequest(
                    task, [{"role": "user", "content": "test"}],
                    local_only=True)
                options = app.router.ranked(req)
                assert [row["model_id"] for _, row in options] == ["qwen4-35b-a3b"]
                await app.router.generate(req)
                assert posted[-1] == "qwen4-35b-a3b"
        finally:
            await app.close()

    asyncio.run(run())


def test_invalid_endpoints_and_contexts_rejected(tmp_path, monkeypatch):
    path = workspace(tmp_path)
    cfg = tmp_path / "settings.json"
    monkeypatch.setattr(dm, "CONFIG", cfg)
    daily = Daily(path)
    app = EVA(path / "eva.db", path / "experiments", daily=daily)
    try:
        daily.configure(app)  # no config file: legacy Qwen untouched
        assert not app.store.get("operational", "inference", {}).get("multi")
        for bad in (
                {**CONFIG, "mode": "B",
                 "endpoints": {"qwen": "http://127.0.0.1:8000/v1",
                               "glimmer": "https://example.com/v1"}},
                {**CONFIG, "mode": "B", "contexts": [8192]},
                {**CONFIG, "mode": "B", "contexts": [8192, 2048]},
                {**CONFIG, "mode": "B", "endpoints": {"glimmer": "http://127.0.0.1:18082/v1"}},
        ):
            cfg.write_text(json.dumps(bad))
            with pytest.raises(ValueError, match="daily-models.json"):
                dm.configure(app)
    finally:
        asyncio.run(app.close())


def test_glimmer_scripts_and_docs():
    setup = (ROOT / "Setup-Glimmer.ps1").read_text(encoding="utf-8")
    assert "AtomicChat/Muse-Glimmer-1.5-30B-GGUF/resolve/main/" in setup
    assert "Muse-Glimmer-1.5-30B-IQ3_S.gguf" in setup
    assert "Uncensored-GGUF/resolve" not in setup
    assert "18082" in setup and "legacy" in setup
    # The default is the efficient state: mode B (Glimmer alone).
    assert '[string]$Mode = "B"' in setup
    assert "Start-EVA.ps1" in setup
    start = (ROOT / "Start-Glimmer.ps1").read_text(encoding="utf-8")
    for flag in ('"-fa", "on"', '"-ctk", "q8_0"', '"-ctv", "q8_0"', "--jinja",
                 "muse-glimmer-1.5-iq3s", "-Background"):
        assert flag in start
    daily = (ROOT / "work/EVA/Start-Daily.ps1").read_text(encoding="utf-8")
    assert "endpoints.qwen" in daily and "endpoints.glimmer" in daily
    assert "Qwen fallback" in daily
    # One command starts supply, the Glimmer server and EVA, writes
    # the mode B config only when none exists, and never overwrites
    # an explicit mode choice.
    start_eva = (ROOT / "Start-EVA.ps1").read_text(encoding="utf-8")
    for fragment in ("Register-Supply.ps1", "Start-Glimmer.ps1",
                     "Start-Desktop-EVA.ps1", "Setup-Glimmer.ps1",
                     "daily-models.json", "Qwen fallback"):
        assert fragment in start_eva
    example = json.loads(
        (ROOT / "daily-models.glimmer.example.json").read_text(encoding="utf-8"))
    assert example["mode"] == "B"
    assert example["endpoints"]["glimmer"].endswith(":18082/v1")
    assert example["contexts"] == [8192, 32768]

def test_llama_server_auto_install():
    helper = (ROOT / "LlamaServer.ps1").read_text(encoding="utf-8")
    # Official release assets, verified 2026-12-24 (b13679), with the
    # Glimmer support floor from Meta's docs (b10353).
    assert "ggml-org/llama.cpp/releases" in helper
    assert "bin-win-cuda-12.4-x64.zip" in helper
    assert "cudart-llama-bin-win-cuda-12.4-x64.zip" in helper
    assert "10353" in helper and "b13679" in helper
    assert "Expand-Archive" in helper
    # An existing server is preferred; installation is only a fallback.
    assert "Find-LlamaServer" in helper and "Install-LlamaServer" in helper
    setup = (ROOT / "Setup-Glimmer.ps1").read_text(encoding="utf-8")
    assert "Install-LlamaServer" in setup and "SkipServerDownload" in setup
    start = (ROOT / "Start-Glimmer.ps1").read_text(encoding="utf-8")
    assert "Install-LlamaServer" in start and "NoInstall" in start
    # Waiting displays name Glimmer, not a generic model server.
    daily = (ROOT / "work/EVA/Start-Daily.ps1").read_text(encoding="utf-8")
    assert "Glimmer (llama-server)" in daily
    start_eva = (ROOT / "Start-EVA.ps1").read_text(encoding="utf-8")
    assert "Waiting for Glimmer (llama-server, 127.0.0.1:18082)" in start_eva


def test_mode_b_low_reasoning_and_notice_names_primary(tmp_path, monkeypatch):
    """2026-12-24 real machine: Glimmer healthy on 18082, library
    question failed and only the stopped Qwen 8000 was named.
    Glimmer's template defaults to high reasoning and reasoning
    tokens count against max_tokens, so small EVA budgets return
    empty content; the notice must also name the primary."""
    path = workspace(tmp_path)
    cfg = tmp_path / "settings.json"
    monkeypatch.setattr(dm, "CONFIG", cfg)
    cfg.write_text(json.dumps({**CONFIG, "mode": "B"}))
    bodies = []

    def glimmer(req):
        if req.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [
                {"id": "muse-glimmer-1.5-iq3s"}]})
        bodies.append(json.loads(req.content))
        return httpx.Response(200, json={"choices": [
            {"message": {"content": "ok"}, "finish_reason": "stop"}]})

    def qwen_down(req):
        raise httpx.ConnectError("LAMQ stopped", request=req)

    transports = {
        dm.BACKENDS["qwen"]: httpx.MockTransport(qwen_down),
        dm.BACKENDS["glimmer"]: httpx.MockTransport(glimmer),
    }

    async def run():
        daily = Daily(path)
        app = EVA(path / "eva.db", path / "experiments", daily=daily,
                  transports=transports)
        try:
            daily.configure(app)
            for name in dm.BACKENDS.values():
                row = app.store.get("intelligence_backends", name)
                assert row["reasoning_effort"] == "low"
            await app.registry.refresh()
            req = InferenceRequest(
                "chat", [{"role": "user", "content": "test"}],
                local_only=True, token_budget=260)
            await app.router.generate(req)
            assert bodies[-1]["reasoning_effort"] == "low"
            assert bodies[-1]["chat_template_kwargs"] == {
                "reasoning_strength": "low"}
            notice = app.model_connection_notice(
                "推論に失敗しました: muse-glimmer-1.5-iq3s "
                "(IncompleteGeneration)")
            assert "Glimmer http://127.0.0.1:18082/v1（接続中）" in notice
            assert "Qwen http://127.0.0.1:8000/v1（未接続" in notice
            assert "IncompleteGeneration" in notice
        finally:
            await app.close()

    asyncio.run(run())


def test_glimmer_server_log_and_low_reasoning_flags():
    start = (ROOT / "Start-Glimmer.ps1").read_text(encoding="utf-8")
    # Low reasoning server-wide, and a log that can never be empty:
    # header line plus llama-server's own --log-file.
    assert "LLAMA_ARG_CHAT_TEMPLATE_KWARGS" in start
    assert '"reasoning_strength":"low"' in start
    assert '"--reasoning-effort", "low"' in start
    assert '"--log-file", $log' in start
    assert "Add-Content -LiteralPath $log" in start
    assert "-RedirectStandardOutput $log" not in start


def test_mode_c_chat_falls_back_to_glimmer_when_qwen_down(tmp_path, monkeypatch):
    """Audit 2026-12-24: mode C routed chat to Qwen with Qwen as the
    only fallback, so chat stalled when Qwen stopped even though
    Glimmer was healthy."""
    path = workspace(tmp_path)
    cfg = tmp_path / "settings.json"
    monkeypatch.setattr(dm, "CONFIG", cfg)
    cfg.write_text(json.dumps({**CONFIG, "mode": "C"}))
    posted = []

    def qwen_down(req):
        raise httpx.ConnectError("lamq stopped", request=req)

    transports = {
        dm.BACKENDS["qwen"]: httpx.MockTransport(qwen_down),
        dm.BACKENDS["glimmer"]: httpx.MockTransport(
            _handler("muse-glimmer-1.5-iq3s", posted, 18082)),
    }

    async def run():
        daily = Daily(path)
        app = EVA(path / "eva.db", path / "experiments", daily=daily,
                  transports=transports)
        try:
            daily.configure(app)
            await app.registry.refresh()
            for task in ("chat", "think"):
                req = InferenceRequest(
                    task, [{"role": "user", "content": "test"}],
                    local_only=True)
                options = app.router.ranked(req)
                assert [row["model_id"] for _, row in options] == [
                    "muse-glimmer-1.5-iq3s"]
                await app.router.generate(req)
                assert posted[-1] == "muse-glimmer-1.5-iq3s"
        finally:
            await app.close()

    asyncio.run(run())


def test_start_glimmer_checks_model_id_of_existing_server():
    start = (ROOT / "Start-Glimmer.ps1").read_text(encoding="utf-8")
    assert 'if ($ids -contains "muse-glimmer-1.5-iq3s")' in start
    assert "already serves a different model" in start
