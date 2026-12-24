"""Remaining PC-operation / startup / GUI fixes:

1. Public information is directly selectable from the PC-operation menu
   (pc.search_web / pc.fetch_url return text to EVA; no browser window,
   no approval; credential/login territory still refused).
2. app.close() shutdown order is bounded and failure-isolated, so a
   stuck task/component neither freezes exit nor skips the save.
3. A disconnected local model is a managed state: backoff reconnect,
   endpoint/error/next-retry presentation, bounded chat wait, and
   automatic resume when it connects.
"""
import asyncio
import sqlite3
import time
from types import SimpleNamespace

import pytest

from eva import pc_operation
from eva.cognition import session, session_prompt


def make_broker(tmp_path, **kwargs):
    return pc_operation.Broker(
        launcher=lambda argv: None,
        output_dir=str(tmp_path / "out"),
        allowed_roots=(str(tmp_path),), **kwargs)


HTML = (b"<html><head><title>T</title><style>x{}</style></head><body>"
        b"<script>secret()</script><h1>Heading</h1>"
        b"<p>First <a href='https://example.org/a'>link</a> text.</p>"
        b"<p>Second paragraph.</p></body></html>")


# -- 1. public direct selection -------------------------------------------

def test_fetch_url_returns_text_with_links(tmp_path):
    seen = []
    def fetcher(url):
        seen.append(url)
        return 200, url, "text/html; charset=utf-8", HTML
    broker = make_broker(tmp_path, public_fetcher=fetcher)
    receipt = broker.fetch_url(
        pc_operation.FetchUrlRequest("https://example.org/page"))
    assert receipt.status == "done"
    assert "Heading" in receipt.content
    assert "link (https://example.org/a)" in receipt.content
    assert "secret()" not in receipt.content
    assert seen == ["https://example.org/page"]


def test_search_web_fetches_results_directly(tmp_path):
    seen = []
    def fetcher(url):
        seen.append(url)
        return 200, url, "text/html", HTML
    broker = make_broker(tmp_path, public_fetcher=fetcher)
    receipt = broker.execute("pc.search_web",
                             pc_operation.SearchWebRequest("river sediment"))
    assert receipt.status == "done"
    assert receipt.capability == "pc.search_web"
    assert seen and "bing.com/search" in seen[0]
    assert "river+sediment" in seen[0]
    assert "Second paragraph." in receipt.content


def test_fetch_paging_and_binary(tmp_path):
    body = ("x" * 100).encode()
    broker = make_broker(
        tmp_path,
        public_fetcher=lambda url: (200, url, "text/plain", body))
    page = broker.fetch_url(pc_operation.FetchUrlRequest(
        "https://example.org/a.txt", offset=90, max_chars=5))
    assert page.content == "xxxxx"
    assert "next_offset=95" in page.detail
    broker2 = make_broker(
        tmp_path,
        public_fetcher=lambda url: (200, url, "image/png", b"\x89PNG"))
    binary = broker2.fetch_url(
        pc_operation.FetchUrlRequest("https://example.org/a.png"))
    assert binary.status == "done" and binary.content == ""
    assert "image/png" in binary.detail


def test_fetch_login_territory_refused(tmp_path):
    broker = make_broker(tmp_path, public_fetcher=lambda url: (
        200, url, "text/html", HTML))
    credential = broker.fetch_url(pc_operation.FetchUrlRequest(
        "https://user:pass@example.org/"))
    assert credential.status == "refused"
    assert credential.reason == "credential_url_refused"

    def login(url):
        raise pc_operation.ExternalHttpError(401, "login required")
    broker2 = make_broker(tmp_path, public_fetcher=login)
    receipt = broker2.fetch_url(
        pc_operation.FetchUrlRequest("https://example.org/private"))
    assert receipt.status == "refused"
    assert receipt.reason == "login_step_reached_http_401"


def test_fetch_failure_detail_and_stop(tmp_path):
    def boom(url):
        raise TimeoutError("dns_timeout:example.org:5s")
    broker = make_broker(tmp_path, public_fetcher=boom)
    receipt = broker.fetch_url(
        pc_operation.FetchUrlRequest("https://example.org/"))
    assert receipt.status == "launch_failed"
    assert "TimeoutError" in receipt.error
    broker.stop()
    assert broker.fetch_url(pc_operation.FetchUrlRequest(
        "https://example.org/")).reason == "stopped_or_revoked"
    assert broker.available_capabilities() == ()


def test_public_capabilities_in_menu_and_guide(tmp_path):
    broker = make_broker(tmp_path)
    caps = broker.available_capabilities()
    assert "pc.fetch_url" in caps and "pc.search_web" in caps
    typed = session._pc_typed_request(
        "pc.search_web", {"query": "q", "offset": 3, "max_chars": 50})
    assert isinstance(typed, pc_operation.SearchWebRequest)
    assert (typed.query, typed.offset, typed.max_chars) == ("q", 3, 50)
    typed = session._pc_typed_request(
        "pc.fetch_url", {"url": "https://example.org/"})
    assert isinstance(typed, pc_operation.FetchUrlRequest)
    assert "pc.search_web" in session_prompt.PC_OPERATION_GUIDE
    assert "pc.fetch_url" in session_prompt.PC_OPERATION_GUIDE
    assert "直接選ばず" not in session_prompt.input_channels_guide(
        ["Wikipedia"])


def test_default_fetcher_against_local_http_server():
    """Real fetcher mechanics (redirect validation, decoding) on a
    loopback server; no external network."""
    import http.server
    import threading

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/redir":
                self.send_response(302)
                self.send_header("Location", "/page")
                self.end_headers()
            elif self.path == "/evil":
                self.send_response(302)
                self.send_header("Location",
                                 "https://user:pass@example.org/")
                self.end_headers()
            else:
                body = "<html><body><p>hello</p></body></html>".encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        status, final, _ctype, body = pc_operation._default_public_fetcher(
            base + "/redir")
        assert status == 200 and final.endswith("/page")
        assert b"hello" in body
        with pytest.raises(ValueError):
            pc_operation._default_public_fetcher(base + "/evil")
    finally:
        server.shutdown()
        thread.join(timeout=5)


# -- 2. close order ---------------------------------------------------------

def test_app_close_bounded_and_isolated(tmp_path):
    from eva.app import EVA

    async def run():
        app = EVA(tmp_path / "eva.db", tmp_path / "experiments")
        order = []

        release = {"stop": False}

        async def stuck():
            # Ignores cancellation: shutdown must not wait forever.
            while not release["stop"]:
                try:
                    await asyncio.sleep(60)
                except asyncio.CancelledError:
                    continue

        async def failing():
            order.append("hub")
            raise RuntimeError("hub boom")

        async def hanging():
            order.append("research")
            await asyncio.sleep(60)

        async def ok(name):
            order.append(name)

        app.workers["stuck"] = asyncio.create_task(stuck(), name="stuck")
        await asyncio.sleep(0.05)  # let it actually start running
        app.hub.close = failing
        app.research.close = hanging
        app.router.close = lambda: ok("router")
        app.registry.close = lambda: ok("registry")
        started = time.monotonic()
        await app.close(task_timeout=0.3, step_timeout=0.3)
        elapsed = time.monotonic() - started
        assert elapsed < 5
        # Research hung and hub failed, yet later steps still ran and
        # the store was closed last.  Hub/research/router close in
        # parallel (no dependency between them); the registry, which
        # the router uses, still closes after them.
        assert set(order[:3]) == {"hub", "research", "router"}
        assert order[3] == "registry"
        assert any(e.startswith("hub:") for e in app.close_errors)
        assert any(e.startswith("research:") for e in app.close_errors)
        assert any(e.startswith("tasks_stuck:") for e in app.close_errors)
        with pytest.raises(sqlite3.ProgrammingError):
            app.store.db.execute("SELECT 1")
        # Idempotent: a second close is a no-op, not an error.
        await app.close(task_timeout=0.1, step_timeout=0.1)
        # Saved state survived: reopening sees the close_errors record.
        from eva.memory import Store
        store = Store(tmp_path / "eva.db")
        try:
            record = store.get("operational", "close_errors", {})
            assert record.get("errors")
        finally:
            store.close()
        release["stop"] = True
        app.workers["stuck"].cancel()
        await asyncio.gather(app.workers["stuck"], return_exceptions=True)

    asyncio.run(run())


def test_bridge_shutdown_bounded(tmp_path, monkeypatch):
    try:
        from PySide6.QtWidgets import QApplication
        from eva import gui
    except ImportError as exc:  # e.g. libEGL missing in this VM
        pytest.skip(f"PySide6 GUI unavailable here: {exc}")
    QApplication.instance() or QApplication([])

    closed = []

    class FakeApp:
        assistant_notice = None

        def __init__(self, *args, **kwargs):
            pass

        async def start(self):
            pass

        def snapshot(self):
            return {}

        async def close(self):
            closed.append(True)

    monkeypatch.setattr(gui, "EVA", FakeApp)
    monkeypatch.setattr(gui.Bridge, "_snapshot", staticmethod(lambda app: {}))

    async def run():
        bridge = gui.Bridge(tmp_path / "eva.db", tmp_path / "exp")
        task = asyncio.create_task(bridge._run())
        await asyncio.sleep(0.1)

        release = {"stop": False}

        async def stuck():
            while not release["stop"]:
                try:
                    await asyncio.sleep(60)
                except asyncio.CancelledError:
                    continue

        bridge.peer_task = asyncio.create_task(stuck())
        await asyncio.sleep(0.05)
        bridge.stop()
        started = time.monotonic()
        # Peer ignores cancellation; the 10s bound is shortened by
        # cancelling the wait indirectly is not possible, so just
        # assert it finishes well under the stuck task's lifetime by
        # racing with a generous timeout after patching wait below.
        await asyncio.wait_for(task, timeout=15)
        assert time.monotonic() - started < 15
        assert closed == [True]
        release["stop"] = True
        bridge.peer_task.cancel()
        await asyncio.gather(bridge.peer_task, return_exceptions=True)

    asyncio.run(run())


# -- 3. model connection ----------------------------------------------------

def test_registry_connection_status_and_backoff(tmp_path):
    from eva.intelligence.registry import Registry
    from eva.memory import Store

    async def run():
        store = Store(tmp_path / "eva.db")
        try:
            registry = Registry(store)
            registry.configure("compatible", "http://127.0.0.1:8000/v1",
                               key="daily-lamq")
            # Nothing listens on 8000 here: refresh records a managed
            # offline state with endpoint, error and next retry.
            await registry.refresh()
            rows = {row["key"]: row
                    for row in registry.connection_status()}
            row = rows["daily-lamq"]
            assert row["status"] == "offline"
            assert row["url"] == "http://127.0.0.1:8000/v1"
            assert row["failures"] >= 1
            assert row["error"]
            assert 0 < row["retry_in_seconds"] <= 2.5
            assert 0.5 <= registry.retry_delay() <= 2.5
            # Backoff grows, capped at the healthy interval.
            assert Registry._retry_delay(1) == 2.
            assert Registry._retry_delay(3) == 8.
            assert Registry._retry_delay(99) == 28.
            for key in list(registry.connection):
                registry._note_connection(key, "disabled")
            assert registry.retry_delay() == 28.
            registry._note_connection("daily-lamq", "online")
            row = {r["key"]: r for r in registry.connection_status()}[
                "daily-lamq"]
            assert row["failures"] == 0 and row["retry_in_seconds"] is None
            await registry.close()
        finally:
            store.close()

    asyncio.run(run())


def test_router_waits_for_reconnect_and_notice_is_measured(tmp_path):
    from eva.app import EVA
    from eva.intelligence.backends import InferenceRequest

    async def run():
        app = EVA(tmp_path / "eva.db", tmp_path / "experiments")
        try:
            app.router.model_wait_seconds = 0.3
            request = InferenceRequest("chat", [], priority=0,
                                       local_only=True)
            # No route and backend unchecked: bounded wait, immediate
            # reconnect trigger, then give up (caller falls back).
            started = time.monotonic()
            await app.router._await_route(request)
            assert time.monotonic() - started < 2
            assert app.registry.refresh_requested.is_set()
            # Notice only once a backend is measured offline.
            assert app.model_connection_notice() == ""
            app.registry.configure("compatible",
                                   "http://127.0.0.1:8000/v1",
                                   key="daily-lamq")
            app.registry._note_connection(
                "daily-lamq", "offline", "ConnectError: refused")
            config = app.store.get("intelligence_backends", "daily-lamq")
            app.store.put("intelligence_backends", "daily-lamq",
                          {**config, "status": "offline"})
            notice = app.model_connection_notice()
            assert "モデル未接続" in notice
            assert "127.0.0.1:8000" in notice
            assert "自動で繋がり" in notice
            # Route appearing ends the wait at once.
            app.router.ranked = lambda req: [("k", {"backend_id": "b"})]
            started = time.monotonic()
            await app.router._await_route(request)
            assert time.monotonic() - started < 0.2
        finally:
            await app.close(task_timeout=1., step_timeout=1.)

    asyncio.run(run())


def test_snapshot_and_daily_status_carry_model_connection(tmp_path):
    from eva.app import EVA
    from eva.daily import Daily, profile

    async def run():
        path = tmp_path / "daily"
        path.mkdir()
        profile(path)
        daily = Daily(path)
        app = EVA(path / "eva.db", path / "experiments", daily=daily)
        try:
            daily.configure(app)
            snapshot = app.snapshot()
            rows = snapshot["model_connection"]
            assert any(row["url"] == "http://127.0.0.1:8000/v1"
                       for row in rows)
            status = daily.status(app, "running")
            assert any(row.get("url") == "http://127.0.0.1:8000/v1"
                       and "retry_in_seconds" in row
                       for row in status["backends"])
        finally:
            await app.close(task_timeout=1., step_timeout=2.)

    asyncio.run(run())
