"""Shutdown must not stack sequential timeouts or repeat a fresh backup.

Real machine 2026-12-24: closing EVA sat on the saving message long
enough for the owner to ask whether it always took that long.  The
waits were sequential 10s timeouts (bridge calls, background tasks,
hub, research, router, registry, daily up to 30s) plus a full final
backup copy minutes after the periodic one.
"""
import asyncio
import time
from types import SimpleNamespace

from eva.daily import Daily
from eva.kernel import now


def test_fresh_backup_is_not_repeated_at_shutdown(tmp_path):
    daily = object.__new__(Daily)
    daily.backup_status = "saved"
    daily.backup_at = now()
    copied = []
    app = SimpleNamespace(store=SimpleNamespace(
        checkpoint=lambda: copied.append("checkpoint"),
        backup=lambda: copied.append("backup")))
    daily.backup_allowed = lambda app: True
    assert daily.backup(app, max_age_seconds=600.) is False
    assert copied == []


def test_stale_backup_still_runs_at_shutdown(tmp_path):
    daily = object.__new__(Daily)
    daily.backup_status = "saved"
    daily.backup_at = "2020-01-01T00:00:00+00:00"
    daily.backup_failures = 0
    copied = []
    app = SimpleNamespace(store=SimpleNamespace(
        checkpoint=lambda: copied.append("checkpoint"),
        backup=lambda: copied.append("backup")))
    daily.backup_allowed = lambda app: True
    daily.backup(app, max_age_seconds=600.)
    assert copied == ["checkpoint", "backup"]
    assert daily.backup_status == "saved"


def test_close_steps_run_in_parallel_not_stacked(tmp_path):
    from eva.app import EVA

    async def run():
        app = EVA(tmp_path / "eva.db", tmp_path / "experiments")

        async def slow(name):
            await asyncio.sleep(0.4)

        app.hub.close = lambda: slow("hub")
        app.research.close = lambda: slow("research")
        app.router.close = lambda: slow("router")
        app.registry.close = lambda: slow("registry")
        started = time.monotonic()
        await app.close(task_timeout=0.2, step_timeout=2.)
        elapsed = time.monotonic() - started
        # Sequential would be >= 1.6s; parallel hub/research/router
        # plus the registry after them is ~0.8s.
        assert elapsed < 1.3, elapsed
        assert app.close_phase == "状態の保存"

    asyncio.run(run())
