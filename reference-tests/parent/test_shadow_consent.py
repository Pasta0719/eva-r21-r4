"""Deterministic interleavings at the two suspended consent boundaries."""
import asyncio
import sys

import pytest

from eva.learning import shadow_admission as shadow
from test_cognition_session import app_for
from test_method_outcomes import fixture
from test_shadow_admission import staged

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="same Linux shadow scope as the admitted worker")


@pytest.mark.parametrize("phase", ["prove", "run"])
def test_valid_new_owner_selection_supersedes_inflight_phase(tmp_path, monkeypatch, phase):
    async def go():
        app, backend, _, _, methods = await fixture(tmp_path)
        try:
            plans = await staged(app, tmp_path)
            gate = shadow.ShadowAdmission(app)
            first = gate.confirm_trusted_local_selection(plans, methods)
            before = app.store.db.serialize()
            old_proof = await gate.prove(first) if phase == "run" else None
            entered = asyncio.Event()
            cancellation_started = asyncio.Event()
            blocked_reap = asyncio.Event()
            reaped = asyncio.Event()
            if phase == "prove":
                original = shadow.Laboratory.evaluate
            else:
                original = shadow.benchmark

            async def hold_first(*args, **kwargs):
                if not entered.is_set():
                    entered.set()
                    try:
                        await asyncio.Future()
                    finally:
                        # Represent a child whose cancellation has started
                        # but whose pipes/process still have to be cleaned up.
                        cancellation_started.set()
                        await blocked_reap.wait()
                        reaped.set()
                return await original(*args, **kwargs)

            if phase == "prove":
                monkeypatch.setattr(shadow.Laboratory, "evaluate", hold_first)
                pending = asyncio.create_task(gate.prove(first))
            else:
                monkeypatch.setattr(shadow, "benchmark", hold_first)
                pending = asyncio.create_task(gate.run(old_proof))
            try:
                await asyncio.wait_for(entered.wait(), 2)
                # Distinct study order gives B a new, valid frozen protocol.
                second = gate.confirm_trusted_local_selection(plans[::-1], methods)
                await asyncio.wait_for(cancellation_started.wait(), 2)
                assert not pending.done() and not reaped.is_set()
                assert gate._proof is None
                if phase == "run":
                    with pytest.raises(shadow.AdmissionError, match="reproduced_local_reference"):
                        await gate.run(old_proof)
                with pytest.raises(shadow.AdmissionError, match="already_running"):
                    await gate.prove(second)
                assert gate._approval[0] is second
            finally:
                blocked_reap.set()
            with pytest.raises(shadow.AdmissionError, match="consent_superseded"):
                await asyncio.wait_for(pending, 3)
            assert reaped.is_set() and gate._proof is None
            # B's token was not consumed in the rejected lease attempt.
            new_proof = await gate.prove(second)
            assert gate._proof[0] is new_proof and app.store.db.serialize() == before
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())


def test_invalid_selection_and_forged_tickets_do_not_change_existing_consent(tmp_path):
    async def go():
        app, backend, _, _, methods = await fixture(tmp_path)
        try:
            plans = await staged(app, tmp_path)
            gate = shadow.ShadowAdmission(app)
            first = gate.confirm_trusted_local_selection(plans, methods)
            revision = gate._consent_revision
            with pytest.raises(shadow.AdmissionError, match="two_to_eight"):
                gate.confirm_trusted_local_selection(plans[:1], methods)
            with pytest.raises(shadow.AdmissionError, match="explicit_selection_approval"):
                await gate.prove(shadow.Ticket(first.token))
            assert gate._approval[0] is first and gate._consent_revision == revision
            proof = await gate.prove(first)
            with pytest.raises(shadow.AdmissionError, match="reproduced_local_reference"):
                await gate.run(shadow.Ticket(proof.token))
            assert gate._proof[0] is proof and gate._consent_revision == revision
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())


def test_permission_snapshot_refuses_overflow_before_any_worker(tmp_path):
    async def go():
        app,backend=await app_for(tmp_path,lambda req: pytest.fail("unexpected service call"))
        try:
            for i in range(101):
                app.store.put("permissions",f"synthetic_permit_{i}",{"enabled":False})
            gate=shadow.ShadowAdmission(app)
            with pytest.raises(shadow.AdmissionError,match="permission_snapshot_exceeds_bound"):
                gate.confirm_trusted_local_selection([],[])
            assert gate._approval is None and gate._consent_revision == 0 and not app.workers
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())
