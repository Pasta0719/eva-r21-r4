import asyncio
from copy import deepcopy
import os
import signal
import sys

import pytest

from eva.learning import composition_worker as worker
from eva.learning.composition_probe import TrainingProblem
from eva.learning.method_outcomes import freeze
from test_composition_probe import fresh_targets
from test_method_outcomes import fixture

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="isolated composition worker is Linux-only")


def tiny():
    examples = [(x, x.lower()) for x in (" TuFA ", " OXE ", " QUAY   ", "BRACKISH")]
    return TrainingProblem("source-not-serialized", "private-description-not-serialized", "text", "text", tuple(examples))


def test_real_isolated_composition_preserves_outcomes_and_normal_origin(tmp_path):
    async def go():
        app, backend, _, _, method_ids = await fixture(tmp_path)
        try:
            original = app.store.db.serialize()
            study = freeze(app.store, fresh_targets(), method_ids)
            measurement = asyncio.create_task(worker.benchmark(app.store, study))
            beats = 0
            while not measurement.done():
                await asyncio.sleep(.015)
                beats += 1
            result = await measurement
            assert beats >= 2
            assert app.store.db.serialize() == original
            assert result["live_adoption_allowed"] is False
            pairs = []
            for row in result["results"]:
                print("isolated composition:", row["task"], f'{row["search_worker_wall_s"]:.4f}s child',
                      [(row[arm]["exact_matches"], row[arm]["search"]["feature_attempts"],
                        row[arm]["search"]["preprocessing_trials"], row[arm]["search"]["dsl_calls"],
                        row[arm]["search"]["completed_dsl_steps"], round(row[arm]["search"]["elapsed_search_s"],6))
                       for arm in ("baseline", "prototype")])
                assert row["search_worker_pid"] != os.getpid()
                assert row["confinement"] == "linux_seccomp_no_open_socket_spawn"
                assert 0 < row["search_worker_wall_s"] <= worker.MAX_TIMEOUT
                base, probe = row["baseline"], row["prototype"]
                assert base["search"]["feature_attempts"] == probe["search"]["feature_attempts"] <= 24
                for arm in (base, probe):
                    assert arm["status"] == "reproduced" and arm["comparison_receipt"]
                    assert arm["preservation"]["matches"] == arm["preservation"]["total"] == 12
                pairs.append((base["exact_matches"], probe["exact_matches"]))
            assert pairs == [(0,4),(0,4),(0,4),(4,4)]
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())


def test_cancel_after_real_launch_reaps_child_and_can_rerun(monkeypatch):
    async def go():
        start = asyncio.Event()
        children = []
        real = asyncio.create_subprocess_exec
        async def observe(*args, **kwargs):
            assert set(kwargs["env"]) == {"LANG", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"}
            process = await real(*args, **kwargs)
            children.append(process)
            start.set()
            return process
        monkeypatch.setattr(worker.asyncio, "create_subprocess_exec", observe)
        running = asyncio.create_task(worker.search_worker(tiny(), {}, ()))
        await asyncio.wait_for(start.wait(), 2)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(running, 3)
        assert len(children) == 1 and children[0].returncode == -signal.SIGKILL
        result = await worker.search_worker(tiny(), {}, ())
        assert result["worker_pid"] == children[1].pid and children[1].returncode == 0
    asyncio.run(go())


def test_real_crash_and_timeout_never_return_partial_result(monkeypatch):
    async def go():
        children = []
        real = asyncio.create_subprocess_exec
        async def crash(*args, **kwargs):
            process = await real(*args, **kwargs)
            children.append(process)
            if len(children) == 1:
                process.kill()  # only this test's own subprocess
            return process
        monkeypatch.setattr(worker.asyncio, "create_subprocess_exec", crash)
        with pytest.raises(worker.WorkerFailure, match="signal"):
            await worker.search_worker(tiny(), {}, ())
        with pytest.raises(worker.WorkerFailure, match="timeout"):
            await worker.search_worker(tiny(), {}, (),timeout=.025)
        assert len(children)==2 and all(child.returncode == -signal.SIGKILL for child in children)
        payload = {"version":1,"input_type":"text","output_type":"text","training":[],"skills":[],"seeds":[],
                   "holdout":[["private", "label"]]}
        with pytest.raises(ValueError,match="schema"):
            worker.decode(payload)
    asyncio.run(go())


def test_rejects_impossible_work_receipts_from_real_child():
    async def go():
        problem = tiny()
        response = await worker.search_worker(problem, {}, ())
        response.pop("subprocess_wall_s")
        job = {"version":1,"input_type":"text","output_type":"text","training":list(problem.training),
               "skills":[],"seeds":[]}
        pid = response["worker_pid"]
        assert worker._read_result(response,job,problem,{},pid)==response
        for key,value in [("dsl_calls",0),("fitted_programs",500),("preprocessing_trials",1),
                          ("completed_dsl_steps",0),("failures",9999)]:
            changed = deepcopy(response)
            changed["arms"][0][key] = value
            with pytest.raises(worker.WorkerFailure, match="impossible_counters|bad_arm"):
                worker._read_result(changed,job,problem,{},pid)
    asyncio.run(go())
