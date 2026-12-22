"""Run the typed-only prototype in a capped, cancel-safe offline subprocess."""
import asyncio
from contextlib import closing
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
from uuid import uuid4
import tempfile
from time import perf_counter

import sklearn

from eva.dsl import MAX_STEPS, validate
from eva.kernel import canonical, digest
from eva.laboratory import Laboratory
from eva.laboratory.guarded_input import send_guarded
from eva.learning import Task
from eva.learning.composition_probe import ATOM_TRIALS, CAP, TrainingProblem
from eva.learning.method_outcomes import Study, _arm, freeze
from eva.learning.proposal_worker_protocol import check_plan_result, decode_plan_job
from eva.memory import Store

MAX_DATA = 384 * 1024
MAX_TIMEOUT = 15.
WORKER = Path(__file__).with_name("_composition_worker.py").resolve()
COUNTS = {"feature_attempts", "preprocessing_trials", "composed_trials", "fitted_programs", "dsl_calls",
          "completed_dsl_steps", "failures"}
ARM_KEYS = COUNTS | {"elapsed_search_s", "stop_reason", "candidate", "winner_lane", "score", "steps"}


class WorkerFailure(RuntimeError):
    pass


def decode(payload):
    """Accept typed values/ASTs only. No file locations, permissions or code."""
    if type(payload) is not dict or set(payload) != {"version", "input_type", "output_type", "training", "skills", "seeds"}:
        raise ValueError("composition_worker_schema")
    if type(payload["version"]) is not int or payload["version"] != 1:
        raise ValueError("composition_worker_version")
    ins, outs, training = payload["input_type"], payload["output_type"], payload["training"]
    if type(training) is not list or not 4 <= len(training) <= 60:
        raise ValueError("composition_worker_training")
    # Existing validator enforces types/split with real oracles; here only the
    # training DTO is permitted. Do not manufacture a holdout to validate it.
    from eva.dsl import TYPES, typecheck
    from eva.learning import input_signature
    if (type(ins) is not str or type(outs) is not str or ins not in TYPES or outs not in TYPES
            or not all(type(row) is list and len(row) == 2 and typecheck(row[0], ins) and
                       typecheck(row[1], outs) for row in training)
            or len({input_signature(row[0]) for row in training}) < 4):
        raise ValueError("composition_worker_training")
    entries = payload["skills"]
    if (type(entries) is not list or len(entries) > 23 or not all(
            type(item) is list and len(item) == 2 and type(item[0]) is str and
            1 <= len(item[0]) <= 96 and type(item[1]) is dict for item in entries)):
        raise ValueError("composition_worker_skills")
    skills = dict(entries)
    if len(skills) != len(entries):
        raise ValueError("composition_worker_skills")
    for executable in skills.values():
        if set(executable) != {"input_type", "output_type", "ast"}:
            raise ValueError("composition_worker_skill_program")
        validate(executable, skills)
    seeds = payload["seeds"]
    if type(seeds) is not list or len(seeds) > 8:
        raise ValueError("composition_worker_seeds")
    for ast in seeds:
        if type(ast) is not dict or ast.get("type") not in TYPES:
            raise ValueError("composition_worker_seeds")
        validate({"input_type": ins, "output_type": ast["type"], "ast": ast}, skills)
    return TrainingProblem("offline:typed", "", ins, outs, tuple(training)), skills, tuple(seeds)


async def _cleanup(process):
    if process.returncode is None:
        try:
            process.kill()
        except ProcessLookupError:
            pass
    process.stdin.close()
    async def drain(stream):
        while await stream.read(65536):
            pass
    # A stopped writer may have filled an asyncio pipe. Drain after killing
    # rather than waiting forever for a paused pipe transport to finish.
    await asyncio.gather(drain(process.stdout), drain(process.stderr))
    await process.wait()


async def _exchange(process, encoded, *, source_check=None):
    if source_check is not None:
        await send_guarded(process, encoded, source_check)
    else:
        try:
            process.stdin.write(encoded)
            await process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            pass
        process.stdin.close()

    async def bounded(stream, cap):
        chunks, length = [], 0
        while data := await stream.read(min(65536, cap + 1 - length)):
            chunks.append(data)
            length += len(data)
            if length > cap:
                raise WorkerFailure("composition_worker_output_limit")
        return b"".join(chunks)

    async with asyncio.TaskGroup() as pipes:
        out = pipes.create_task(bounded(process.stdout, MAX_DATA))
        err = pipes.create_task(bounded(process.stderr, 8192))
    status = await process.wait()
    return status, out.result(), err.result()


def _read_result(response, job, problem, skills, pid):
    if (type(response) is not dict or set(response) != {"version", "input_digest", "worker_pid", "confinement", "arms"}
            or type(response["version"]) is not int or response["version"] != 1 or response["input_digest"] != digest(job)
            or type(response["worker_pid"]) is not int or response["worker_pid"] != pid
            or response["confinement"] != "linux_seccomp_no_open_socket_spawn"
            or type(response["arms"]) is not list or len(response["arms"]) != 2):
        raise WorkerFailure("composition_worker_bad_receipt")
    arms = response["arms"]
    n = len(problem.training)
    for idx, row in enumerate(arms):
        if (type(row) is not dict or not COUNTS <= set(row) <= ARM_KEYS
                or any(type(row[k]) is not int or row[k] < 0 for k in COUNTS)
                or type(row["elapsed_search_s"]) not in (int, float)
                or not 0 <= row["elapsed_search_s"] <= MAX_TIMEOUT
                or row["stop_reason"] not in {"shared_feature_cap", "baseline_exhausted", "prototype_exhausted", "both_exhausted"}
                or row["preprocessing_trials"] + row["composed_trials"] > row["feature_attempts"]):
            raise WorkerFailure("composition_worker_bad_arm")
        attempts, fitted = row["feature_attempts"], row["fitted_programs"]
        calls, steps, fail = row["dsl_calls"], row["completed_dsl_steps"], row["failures"]
        max_variants = 4 if problem.output_type == "bool" else 1
        if (not 0 <= attempts <= CAP or not attempts <= calls <= n * (attempts + fitted)
                or fitted > max_variants * attempts or fail > attempts + fitted
                or not calls - fail <= steps <= calls * MAX_STEPS
                or row["preprocessing_trials"] > ATOM_TRIALS
                or (idx == 0 and (row["preprocessing_trials"] or row["composed_trials"]))
                or (row["stop_reason"] == "shared_feature_cap") != (attempts == CAP)):
            raise WorkerFailure("composition_worker_impossible_counters")
        candidate = row["candidate"]
        lane = row["winner_lane"]
        if candidate is None:
            if lane is not None or "score" in row or "steps" in row:
                raise WorkerFailure("composition_worker_bad_candidate_summary")
        else:
            if (not row["feature_attempts"] or type(candidate) is not dict or set(candidate) != {"input_type", "output_type", "ast"}
                    or (candidate["input_type"], candidate["output_type"]) != (problem.input_type, problem.output_type)):
                raise WorkerFailure("composition_worker_bad_types")
            if (not fitted or lane not in ({"legacy"} if idx == 0 else {"legacy", "operand", "composition"})
                    or (lane == "composition" and not row["composed_trials"])
                    or (lane == "operand" and not row["preprocessing_trials"])
                    or type(row["score"]) not in (int, float) or not 0 <= row["score"] <= 1
                    or type(row["steps"]) not in (int, float) or not 1 <= row["steps"] <= MAX_STEPS):
                raise WorkerFailure("composition_worker_bad_candidate_summary")
            validate(candidate, skills)  # hostile or corrupt candidate is never evaluated by the parent
    if (arms[0]["feature_attempts"], arms[0]["stop_reason"]) != (arms[1]["feature_attempts"], arms[1]["stop_reason"]):
        raise WorkerFailure("composition_worker_mismatched_attempts")
    return response


async def search_worker(problem, skills, seeds, *, timeout=MAX_TIMEOUT, source_check=None):
    """Bound wall time and return diagnostics, never partial candidate output."""
    if sys.platform != "linux" or not math.isfinite(timeout) or not 0 < timeout <= MAX_TIMEOUT:
        raise ValueError("composition_worker_not_available")
    if type(problem) is not TrainingProblem:
        raise ValueError("composition_worker_requires_training_only")
    if source_check is not None:
        source_check()
    # Keep typed program ordering from the frozen snapshot through the wire.
    job = {"version": 1, "input_type": problem.input_type, "output_type": problem.output_type,
           "training": list(problem.training), "skills": list(skills.items()), "seeds": list(seeds)}
    return await _launch_worker(job, decode,
        lambda response, exact, pid: _read_result(response, exact, problem, skills, pid),
        timeout=timeout, source_check=source_check)


def _read_plan_result(response, job, pid):
    if (type(response) is not dict or
            set(response) != {"version", "input_digest", "worker_pid", "confinement", "training"}
            or type(response["version"]) is not int or response["version"] != 2
            or response["input_digest"] != digest(job)
            or type(response["worker_pid"]) is not int or response["worker_pid"] != pid
            or response["confinement"] != "linux_seccomp_no_open_socket_spawn"):
        raise WorkerFailure("proposal_worker_bad_receipt")
    check_plan_result(response["training"], job, MAX_TIMEOUT)
    return response


async def train_plan_worker(problem, plan, *, timeout=MAX_TIMEOUT, source_check=None):
    """Run one exact typed structural plan, with no held-out rows or adoption."""
    if sys.platform != "linux" or not math.isfinite(timeout) or not 0 < timeout <= MAX_TIMEOUT:
        raise ValueError("composition_worker_not_available")
    if type(problem) is not TrainingProblem:
        raise ValueError("composition_worker_requires_training_only")
    if source_check is not None:
        source_check()
    job = {"version": 2, "input_type": problem.input_type, "output_type": problem.output_type,
           "training": list(problem.training), "plan": plan}
    return await _launch_worker(job, decode_plan_job, _read_plan_result,
                                timeout=timeout, source_check=source_check)


async def incumbent_fit_worker(problem, skills, strategy, cap, seeds=(), *,
                               timeout=MAX_TIMEOUT, source_check=None):
    """Training-only fold or finalist search using the unchanged production function."""
    from eva.learning.incumbent_worker_protocol import check_result, decode_job

    if sys.platform != "linux" or not math.isfinite(timeout) or not 0 < timeout <= MAX_TIMEOUT:
        raise ValueError("composition_worker_not_available")
    if type(problem) is not TrainingProblem:
        raise ValueError("composition_worker_requires_training_only")
    if source_check is not None:
        source_check()
    job = {"version": 3, "input_type": problem.input_type, "output_type": problem.output_type,
           "training": list(problem.training), "skills": list(skills.items()), "seeds": list(seeds),
           "strategy": strategy, "feature_cap": cap}

    def read(response, exact, pid):
        if (type(response) is not dict
                or set(response) != {"version", "input_digest", "worker_pid", "confinement", "training"}
                or type(response["version"]) is not int or response["version"] != 3
                or response["input_digest"] != digest(exact)
                or type(response["worker_pid"]) is not int or response["worker_pid"] != pid
                or response["confinement"] != "linux_seccomp_no_open_socket_spawn"):
            raise WorkerFailure("incumbent_worker_bad_receipt")
        check_result(response["training"], exact, MAX_TIMEOUT)
        return response

    return await _launch_worker(job, decode_job, read, timeout=timeout, source_check=source_check)


def native_probe_available():
    """No WSL, direct or simulated fallback on a native non-Linux host."""
    return sys.platform == "linux" and WORKER.is_file()


async def attest_native_worker(*, source_check):
    """Bounded, empty-data boot challenge against the actual worker executable."""
    if not native_probe_available():
        raise WorkerFailure("composition_worker_not_available")
    job={"version":4,"challenge":uuid4().hex}

    def validate_probe(packet):
        if packet != job:
            raise ValueError("composition_probe_changed")

    def read(response, exact, pid):
        expected={"version":4,"input_digest":digest(exact),"worker_pid":pid,
                  "confinement":"linux_seccomp_no_open_socket_spawn"}
        if type(response) is not dict or response != expected:
            raise ValueError("composition_probe_bad_receipt")
        return response

    return await _launch_worker(job,validate_probe,read,timeout=MAX_TIMEOUT,
                                source_check=source_check)


async def _launch_worker(job, validate_job, read_result, *, timeout, source_check):
    encoded = canonical(job).encode("utf-8")
    if len(encoded) > MAX_DATA:
        raise ValueError("composition_payload_limit")
    job = json.loads(encoded)
    validate_job(job)
    trusted_dependencies = Path(sklearn.__file__).resolve().parents[1]
    env = {"OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "LANG": "C.UTF-8"}
    before = perf_counter()
    with tempfile.TemporaryDirectory(prefix="eva-search-child-") as cwd:
        # Shield startup so cancellation during fork cannot skip kill/wait.
        if source_check is not None:
            source_check()
        launch = asyncio.create_task(asyncio.create_subprocess_exec(
            sys.executable, "-I", "-B", "-S", str(WORKER), str(trusted_dependencies), cwd=cwd, env=env,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE))
        process = None
        try:
            async with asyncio.timeout(timeout):
                process = await asyncio.shield(launch)
                status, body, _ = await _exchange(process, encoded,
                                                  **({"source_check":source_check} if source_check is not None else {}))
            if source_check is not None:
                source_check()
            if status != 0:
                raise WorkerFailure("composition_worker_signal" if status < 0 else "composition_worker_failed")
            try:
                response = read_result(json.loads(body), job, process.pid)
            except (AttributeError, KeyError, TypeError, ValueError, RecursionError) as exc:
                raise WorkerFailure("composition_worker_bad_response") from exc
            return {**response, "subprocess_wall_s": perf_counter() - before}
        except TimeoutError as exc:
            raise WorkerFailure("composition_worker_timeout") from exc
        except ExceptionGroup as exc:
            raise WorkerFailure("composition_worker_pipe_failure") from exc
        except OSError as exc:
            raise WorkerFailure("composition_worker_launch_failed") from exc
        finally:
            async def finish():
                try:
                    started = process if process is not None else await launch
                except OSError:
                    return
                await _cleanup(started)
            cleanup = asyncio.create_task(finish())
            interrupted = False
            while not cleanup.done():
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    interrupted = True
            cleanup.result()
            if interrupted:
                raise asyncio.CancelledError


async def benchmark(origin, study, *, source_check=None):
    """Detached experiment. Optional caller's source authority stays in the host."""
    if source_check is not None:
        source_check()
    guarded = {"source_check":source_check} if source_check is not None else {}
    if not isinstance(study, Study) or digest(json.loads(study.snapshot)) != study.protocol_id:
        raise ValueError("composition_worker_protocol_changed")
    snapshot = json.loads(study.snapshot)
    tasks = [Task(**item["task"]) for item in snapshot["designs"]]
    if freeze(origin, tasks, snapshot["method_ids"]) != study:
        raise ValueError("composition_worker_source_changed")
    inventory = snapshot["inventory"]
    skills = {skill: executable for skill, owner, executable, _, _ in inventory if not owner.startswith("telemetry:")}
    in_flight = []
    for task, design in zip(tasks, snapshot["designs"]):
        data = TrainingProblem(task.key, task.description, task.input_type, task.output_type, tuple(task.training))
        in_flight.append(await search_worker(data, deepcopy(skills), tuple(seed[0] for seed in design["seeds"]), **guarded))
        if source_check is not None:
            source_check()
    if freeze(origin, tasks, snapshot["method_ids"]) != study:
        raise ValueError("composition_worker_source_changed")
    results = []
    with tempfile.TemporaryDirectory(prefix="eva-composition-measure-") as tmp:
        directory = Path(tmp)
        with closing(Store(directory / "receipt.db")) as receipt_store:
            lab = Laboratory(receipt_store, directory / "lab")
            for task, receipt in zip(tasks, in_flight):
                arms = []
                for arm in receipt["arms"]:
                    measured = await _arm(lab, arm, task, skills, inventory, **guarded)
                    arms.append({**measured, "search": {k:v for k,v in arm.items() if k != "candidate"}})
                results.append({"task": task.key, "cases": len(task.holdout), "holdout_hash": digest(task.holdout),
                                "baseline": arms[0], "prototype": arms[1], "search_worker_pid": receipt["worker_pid"],
                                "search_worker_wall_s": receipt["subprocess_wall_s"], "confinement": receipt["confinement"]})
    if freeze(origin, tasks, snapshot["method_ids"]) != study:
        raise ValueError("composition_worker_source_changed")
    if source_check is not None:
        source_check()
    return {"scope": "offline_separate_typed_search_worker", "protocol_id": study.protocol_id,
            "live_adoption_allowed": False, "results": results}
