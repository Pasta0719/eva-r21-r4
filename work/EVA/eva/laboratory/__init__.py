from __future__ import annotations

import asyncio
import inspect
from contextlib import contextmanager
from contextvars import ContextVar
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

from ..dsl import MAX_BATCH_EXECUTIONS, skills_for_batch
from ..kernel import canonical, digest, now, uid
from .guarded_input import TransactionalInput, bound_source, send_guarded

PAIRED_TRIAL_VERSION = 4
PAIRED_TRIAL_BUDGET = 24
PAIRED_TRIAL_ROLES = ("without_recipe", "with_recipe")

INTERPRETER = (Path(__file__).resolve().parent.parent / "dsl.py")


WORKER_TIMEOUT_SECONDS = 12
# A single program on a single input is finite work (the DSL caps steps),
# so a timeout there is evaluator-side slowness, never a candidate verdict.
# Retry it with a growing allowance instead of failing the learning run.
WORKER_TIMEOUT_ESCALATION = (30, 60, 120, 240)
# One independent evaluation run (Laboratory.evaluate: candidate,
# replicate and baseline arms together, however the batch splits and
# retries) is capped at 240 seconds of wall time.  Splitting used to
# hand every sub-batch a fresh allowance and a single execution could
# retry for 12+30+60+120+240s, so one evaluation had no upper bound at
# all.  Past the cap the run raises EvaluationTimeout -- a system-side
# stop with diagnostics, never a candidate verdict -- instead of
# occupying the learning lane indefinitely.
INDEPENDENT_EVALUATION_LIMIT_SECONDS = 240.0
# The same 240 seconds is also the whole-learning evaluation cap:
# one Evolution.improve() run contains many evaluation arms
# (skill precheck, existing-skill equivalence, cold comparison,
# method trial, per-candidate independent evaluation, regression
# gate), and capping each arm at 240 left the learning run as a
# whole unbounded -- six candidates a stage, several stages, and a
# regression check per inherited skill could each spend a fresh
# 240.  learning_evaluation_deadline() installs one shared deadline
# for the run; every evaluate_worker / Laboratory.evaluate inside
# it clamps to that deadline, so the total worker-evaluation wall
# time of a learning run is bounded by the same number, and past
# it the run stops system-side (recorded, no task attempt consumed,
# retryable) instead of occupying the lane.  Measurement arms that
# must not eat the whole cap (precheck, equivalence, cold/method
# comparisons) get a quarter of it as their sub-budget, reserving
# the rest for the candidate evaluation and regression gate that
# actually decide adoption.
LEARNING_EVALUATION_LIMIT_SECONDS = INDEPENDENT_EVALUATION_LIMIT_SECONDS
LEARNING_MEASUREMENT_LIMIT_SECONDS = LEARNING_EVALUATION_LIMIT_SECONDS / 4

_worker_diagnostics: ContextVar = ContextVar("eva_worker_diagnostics", default=None)
_learning_deadline: ContextVar = ContextVar(
    "eva_learning_evaluation_deadline", default=None)


@contextmanager
def learning_evaluation_deadline(seconds=LEARNING_EVALUATION_LIMIT_SECONDS):
    """One shared evaluation deadline for a whole learning run.

    Nested scopes keep the earlier deadline: an inner arm cannot
    extend the run's cap by opening its own scope.
    """
    deadline = time.perf_counter() + seconds
    current = _learning_deadline.get()
    if current is not None:
        deadline = min(deadline, current)
    token = _learning_deadline.set(deadline)
    try:
        yield deadline
    finally:
        _learning_deadline.reset(token)


def learning_deadline_remaining():
    """Seconds left in the whole-learning evaluation cap, or None."""
    deadline = _learning_deadline.get()
    if deadline is None:
        return None
    return deadline - time.perf_counter()


def _clamp_deadline(deadline):
    """Earliest of an explicit deadline and the learning cap."""
    ambient = _learning_deadline.get()
    if ambient is None:
        return deadline
    if deadline is None:
        return ambient
    return min(deadline, ambient)


@contextmanager
def collect_worker_diagnostics():
    """Collect every worker timeout/split event in this scope.

    Events carry the stage name, batch size, allowance and elapsed time so
    a slow evaluation is recorded as evaluator behaviour, with evidence,
    instead of surfacing as an unexplained learning failure.
    """
    events = []
    token = _worker_diagnostics.set(events)
    try:
        yield events
    finally:
        _worker_diagnostics.reset(token)


class EvaluationTimeout(TimeoutError):
    """Evaluation could not finish even split to one execution and retried
    with the largest allowance. Carries the diagnostic events."""

    def __init__(self, message, diagnostics=()):
        super().__init__(message)
        self.diagnostics = list(diagnostics)


class EvaluationAdmissionChanged(RuntimeError):
    """An optional local lab job lost authority to launch/commit further work."""


def worker_authority(source_check, admitted, *, transaction=None):
    # Distinct permissions: preserve the existing source check and, when
    # both apply, also check the review lease at the same worker handoffs.
    if admitted is None:
        check = bound_source(source_check, transaction) if transaction is not None else source_check
        return {"source_check":check} if check is not None else {}

    def permit():
        if source_check is not None:
            source_check()
        if not admitted():
            raise EvaluationAdmissionChanged("local evaluation admission changed")

    if isinstance(source_check, TransactionalInput):
        transaction = source_check.transaction
    return {"source_check":bound_source(permit, transaction) if transaction is not None else permit}


def _is_acquisition_trial(context):
    if type(context) is not dict or context.keys()!={"version","pair_protocol","role","attempts"}:
        return False
    protocol=context["pair_protocol"]
    return (type(context["version"]) is int and context["version"]==PAIRED_TRIAL_VERSION
            and type(protocol) is str and len(protocol)==64 and set(protocol)<=set("0123456789abcdef")
            and context["role"] in PAIRED_TRIAL_ROLES and type(context["attempts"]) is int
            and 1<=context["attempts"]<=PAIRED_TRIAL_BUDGET)


def score(observed, expected):
    if not observed or len(observed) != len(expected):
        return 0.
    if all(type(v) in (int, float) for v in observed + expected):
        scale = max(1., statistics.fmean(abs(v) for v in expected))
        error = statistics.fmean(abs(a - b) for a, b in zip(observed, expected))
        return 1 / (1 + error / scale)
    return statistics.fmean(a == b for a, b in zip(observed, expected))


async def _evaluate_worker_once(programs, inputs, skills, scratch: Path, *, source_check=None, record_calls=False, timeout=WORKER_TIMEOUT_SECONDS):
    if source_check is not None:
        source_check()
    raw = canonical({"programs": programs, "inputs": inputs,
                     "skills": skills_for_batch(programs, skills),
                     **({"record_calls": True} if record_calls else {})}).encode("utf-8")
    if len(raw) > 512000:
        raise ValueError("実験データの容量上限")
    scratch.mkdir(parents=True, exist_ok=True)
    env = {key: os.environ[key] for key in ("SystemRoot", "WINDIR", "TEMP", "TMP") if key in os.environ}
    launch = asyncio.create_subprocess_exec(
        sys.executable, "-I", "-B", "-S", str(INTERPRETER), cwd=scratch, env=env,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )

    async def reap(process):
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        process.stdin.close()
        async def drain(stream):
            while await stream.read(65536):
                pass
        # A paused full output pipe must not prevent wait() from finishing.
        await asyncio.gather(drain(process.stdout), drain(process.stderr))
        await process.wait()

    if source_check is None:
        process = await launch
    else:
        pending = asyncio.create_task(launch)
        try:
            process = await asyncio.shield(pending)
        except asyncio.CancelledError:
            # Never lose the child handle if the other arm refuses while
            # this launch is in progress. No operands have been passed.
            await reap(await pending)
            raise

    async def exchange():
        # Do not pass input to communicate(): its feeder runs after a
        # scheduling boundary. Send under live authority, then only drain.
        await send_guarded(process, raw, source_check)
        response = await process.communicate()
        source_check()
        return response

    try:
        out, err = await asyncio.wait_for(process.communicate(raw) if source_check is None else exchange(),timeout)
    except BaseException:
        await reap(process)
        raise
    if process.returncode or len(out) > 12_000_000:
        raise RuntimeError(f"DSLワーカーの異常終了 ({process.returncode}): {err[:300]!r}")
    response = json.loads(out)
    if not isinstance(response, list) or len(response) != len(programs):
        raise ValueError(f"実験応答が無効です: {response}")
    return response



def _merge_input_chunks(chunks):
    """Merge per-program results from input-split worker runs, in order."""
    merged = []
    for index in range(len(chunks[0])):
        parts = [chunk[index] for chunk in chunks]
        error = next((part["error"] for part in parts if "error" in part), None)
        if error is not None:
            merged.append({"error": error})
            continue
        entry = {"outputs": [value for part in parts for value in part.get("outputs", [])],
                 "steps": [value for part in parts for value in part.get("steps", [])]}
        if any("called_skills" in part for part in parts):
            entry["called_skills"] = [value for part in parts
                                      for value in part.get("called_skills", [])]
        merged.append(entry)
    return merged


async def evaluate_worker(programs, inputs, skills, scratch: Path, *, source_check=None,
                          record_calls=False, stage=None, diagnostics=None,
                          timeout=WORKER_TIMEOUT_SECONDS, deadline=None):
    """Evaluate a batch, completing the evaluation even when a worker run
    times out.

    A timeout is evaluator-side slowness, not evidence about the candidate,
    so it must never fail the surrounding learning run. The batch is split
    (programs first, then inputs) and retried until each worker run holds
    one program on one input; that last shape is retried with a growing
    allowance. Every timeout/split is recorded as a diagnostic event with
    the stage, batch size, allowance and elapsed time. Only when a single
    execution still cannot finish at the largest allowance does this raise
    EvaluationTimeout, carrying those events. Cancellation from outside
    (a caller's own deadline) is never converted into a retry.
    """
    if stage is None:
        # Name the calling route so a diagnostic event always says which
        # stage was evaluating, even where no explicit stage was passed.
        frame = inspect.currentframe()
        try:
            caller = frame.f_back if frame is not None else None
            while caller is not None and caller.f_globals.get("__name__") == __name__:
                caller = caller.f_back
            stage = (f"{caller.f_globals.get('__name__', '?')}.{caller.f_code.co_name}"
                     if caller is not None else "evaluate_worker")
        finally:
            del frame
    if diagnostics is None:
        diagnostics = _worker_diagnostics.get()
        if diagnostics is None:
            diagnostics = []
    programs = list(programs)
    inputs = list(inputs)
    # No single worker run may exceed the independent-evaluation cap,
    # whatever allowance a caller asks for.
    timeout = min(timeout, INDEPENDENT_EVALUATION_LIMIT_SECONDS)
    if deadline is None:
        # Default: this one evaluation run -- splits and retries
        # included -- also ends within the cap.  Recursive splits pass
        # the same deadline down, so it is never refreshed per batch.
        deadline = time.perf_counter() + INDEPENDENT_EVALUATION_LIMIT_SECONDS
    # Inside a learning run the shared whole-learning deadline is
    # the binding cap, however many arms the run contains.
    deadline = _clamp_deadline(deadline)

    def record(action, allowance, elapsed):
        if diagnostics is not None:
            diagnostics.append({
                "stage": stage, "action": action,
                "programs": len(programs), "inputs": len(inputs),
                "executions": len(programs) * len(inputs),
                "timeout_s": allowance, "elapsed_s": round(elapsed, 3),
                "timestamp": now()})

    async def split(action, allowance, elapsed):
        record(action, allowance, elapsed)
        if len(programs) > 1:
            middle = len(programs) // 2
            left = await evaluate_worker(programs[:middle], inputs, skills, scratch,
                                         source_check=source_check, record_calls=record_calls,
                                         stage=stage, diagnostics=diagnostics, timeout=timeout,
                                         deadline=deadline)
            right = await evaluate_worker(programs[middle:], inputs, skills, scratch,
                                          source_check=source_check, record_calls=record_calls,
                                          stage=stage, diagnostics=diagnostics, timeout=timeout,
                                         deadline=deadline)
            return left + right
        middle = len(inputs) // 2
        chunks = []
        for part in (inputs[:middle], inputs[middle:]):
            chunks.append(await evaluate_worker(programs, part, skills, scratch,
                                                source_check=source_check, record_calls=record_calls,
                                                stage=stage, diagnostics=diagnostics, timeout=timeout,
                                                deadline=deadline))
        return _merge_input_chunks(chunks)

    splittable = len(programs) > 1 or len(inputs) > 1
    if splittable and (len(programs) > 12 or len(inputs) > 120
                       or len(programs) * len(inputs) > MAX_BATCH_EXECUTIONS):
        # The worker's own batch caps are evaluator-side limits too:
        # split first instead of letting the batch be refused.
        return await split("batch_limit_split_batch", timeout, 0.0)
    allowances = (timeout,) if splittable else (timeout, *WORKER_TIMEOUT_ESCALATION)
    for index, allowance in enumerate(allowances):
        if deadline is not None:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                record("evaluation_deadline_exceeded", allowance, 0.0)
                raise EvaluationTimeout(
                    f"independent evaluation exceeded its "
                    f"{INDEPENDENT_EVALUATION_LIMIT_SECONDS:.0f}s limit "
                    f"at stage {stage} ({len(programs)} programs x "
                    f"{len(inputs)} inputs)",
                    diagnostics or ())
            allowance = min(allowance, remaining)
        started = time.perf_counter()
        try:
            return await _evaluate_worker_once(
                programs, inputs, skills, scratch, source_check=source_check,
                record_calls=record_calls, timeout=allowance)
        except TimeoutError:
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                raise
            elapsed = time.perf_counter() - started
            if splittable:
                return await split("timeout_split_batch", allowance, elapsed)
            if index + 1 < len(allowances):
                record("timeout_retry_single_execution", allowance, elapsed)
                continue
            record("timeout_exhausted_single_execution", allowance, elapsed)
            raise EvaluationTimeout(
                f"evaluation worker timed out at stage {stage} "
                f"({len(programs)} programs x {len(inputs)} inputs, "
                f"largest allowance {allowance}s)",
                diagnostics or ())
        except ValueError as exc:
            # An oversized packet is the same evaluator-side shape: split
            # the batch instead of failing the learning run.
            if splittable and str(exc) == "実験データの容量上限":
                return await split("oversized_split_batch", allowance,
                                   time.perf_counter() - started)
            raise


class Laboratory:
    def __init__(self, store, scratch: Path, resources=None):
        self.store = store
        self.scratch = scratch
        self.resources = resources
        self.replication = None

    async def evaluate(self, program, holdout, skills, baseline=None, *, policy=False, local_examples=False,
                       independent_replay=False, archive_task=None, acquisition_trial=None, parent_attempt=None,
                       source_check=None, admitted=None, record_local=False, deadline=None):
        inherited_gate=worker_authority(source_check,admitted,transaction=self.store.transaction)
        if source_check is not None:
            if local_examples is not True:
                raise ValueError("file source check requires isolated local examples")
            source_check()
        if admitted is not None and (local_examples is not True or independent_replay is not True):
            raise ValueError("optional local review needs isolated independent evaluation")

        def require_admitted():
            if admitted is not None and not admitted():
                raise EvaluationAdmissionChanged("local evaluation admission changed")

        require_admitted()
        if type(record_local) is not bool:
            raise ValueError("invalid_local_experiment_scope")
        local_examples = local_examples or record_local
        if archive_task is not None and (type(archive_task) is not str or not 1<=len(archive_task)<=120 or independent_replay is not True):
            raise ValueError("無効な保存候補の評価課題")
        if acquisition_trial is not None:
            if (not _is_acquisition_trial(acquisition_trial) or local_examples is not True
                    or independent_replay is not True or archive_task is not None or baseline is not None or policy):
                raise ValueError("無効な学習手法の比較版")
            acquisition_trial=dict(acquisition_trial)  # Freeze before worker awaits.
        if parent_attempt is not None:
            from ..cognition.parent_result import running_attempt
            parent_attempt = (dict(parent_attempt) if local_examples is True and independent_replay is True
                              and acquisition_trial is None and not policy
                              and running_attempt(self.store,archive_task,parent_attempt) else None)
        inputs, expected = map(list, zip(*holdout))
        batch = [program, program]
        if baseline:
            batch.append(baseline)
        started = time.perf_counter()
        # All arms of this evaluation share one deadline, clamped
        # by any caller sub-budget (measurement arms) and by the
        # whole-learning cap when inside a learning run.
        deadline = _clamp_deadline(min(
            started + INDEPENDENT_EVALUATION_LIMIT_SECONDS,
            deadline if deadline is not None else float("inf")))
        workers = self.resources.budget().experiment_workers if self.resources else 1

        worker_diagnostics = []
        async def local(programs):
            return await evaluate_worker(programs,inputs,skills,self.scratch,
                                         stage="independent_evaluation",
                                         diagnostics=worker_diagnostics,
                                         deadline=deadline,
                                         **inherited_gate)

        if admitted is not None:
            # A review lease cannot be renewed by a valid document source.
            # Keep the existing source check at child launch and operand handoff.
            require_admitted()
            candidate, *previous = await local([batch[0], *batch[2:]])
            require_admitted()
            replicate, = await local([batch[1]])
            require_admitted()
        elif workers >= 2 and source_check is not None:
            # If either source-bound worker refuses, reap/cancel the other
            # before returning. Preserve the normal two-worker capacity.
            jobs=[asyncio.create_task(local([batch[0], *batch[2:]])),
                  asyncio.create_task(local([batch[1]]))]
            try:
                primary,verify=await asyncio.gather(*jobs)
            except BaseException:
                for job in jobs:
                    job.cancel()
                await asyncio.gather(*jobs,return_exceptions=True)
                raise
            candidate,*previous=primary
            replicate,=verify
        elif workers >= 2:
            primary, verify = await asyncio.gather(
                evaluate_worker([batch[0], *batch[2:]], inputs, skills, self.scratch,
                                stage="independent_evaluation", diagnostics=worker_diagnostics,
                                deadline=deadline),
                evaluate_worker([batch[1]], inputs, skills, self.scratch,
                                stage="independent_evaluation", diagnostics=worker_diagnostics,
                                deadline=deadline),
            )
            candidate, *previous = primary
            replicate, = verify
        elif local_examples or independent_replay:
            candidate, *previous = await local([batch[0], *batch[2:]])
            replicate, = await local([batch[1]])
        else:
            candidate, replicate, *previous = await evaluate_worker(
                batch, inputs, skills, self.scratch,
                stage="independent_evaluation", diagnostics=worker_diagnostics,
                deadline=deadline)
        runtime = time.perf_counter() - started
        ambient = _worker_diagnostics.get()
        if ambient is not None and worker_diagnostics:
            ambient.extend(worker_diagnostics)
        valid = "error" not in candidate and candidate == replicate
        achieved = score(candidate.get("outputs", []), expected)
        baseline_score = (score(previous[0].get("outputs", []), expected) if previous else
                          score([.5] * len(expected), expected) if policy else 0.)
        baseline_steps = statistics.fmean(previous[0].get("steps") or [0]) if previous else 0.
        steps = statistics.fmean(candidate.get("steps") or [0])
        peer = await self.replication(program, inputs, skills) if self.replication and valid and not local_examples else None
        observed = candidate.get("outputs", [])
        all_matched = len(observed) == len(expected) and all(
            math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-9) if type(a) in (int,float) and type(b) in (int,float)
            else type(a) is type(b) and a == b for a,b in zip(observed,expected))
        external = None if peer is None else {"device": peer["device"], "job": peer["id"],
                    "matches": peer["result"] == candidate if peer["result"] is not None else None}
        record = {
            "inputs": inputs, "expected": expected, "outputs": candidate.get("outputs", []),
            "error": candidate.get("error"), "repeatable": valid, "runtime": runtime, "steps": steps,
            "score": achieved, "baseline_score": baseline_score, "baseline_steps": baseline_steps,
            "local_examples": local_examples,
            "independent_replay": workers>=2 or local_examples or independent_replay,
            "all_examples_matched": all_matched,
            "passed": valid and (not local_examples or all_matched) and achieved >= (.90 if policy else .98) and math.isfinite(steps) and (
                achieved > baseline_score + (.025 if policy else .004)
                or (baseline_steps > 0 and achieved >= baseline_score and steps < baseline_steps * .85)),
            "timestamp": now(), "peer_replication": external,
            **({"worker_diagnostics": worker_diagnostics} if worker_diagnostics else {}),
        }
        key = uid()
        if record_local:
            # The privacy field is part of the exact experiment record and
            # its independently verifiable hash, including teacher trials.
            record["_local_experience"] = True
        with self.store.transaction():
            if source_check is not None:
                source_check()
            require_admitted()
            self.store.put("experiments", key, record)
            if independent_replay and record["repeatable"]:
                self.store.put("operational","isolated-learning-check:"+key,{
                    "experiment_hash":digest(record),"program_hash":digest(program),"skills_hash":digest(skills),
                    **({"archive_task":archive_task} if archive_task is not None else {}),
                    **({"acquisition_trial":acquisition_trial} if acquisition_trial is not None else {}),
                    **({"parent_attempt":parent_attempt} if parent_attempt is not None
                       and running_attempt(self.store,archive_task,parent_attempt) else {})})
        return key, record
