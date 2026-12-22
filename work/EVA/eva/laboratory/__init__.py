from __future__ import annotations

import asyncio
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

from ..dsl import skills_for_batch
from ..kernel import canonical, digest, now, uid
from .guarded_input import TransactionalInput, bound_source, send_guarded

PAIRED_TRIAL_VERSION = 4
PAIRED_TRIAL_BUDGET = 24
PAIRED_TRIAL_ROLES = ("without_recipe", "with_recipe")

INTERPRETER = (Path(__file__).resolve().parent.parent / "dsl.py")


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


async def evaluate_worker(programs, inputs, skills, scratch: Path, *, source_check=None, record_calls=False):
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
        out, err = await asyncio.wait_for(process.communicate(raw) if source_check is None else exchange(),12)
    except BaseException:
        await reap(process)
        raise
    if process.returncode or len(out) > 12_000_000:
        raise RuntimeError(f"DSLワーカーの異常終了 ({process.returncode}): {err[:300]!r}")
    response = json.loads(out)
    if not isinstance(response, list) or len(response) != len(programs):
        raise ValueError(f"実験応答が無効です: {response}")
    return response


class Laboratory:
    def __init__(self, store, scratch: Path, resources=None):
        self.store = store
        self.scratch = scratch
        self.resources = resources
        self.replication = None

    async def evaluate(self, program, holdout, skills, baseline=None, *, policy=False, local_examples=False,
                       independent_replay=False, archive_task=None, acquisition_trial=None, parent_attempt=None,
                       source_check=None, admitted=None, record_local=False):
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
        workers = self.resources.budget().experiment_workers if self.resources else 1

        async def local(programs):
            return await evaluate_worker(programs,inputs,skills,self.scratch,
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
                evaluate_worker([batch[0], *batch[2:]], inputs, skills, self.scratch),
                evaluate_worker([batch[1]], inputs, skills, self.scratch),
            )
            candidate, *previous = primary
            replicate, = verify
        elif local_examples or independent_replay:
            candidate, *previous = await local([batch[0], *batch[2:]])
            replicate, = await local([batch[1]])
        else:
            candidate, replicate, *previous = await evaluate_worker(batch, inputs, skills, self.scratch)
        runtime = time.perf_counter() - started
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
