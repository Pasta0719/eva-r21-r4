"""Independent, read-only comparison harness for bounded learner revisions."""
import asyncio
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import hashlib

from . import Task, input_signature, synthesize
from .meta_source import REVIEW_FORMAT, render, revision_function, runtime_anchor
from ..dsl import validate
from ..kernel import digest
from ..laboratory import evaluate_worker

STRATEGIES = {"reuse", "compose", "novelty"}


def checked_corpus(corpus):
    if corpus.get("format") != "eva-daily-meta-corpus/1":
        raise ValueError("unexpected_meta_corpus")
    inherited = corpus["inherited"]
    if not 1 <= len(inherited) <= 12:
        raise ValueError("inherited_corpus_size")
    for program in inherited.values():
        validate(program, inherited)
    names = set()
    consumed = set()

    def admit(items):
        if not 1 <= len(items) <= 12:
            raise ValueError("evaluation_tasks_size")
        plans = []
        for item in items:
            task = Task(**item["task"])
            task.validate()
            values = [input_signature(x) for x, _ in task.training + task.holdout]
            native = item["native"]
            if (task.key in names or set(values) & consumed or len(values) != len(set(values))
                    or native not in STRATEGIES):
                raise ValueError("evaluation_task_already_seen")
            consumed.update(values)
            names.add(task.key)
            plans.append((task, native))
        return plans

    ordinary, onward = admit(corpus["evaluation"]), admit(corpus["next_method"])
    preservation = corpus["preservation"]
    if not 1 <= len(preservation) <= 12 or set(preservation) != set(inherited):
        raise ValueError("incomplete_inherited_preservation")
    if any(not 1 <= len(held) <= 24 or not all(type(pair) is list and len(pair)==2 for pair in held)
           for held in preservation.values()):
        raise ValueError("bad_preservation_cases")
    previous = [input_signature(x) for held in preservation.values() for x,_ in held]
    if set(previous) & consumed:
        raise ValueError("preservation_exposed_to_task_partition")
    return inherited, ordinary, onward, preservation


async def compare(changes, corpus, folder):
    """Use the same task partitions, caps, programs and labels in both arms."""
    source = render(changes)
    (folder / "candidate-learner.py").write_bytes(source)
    strategy = revision_function(changes, (folder / "candidate-learner.py").read_bytes())
    inherited, ordinary, onward, preservation = checked_corpus(corpus)
    scratch = folder / "worker"
    scratch.mkdir()

    async def measure(program, cases):
        inputs, expected = map(list, zip(*cases))
        result = await evaluate_worker([program], inputs, inherited, scratch)
        [row] = result
        costs = row.get("steps")
        if (row.get("error") or len(row.get("outputs", [])) != len(expected) or not isinstance(costs, list)
                or len(costs) != len(expected) or not all(type(v) is int and v >= 0 for v in costs)):
            raise ValueError("meta_worker_incomplete")
        return sum(a == b for a,b in zip(row["outputs"], expected)), sum(costs)

    async def learn(task, methods):
        training = replace(task, holdout=[])
        attempts = 0
        for method in dict.fromkeys(methods):
            options, tried = await asyncio.to_thread(synthesize, training, inherited, method)
            attempts += tried
            if options and options[0]["train_score"] >= .999999:
                # Synthesis ranks using training alone. The independent score
                # cannot change which candidate or method has been selected.
                program = options[0]["program"]
                exact, steps = await measure(program, task.holdout)
                return exact, steps, attempts, digest(program), method
        return 0, 0, attempts, None, None

    async def arm(apply):
        summary = dict.fromkeys(("exact","total","previous_exact","previous_total","attempts","steps"), 0)
        for key, cases in preservation.items():
            correct, _ = await measure(inherited[key], cases)
            summary["previous_exact"] += correct
            summary["previous_total"] += len(cases)
        next_result = []
        for plan, records in ((ordinary, None), (onward, next_result)):
            for task,native in plan:
                changed = strategy(native, any(p["input_type"] == task.input_type for p in inherited.values()))
                # The first arm is the normal strategy (and its ordinary
                # reuse fallback). Next-method research can try the alternate
                # route after an inconclusive first experiment.
                initial = changed if apply else native
                choices = [initial, "compose"] if initial == "reuse" else [initial]
                if records is not None:
                    choices += ["reuse", "compose", "novelty"]
                result = await learn(task, choices)
                if records is not None:
                    records.append({"task":task.key, "exact":result[0] == len(task.holdout),
                                    "steps":result[1], "attempts":result[2], "selected":result[3],
                                    "method":result[4], "initial":initial})
                else:
                    summary["total"] += len(task.holdout)
                    for key, qty in zip(("exact","steps","attempts"),result):
                        summary[key] += qty
        return summary, next_result

    baseline, first = await arm(False)
    improved, second = await arm(True)
    repeated = await arm(False) == (baseline, first) and await arm(True) == (improved, second)
    return {
        "format": REVIEW_FORMAT, "changes": changes, "runtime_anchor": runtime_anchor(),
        "corpus_sha256": digest(corpus),
        "expires": (datetime.now(timezone.utc)+timedelta(days=7)).isoformat(),
        "boundary": "independently_owned_unseen_tasks",
        "repeatable": repeated, "source_sha256": hashlib.sha256(source).hexdigest(),
        "baseline": baseline, "candidate": improved,
        "next_method": {
            "baseline_attempts": sum(row["attempts"] for row in first),
            "candidate_attempts": sum(row["attempts"] for row in second),
            "baseline_steps": sum(row["steps"] for row in first),
            "candidate_steps": sum(row["steps"] for row in second),
            # The learned program is the method. Its discovery route is
            # separately reported and may differ between the two arms.
            "same_method": all(a["selected"] is not None and a["selected"] == b["selected"] for a,b in zip(first,second)),
            "actual_use": any(a["initial"] != b["initial"] for a,b in zip(first,second)),
            "with_exact": all(row["exact"] for row in second), "without_exact": all(row["exact"] for row in first),
            "arms": {"baseline": first, "candidate": second},
        }
    }
