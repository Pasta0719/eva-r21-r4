"""Offline fixed-attempt search comparison; no path into normal EVA dispatch."""
from contextlib import closing
from dataclasses import dataclass, field
import json
from pathlib import Path
from statistics import fmean
import tempfile
from time import perf_counter

from eva.dsl import SIGNATURES, execute, node
from eva.kernel import digest
from eva.laboratory import Laboratory, score
from eva.learning import Task, affine, classifiers, features, program
from eva.learning.method_outcomes import CAP, Study, _arm, freeze
from eva.memory import Store


ATOM_TRIALS = 8
WIDTH = 4
# Algebraic identities of existing DSL operations, not target functions.
COMMUTATIVE = frozenset({"add", "mul", "and", "or", "dot", "pearson"})


@dataclass(frozen=True)
class TrainingProblem:
    key: str
    description: str
    input_type: str
    output_type: str
    training: tuple

    def _as_task(self):
        return Task(self.key, self.description, self.input_type, self.output_type, list(self.training), [])


@dataclass
class Book:
    best: dict | None = None
    atoms: dict = field(default_factory=dict)
    feature_attempts: int = 0
    preprocessing_trials: int = 0
    composed_trials: int = 0
    fitted_programs: int = 0
    dsl_calls: int = 0
    completed_dsl_steps: int = 0
    failures: int = 0
    elapsed_search_s: float = 0.

    def read(self):
        return {name: getattr(self, name) for name in (
            "feature_attempts", "preprocessing_trials", "composed_trials", "fitted_programs", "dsl_calls",
            "completed_dsl_steps", "failures", "elapsed_search_s")}


def _fits(kind, output):
    return kind == output or (kind, output) == ("num", "bool")


def _fingerprint(ast):
    if ast["op"] in COMMUTATIVE:
        return digest([ast["op"], ast["type"], sorted(digest(arg) for arg in ast["args"])])
    return digest(ast)


def _fresh(stream, seen, output):
    for ast in stream:
        if not _fits(ast["type"], output):
            continue
        key = _fingerprint(ast)
        if key in seen:
            continue
        seen.add(key)
        yield ast, "legacy"


def _atom_catalog(problem, skills, seeds, operand_types):
    arg = node("input", problem.input_type)
    if arg["type"] in operand_types:
        yield arg
    for op, (required, output) in SIGNATURES.items():
        if required == (problem.input_type,) and output in operand_types:
            yield node(op, output, arg)
    # When applicable these are genuine inherited operations, not new
    # sources of supervision or exemptions from the evaluation budget.
    for ast in seeds:
        if ast["type"] in operand_types:
            yield ast
    for known, expr in skills.items():
        if expr["input_type"] == problem.input_type and expr["output_type"] in operand_types:
            yield node("call", expr["output_type"], arg, skill=known)


def _joined(operators, book):
    """Small typed agenda, interleaving operators before exploring deep ranks."""
    groups = {}
    for kind, entries in book.atoms.items():
        groups[kind] = sorted(entries, key=lambda row: (-row[0], row[1], row[2]))[:WIDTH]
    for distance in range(2 * WIDTH - 1):
        for other in range(distance + 1):
            left_idx, right_idx = distance - other, other
            if max(left_idx, right_idx) >= WIDTH:
                continue
            for op, (left_kind, right_kind), result in operators:
                left, right = groups.get(left_kind, ()), groups.get(right_kind, ())
                if len(left) <= left_idx or len(right) <= right_idx:
                    continue
                l, r = left[left_idx][-1], right[right_idx][-1]
                # Keep unary-derived arguments separate unless no alternative
                # exists. The prior catalog retains its own repeated operands.
                if l != r:
                    yield node(op, result, l, r)


def _interleaved(problem, skills, seeds, book):
    seen = set()
    legacy = _fresh(features(problem._as_task(), skills, "compose", seeds), seen, problem.output_type)
    for _ in range(2):
        trial = next(legacy, None)
        if trial is not None:
            yield trial
    operators = [(op, inputs, result) for op, (inputs, result) in SIGNATURES.items()
                 if len(inputs) == 2 and _fits(result, problem.output_type)]
    types = {kind for _, params, _ in operators for kind in params}
    atoms_tried = 0
    for ast in _atom_catalog(problem, skills, seeds, types):
        if _fingerprint(ast) in seen:
            continue
        seen.add(_fingerprint(ast))
        atoms_tried += 1
        yield ast, "operand"
        if atoms_tried >= ATOM_TRIALS:
            break
    join = _fresh(_joined(operators, book), seen, problem.output_type)
    while True:
        batch = []
        for _ in range(2):
            composed = next(join, None)
            if composed is not None:
                batch.append((composed[0], "composition"))
        old = next(legacy, None)
        if not batch and old is None:
            return
        yield from batch
        if old is not None:
            yield old


def _measure(problem, task, skills, book, candidate):
    feature, lane = candidate
    book.feature_attempts += 1
    book.preprocessing_trials += lane == "operand"
    book.composed_trials += lane == "composition"
    xs, expected = map(list, zip(*problem.training))

    def infer(executable):
        outputs, steps = [], []
        for x in xs:
            # Include failed attempted calls separately; their completed step
            # count cannot be known from the interpreter exception.
            book.dsl_calls += 1
            result, work = execute(executable, x, skills)
            book.completed_dsl_steps += work
            outputs.append(result)
            steps.append(work)
        return outputs, steps

    try:
        predicted, raw_steps = infer({**program(task, feature), "output_type": feature["type"]})
        best_atom = 0.
        out = task.output_type
        if _fits(feature["type"], out):
            if out == "bool":
                alternatives = classifiers(feature, predicted, expected)
            elif out == "num":
                alternatives = [affine(feature, predicted, expected)]
            else:
                alternatives = [feature]
            for ast in alternatives:
                executable = program(task, ast)
                book.fitted_programs += 1
                try:
                    if ast == feature:
                        # Safe deterministic cache: exact same program and
                        # cases. Applied to baseline and prototype alike.
                        outputs, steps = predicted, raw_steps
                    else:
                        outputs, steps = infer(executable)
                except (ValueError, LookupError, ArithmeticError, TypeError):
                    book.failures += 1
                    continue
                quality = score(outputs, expected)
                best_atom = max(best_atom, quality)
                mean_steps = fmean(steps)
                if book.best is None or (quality, -mean_steps) > (book.best["score"], -book.best["steps"]):
                    book.best = {"candidate": executable, "score": quality, "steps": mean_steps, "winner_lane": lane}
        # Only candidates with bounded already-evaluated raw operands enter the
        # new lane. A failed preprocessing attempt still spent budget.
        if lane != "composition":
            book.atoms.setdefault(feature["type"], []).append((best_atom, fmean(raw_steps), _fingerprint(feature), feature))
    except (ValueError, LookupError, ArithmeticError, TypeError):
        book.failures += 1


def search(problem, skills, seeds):
    """Both plans test exactly the same number of features, never over CAP."""
    if not isinstance(problem, TrainingProblem) or not 4 <= len(problem.training) <= 60:
        raise ValueError("composition_search_requires_training_only")
    task = problem._as_task()
    baseline, prototype = Book(), Book()
    streams = [_fresh(features(task, skills, "compose", seeds), set(), problem.output_type),
               _interleaved(problem, skills, seeds, prototype)]
    stopped = "shared_feature_cap"
    for _ in range(CAP):
        before = perf_counter()
        left = next(streams[0], None)
        baseline.elapsed_search_s += perf_counter() - before
        before = perf_counter()
        right = next(streams[1], None)
        prototype.elapsed_search_s += perf_counter() - before
        if left is None or right is None:
            stopped = "both_exhausted" if left is None and right is None else (
                "baseline_exhausted" if left is None else "prototype_exhausted")
            break
        for book, trial in zip((baseline, prototype), (left, right)):
            before = perf_counter()
            _measure(problem, task, skills, book, trial)
            book.elapsed_search_s += perf_counter() - before
    return [{**(book.best or {"candidate": None, "winner_lane": None}), **book.read(), "stop_reason": stopped}
            for book in (baseline, prototype)]


async def compare(origin, study):
    """Frozen oracle + independent observations, never written to origin."""
    if not isinstance(study, Study) or digest(json.loads(study.snapshot)) != study.protocol_id:
        raise ValueError("composition_protocol_changed")
    plan = json.loads(study.snapshot)
    tasks = [Task(**record["task"]) for record in plan["designs"]]
    if freeze(origin, tasks, plan["method_ids"]) != study:
        raise ValueError("composition_source_changed")
    inventory = plan["inventory"]
    skills = {key: expr for key, kind, expr, _, _ in inventory if not kind.startswith("telemetry:")}
    controls = []
    for task, design in zip(tasks, plan["designs"]):
        problem = TrainingProblem(task.key, task.description, task.input_type, task.output_type, tuple(task.training))
        controls.append(search(problem, skills, tuple(seed[0] for seed in design["seeds"])))
    # The top-ranked training procedure for each arm is determined before
    # any held-out case is sent to the independent laboratory.
    results = []
    with tempfile.TemporaryDirectory(prefix="eva-offline-composition-") as tmp:
        directory = Path(tmp)
        with closing(Store(directory / "receipt.db")) as receipt_store:
            lab = Laboratory(receipt_store, directory / "lab")
            for task, chosen in zip(tasks, controls):
                arms = []
                for arm in chosen:
                    measured = await _arm(lab, arm, task, skills, inventory)
                    arms.append({**measured, "search": {k: v for k, v in arm.items() if k != "candidate"}})
                base, probe = arms
                comparable = all(a["status"] == "reproduced" and a["preservation"]["status"] == "pass" for a in arms)
                results.append({"task": task.key, "type_shape": task.features, "oracle_cases": len(task.holdout),
                                "oracle_hash": digest(task.holdout), "baseline": base, "prototype": probe,
                                "heldout_delta": probe["exact_matches"] - base["exact_matches"] if comparable else None,
                                "preservation_passed": comparable})
    return {"scope": "offline_typed_composition_prototype",
            "protocol_id": digest(["composition-v1", study.protocol_id, CAP, ATOM_TRIALS, WIDTH]),
            "feature_attempt_cap": CAP, "operand_preprocessing_cap": ATOM_TRIALS, "operand_width_cap": WIDTH,
            "live_adoption_allowed": False, "results": results}
