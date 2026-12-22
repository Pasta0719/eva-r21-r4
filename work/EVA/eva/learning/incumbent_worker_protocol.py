"""Run the unchanged native learner on one training-only fold or final stage."""

from time import perf_counter

from eva.dsl import MAX_STEPS, validate
from eva.kernel import canonical
from eva.learning import synthesize

SCOPE = "native_synthesize_training_only"
STRATEGIES = frozenset(("compose", "reuse", "novelty"))
KEYS = frozenset(("version", "input_type", "output_type", "training", "skills",
                  "seeds", "strategy", "feature_cap"))


def decode_job(job):
    from eva.learning.composition_worker import decode
    if (type(job) is not dict or set(job) != KEYS or type(job["version"]) is not int
            or job["version"] != 3 or type(job["strategy"]) is not str
            or job["strategy"] not in STRATEGIES or type(job["feature_cap"]) is not int
            or not 1 <= job["feature_cap"] <= 40 or type(job["seeds"]) is not list
            or len(job["seeds"]) > 1):
        raise ValueError("incumbent_worker_schema")
    original = {k: v for k, v in job.items() if k not in {"strategy", "feature_cap"}}
    original["version"] = 1
    return decode(original)


def run_job(job):
    problem, skills, seeds = decode_job(job)
    started = perf_counter()
    candidates, attempts = synthesize(problem._as_task(), skills, job["strategy"],
                                       job["feature_cap"], seeds)
    return {"scope": SCOPE, "attempts": attempts, "candidates": candidates,
            "elapsed_search_s": perf_counter() - started}


def check_result(row, job, timeout_bound):
    problem, skills, _ = decode_job(job)
    if (type(row) is not dict or set(row) != {"scope", "attempts", "candidates", "elapsed_search_s"}
            or row["scope"] != SCOPE or type(row["attempts"]) is not int
            or not 0 <= row["attempts"] <= job["feature_cap"]
            or type(row["elapsed_search_s"]) not in (int, float)
            or not 0 <= row["elapsed_search_s"] <= timeout_bound):
        raise ValueError("incumbent_worker_bad_counters")
    candidates = row["candidates"]
    if type(candidates) is not list or len(candidates) > 6 or candidates and row["attempts"] < 1:
        raise ValueError("incumbent_worker_bad_candidates")
    seen = set()
    preceding = (-1., 0)
    for item in candidates:
        if (type(item) is not dict or set(item) != {"program", "recipe", "train_score", "steps"}
                or type(item["train_score"]) not in (int, float) or not 0 <= item["train_score"] <= 1
                or type(item["steps"]) not in (int, float) or not 1 <= item["steps"] <= MAX_STEPS):
            raise ValueError("incumbent_worker_bad_candidate")
        rank = (-item["train_score"], item["steps"])
        if rank < preceding:
            raise ValueError("incumbent_worker_rank_changed")
        preceding = rank
        program, recipe = item["program"], item["recipe"]
        if (type(program) is not dict or set(program) != {"input_type", "output_type", "ast"}
                or (program["input_type"], program["output_type"]) != (problem.input_type, problem.output_type)
                or type(recipe) is not dict or type(recipe.get("type")) is not str):
            raise ValueError("incumbent_worker_typed_candidate_required")
        validate(program, skills)
        validate({"input_type": problem.input_type, "output_type": recipe["type"], "ast": recipe}, skills)
        key = canonical(program)
        if key in seen:
            raise ValueError("incumbent_worker_duplicate_candidate")
        seen.add(key)
    return row
