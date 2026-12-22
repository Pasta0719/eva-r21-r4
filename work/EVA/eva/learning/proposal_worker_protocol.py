"""Version-2 proposal worker protocol. Training-only; not an evaluation verdict."""
from statistics import fmean
from time import perf_counter

from eva.dsl import MAX_STEPS, execute, node, typecheck, validate
from eva.kernel import digest
from eva.laboratory import score
from eva.learning import input_signature, proposal_methods

PLAN_LIMIT = 24
SCOPE = "bounded_typed_plan_training_only"
KEYS = frozenset({"version", "input_type", "output_type", "training", "plan"})


def decode_plan_job(job):
    """Accept no file, code, skills, seeds, authority, description or holdout."""
    if type(job) is not dict or set(job) != KEYS or type(job["version"]) is not int or job["version"] != 2:
        raise ValueError("proposal_worker_schema")
    plan = job["plan"]
    ins, outs, _ = proposal_methods._decode(plan, proposal_methods.STAGE_ROLES)
    if (job["input_type"], job["output_type"]) != (ins, outs):
        raise ValueError("proposal_worker_plan_shape")
    training = job["training"]
    if (type(training) is not list or not 4 <= len(training) <= 60
            or not all(type(row) is list and len(row) == 2 and typecheck(row[0], ins)
                       and typecheck(row[1], outs) for row in training)
            or len({input_signature(row[0]) for row in training}) < 4):
        raise ValueError("proposal_worker_training")
    return plan, training


def run_plan_job(job):
    """Score only exact expansions of the selected typed plan on training rows."""
    plan, training = decode_plan_job(job)
    started = perf_counter()
    expanded = proposal_methods.generate(plan, limit=PLAN_LIMIT)
    best, winner = None, None
    calls = steps = failed = 0
    for program in expanded["proposals"]:
        observed, used = [], []
        for value, _ in training:
            calls += 1
            try:
                prediction, work = execute(program, value, {}, checked=True)
            except (ValueError, LookupError, ArithmeticError, TypeError):
                failed += 1
                break
            steps += work
            used.append(work)
            observed.append(prediction)
        else:
            quality = score(observed, [answer for _, answer in training])
            mean_steps = fmean(used)
            rank = (quality, -mean_steps)
            if best is None or rank > best:
                winner = {"program": program, "training_score": quality, "mean_dsl_steps": mean_steps}
                best = rank
    return {"plan_sha256": digest(plan), "scope": SCOPE,
            "attempts": len(expanded["proposals"]), "dsl_calls": calls,
            "completed_dsl_steps": steps, "failed_programs": failed,
            "frontier_truncated": expanded["frontier_truncated"], "winner": winner,
            "elapsed_search_s": perf_counter() - started}


def _compatible_expansion(plan, ast):
    """Check returned AST against plan stages without enumerating on the host."""
    states = [proposal_methods.Shape("whole", plan["input_type"])]
    for stage in plan["stages"]:
        states.append(next(target for op, target in proposal_methods._transitions(states[-1])
                           if op == stage["op"] and target.kind == stage["kind"]))
    anchor = None
    for stage, before, after in reversed(list(zip(plan["stages"], states, states[1:]))):
        role = stage["op"]
        if role == "element_scope":
            if ast != node("item", after.kind) or anchor is None:
                return False
            ast, anchor = anchor, None
        elif role == "element_lift":
            if type(ast.get("args")) is not list or len(ast["args"]) != 2:
                return False
            first, second = ast["args"]
            if ast != node("map", after.kind, first, second):
                return False
            ast, anchor = second, first
        else:
            if type(ast.get("args")) is not list or len(ast["args"]) != 1:
                return False
            [arg] = ast["args"]
            operation = ast["op"]
            if ((operation, before.kind, after.kind) not in proposal_methods.UNARY
                    or ast != node(operation, after.kind, arg)):
                return False
            ast = arg
    return anchor is None and ast == node("input", plan["input_type"])


def check_plan_result(result, job, timeout_bound):
    _, training = decode_plan_job(job)
    count = len(training)
    if (type(result) is not dict or set(result) != {"plan_sha256", "scope", "attempts",
            "dsl_calls", "completed_dsl_steps", "failed_programs", "frontier_truncated",
            "winner", "elapsed_search_s"} or result["plan_sha256"] != digest(job["plan"])
            or result["scope"] != SCOPE or type(result["frontier_truncated"]) is not bool
            or type(result["elapsed_search_s"]) not in (int, float)
            or not 0 <= result["elapsed_search_s"] <= timeout_bound
            or any(type(result[x]) is not int for x in ("attempts", "dsl_calls", "completed_dsl_steps", "failed_programs"))):
        raise ValueError("proposal_worker_receipt")
    attempts, calls, steps, failed = (result[x] for x in
        ("attempts", "dsl_calls", "completed_dsl_steps", "failed_programs"))
    if (not 0 <= failed <= attempts <= PLAN_LIMIT or
            not (attempts - failed)*count + failed <= calls <= attempts*count
            or not calls - failed <= steps <= (calls - failed)*MAX_STEPS):
        raise ValueError("proposal_worker_counters")
    winner = result["winner"]
    if winner is None and attempts == failed:
        return result
    if (attempts == failed or type(winner) is not dict or
            set(winner) != {"program", "training_score", "mean_dsl_steps"}
            or type(winner["training_score"]) not in (int, float) or not 0 <= winner["training_score"] <= 1
            or type(winner["mean_dsl_steps"]) not in (int, float) or not 1 <= winner["mean_dsl_steps"] <= MAX_STEPS):
        raise ValueError("proposal_worker_winner")
    program = winner["program"]
    if (type(program) is not dict or set(program) != {"input_type", "output_type", "ast"}
            or (program["input_type"], program["output_type"]) != (job["input_type"], job["output_type"])):
        raise ValueError("proposal_worker_program")
    validate(program, {})
    if not _compatible_expansion(job["plan"], program["ast"]):
        raise ValueError("proposal_worker_outside_selected_plan")
    return result
