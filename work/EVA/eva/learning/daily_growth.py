"""Local matched ablation of an ordinarily acquired capability."""
import asyncio
from dataclasses import replace
import hashlib

from ..evolution import dependencies
from ..kernel import digest, now
from ..laboratory import evaluate_worker
from ..perception import file_access
from ..perception.example_manifest import parse_table
from . import synthesize

STRATEGIES = ("reuse", "compose", "novelty")


def schedule_for(trace):
    """The full stage schedule both arms must be offered.

    Acquisition stops at the first stage that fits, so the recorded
    stages are only a prefix of the method's schedule.  Replaying
    just that prefix would deny the without-prior arm stages the
    factual arm had available (and, for a multi-stage method whose
    first stage failed, deriving the schedule from the first recorded
    stage alone would not even reproduce the factual run).  Traces
    recorded before the schedule was stored fall back to the recorded
    stages, expanding a lone reuse stage to the reuse method's
    compose fallthrough.
    """
    recorded = [stage.get("strategy") for stage in trace.get("stages", [])]
    declared = trace.get("schedule")
    if (isinstance(declared, list) and 1 <= len(declared) <= 4
            and all(stage in STRATEGIES for stage in declared)
            and recorded and recorded == declared[:len(recorded)]):
        return list(declared)
    if recorded == ["reuse"]:
        return ["reuse", "compose"]
    return recorded


async def assess(owner, task, receipt, inherited, skill, check):
    store = owner.store
    witness = receipt.get("comparison")
    program = skill["executable_representation"]
    calls = sorted(set(dependencies(program["ast"])))
    result = {"kind": "daily-growth-attribution", "task": task.key, "new_skill": skill["id"],
              "request": receipt["id"], "status": "unmeasured", "at": now()}
    key = "daily-growth-attribution:" + receipt["id"]

    def save(**fields):
        value = {**result, **fields}
        store.put("operational", key, value)
        return value

    if not calls:
        return save(reason="no_inherited_dependency")
    if not witness:
        return save(reason="independent_comparison_missing")
    if len(calls) != 1 or calls[0] not in inherited:
        return save(reason="missing_or_multiple_dependencies")
    a = calls[0]
    if any(a in dependencies(row["ast"]) for ident, row in inherited.items() if ident != a):
        return save(reason="single_removal_not_isolatable")
    candidate = store.get("evolution_candidates", skill.get("source_candidate", ""), {})
    if not candidate:
        candidate = next((row for _, row in store.rows("evolution_candidates", 16, target_capability=task.key)
                          if row.get("status") == "adopted" and row.get("proposed_structure") == program), {})
    trace = candidate.get("ordinary_search") or {}
    stages = [stage["strategy"] for stage in trace.get("stages", [])]
    ordered = trace.get("available_in_order", [])
    if (not stages or trace.get("training") != digest(task.training) or trace.get("holdout") != digest(task.holdout)
            or any(ident not in inherited for ident in ordered) or a not in ordered):
        return save(reason="ordinary_search_trace_missing")
    with_a = {ident: inherited[ident] for ident in ordered}
    if digest(with_a) != trace["available_sha256"]:
        return save(reason="ordinary_parent_inventory_changed")
    without_a = {ident: value for ident, value in with_a.items() if ident != a}
    schedule = schedule_for(trace)
    if not 1 <= len(schedule) <= 4 or any(stage not in STRATEGIES for stage in schedule):
        return save(reason="ordinary_schedule_unrecognized")
    check()
    staging = store.path.parent / "evaluation-material" / (witness["id"] + ".json")
    try:
        policy = file_access.policy(store)
        raw, _ = file_access.read(staging, policy, mode="manual", root=None, limit=32_000)
        parsed = parse_table(raw.decode())
        if hashlib.sha256(raw).hexdigest() != witness["sha"] or not parsed or parsed[1] != "holdout":
            return save(reason="comparison_material_changed")
        blind = parsed[2]
    except (OSError, ValueError, UnicodeError):
        return save(reason="comparison_material_unavailable")
    save(reason="incomplete_counterfactual")
    return await paired(task,trace,program,a,with_a,without_a,schedule,blind,witness["sha"],
                        owner.evolution.lab.scratch,check,save)


async def paired(task,trace,program,a,with_a,without_a,schedule,blind,comparison_sha,scratch,check,save,
                 *,training_only=False):
    """Same search scheduler and isolated repeat checks. No adoption or policy updates here."""
    visible = replace(task, holdout=[])
    guard = {"source_check": check}

    def nodes(program):
        def count(node):
            if not isinstance(node, dict):
                return 0
            return 1 + sum(count(arg) for arg in node.get("args") or [])
        return count((program or {}).get("ast") or {})

    # Replay under the exact search conditions acquisition recorded:
    # the same per-stage budget, recipe seeds, and EVA-written method
    # directives for both arms.  Running the replay at defaults while
    # acquisition ran a declared budget/order would make the factual
    # arm diverge for reasons unrelated to the prior skill.
    recorded_stages = trace.get("stages") or []
    recipes = tuple(trace.get("recipes") or ())
    directives = trace.get("directives")
    method_spec = {"directives": directives} if directives else None

    async def arm(skills):
        history = []
        total = 0
        # Exact rate on the same blind comparison cases, from the
        # first frontier program this arm produced (chosen by the
        # training frontier order, never by blind outcomes, so the
        # comparison cannot select its own winner).  Replaced by the
        # rate of a holdout-exact program when one is found.
        blind_rate = None
        for index, strategy in enumerate(schedule):
            check()
            # The without-prior arm may run past the recorded prefix;
            # those stages inherit the last recorded stage's shape and
            # budget so both arms face identical conditions.
            recorded = recorded_stages[min(index, len(recorded_stages) - 1)] if recorded_stages else {}
            budget = recorded.get("budget", trace.get("budget", 40))
            if type(budget) is not int or not 1 <= budget <= 400:
                raise ValueError("recorded_search_budget_invalid")
            found, count = await asyncio.to_thread(
                synthesize, visible, skills, strategy, budget, recipes, method_spec)
            programs = [proposal["program"] for proposal in (found if training_only else found[:4])]
            # Record the stage in exactly the shape acquisition
            # recorded it, so the factual comparison below stays a
            # full equality check over every recorded field.
            entry = {"strategy": strategy, "attempts": count,
                     "frontier": [digest(p) for p in programs]}
            if "budget" in recorded:
                entry["budget"] = budget
            if "best_train_score" in recorded:
                entry["best_train_score"] = max(
                    (proposal["train_score"] for proposal in found), default=None)
            history.append(entry)
            total += count
            if training_only:
                # The protected route stops at the first training fit and never chooses by hidden outcomes.
                # Acquisition nominates the best training fit, so the
                # replay selects the same way rather than by position.
                best = max(found, key=lambda proposal: proposal["train_score"], default=None)
                if best is None or best["train_score"]<.999:continue
                programs=[best["program"]]
            for proposed in programs:
                held, held_truth = map(list, zip(*task.holdout))
                first = await evaluate_worker([proposed], held, skills, scratch, **guard)
                if first != await evaluate_worker([proposed], held, skills, scratch, **guard):
                    raise ValueError("counterfactual_replay_unstable")
                if training_only and first[0].get("error"):
                    raise ValueError("protected_counterfactual_unavailable")
                if training_only and first[0].get("outputs")!=held_truth:
                    return history,total,digest(proposed),False,[],nodes(proposed),None
                if blind_rate is None and not training_only:
                    inputs, labels = map(list, zip(*blind))
                    probe = await evaluate_worker([proposed], inputs, skills, scratch,
                                                  record_calls=True, **guard)
                    if probe[0].get("error"):
                        blind_rate = 0.0
                    else:
                        outputs = probe[0].get("outputs") or []
                        blind_rate = (sum(1 for got, want in zip(outputs, labels)
                                          if got == want) / len(labels)
                                      if labels else None)
                if first[0].get("outputs") == held_truth:
                    inputs, labels = map(list, zip(*blind))
                    once = await evaluate_worker([proposed], inputs, skills, scratch,
                                                 record_calls=True, **guard)
                    again = await evaluate_worker([proposed], inputs, skills, scratch,
                                                  record_calls=True, **guard)
                    if once != again or once[0].get("error"):
                        raise ValueError("counterfactual_replay_unstable")
                    outputs = once[0].get("outputs") or []
                    rate = (sum(1 for got, want in zip(outputs, labels)
                                if got == want) / len(labels)
                            if labels else None)
                    return (history, total, digest(proposed),
                            once[0].get("outputs") == labels,
                            once[0].get("called_skills", []), nodes(proposed),
                            rate)
        return history, total, None, None, [], 0, blind_rate

    try:
        factual = await arm(with_a)
        absent = await arm(without_a)
        check()
        if (factual[0] != trace["stages"] or factual[2] != digest(program) or factual[3] is not True
                or not any(a in row for row in factual[4])):
            return save(reason="factual_acquisition_not_reproduced")
        # Attempts alone understate the schedule under analytic
        # fitting: both arms can solve in one counted attempt while
        # the factual arm succeeds in an earlier stage and/or with a
        # strictly smaller program that calls the prior skill.
        # Exactness on independent cases remains the first criterion.
        factual_key = (factual[1], len(factual[0]) - 1, factual[5])
        absent_key = (absent[1], len(absent[0]) - 1, absent[5])
        verdict = ("positive" if absent[3] is not True or factual_key < absent_key else
                   "tie" if factual_key == absent_key else "negative")
        with_rate = factual[6]
        without_rate = absent[6] if absent[6] is not None else 0.0
        contribution = (round(with_rate - without_rate, 4)
                        if with_rate is not None else None)
        return save(status=verdict, reason="exact_independent_cases_then_attempts_stage_program_size",
                    prior_skill=a,
                    with_skill_exact_rate=(round(with_rate, 4)
                                           if with_rate is not None else None),
                    without_skill_exact_rate=round(without_rate, 4),
                    contribution=contribution,
                    contribution_scope="same_blind_comparison_cases_reacquisition_with_vs_without_prior_skill",
                    factual_attempts=factual[1], absent_attempts=absent[1], absent_exact=absent[3],
                    factual_program_nodes=factual[5], absent_program_nodes=absent[5],
                    factual_stage=factual[0][-1]["strategy"] if factual[0] else None,
                    absent_stage=absent[0][-1]["strategy"] if absent[0] else None,
                    cases=len(blind), cases_using_prior=sum(a in row for row in factual[4]),
                    comparison_sha=comparison_sha, schedule=schedule)
    except (OSError, ValueError, RuntimeError, TimeoutError, ArithmeticError):
        return save(reason="counterfactual_not_reproduced")
