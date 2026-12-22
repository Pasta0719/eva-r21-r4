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
    schedule = ["reuse", "compose"] if stages[0] == "reuse" else stages
    if schedule not in (["reuse", "compose"], ["compose"], ["novelty"]):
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

    async def arm(skills):
        history = []
        total = 0
        for strategy in schedule:
            check()
            found, count = await asyncio.to_thread(synthesize, visible, skills, strategy)
            programs = [proposal["program"] for proposal in (found if training_only else found[:4])]
            history.append({"strategy": strategy, "attempts": count, "frontier": [digest(p) for p in programs]})
            total += count
            if training_only:
                # The protected route stops at the first training fit and never chooses by hidden outcomes.
                if not found or found[0]["train_score"]<.999:continue
                programs=programs[:1]
            for proposed in programs:
                held, held_truth = map(list, zip(*task.holdout))
                first = await evaluate_worker([proposed], held, skills, scratch, **guard)
                if first != await evaluate_worker([proposed], held, skills, scratch, **guard):
                    raise ValueError("counterfactual_replay_unstable")
                if training_only and first[0].get("error"):
                    raise ValueError("protected_counterfactual_unavailable")
                if training_only and first[0].get("outputs")!=held_truth:
                    return history,total,digest(proposed),False,[]
                if first[0].get("outputs") == held_truth:
                    inputs, labels = map(list, zip(*blind))
                    once = await evaluate_worker([proposed], inputs, skills, scratch,
                                                 record_calls=True, **guard)
                    again = await evaluate_worker([proposed], inputs, skills, scratch,
                                                  record_calls=True, **guard)
                    if once != again or once[0].get("error"):
                        raise ValueError("counterfactual_replay_unstable")
                    return history, total, digest(proposed), once[0].get("outputs") == labels, once[0].get("called_skills", [])
        return history, total, None, None, []

    try:
        factual = await arm(with_a)
        absent = await arm(without_a)
        check()
        if (factual[0] != trace["stages"] or factual[2] != digest(program) or factual[3] is not True
                or not any(a in row for row in factual[4])):
            return save(reason="factual_acquisition_not_reproduced")
        verdict = ("positive" if absent[3] is not True or factual[1] < absent[1] else
                   "tie" if factual[1] == absent[1] else "negative")
        return save(status=verdict, reason="exact_independent_cases_then_search_attempts", prior_skill=a,
                    factual_attempts=factual[1], absent_attempts=absent[1], absent_exact=absent[3],
                    cases=len(blind), cases_using_prior=sum(a in row for row in factual[4]),
                    comparison_sha=comparison_sha, schedule=schedule)
    except (OSError, ValueError, RuntimeError, TimeoutError, ArithmeticError):
        return save(reason="counterfactual_not_reproduced")
