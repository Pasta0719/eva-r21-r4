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
from .certification import is_certified

STRATEGIES = ("reuse", "compose", "novelty")

# Measurement cost cap.  Every condition re-runs the recorded search
# schedule, so the number of distinct removal conditions actually run
# (identical removal sets share one arm) and their total recorded
# attempt budget are both capped.  Past the cap the attribution is
# recorded unmeasured with the reason, never partially measured.
MAX_MEASUREMENT_ARMS = 12
MAX_MEASUREMENT_ATTEMPT_BUDGET = 12800


def transitive_dependencies(inventory, direct):
    """Direct calls plus everything those skills themselves call."""
    seen = []
    stack = list(direct)
    while stack:
        ident = stack.pop(0)
        if ident in seen:
            continue
        seen.append(ident)
        row = inventory.get(ident)
        if row:
            stack.extend(dependencies(row["ast"]))
    return seen


def removal_closure(inventory, targets):
    """Skills that must go when ``targets`` are removed.

    Removing a part that another skill calls internally would leave
    that skill broken rather than merely part-less, so containers of
    a removed part are removed too, transitively.  Returns the full
    removed set and, per removed skill, the removed dependencies
    that forced its removal (empty for the targets themselves).
    """
    removed = set(targets)
    reasons = {ident: [] for ident in targets}
    changed = True
    while changed:
        changed = False
        for ident, row in inventory.items():
            if ident in removed:
                continue
            hits = sorted(set(dependencies(row["ast"])) & removed)
            if hits:
                removed.add(ident)
                reasons[ident] = hits
                changed = True
    return removed, reasons


def ablation_conditions(inventory, parts, certified):
    """The separated removal conditions for one acquired skill.

    ``parts`` is every dependency of the new skill (direct and
    transitive); ``certified`` is the subset that is certified.
    Conditions: everything in, each certified part removed one at a
    time, all certified parts removed, and all parts removed.  Each
    removal takes the dependency closure with it and records exactly
    what was removed and what remains, so a statement about one
    certified part is never silently a statement about its
    containers as well -- the containers are named.
    """
    specs = [("all_in", [])]
    specs += [("without_certified_part:" + ident, [ident])
              for ident in certified]
    specs.append(("without_all_certified_parts", list(certified)))
    specs.append(("without_all_dependencies", list(parts)))
    conditions = []
    for name, targets in specs:
        removed, reasons = removal_closure(inventory, targets)
        remaining = {ident: value for ident, value in inventory.items()
                     if ident not in removed}
        condition = {
            "name": name,
            "targets": list(targets),
            "removed_skills": sorted(removed),
            "removed_via_closure": sorted(removed - set(targets)),
            "removal_reasons": {ident: reasons[ident]
                                for ident in sorted(reasons)},
            "remaining_skill_ids": sorted(remaining),
            "skills": remaining,
            "applicable": True,
        }
        if name == "without_all_certified_parts" and not certified:
            condition["applicable"] = False
            condition["unmeasured_reason"] = "no_certified_dependencies"
        conditions.append(condition)
    return conditions


def _public_condition(condition):
    return {key: value for key, value in condition.items()
            if key != "skills"}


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
    missing = [ident for ident in calls if ident not in inherited]
    if missing:
        return save(reason="dependency_not_in_inherited_inventory",
                    dependencies=calls, missing_dependencies=missing)
    candidate = store.get("evolution_candidates", skill.get("source_candidate", ""), {})
    if not candidate:
        candidate = next((row for _, row in store.rows("evolution_candidates", 16, target_capability=task.key)
                          if row.get("status") == "adopted" and row.get("proposed_structure") == program), {})
    trace = candidate.get("ordinary_search") or {}
    stages = [stage["strategy"] for stage in trace.get("stages", [])]
    ordered = trace.get("available_in_order", [])
    if (not stages or trace.get("training") != digest(task.training) or trace.get("holdout") != digest(task.holdout)
            or any(ident not in inherited for ident in ordered)
            or any(ident not in ordered for ident in calls)):
        return save(reason="ordinary_search_trace_missing", dependencies=calls)
    with_a = {ident: inherited[ident] for ident in ordered}
    if digest(with_a) != trace["available_sha256"]:
        return save(reason="ordinary_parent_inventory_changed", dependencies=calls)
    parts = transitive_dependencies(with_a, calls)
    unrecorded = [ident for ident in parts if ident not in ordered]
    if unrecorded:
        return save(reason="dependency_not_in_recorded_inventory",
                    dependencies=calls, missing_dependencies=unrecorded)
    # Certified parts are judged from the skill rows, never from the
    # executable form alone; a missing row is not certified.
    certified = [ident for ident in ordered if ident in parts
                 and is_certified(store.get("skills", ident, {}))]
    conditions = ablation_conditions(with_a, parts, certified)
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
    save(reason="incomplete_counterfactual", dependencies=calls,
         transitive_dependencies=parts, certified_dependencies=certified,
         conditions=[_public_condition(condition) for condition in conditions])
    return await ablation(task, trace, program, conditions, schedule, blind,
                          witness["sha"], owner.evolution.lab.scratch, check,
                          save, direct_dependencies=calls,
                          transitive=parts, certified=certified)


async def _replay(task, trace, program, inventories, schedule, blind,
                  scratch, check, *, training_only=False):
    """Re-run acquisition once per inventory under identical conditions.

    Same search scheduler, per-stage budget, recipe seeds, directives,
    training material and blind comparison cases for every arm; only
    the available skills differ.  No adoption or policy updates here.
    Returns one result tuple per inventory, factual (all-in) first.
    """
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
                synthesize, visible, skills, strategy, budget, recipes, method_spec,
                trace.get("part_skill_ids") or ())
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

    results = []
    for skills in inventories:
        results.append(await arm(skills))
        check()
    return results


def _compare(factual, absent):
    """Verdict for one removal arm against the factual arm.

    Attempts alone understate the schedule under analytic fitting:
    both arms can solve in one counted attempt while the factual arm
    succeeds in an earlier stage and/or with a strictly smaller
    program.  Exactness on independent cases remains the first
    criterion; then attempts, stage, and program size.
    """
    factual_key = (factual[1], len(factual[0]) - 1, factual[5])
    absent_key = (absent[1], len(absent[0]) - 1, absent[5])
    verdict = ("positive" if absent[3] is not True
               or factual_key < absent_key else
               "tie" if factual_key == absent_key else "negative")
    with_rate = factual[6]
    without_rate = absent[6] if absent[6] is not None else 0.0
    return {
        "verdict": verdict,
        "with_rate": with_rate,
        "without_rate": without_rate,
        "contribution": (round(with_rate - without_rate, 4)
                         if with_rate is not None else None),
        # The factual arm acquired exactly and this arm did not:
        # under the same conditions, acquisition needed what was
        # removed.  Scoped to this search and these cases.
        "necessary_for_acquisition": absent[3] is not True,
    }


def _factual_reproduced(trace, program, factual):
    return (factual[0] == trace["stages"]
            and factual[2] == digest(program)
            and factual[3] is True)


async def paired(task,trace,program,a,with_a,without_a,schedule,blind,comparison_sha,scratch,check,save,
                 *,training_only=False):
    """Single-part form of the ablation, kept for existing callers."""
    try:
        factual, absent = await _replay(
            task, trace, program, [with_a, without_a], schedule, blind,
            scratch, check, training_only=training_only)
        if (not _factual_reproduced(trace, program, factual)
                or not any(a in row for row in factual[4])):
            return save(reason="factual_acquisition_not_reproduced")
        compared = _compare(factual, absent)
        return save(status=compared["verdict"], reason="exact_independent_cases_then_attempts_stage_program_size",
                    prior_skill=a,
                    with_skill_exact_rate=(round(compared["with_rate"], 4)
                                           if compared["with_rate"] is not None else None),
                    without_skill_exact_rate=round(compared["without_rate"], 4),
                    contribution=compared["contribution"],
                    contribution_scope="same_blind_comparison_cases_reacquisition_with_vs_without_prior_skill",
                    factual_attempts=factual[1], absent_attempts=absent[1], absent_exact=absent[3],
                    factual_program_nodes=factual[5], absent_program_nodes=absent[5],
                    factual_stage=factual[0][-1]["strategy"] if factual[0] else None,
                    absent_stage=absent[0][-1]["strategy"] if absent[0] else None,
                    cases=len(blind), cases_using_prior=sum(a in row for row in factual[4]),
                    comparison_sha=comparison_sha, schedule=schedule)
    except (OSError, ValueError, RuntimeError, TimeoutError, ArithmeticError):
        return save(reason="counterfactual_not_reproduced")


def _attempt_budget(trace, schedule):
    recorded_stages = trace.get("stages") or []
    total = 0
    for index in range(len(schedule)):
        recorded = (recorded_stages[min(index, len(recorded_stages) - 1)]
                    if recorded_stages else {})
        budget = recorded.get("budget", trace.get("budget", 40))
        if type(budget) is not int or not 1 <= budget <= 400:
            raise ValueError("recorded_search_budget_invalid")
        total += budget
    return total


async def ablation(task, trace, program, conditions, schedule, blind,
                   comparison_sha, scratch, check, save, *,
                   training_only=False, direct_dependencies=(),
                   transitive=(), certified=()):
    """Measure every removal condition against the factual arm.

    Conditions with identical removal sets (for example all certified
    parts are also all the parts) share one arm; the sharing is
    recorded on each condition.  A condition that cannot be measured
    keeps its explicit reason instead of a verdict.
    """
    public = [_public_condition(condition) for condition in conditions]
    shared = {}
    for condition in conditions:
        if condition.get("applicable", True):
            shared.setdefault(frozenset(condition["removed_skills"]),
                              []).append(condition["name"])
    arms = [condition for condition in conditions
            if condition.get("applicable", True)
            and shared[frozenset(condition["removed_skills"])][0]
            == condition["name"]]
    try:
        per_arm_budget = _attempt_budget(trace, schedule)
    except ValueError:
        return save(reason="counterfactual_not_reproduced",
                    dependencies=list(direct_dependencies),
                    transitive_dependencies=list(transitive),
                    certified_dependencies=list(certified),
                    conditions=public)
    estimated = per_arm_budget * len(arms)
    cost = {"arms_run": len(arms), "arms_cap": MAX_MEASUREMENT_ARMS,
            "conditions_requested": len(conditions),
            "per_arm_attempt_budget": per_arm_budget,
            "estimated_attempt_budget": estimated,
            "attempt_budget_cap": MAX_MEASUREMENT_ATTEMPT_BUDGET}
    if len(arms) > MAX_MEASUREMENT_ARMS or \
            estimated > MAX_MEASUREMENT_ATTEMPT_BUDGET:
        return save(reason="contribution_cost_cap_exceeded",
                    dependencies=list(direct_dependencies),
                    transitive_dependencies=list(transitive),
                    certified_dependencies=list(certified),
                    conditions=public, measurement_cost=cost)
    try:
        results = await _replay(
            task, trace, program,
            [condition["skills"] for condition in arms], schedule, blind,
            scratch, check, training_only=training_only)
    except (OSError, ValueError, RuntimeError, TimeoutError,
            ArithmeticError):
        return save(reason="counterfactual_not_reproduced",
                    dependencies=list(direct_dependencies),
                    transitive_dependencies=list(transitive),
                    certified_dependencies=list(certified),
                    conditions=public, measurement_cost=cost)
    by_removal = {frozenset(condition["removed_skills"]): result
                  for condition, result in zip(arms, results)}
    factual = by_removal[frozenset()]
    if not _factual_reproduced(trace, program, factual):
        return save(reason="factual_acquisition_not_reproduced",
                    dependencies=list(direct_dependencies),
                    transitive_dependencies=list(transitive),
                    certified_dependencies=list(certified),
                    conditions=public, measurement_cost=cost)
    entries = {}
    for condition in conditions:
        entry = _public_condition(condition)
        names = shared.get(frozenset(condition["removed_skills"]), [])
        if len(names) > 1:
            entry["shared_arm_with"] = [name for name in names
                                        if name != condition["name"]]
        if not condition.get("applicable", True):
            entry["status"] = "unmeasured"
            entries[condition["name"]] = entry
            continue
        result = by_removal[frozenset(condition["removed_skills"])]
        compared = _compare(factual, result)
        entry.update(
            status="measured",
            verdict_vs_all_in=(None if condition["name"] == "all_in"
                               else compared["verdict"]),
            exact_on_comparison_cases=result[3],
            exact_rate=(round(result[6], 4)
                        if result[6] is not None else
                        0.0 if condition["name"] != "all_in" else None),
            attempts=result[1],
            stage=result[0][-1]["strategy"] if result[0] else None,
            program_digest=result[2],
            program_nodes=result[5],
            contribution_exact_rate_delta=(
                None if condition["name"] == "all_in"
                else compared["contribution"]),
            necessary_for_acquisition=(
                None if condition["name"] == "all_in"
                else compared["necessary_for_acquisition"]))
        entries[condition["name"]] = entry
    cases_using = {ident: sum(ident in row for row in factual[4])
                   for ident in transitive}
    certified_contributions = []
    for ident in certified:
        entry = entries["without_certified_part:" + ident]
        if entry["necessary_for_acquisition"]:
            statement = ("not_acquired_without_this_certified_part"
                         "_under_same_conditions")
        elif entry["verdict_vs_all_in"] == "positive":
            statement = ("acquired_without_this_certified_part_at"
                         "_higher_cost_or_lower_exact_rate")
        elif entry["verdict_vs_all_in"] == "negative":
            statement = ("acquired_without_this_certified_part_better"
                         "_under_same_conditions")
        else:
            statement = ("acquired_without_this_certified_part_equally"
                         "_under_same_conditions")
        certified_contributions.append({
            "skill": ident,
            "verdict": entry["verdict_vs_all_in"],
            "necessary_for_acquisition":
                entry["necessary_for_acquisition"],
            "statement": statement,
            "exact_rate_without": entry["exact_rate"],
            "contribution_exact_rate_delta":
                entry["contribution_exact_rate_delta"],
            "attempts_without": entry["attempts"],
            "cases_using": cases_using.get(ident, 0),
            "exercised_on_comparison_cases":
                cases_using.get(ident, 0) > 0,
            "removed_skills": entry["removed_skills"],
            "removed_via_closure": entry["removed_via_closure"],
            "removal_reasons": entry["removal_reasons"],
        })
    primary_name = ("without_all_certified_parts" if certified
                    else "without_all_dependencies")
    primary = entries[primary_name]
    primary_result = by_removal[frozenset(primary["removed_skills"])]
    compared = _compare(factual, primary_result)
    relevant = [entry["verdict"] for entry in
                certified_contributions] if certified else []
    relevant.append(primary["verdict_vs_all_in"])
    verdict = ("positive" if "positive" in relevant else
               "negative" if relevant and
               all(value == "negative" for value in relevant) else "tie")
    return save(
        status=verdict,
        reason="exact_independent_cases_then_attempts_stage_program_size",
        prior_skill=(direct_dependencies[0]
                     if len(direct_dependencies) == 1 else None),
        prior_skills=list(direct_dependencies),
        dependencies=list(direct_dependencies),
        transitive_dependencies=list(transitive),
        certified_dependencies=list(certified),
        uncertified_dependencies=[ident for ident in transitive
                                  if ident not in certified],
        conditions=[entries[condition["name"]]
                    for condition in conditions],
        certified_contributions=certified_contributions,
        collective_contributions={
            "all_certified_parts": entries[
                "without_all_certified_parts"],
            "all_dependencies": entries["without_all_dependencies"]},
        with_skill_exact_rate=(round(compared["with_rate"], 4)
                               if compared["with_rate"] is not None
                               else None),
        without_skill_exact_rate=round(compared["without_rate"], 4),
        contribution=compared["contribution"],
        contribution_scope=("same_blind_comparison_cases_reacquisition"
                            "_all_in_vs_each_removal_condition"),
        factual_attempts=factual[1],
        absent_attempts=primary_result[1],
        absent_exact=primary_result[3],
        factual_program_nodes=factual[5],
        absent_program_nodes=primary_result[5],
        factual_stage=factual[0][-1]["strategy"] if factual[0] else None,
        absent_stage=(primary_result[0][-1]["strategy"]
                      if primary_result[0] else None),
        cases=len(blind),
        cases_using_prior=sum(
            any(ident in row for ident in direct_dependencies)
            for row in factual[4]),
        cases_using_by_skill=cases_using,
        comparison_sha=comparison_sha, schedule=schedule,
        measurement_cost=cost)
