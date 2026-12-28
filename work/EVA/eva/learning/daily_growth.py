"""Local matched ablation of an ordinarily acquired capability."""
import asyncio
from dataclasses import replace
import hashlib

from ..evolution import dependencies
from ..kernel import digest, now
from ..laboratory import evaluate_worker
from ..perception import file_access
from ..perception.documents import chunks
from ..perception.example_manifest import parse_selected_table, parse_table
from . import Task, synthesize, task_description
from .certification import certification_status, is_certified

STRATEGIES = ("reuse", "compose", "novelty")

# Measurement cost cap.  Every condition re-runs the recorded search
# schedule, so the number of distinct removal conditions actually run
# (identical removal sets share one arm) and their total recorded
# attempt budget are both capped.  Past the cap the attribution is
# recorded unmeasured with the reason, never partially measured.
MAX_MEASUREMENT_ARMS = 12
MAX_MEASUREMENT_ATTEMPT_BUDGET = 12800

# Reproducibility measurement (owner, 2026-12-27): a capability is
# not one successful acquisition but stable reacquisition when the
# task varies slightly.  Each condition is therefore replayed
# several times under paired variations (training-material
# subsample and inventory order, identical across arms per trial;
# trial 0 is the exact recorded replay).  The parts earn their
# statement only when acquisition succeeds stably with them and
# unstably or rarely without them.  One trial never decides.
# One number everywhere: the measurement runs this many paired
# trials, the verdict requires this many, certification re-derives
# the pass against this many, and a record with fewer is
# re-measured.  (These used to disagree -- five in principle,
# three accepted -- so a three-trial pass certified on evidence
# the measurement itself called insufficient in principle.)
REPRODUCIBILITY_TRIALS = 5
MIN_REPRODUCIBILITY_TRIALS = REPRODUCIBILITY_TRIALS
REPRODUCIBLE_RATE = 0.75
UNSTABLE_RATE = 0.5
MIN_RATE_GAP = 0.4


def reproducibility_verdict(with_results, without_results):
    """Success-rate comparison over paired reacquisition trials.

    A trial succeeds when the reacquired program is exact on the
    blind comparison cases.  Pass needs stable success with the
    parts, at most unstable success without them, and a clear gap.
    Stable success without the parts, or no stability even with
    them, is a measured negative (blocked), not missing evidence.
    Anything between is undetermined: more trials could decide it,
    so it must not certify and must not reject.
    """
    # Paired trials only: rates and successes are counted over
    # the same first ``trials`` results in each arm, so the
    # recorded numbers always re-derive from each other.  An arm
    # with extra results does not dilute or inflate its rate.
    trials = min(len(with_results), len(without_results))
    with_paired = list(with_results)[:trials]
    without_paired = list(without_results)[:trials]

    def rate(results):
        if not results:
            return None
        return sum(1 for result in results
                   if result[3] is True) / len(results)
    with_rate = rate(with_paired)
    without_rate = rate(without_paired)
    record = {
        "trials": trials,
        "with_trials": len(with_results),
        "without_trials": len(without_results),
        "with_successes": sum(1 for result in with_paired
                              if result[3] is True),
        "without_successes": sum(1 for result in without_paired
                                 if result[3] is True),
        "with_success_rate": (round(with_rate, 4)
                              if with_rate is not None else None),
        "without_success_rate": (round(without_rate, 4)
                                 if without_rate is not None else None),
        "thresholds": {"reproducible_rate": REPRODUCIBLE_RATE,
                       "unstable_rate": UNSTABLE_RATE,
                       "min_rate_gap": MIN_RATE_GAP,
                       "min_trials": MIN_REPRODUCIBILITY_TRIALS},
    }
    if trials < MIN_REPRODUCIBILITY_TRIALS or with_rate is None \
            or without_rate is None:
        record.update(verdict="undetermined",
                      reason="reproducibility_trials_insufficient")
    elif with_rate >= REPRODUCIBLE_RATE \
            and without_rate <= UNSTABLE_RATE \
            and with_rate - without_rate >= MIN_RATE_GAP:
        record.update(verdict="pass",
                      reason="reproducibility_gained_with_parts")
    elif without_rate >= REPRODUCIBLE_RATE:
        record.update(verdict="blocked",
                      reason="reproducible_without_parts")
    elif with_rate <= UNSTABLE_RATE:
        record.update(verdict="blocked",
                      reason="not_reproducible_even_with_parts")
    else:
        record.update(verdict="undetermined",
                      reason="reproducibility_borderline")
    return record


def _trial_variant(task, inventories, trial):
    """Paired variation for one reproducibility trial.

    Trial 0 is the recorded acquisition exactly.  Later trials
    drop a deterministic quarter of the training rows and permute
    the inventory order; the same variation applies to every arm,
    so arms differ only in which skills are available.
    """
    if trial == 0:
        return task, inventories
    training = list(task.training)
    if len(training) >= 4:
        drop_count = max(1, len(training) // 4)
        ranked = sorted(range(len(training)),
                        key=lambda index: digest(
                            ["reproducibility-trial", trial, index]))
        dropped = set(ranked[:drop_count])
        training = [row for index, row in enumerate(training)
                    if index not in dropped]
    variant = replace(task, training=training)
    permuted = []
    for inventory in inventories:
        order = sorted(inventory, key=lambda ident: digest(
            ["reproducibility-trial", trial, ident]))
        permuted.append({ident: inventory[ident] for ident in order})
    return variant, permuted


async def _replay_trials(task, trace, program, inventories, schedule,
                         blind, scratch, check, *, trials,
                         training_only=False):
    """Replay every inventory once per trial; trial-major results.

    Returns one list of per-trial results per inventory.  Trial 0
    is the exact recorded replay used for the factual check.
    """
    per_inventory = [[] for _ in inventories]
    for trial in range(trials):
        variant, varied = _trial_variant(task, inventories, trial)
        results = await _replay(
            variant, trace, program, varied, schedule, blind,
            scratch, check, training_only=training_only)
        for bucket, result in zip(per_inventory, results):
            bucket.append(result)
    return per_inventory


def _trial_records(results):
    return [{"trial": index, "exact": result[3] is True,
             "exact_rate": (round(result[6], 4)
                            if result[6] is not None else None),
             "attempts": result[1]}
            for index, result in enumerate(results)]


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


async def assess(owner, task, receipt, inherited, skill, check,
                 *, certified_parts=None):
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
    # executable form alone; a missing row is not certified.  A
    # re-measurement of an older acquisition passes the parts that
    # were certified when it was acquired (recorded on the original
    # attribution), because the question is whether that acquisition
    # is reproducible with its named parts under the new ruler.
    if certified_parts is None:
        certified = [ident for ident in ordered if ident in parts
                     and is_certified(store.get("skills", ident, {}))]
    else:
        recorded = set(certified_parts)
        certified = [ident for ident in ordered if ident in parts
                     and ident in recorded]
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
        factual_trials, absent_trials = await _replay_trials(
            task, trace, program, [with_a, without_a], schedule, blind,
            scratch, check, trials=REPRODUCIBILITY_TRIALS,
            training_only=training_only)
        factual, absent = factual_trials[0], absent_trials[0]
        if (not _factual_reproduced(trace, program, factual)
                or not any(a in row for row in factual[4])):
            return save(reason="factual_acquisition_not_reproduced")
        compared = _compare(factual, absent)
        reproducibility = reproducibility_verdict(
            factual_trials, absent_trials)
        return save(status=compared["verdict"], reason="exact_independent_cases_then_attempts_stage_program_size",
                    reproducibility=reproducibility,
                    with_trials=_trial_records(factual_trials),
                    without_trials=_trial_records(absent_trials),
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
    # Reproducibility trials multiply the cost, but the trial
    # count is the ruler, not a budget knob: it is never shrunk
    # to fit the cost cap.  Past the cap the measurement is
    # recorded unmeasured with the cost reason, never a verdict
    # on fewer trials than certification requires.
    trials = REPRODUCIBILITY_TRIALS
    estimated = per_arm_budget * len(arms) * trials
    cost = {"arms_run": len(arms), "arms_cap": MAX_MEASUREMENT_ARMS,
            "conditions_requested": len(conditions),
            "per_arm_attempt_budget": per_arm_budget,
            "reproducibility_trials": trials,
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
        trial_results = await _replay_trials(
            task, trace, program,
            [condition["skills"] for condition in arms], schedule, blind,
            scratch, check, trials=trials,
            training_only=training_only)
        results = [bucket[0] for bucket in trial_results]
    except (OSError, ValueError, RuntimeError, TimeoutError,
            ArithmeticError):
        return save(reason="counterfactual_not_reproduced",
                    dependencies=list(direct_dependencies),
                    transitive_dependencies=list(transitive),
                    certified_dependencies=list(certified),
                    conditions=public, measurement_cost=cost)
    by_removal = {frozenset(condition["removed_skills"]): result
                  for condition, result in zip(arms, results)}
    trials_by_removal = {
        frozenset(condition["removed_skills"]): bucket
        for condition, bucket in zip(arms, trial_results)}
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
        bucket = trials_by_removal[
            frozenset(condition["removed_skills"])]
        entry["trials"] = _trial_records(bucket)
        entry["success_rate"] = round(
            sum(1 for item in bucket if item[3] is True)
            / len(bucket), 4) if bucket else None
        if condition["name"] != "all_in":
            entry["reproducibility"] = reproducibility_verdict(
                trials_by_removal[frozenset()], bucket)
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
            "reproducibility": entry.get("reproducibility"),
            "success_rate_without": entry.get("success_rate"),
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


def _attribution_row(store, skill_id):
    try:
        rows = store.rows("operational", 64,
                          kind="daily-growth-attribution",
                          new_skill=skill_id)
    except Exception:
        rows = []
    for _key, row in rows or []:
        if isinstance(row, dict):
            return row
    return None


def _recorded_task(store, skill, receipt):
    """Rebuild the acquisition task from the ticket's documents.

    The ticket binds one document per split; each document body is
    the selected table whose schema carries the spec.  Anything
    that does not match the binding exactly is a reason, never a
    silently different task.
    """
    documents = (receipt or {}).get("documents") or {}
    entries = {}
    spec = None
    for split in ("training", "holdout"):
        reference = documents.get(split)
        if not isinstance(reference, dict):
            return None, "ticket_document_binding_missing"
        document = store.get("observed_documents",
                             reference.get("id", ""), {}) or {}
        if (document.get("id") != reference.get("id")
                or document.get("status") != "complete"
                or document.get("sha256") != reference.get("sha")):
            return None, "ticket_document_changed"
        try:
            parts = list(chunks(store, document))
        except Exception:
            return None, "ticket_document_unreadable"
        if not parts or any(not part for part in parts):
            return None, "ticket_document_unreadable"
        body = "".join(part["text"] for part in parts)
        if len(body) != document.get("characters"):
            return None, "ticket_document_changed"
        try:
            parsed = parse_selected_table(body, document.get("ext"))
        except (ValueError, TypeError, UnicodeError, OverflowError):
            parsed = None
        if not parsed or parsed[1] != split:
            return None, "ticket_document_unparseable"
        if spec is None:
            spec = parsed[0]
        elif spec != parsed[0]:
            return None, "ticket_document_spec_mismatch"
        entries[split] = parsed[2]
    task = Task(skill.get("task"), task_description(spec),
                spec.get("input_type"), spec.get("output_type"),
                entries["training"], entries["holdout"])
    try:
        task.validate()
    except (ValueError, TypeError):
        return None, "recorded_task_invalid"
    return task, None




# A failed baseline re-measurement (timeout, model identity not
# confirmed, recorded material not found) is retried, but not on
# every ten-minute sweep: the same failure inside the cooldown is
# skipped so other skills drain first, and a changed record
# (new baseline evidence, new attribution) retries at once.
BASELINE_REMEASURE_COOLDOWN_SECONDS = 3600
# A route-transient failure (the local model server reset the
# connection and discovery had not restored availability yet, the
# transport breaker was open, or the background queue was full)
# says nothing about this skill's material, and the measurement
# now waits such outages out in-call.  If it still fails that
# way, retrying on the next ten-minute sweep is the exit; the
# full hour only buries certification evidence behind a
# seconds-long outage.  Skill-specific failures (identity not
# confirmed, material unbound, format) keep the full cooldown so
# other skills drain first.
BASELINE_REMEASURE_TRANSIENT_COOLDOWN_SECONDS = 600


def _baseline_attempt_transient(attempt):
    from .model_baseline import TRANSIENT_ROUTE_CODES
    reason = str(attempt.get("reason") or "")
    if any(code in reason for code in TRANSIENT_ROUTE_CODES):
        return True
    measurement = attempt.get("measurement") or {}
    if measurement.get("route_waits"):
        # The attempt already waited out route outages; its
        # failure is entangled with them, not skill-specific.
        return True
    failures = measurement.get("failures") or []
    if any(any(code in str(failure)
               for code in TRANSIENT_ROUTE_CODES)
           for failure in failures):
        return True
    # Records written before failure codes existed carry only
    # the exception type.  Three instant InferenceUnavailable
    # rounds with zero trials is the documented route-outage
    # shape (2026-12-28 13:05/13:15 JST); the next attempt
    # overwrites the record with a coded one, so this legacy
    # reading can only shorten one cooldown per skill.
    return ("route_waits" not in measurement
            and bool(failures)
            and all(failure == "InferenceUnavailable"
                    for failure in failures)
            and not measurement.get("trials"))


def _baseline_attempt_recent(attempt, fingerprint):
    if not attempt or attempt.get("status") != "unmeasured":
        return False
    if attempt.get("fingerprint") != fingerprint:
        return False
    try:
        from datetime import datetime, timezone
        at = datetime.fromisoformat(str(attempt.get("at")))
        if at.tzinfo is None:
            at = at.replace(tzinfo=timezone.utc)
        age = (datetime.now(timezone.utc) - at).total_seconds()
    except (TypeError, ValueError):
        return False
    cooldown = (BASELINE_REMEASURE_TRANSIENT_COOLDOWN_SECONDS
                if _baseline_attempt_transient(attempt)
                else BASELINE_REMEASURE_COOLDOWN_SECONDS)
    return age < cooldown


def _baseline_task(store, skill, attribution):
    """Rebuild the recorded task for a baseline re-measurement.

    The material is the acquisition ticket's own documents
    (training + holdout), verified against the skill row: the
    training rows must be exactly the examples the skill was
    adopted from, the types must match, and Task.validate()
    guarantees the holdout inputs do not overlap the training
    inputs.  Material that cannot be bound to this skill is not
    measured on -- an unverified task would produce evidence
    about some other task.  Returns (task, source, reason).
    """
    receipts = []
    if attribution and attribution.get("request"):
        receipt = store.get(
            "operational",
            "daily-evaluation-ticket:"
            + str(attribution["request"]), {}) or {}
        if receipt:
            receipts.append((receipt, "attribution_ticket"))
    try:
        tickets = store.rows(
            "operational", 400, kind="daily-evaluation-ticket",
            oldest=True)
    except Exception:
        tickets = []
    seen = {id(receipt) for receipt, _source in receipts}
    for _key, receipt in tickets or []:
        if isinstance(receipt, dict) and id(receipt) not in seen:
            receipts.append((receipt, "recorded_ticket"))
    training_examples = skill.get("training_examples")
    reasons = []
    for receipt, source in receipts:
        task, reason = _recorded_task(store, skill, receipt)
        if task is None:
            reasons.append(reason)
            continue
        if (task.input_type != skill.get("input_type")
                or task.output_type != skill.get("output_type")):
            reasons.append("recorded_task_type_mismatch")
            continue
        if training_examples is not None and \
                digest(task.training) != digest(training_examples):
            # A different acquisition's material: not this
            # skill's task, however similar it looks.
            reasons.append("recorded_training_not_skill_training")
            continue
        if training_examples is None:
            # No training rows on the skill row to bind against:
            # require the adopted candidate trace to bind both
            # splits to this exact program instead.
            candidate = next(
                (row for _key, row in store.rows(
                    "evolution_candidates", 16,
                    target_capability=task.key)
                 if row.get("status") == "adopted"
                 and row.get("proposed_structure")
                 == skill.get("executable_representation")), {})
            trace = candidate.get("ordinary_search") or {}
            if (trace.get("training") != digest(task.training)
                    or trace.get("holdout")
                    != digest(task.holdout)):
                reasons.append("recorded_task_unbound")
                continue
        return task, source, None
    return None, None, (
        reasons[0] if reasons else "baseline_material_unavailable")


def _baseline_identity_confirmed(store, record):
    """The answering model is the configured thinking model.

    A registry digest standing in for a name, a model the
    registry does not know, or the fallback model answering in
    place of the configured one cannot ground a beyond-prior
    claim: identity unconfirmed is unmeasured, never a pass.
    """
    model_key = record.get("model_key")
    model_id = record.get("model_id")
    if not model_key or not model_id:
        return "model_identity_unconfirmed"
    try:
        row = store.get("model_registry", model_key, {}) or {}
    except Exception:
        row = {}
    if row.get("model_id") != model_id:
        return "model_identity_unconfirmed"
    try:
        settings = store.get("operational", "inference", {}) or {}
    except Exception:
        settings = {}
    routes = settings.get("routes") or {}
    configured = routes.get("think") or routes.get("chat")
    if configured and configured not in (
            model_key, model_id, record.get("model")):
        return "baseline_model_not_configured"
    return None


async def _remeasure_baseline(owner, skill, evidence, check):
    """Measure the bare model again for one incomplete baseline.

    The skill already exists, so this is a post-adoption
    measurement and the record says so.  What makes it evidence
    about the model alone is the measurement itself: no skills,
    no training material and no answers in the packet (the same
    lean contract as the pre-learning measurement), unseen
    holdout inputs bound to the recorded acquisition and disjoint
    from its training inputs, the configured model confirmed by
    registry identity, and the unchanged thresholds.  A high
    rate rejects the claim exactly as a pre-learning one would;
    nothing about the old incomplete record is carried over as a
    pass.  Returns the attempt record, or None when a recent
    identical failure is still in cooldown.
    """
    from .model_baseline import capability_claim, measure
    store = owner.store
    skill_id = skill["id"]
    previous = evidence.get("model_baseline") or {}
    attribution = _attribution_row(store, skill_id)
    # The attribution row's own stamp is excluded: a
    # reproducibility replay rewrites that row, and that must not
    # look like new baseline material and defeat the cooldown.
    fingerprint = digest([
        skill.get("task"), previous,
        (attribution or {}).get("request"),
        digest(skill.get("training_examples"))])
    attempt_key = "baseline-remeasure:" + skill_id
    prior_attempt = store.get("operational", attempt_key, {}) or {}
    if _baseline_attempt_recent(prior_attempt, fingerprint):
        return None
    attempts = (prior_attempt.get("attempts") or 0) + 1

    def save_attempt(status, reason, **fields):
        value = {"kind": "baseline_remeasure",
                 "skill_id": skill_id,
                 "skill_task": skill.get("task"),
                 "status": status, "reason": reason,
                 "attempts": attempts,
                 "fingerprint": fingerprint,
                 "previous_baseline": {
                     field: previous.get(field) for field in (
                         "status", "classification", "exact_rate",
                         "model", "model_id", "at")
                     if previous.get(field) is not None},
                 "at": now(), **fields}
        store.put("operational", attempt_key, value)
        return value

    deliberation = getattr(owner, "deliberation", None)
    if deliberation is None or not hasattr(deliberation, "infer"):
        return save_attempt("unmeasured",
                            "deliberation_unavailable")
    task, source, reason = _baseline_task(store, skill, attribution)
    if task is None:
        return save_attempt("unmeasured", reason)
    check()
    try:
        measured = await measure(deliberation, task)
    except Exception as exc:
        # measure() already turns ordinary inference failure into
        # an unmeasured record; anything escaping it is still an
        # unmeasured attempt with a retry, not a sweep failure.
        return save_attempt(
            "unmeasured",
            "baseline_measurement_error:" + type(exc).__name__)
    if measured.get("status") != "measured":
        return save_attempt(
            "unmeasured",
            measured.get("reason") or "baseline_unmeasured",
            measurement=measured)
    identity_reason = _baseline_identity_confirmed(store, measured)
    if identity_reason:
        return save_attempt("unmeasured", identity_reason,
                            measurement=measured)
    record = {
        **measured,
        "measured_after_adoption": True,
        "measurement_timing": "post_adoption_remeasure",
        "remeasure_reason":
            "baseline_evidence_incomplete_or_inconsistent",
        "inputs_source": source,
        "training_inputs_digest": digest(
            [pair[0] for pair in task.training]),
        "holdout_inputs_digest": digest(
            [pair[0] for pair in task.holdout]),
        "training_overlap_checked": True,
        "model_identity_confirmed": True,
        "replaced_baseline": {
            field: previous.get(field) for field in (
                "status", "classification", "exact_rate", "model",
                "model_id", "models", "format_mismatch_rate", "at")
            if previous.get(field) is not None},
    }
    claim = capability_claim(
        record, evidence.get("holdout_score"), True)
    with store.transaction():
        current = store.get("skills", skill_id) or skill
        current_evidence = dict(
            current.get("certification_evidence") or {})
        current_evidence["model_baseline"] = record
        current_evidence["capability_claim"] = claim
        store.put("skills", skill_id, {
            **current,
            "certification_evidence": current_evidence})
    return save_attempt(
        "measured", "baseline_remeasured_post_adoption",
        baseline={field: record.get(field) for field in (
            "exact_rate", "classification", "model", "model_id",
            "models", "format_mismatch_rate", "rounds",
            "examples", "trials", "measured_after_adoption")},
        capability_claim=claim)


async def _remeasure_reproducibility(owner, skill, check):
    """Replay one recorded acquisition; attempt record or None.

    Same ticket documents, same candidate trace, same comparison
    material, same parts that were certified at acquisition.  The
    new attribution replaces the old one only after every recorded
    binding has been verified, so a changed record leaves the old
    measurement untouched and records why instead.  A skill whose
    reproducibility verdict already exists (pass, blocked, or
    borderline over enough trials) is not replayed again: the
    trials are deterministic, so replaying would only repeat the
    same numbers.
    """
    store = owner.store
    skill_id = skill["id"]
    attribution = _attribution_row(store, skill_id)
    attempt_key = "reproducibility-remeasure:" + skill_id

    def save_attempt(status, reason, **fields):
        value = {"kind": "reproducibility_remeasure",
                 "skill_id": skill_id,
                 "skill_task": skill.get("task"),
                 "status": status, "reason": reason,
                 "previous_attribution_at":
                     (attribution or {}).get("at"),
                 "at": now(), **fields}
        store.put("operational", attempt_key, value)
        return value

    if attribution is None:
        return save_attempt("unmeasured",
                            "attribution_record_missing")
    collective = (attribution.get("collective_contributions")
                  or {}).get("all_certified_parts") or {}
    reproducibility = collective.get("reproducibility") or {}
    if reproducibility.get("verdict") in (
            "pass", "blocked", "undetermined") and (
            reproducibility.get("trials") or 0) \
            >= MIN_REPRODUCIBILITY_TRIALS:
        return None
    previous_attempt = store.get("operational", attempt_key, {}) \
        or {}
    if (previous_attempt.get("status") == "unmeasured"
            and previous_attempt.get(
                "previous_attribution_at")
            == attribution.get("at")):
        return None
    receipt = store.get(
        "operational",
        "daily-evaluation-ticket:"
        + str(attribution.get("request") or ""), {}) or {}
    if not receipt.get("comparison"):
        return save_attempt("unmeasured",
                            "independent_comparison_missing")
    task, reason = _recorded_task(store, skill, receipt)
    if task is None:
        return save_attempt("unmeasured", reason)
    # Verify every recorded binding before assess() can replace
    # the attribution row: a changed inventory, material, or
    # comparison file must not erase the old measurement.
    candidate = store.get(
        "evolution_candidates",
        skill.get("source_candidate", ""), {}) or {}
    if not candidate:
        candidate = next(
            (row for _key, row in store.rows(
                "evolution_candidates", 16,
                target_capability=task.key)
             if row.get("status") == "adopted"
             and row.get("proposed_structure")
             == skill.get("executable_representation")), {})
    trace = candidate.get("ordinary_search") or {}
    ordered = trace.get("available_in_order") or []
    inherited = {}
    for ident in ordered:
        row = store.get("skills", ident, {}) or {}
        if row.get("executable_representation") is not None:
            inherited[ident] = row["executable_representation"]
    witness = receipt["comparison"]
    staging = (store.path.parent / "evaluation-material"
               / (str(witness.get("id")) + ".json"))
    try:
        comparison_ok = staging.is_file() and hashlib.sha256(
            staging.read_bytes()).hexdigest() == witness.get(
                "sha")
    except OSError:
        comparison_ok = False
    if (not ordered or len(inherited) != len(ordered)
            or digest({ident: inherited[ident]
                       for ident in ordered})
            != trace.get("available_sha256")
            or trace.get("training") != digest(task.training)
            or trace.get("holdout") != digest(task.holdout)):
        return save_attempt("unmeasured",
                            "recorded_acquisition_changed")
    if not comparison_ok:
        return save_attempt("unmeasured",
                            "comparison_material_unavailable")
    certified_parts = attribution.get("certified_dependencies")
    if not certified_parts:
        certified_parts = [
            ident for ident in skill.get("dependencies") or []
            if is_certified(store.get("skills", ident, {}))]
    proof = await assess(owner, task, receipt, inherited, skill,
                         check,
                         certified_parts=certified_parts)
    collective = (proof.get("collective_contributions")
                  or {}).get("all_certified_parts") or {}
    reproducibility = collective.get("reproducibility") or {}
    return save_attempt(
        "measured" if reproducibility.get("verdict")
        else "unmeasured",
        proof.get("reason"),
        attribution_status=proof.get("status"),
        reproducibility=reproducibility or None,
        certified_parts=list(certified_parts))


async def remeasure_undetermined(owner, check=lambda: None, *,
                                 limit=2):
    """Re-measure the open evidence of undetermined skills.

    Two gates can be open only because evidence is missing, and
    each has its own exit here, targeted by the gate itself --
    never by the overall status, which used to hide an open
    gate 3 behind a blocked gate 6 and report zero undetermined
    skills while every baseline was still incomplete:

    * Gate 3 (beyond_prior): the stored baseline is unmeasured or
      in the old incomplete form.  The bare model is measured
      again on the recorded acquisition's unseen holdout inputs
      (post-adoption, and the record says so), and the complete
      record replaces the incomplete one in the skill's
      certification evidence for the next certify sweep.
    * Gate 6 (part_contribution): the contribution record
      predates the reproducibility measurement.  The recorded
      acquisition is replayed under the reproducibility ruler.

    Certified and rejected skills are terminal and untouched.
    Each kind drains up to ``limit`` skills per sweep so one
    kind cannot starve the other.  Returns {skill_id: attempt
    record}; a skill measured both ways carries the baseline
    attempt under ``baseline``.
    """
    from .certification import evidence_for
    from .model_baseline import is_complete_baseline
    store = owner.store
    results = {}
    baseline_done = 0
    reproducibility_done = 0
    genome = store.genome()
    for skill_id in genome.get("inherited_skill_ids") or []:
        if baseline_done >= limit and reproducibility_done >= limit:
            break
        skill = store.get("skills", skill_id)
        if not isinstance(skill, dict):
            continue
        if certification_status(skill) in ("certified", "rejected"):
            continue
        record = skill.get("certification") or {}
        gates = record.get("gates") or {}
        entry = None
        if baseline_done < limit:
            evidence = evidence_for(store, skill)
            if not is_complete_baseline(
                    evidence.get("model_baseline") or {}):
                attempt = await _remeasure_baseline(
                    owner, skill, evidence, check)
                if attempt is not None:
                    baseline_done += 1
                    entry = attempt
        gate = gates.get("part_contribution") or {}
        if reproducibility_done < limit and \
                gate.get("status") == "undetermined":
            attempt = await _remeasure_reproducibility(
                owner, skill, check)
            if attempt is not None:
                reproducibility_done += 1
                if entry is not None:
                    attempt = {**attempt, "baseline": entry}
                entry = attempt
        if entry is not None:
            results[skill_id] = entry
    return results
