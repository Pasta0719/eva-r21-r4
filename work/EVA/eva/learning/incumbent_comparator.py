"""Read-only comparison of ordinary incumbent and selected training proposers."""
import asyncio
from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from eva.evolution import dependencies
from eva.kernel import canonical, digest
from eva.laboratory import evaluate_worker
from eva.laboratory.guarded_input import TransactionalInput, bound_source
from eva.learning import Task, policy_sample, proposal_methods, recipe_grounding, select_strategy, strategy_inputs
from eva.learning.composition_probe import TrainingProblem
from eva.learning.composition_worker import MAX_TIMEOUT, WorkerFailure, incumbent_fit_worker, train_plan_worker


MAX_OUTER_WALL = 90.
CAP = 40  # Ordinary production final synthesis budget.
SCOPE = "guarded_native_training_proposers/1"


class OuterBudgetExpired(Exception):
    """Do not let recipe_grounding's ordinary soft errors imply fallback."""


class PerChildBudgetExpired(Exception):
    """An individual worker limit elapsed, not necessarily the whole arm."""


class IncumbentScopeChanged(Exception):
    """Don't swallow in the real recipe contrast's recoverable-error handler."""


class _Budget:
    def __init__(self, seconds):
        self.loop = asyncio.get_running_loop()
        self.started = self.loop.time()
        self.deadline = self.started + seconds

    def remaining(self):
        left = self.deadline - self.loop.time()
        if left <= 0:
            raise OuterBudgetExpired("training_outer_wall_limit")
        return left


def _decision(origin, view, explore):
    identity = origin.identity()["id"]
    genome = origin.genome()
    generation = genome["genome_id"]
    epoch = origin.genome_pointer_epoch(identity, generation)
    if epoch is None or len(genome["inherited_skill_ids"]) >= 24:
        raise IncumbentScopeChanged("incumbent_unverified_genome_or_skill_limit")
    rows = [(key, origin.get("skills", key)) for key in genome["inherited_skill_ids"]]
    available = {key: row["executable_representation"] for key, row in rows
                 if not row["task"].startswith("telemetry:")}
    reusable = any(skill["input_type"] == view.input_type for skill in available.values())
    _, receipt = policy_sample(origin, "policy:method_search", strategy_inputs(view, reusable, explore), 0.)
    strategy = select_strategy(origin, view, reusable, explore)
    recipe, proof, trace = recipe_grounding.prepare(origin, view, available, dependencies)
    stamp = canonical([identity, generation, epoch, rows, strategy, receipt, recipe, proof, trace])
    return stamp, available, strategy, recipe, proof, trace


def _problem(view):
    # Production feature generator only treats special policy task keys
    # differently, and those are refused in this ordinary-study lane.
    return TrainingProblem("", "", view.input_type, view.output_type, tuple(view.training))


def _time(report, budget):
    return {**report, "elapsed_wall_s": budget.loop.time() - budget.started}


async def _under_budget(wall_timeout_s, work):
    budget = _Budget(wall_timeout_s)
    try:
        async with asyncio.timeout_at(budget.deadline):
            result = await work(budget)
            budget.remaining()
    except (OuterBudgetExpired, TimeoutError):
        result = {"status": "outer_wall_timeout", "candidate": None}
    except PerChildBudgetExpired:
        result = {"status": "per_child_timeout", "candidate": None}
    return _time(result, budget)


async def compare_training_proposals(origin, task, selected_plan, *, wall_timeout_s, source_check, explore=False):
    """Prospective equal per-method wall bounds, selected without holdout answers.

    Nomination is the top training-ranked candidate (reuse falls through only
    if no training finalist). This is not the live holdout-conditioned first-
    success acceptance procedure or matched aggregate CPU/RSS accounting.
    """
    if not isinstance(source_check, TransactionalInput):
        raise ValueError("incumbent_study_requires_transactional_source")
    if (type(wall_timeout_s) not in (int, float) or not 0 < wall_timeout_s <= MAX_OUTER_WALL
            or type(explore) is not bool or type(task) is not Task):
        raise ValueError("incumbent_study_invalid_scope")
    with source_check.transaction():
        source_check()
        # Detach private mutable objects before any await; only training view
        # passes to policy/recipe/worker. Full task is only for final eligibility.
        frozen = Task(**json.loads(canonical(asdict(task))))
        if frozen.key.startswith(("policy:", "telemetry:")):
            raise ValueError("incumbent_study_ordinary_task_required")
        frozen.validate()
        plan = json.loads(canonical(selected_plan))
        ins, outs, _ = proposal_methods._decode(plan, proposal_methods.STAGE_ROLES)
        if (ins, outs) != (frozen.input_type, frozen.output_type):
            raise ValueError("incumbent_study_plan_shape")
    view = replace(frozen, holdout=[])
    frozen_context = None

    async def incumbent(budget):
        nonlocal frozen_context
        with source_check.transaction():
            source_check()
            frozen_context = _decision(origin, view, explore)
        stamp, available, chosen, recipe, proof, trace = frozen_context
        initial_trace = trace
        fits, checks = [], 0
        invalidated = False

        def current():
            nonlocal invalidated
            if invalidated:
                raise IncumbentScopeChanged("incumbent_authority_previously_refused")
            budget.remaining()
            try:
                with source_check.transaction():
                    source_check()
                    if _decision(origin, view, explore)[0] != stamp:
                        raise IncumbentScopeChanged("incumbent_frozen_decision_changed")
            except Exception as exc:
                # A worker may wrap a pipe guard error in WorkerFailure,
                # which contrast treats as recoverable. Latch any refusal so
                # a temporary restoration cannot reopen this measured arm.
                invalidated = True
                raise IncumbentScopeChanged("incumbent_authority_refused") from exc
            budget.remaining()

        guard = bound_source(current, source_check.transaction)

        async def fit(fit_view, skills, strategy, cap, seeds):
            if fit_view.holdout or canonical(list(skills.items())) != canonical(list(available.items())):
                raise IncumbentScopeChanged("incumbent_fold_scope_changed")
            current()
            whole_left = budget.remaining()
            try:
                receipt = await incumbent_fit_worker(_problem(fit_view), skills, strategy, cap, seeds,
                                                     timeout=min(MAX_TIMEOUT, whole_left), source_check=guard)
            except WorkerFailure as exc:
                if invalidated:
                    raise IncumbentScopeChanged("incumbent_authority_previously_refused") from exc
                if str(exc) == "composition_worker_timeout":
                    failure = OuterBudgetExpired if whole_left <= MAX_TIMEOUT else PerChildBudgetExpired
                    raise failure("incumbent_fit_worker_timeout") from exc
                raise
            current()
            observed = receipt["training"]
            fits.append({"strategy": strategy, "cap": cap, "seeded": bool(seeds), "rows": len(fit_view.training),
                         "attempts": observed["attempts"], "work_s": observed["elapsed_search_s"],
                         "wire_sha256": receipt["input_digest"]})
            return observed["candidates"], observed["attempts"]

        if recipe is not None:
            # Only disposable lab scratch and exact training operands.
            with TemporaryDirectory(prefix="eva-incumbent-fold-") as folder:
                async def check(programs, inputs, skills):
                    nonlocal checks
                    current()
                    checks += 1
                    result = await evaluate_worker(programs, inputs, skills, Path(folder), source_check=guard)
                    current()
                    return result

                def ready():
                    current()
                    with source_check.transaction():
                        return recipe_grounding.current_authority(origin, view, recipe, proof, initial_trace,
                                                                  available, dependencies)

                trace = await recipe_grounding.contrast(view, available, chosen, recipe, trace,
                                                          fit=fit, check=check, ready=ready)
                current()
        prefix_fit_count = len(fits)
        grounding = trace["grounding"]
        use_seed = recipe is not None and grounding == "supported"
        stages = (chosen, "compose") if chosen == "reuse" else (chosen,)
        nominee = None
        status = "abstained"
        for strategy in stages:
            seeds = (recipe,) if use_seed and strategy == chosen else ()
            ranked, _ = await fit(view, available, strategy, CAP, seeds)
            if seeds:
                # Use no held-out labels to rank or retry; native protected
                # overlap must reject, not trigger a new training nomination.
                with source_check.transaction():
                    current()
                    eligible = recipe_grounding.replay_eligibility(origin, frozen, recipe, proof)
                if eligible != "eligible":
                    status = "evaluation_ineligible_" + eligible
                    break
            if ranked:
                nominee, status = ranked[0]["program"], "nominated"
                break
        current()
        return {"status": status, "candidate": nominee, "decision_sha256": digest(json.loads(stamp)),
                "chosen_strategy": chosen, "recipe_grounding": grounding,
                "recipe_training_checks": trace.get("training_checks", []),
                "fold_fit_cost": fits[:prefix_fit_count], "final_fit_cost": fits[prefix_fit_count:],
                "fold_check_calls": checks}

    async def selected(budget):
        def current():
            budget.remaining()
            with source_check.transaction():
                source_check()
            budget.remaining()
        guard = bound_source(current, source_check.transaction)
        current()
        whole_left = budget.remaining()
        try:
            receipt = await train_plan_worker(_problem(view), plan, timeout=min(MAX_TIMEOUT, whole_left),
                                              source_check=guard)
        except WorkerFailure as exc:
            if str(exc) == "composition_worker_timeout":
                failure = OuterBudgetExpired if whole_left <= MAX_TIMEOUT else PerChildBudgetExpired
                raise failure("selected_worker_timeout") from exc
            raise
        current()
        report = receipt["training"]
        if report["plan_sha256"] != digest(plan):
            raise IncumbentScopeChanged("selected_plan_changed")
        winner = report["winner"]
        return {"status": "abstained" if winner is None else "nominated",
                "candidate": None if winner is None else winner["program"],
                "wire_sha256": receipt["input_digest"],
                "training_cost": {key: value for key, value in report.items() if key != "winner"}}

    baseline = await _under_budget(wall_timeout_s, incumbent)
    chosen = await _under_budget(wall_timeout_s, selected)
    with source_check.transaction():
        source_check()
        if frozen_context is not None and frozen_context[0] != _decision(origin, view, explore)[0]:
            raise IncumbentScopeChanged("incumbent_frozen_decision_changed")
    return {"scope": SCOPE, "wall_timeout_s_per_arm": wall_timeout_s, "aggregate_cpu_rss_matched": False, "training_child_wall_cap_s": MAX_TIMEOUT,
            "plan_sha256": digest(plan), "incumbent": baseline, "selected": chosen,
            "live_adoption_allowed": False}
