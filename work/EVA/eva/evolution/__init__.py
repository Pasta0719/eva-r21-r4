from __future__ import annotations

from contextlib import nullcontext

import asyncio
import random
import sqlite3
import statistics
from dataclasses import asdict, replace
from itertools import islice
from time import perf_counter

from ..dsl import execute, validate
from ..kernel import PRINCIPLE, CognitiveEvent, canonical, digest, now, uid
from ..laboratory import (EvaluationAdmissionChanged, EvaluationTimeout, Laboratory,
                          LEARNING_MEASUREMENT_LIMIT_SECONDS, collect_worker_diagnostics,
                          LEARNING_EVALUATION_LIMIT_SECONDS, evaluate_worker,
                          learning_deadline_remaining,
                          learning_evaluation_deadline, score, worker_authority)
from ..laboratory.guarded_input import bound_source
from ..perception.file_access import ReadDenied
from ..learning import BOOLEAN_POLICIES, POLICY_SLOTS, Task, calls_all_named_parts, commit_method_recipe, named_part_claim, policy_sample, record_method, reusable_recipes, reuse_comparison, select_method, select_strategy, strategy_inputs, synthesize


# Every way the adoption interval (independent evaluation through
# commit) can fail, classified once: (side, counts_as_task_attempt).
# "candidate" failures are verdicts on the candidate/task and count;
# "system" failures say nothing about the candidate, never count, and
# leave the task retryable once repaired; "authority" failures abort
# the run outright (ReadDenied / admission change) because continuing
# would act without authority; "exploration" failures mean the search
# budget ran out before a verdict existed and never count.  Every
# rejection reason improve() can return is in this table -- including
# the teacher, recipe-eligibility, protected-assessment and
# whole-learning-deadline exits, which used to fall through to a
# silent ("system", False) default.  A reason not in this table is a
# classification bug: adoption_failure_kind reports it as "unknown"
# and the run records the missing classification explicitly instead
# of silently treating it as a system stop.
ADOPTION_FAILURE_KINDS = {
    # Candidate verdicts.
    "holdout_failed": ("candidate", True),
    "named_part_candidate_below_training_bar": ("candidate", True),
    "no_candidate_calling_all_named_parts": ("candidate", True),
    "no_new_training_candidate": ("candidate", True),
    "no_candidate_evaluated": ("candidate", True),
    "exploration_budget_exhausted": ("exploration", False),
    "already_covered_by_inherited_skill": ("candidate", False),
    # System-side: evaluation/regression machinery, missing cases,
    # principle/admission state, malformed results, commit failure.
    "evaluation_worker_error": ("system", False),
    "evaluation_result_malformed": ("system", False),
    "regression_worker_error": ("system", False),
    # The regression gate compares each inherited skill's cases
    # before and after the candidate is installed.  A mismatch
    # that already exists before installation (e.g. semantics
    # drift after adoption made the recorded cases stale) is
    # attributed to the existing skill/case set, recorded as a
    # repair target, and does not stop this candidate: the
    # gate's ruler is degradation caused by adoption, and
    # blaming the candidate for breakage that predates it is
    # misattribution, not strictness.  regression_mismatch is
    # now only the candidate-caused verdict (a case that
    # reproduced before installation fails with the candidate
    # installed, or the reproduced count drops); adoption
    # stops as before, system-side, without consuming the
    # task's bounded attempts or sealing it.
    "regression_mismatch": ("system", False),
    "regression_cases_missing": ("system", False),
    "protected_regression_unresolved": ("system", False),
    "principle_mismatch": ("system", False),
    "regression_admission_changed": ("system", False),
    "regression_failed": ("system", False),
    "adoption_commit_error": ("system", False),
    "learning_evaluation_deadline_exceeded": ("system", False),
    "independent_recipe_unverified": ("system", False),
    "automatic_teacher_fit_replay_unavailable": ("system", False),
    "automatic_teacher_fit_receipt_changed": ("system", False),
    "automatic_teacher_foreign_replay_unavailable": ("system", False),
    # Teacher candidate verdicts: the frozen candidate was judged.
    "automatic_teacher_no_candidate_reproduces_fit_labels":
        ("candidate", True),
    "automatic_teacher_prior_capability_regression": ("candidate", True),
    "automatic_teacher_frozen_candidate_failed_foreign_gate":
        ("candidate", True),
    # Authority: abort, never convert into a verdict.
    "read_denied": ("authority", False),
    "evaluation_admission_changed": ("authority", False),
    "automatic_teacher_evidence_superseded": ("authority", False),
    "automatic_teacher_authority_unavailable": ("authority", False),
    "protected_assessment_required": ("authority", False),
    "independent_recipe_overlap": ("authority", False),
}

# Regression-gate reasons that are system-side (candidate passed
# holdout; adoption stopped for a reason outside the candidate).
SYSTEM_REGRESSION_REASONS = frozenset(
    kind for kind, (side, _counts) in ADOPTION_FAILURE_KINDS.items()
    if side == "system")


def adoption_failure_kind(reason):
    """(side, counts_attempt) for a rejection reason, by prefix.

    An unlisted reason is ("unknown", False): it never counts as a
    task attempt (no verdict was reached), and callers record the
    missing classification so the gap is visible and fixable
    instead of masquerading as a classified system stop.
    """
    kind = str(reason or "").split(":", 1)[0]
    return ADOPTION_FAILURE_KINDS.get(kind, ("unknown", False))


def initial_tasks():
    rng = random.Random(711)
    numeric = rng.sample(range(-140, 140), 32)
    words = ["sample", "trail", "map", "test", "plain", "word", "list", "example", "forecast", "measure",
             "forest", "stone", "orbit", "garden", "note", "desk", "plan", "blue", "green", "silver"]
    families = [
        ("lab:quadratic", "二次式の出力推定", "num", numeric, lambda x: 1.75 * x * x + 11),
        ("lab:combined", "既存の数値変換を使った出力推定", "num", numeric[::-1],
         lambda x: 3 * (1.75 * x * x + 11) - 7),
        ("lab:word-count", "空白区切りのトークン数推定", "text",
         [" ".join(words[i:i + 1 + i % 5]) for i in range(len(words))], lambda x: len(x.split())),
    ]
    for key, title, input_type, inputs, formula in families:
        examples = [(x, formula(x)) for x in inputs]
        yield Task(key, title, input_type, "num", examples[::2], examples[1::2])


def dependencies(ast):
    found = {ast["skill"]} if ast["op"] == "call" else set()
    for child in ast.get("args", []):
        found.update(dependencies(child))
    return sorted(found)


def stagnation(history):
    recent = history[:12]
    if len(recent) < 6:
        return False
    successes = statistics.fmean(row.get("reward", 0) for row in recent)
    repeats = statistics.fmean(row.get("duplicate", 0) for row in recent)
    concentration = max(sum(other.get("kind") == row.get("kind") for other in recent) for row in recent) / len(recent)
    structures = [row["structure"] for row in recent if row.get("structure")]
    structural_bias = len(set(structures)) <= len(structures) / 2 if len(structures) >= 4 else False
    return successes < .32 and (repeats > .55 or concentration > .66 or structural_bias)


class Evolution:
    def __init__(self, store, scratch, resources=None):
        self.store = store
        self.lab = Laboratory(store, scratch, resources)
        self.approved_learning_revision = None
        # Optional pre-learning model-alone baseline hook, installed by
        # the app (it owns model inference).  Absent in tests and in
        # protected embeddings; absence records no baseline rather
        # than blocking learning.
        self.model_baseline_measure = None
        # Whole-learning evaluation cap for one improve() run; see
        # laboratory.learning_evaluation_deadline.  An attribute so
        # tests and the operator can bound a run explicitly.
        self.learning_evaluation_limit_seconds = \
            LEARNING_EVALUATION_LIMIT_SECONDS

    def inherited(self) -> dict:
        return {key: self.store.get("skills", key)["executable_representation"]
                for key in self.store.genome()["inherited_skill_ids"]}

    def next_task(self, *, explore=False, key=None, include_diagnostics=True):
        if self.store.get("operational", "daily-protected-training-profile"):
            return None
        available = [Task(**item["task"]) for _, item in self.store.rows("operational", 60, kind="dataset")
                     if item["task"]["key"] != "telemetry:cpu"]
        if include_diagnostics:
            available.extend(initial_tasks())
        from ..learning.teacher_dispatch import RECIPE_TASK, explicit_available
        eligible=[]
        for task in available:
            if task.key==RECIPE_TASK and not explicit_available(self.store):
                continue
            if key and task.key != key:
                continue
            old=self.store.get("operational","learned:"+task.key,{})
            reopen=False
            if old.get("status")=="rejected" and old.get("attempts",0)>=3 \
                    and old.get("reopen_count",0)<3:
                from ..learning.method_evidence import capability_fingerprint
                recorded=old.get("capability_fingerprint")
                reopen=recorded is None or \
                    recorded!=capability_fingerprint(self.store)
            if not old or (explore and not task.key.startswith("lab:") and
                           old.get("status") not in ("adopted","already_covered") and
                           (old.get("attempts",0)<3 or reopen)):
                eligible.append(task)
        if not eligible:return None
        if key:return eligible[0]
        recent=[r.get("task","") for _,r in self.store.rows("learning_results",8)]
        def family(task):
            if task.startswith("policy:"):return "policy"
            if task.startswith(("gap:", "experience:")):return "gap"
            if task.startswith("lab:"):return "lab"
            return "registered"
        def rank(item):
            group=family(item.key)
            concentration=sum(family(t)==group for t in recent)/max(1,len(recent))
            base={"gap":0.,"registered":.12,"lab":.24,"policy":.36}[group]
            return base+.4*concentration+.11*self.task_runs(item.key),eligible.index(item)
        return min(eligible,key=rank)

    def task_runs(self, key):
        return self.store.get("operational", "learned:" + key, {}).get("attempts", 0)

    def register_task(self, task):
        task.validate()
        previous = self.store.get("operational", "dataset:" + task.key, {}).get("task")
        if digest(previous) != digest(asdict(task)):
            self.store.delete("operational", "learned:" + task.key)
        self.store.put("operational", "dataset:" + task.key, {"kind": "dataset", "task": asdict(task),
                       **({"task_origin":"explicit"} if task.key == "policy:recipe_use" else {})})

    def use(self, key, value):
        skills = self.inherited()
        return execute(skills[key], value, skills)[0]

    def skill_catalog(self):
        descriptions = {task.key: task.description for task in initial_tasks()}
        catalog = []
        for key in self.inherited():
            skill = self.store.get("skills", key)
            if skill["task"] == "telemetry:cpu" or skill["task"].startswith("policy:"):
                continue
            catalog.append({"id": key, "description": skill.get("description") or descriptions.get(skill["task"], skill["task"]),
                "input_type": skill["input_type"], "output_type": skill["output_type"]})
        # Every inherited skill stays in the catalogue EVA is shown:
        # keeping only the latest ten silently removed older skills
        # from EVA's choices (and from lookups by description) once
        # more than ten had accumulated.  Prompt-facing callers bound
        # or rank what they display; the catalogue itself is complete.
        return catalog

    def apply(self, key, value):
        skills = self.inherited()
        skill = self.store.get("skills", key, {})
        if key not in skills or skill["task"].startswith(("telemetry:", "policy:")):
            raise ValueError("課題に使える継承済み能力を指定してください")
        result, steps = execute(skills[key], value, skills)
        return {"skill_id": key, "input": value, "output": result, "steps": steps, "task": skill["task"]}

    async def compare_acquisition_methods(self, task, available, recipes, *, source_check=None, record_local=False):
        """Controlled ablation: same inherited skills, training examples and search cap.
        An independent evaluator checks untouched inputs; the candidate is never adopted here.
        """
        from copy import deepcopy
        from ..memory.genome_scope import local_only
        if source_check is not None:
            source_check()
        record_local = record_local or local_only(self.store.genome())
        from ..learning.meta import (TRIAL_VERSION, TRIAL_BUDGET, TRIAL_PREFIX, arm_protocol,
                                     pair_protocol, partition_key)
        from ..learning.recipe_origin import cases, current_skill_origin, inspect, skill_disjoint

        task=deepcopy(task)
        task.validate()
        available=deepcopy(available)
        lineage=[(ast,*inspect(self.store,task,ast)) for ast in deepcopy(list(recipes[:8]))]
        usable=[(ast,state,snapshot) for ast,state,snapshot in lineage if state not in {"overlap","invalid"}]
        recipes=tuple(ast for ast,_,_ in usable)
        training_only=replace(task,holdout=[])
        training_hash=digest(task.training)
        holdout_hash=digest(task.holdout)
        skills_hash=digest(available)
        input_partition=partition_key(task)
        arms={}
        # Freeze both search outcomes before introducing either holdout result.
        candidates_by_arm={}
        for name,seeds in (("without_recipe",()),("with_recipe",recipes)):
            if source_check is not None:
                source_check()
            started=perf_counter()
            candidates,attempts=await asyncio.to_thread(synthesize,training_only,available,"compose",TRIAL_BUDGET,seeds,deadline=(perf_counter()+learning_deadline_remaining() if learning_deadline_remaining() is not None else None))
            arms[name]={"attempts":attempts,"search_seconds":round(perf_counter()-started,6),
                 "score":None,"repeatable":False,"all_examples_matched":False,"candidate":bool(candidates)}
            if candidates:
                candidates_by_arm[name]=candidates[0]["program"]
        exposure=cases(task.input_type,task.holdout)
        trusted={name:{"program_hash":digest(program),"attempts":arms[name]["attempts"],
                           "input_type":program["input_type"],"output_type":program["output_type"],
                           "skill_origins":[[skill,current_skill_origin(self.store,skill)[1]
                                             if available.get(skill)==self.store.get("skills",skill,{}).get("executable_representation")
                                             else None] for skill in dependencies(program["ast"])]}
                    for name,program in candidates_by_arm.items()}
        receipt={"kind":"local_paired_acquisition","version":TRIAL_VERSION,"pair_run":uid(),"task":task.key,
                 "input_type":task.input_type,"output_type":task.output_type,"training_hash":training_hash,
                 "training_count":len(task.training),"holdout_hash":holdout_hash,"partition":input_partition,
                 "skills_hash":skills_hash,"recipe_hashes":[digest(a) for a in recipes],
                 "recipe_origins":[snapshot for _,_,snapshot in usable],"per_arm_budget":TRIAL_BUDGET,
                 "strategy":"compose","arms":trusted}
        proto=pair_protocol(receipt) if len(trusted)==2 else None
        for name,program in candidates_by_arm.items():
            experiment,result=await self.lab.evaluate(program,task.holdout,available,
                                                       local_examples=True,independent_replay=True,
                                                       acquisition_trial=arm_protocol(proto,name,arms[name]["attempts"])
                                                       if proto is not None else None,
                                                       **({"source_check":source_check} if source_check is not None else {}),
                                                       **({"record_local":True} if record_local else {}))
            arms[name].update(score=result["score"],repeatable=result["repeatable"],steps=result["steps"],
                             all_examples_matched=result["all_examples_matched"],experiment_id=experiment)
            trusted[name].update(experiment=experiment,experiment_hash=digest(result))
        base,seeded=arms["without_recipe"],arms["with_recipe"]
        gained=bool(seeded["repeatable"] and seeded["all_examples_matched"] and
             (not base["all_examples_matched"] or seeded["attempts"]<base["attempts"]))
        trial={"task":task.key,"split":"same_independent_holdout","attempt_cap":TRIAL_BUDGET,
               "inheritance":"identical_in_both_arms","recipe_hashes":[digest(a) for a in recipes],
               "baseline":base,"seeded":seeded,"gain_observed":gained,
               "blocked_recipes":len(lineage)-len(usable),
               "recipe_lineage_verified":bool(usable) and all(state=="disjoint" for _,state,_ in usable),
               "gain_scope":"task_local_not_generalized"}
        # Missing/unreproduced arms remain diagnosable but cannot label meta learning.
        if (trial["recipe_lineage_verified"] and len(trusted)==2 and base["repeatable"] and seeded["repeatable"]
                and all(skill_disjoint(self.store,skill,proof,exposure)
                        for arm in trusted.values() for skill,proof in arm["skill_origins"])):
            key=digest(receipt)
            with self.store.transaction() if source_check is not None else nullcontext():
                if source_check is not None:
                    source_check()
                self.store.put("operational",TRIAL_PREFIX+key,receipt)
                trial["local_receipt_id"]=key
        return trial

    async def improve(self, task: Task, *, explore=False, cognition_origin=None, automatic_teacher=None,
                      experience_attempt=None, source_check=None, automatic_teacher_admitted=None,
                      _typed_scope_ref=None, component=None, rejected_programs=(),
                      part_skill_ids=()):
        from ..memory.genome_scope import local_only
        if source_check is not None:
            source_check()
        if self.store.get("operational", "daily-protected-training-profile"):
            return {"task": task.key, "status": "blocked", "holdout_score": None,
                    "reason": "protected_assessment_required"}
        cost_factory = getattr(self,"cost_admission",None)
        cost_admitted = cost_factory() if cost_factory is not None else None
        founder_capture = getattr(self,"_preview_founder_setback",None)
        founder_admitted = (founder_capture(task, experience_attempt, source_check)
                            if callable(founder_capture) else None)
        genome = self.store.genome()
        standalone = local_only(genome)
        # One shared evaluation deadline for the whole learning run:
        # every arm inside (precheck, equivalence, cold comparison,
        # method trial, candidate evaluation, regression gate)
        # clamps to it, so the run's total worker-evaluation time
        # is bounded instead of each arm spending a fresh cap.
        with self.store.local_experience(standalone), collect_worker_diagnostics() as worker_diagnostics, \
                learning_evaluation_deadline(
                    self.learning_evaluation_limit_seconds):
            try:
                result = await self._improve(task,genome,standalone,explore=explore,cognition_origin=cognition_origin,
                                       automatic_teacher=automatic_teacher,experience_attempt=experience_attempt,
                                       source_check=source_check,automatic_teacher_admitted=automatic_teacher_admitted,
                                       cost_admitted=cost_admitted, typed_scope_ref=_typed_scope_ref,
                                       founder_admitted=founder_admitted, component=component,rejected_programs=rejected_programs,
                                       part_skill_ids=part_skill_ids)
            except BaseException as exc:
                # A failure record must say which evaluation stage was
                # running, how large the batch was and how long it took;
                # a bare exception type name is not a diagnosis.
                if worker_diagnostics and not getattr(exc, "worker_diagnostics", None):
                    exc.worker_diagnostics = list(worker_diagnostics)
                raise
            if worker_diagnostics and isinstance(result, dict):
                result = {**result, "worker_diagnostics": list(worker_diagnostics)}
            return result

    async def _improve(self, task, genome, standalone, *, explore=False, cognition_origin=None,
                       automatic_teacher=None, experience_attempt=None, source_check=None,
                       automatic_teacher_admitted=None,cost_admitted=None,typed_scope_ref=None,founder_admitted=None,component=None, rejected_programs=(),part_skill_ids=()):
        def check_source():
            if source_check is not None:
                source_check()

        def guarded_commit():
            return self.store.transaction() if source_check is not None else nullcontext()

        # Whole-learning evaluation deadline (installed by improve):
        # measurement arms get a quarter of it so they cannot starve
        # the candidate evaluation and regression gate; candidate
        # search and evaluation stop system-side past it.
        def deadline_abs():
            remaining = learning_deadline_remaining()
            return None if remaining is None else perf_counter() + remaining

        def measurement_deadline():
            # Measurement arms (precheck, equivalence, cold
            # baseline, method trial, teacher fit) share the
            # whole-learning cap but may not eat the candidate
            # evaluation's reserve: each arm gets at most the
            # measurement limit, and no arm may run into the last
            # half of the cap.  Without the reserve, several
            # 60-second measurement arms in a row could consume
            # the whole 240 seconds before any candidate is judged.
            remaining = learning_deadline_remaining()
            if remaining is None:
                return None
            reserve = self.learning_evaluation_limit_seconds / 2
            allowed = min(LEARNING_MEASUREMENT_LIMIT_SECONDS,
                          remaining - reserve)
            return perf_counter() + max(0.0, allowed)

        def deadline_exceeded():
            remaining = learning_deadline_remaining()
            return remaining is not None and remaining <= 0

        guarded={"source_check":bound_source(source_check,self.store.transaction)} if source_check is not None else {}
        local_record={"record_local":True} if standalone else {}
        check_source()
        task.validate()
        from ..learning import teacher_dispatch, teacher_fit
        if automatic_teacher is not None:
            if task.key!=teacher_dispatch.RECIPE_TASK:
                raise ValueError("automatic teacher only supports recipe policy")
            learned_key=teacher_dispatch.outcome_key(automatic_teacher)
        else:
            learned_key="learned:"+task.key

        # Pre-learning baseline: the bare model on unseen inputs,
        # before any candidate search.  Measurement only -- it never
        # gates learning and never touches evaluation criteria.  It
        # runs after the inherited-skill precheck below, so a task
        # one inherited skill already solves does not spend the
        # measurement inference either.
        model_baseline = None
        from ..learning.model_baseline import capability_claim

        def baseline_fields(post_score, adopted):
            if model_baseline is None:
                return {}
            return {"model_baseline": model_baseline,
                    "capability_claim": capability_claim(
                        model_baseline, post_score, adopted)}

        async def measure_baseline():
            nonlocal model_baseline
            _measure = getattr(self, "model_baseline_measure", None)
            if callable(_measure) and automatic_teacher is None \
                    and not task.key.startswith("policy:"):
                try:
                    # A measurement arm like the others: it shares
                    # the whole-learning cap and may not eat the
                    # candidate evaluation's reserve.  Past the
                    # sub-budget it is unmeasured (retryable), not
                    # a reason to occupy the lane past 240s.
                    _deadline = measurement_deadline()
                    if _deadline is None:
                        model_baseline = await _measure(task)
                    else:
                        # Hand the sub-budget to the measurement
                        # itself: three sequential rounds cannot
                        # fit a 60s arm, and cancelling the whole
                        # call discarded every completed round and
                        # the pending record, so the next attempt
                        # restarted from zero and timed out again
                        # (real DB 2026-12-28: four TimeoutError
                        # baselines, no pending rows).  A budgeted
                        # measurement checkpoints partial rounds
                        # and resumes them next attempt instead.
                        _budget = max(0.0, _deadline
                                      - perf_counter())
                        import inspect as _inspect
                        if "budget_seconds" in _inspect.signature(
                                _measure).parameters:
                            model_baseline = await asyncio.wait_for(
                                _measure(task,
                                         budget_seconds=_budget),
                                timeout=_budget + 5.0)
                        else:
                            model_baseline = await asyncio.wait_for(
                                _measure(task), timeout=_budget)
                except Exception as exc:
                    # Unmeasured is not a dead end: the record
                    # carries its retry condition, and the
                    # certification re-measurement sweep measures
                    # the bare model again after adoption instead
                    # of the skill staying undetermined because a
                    # retry of the adopted task is returned by the
                    # precheck before any baseline runs.
                    model_baseline = {
                        "status": "unmeasured",
                        "reason": ("measurement_timeout"
                                   if isinstance(exc, TimeoutError)
                                   else type(exc).__name__),
                        "classification": "unmeasured",
                        "exact_rate": None, "at": now(),
                        "retryable": True,
                        "recheck_condition":
                            "certification_baseline_remeasure"}
                if isinstance(model_baseline, dict) and \
                        model_baseline.get("status") != "measured":
                    # An unmeasured baseline must always carry its
                    # exit: why, and when it is measured again.
                    model_baseline = {
                        **model_baseline, "retryable": True,
                        "recheck_condition": model_baseline.get(
                            "recheck_condition")
                        or "next_learning_attempt_or_model_return"}
                check_source()

        def attempts_so_far():
            return self.store.get("operational",learned_key,{}).get("attempts",0)

        parent = genome["genome_id"]
        training_only=replace(task,holdout=[])
        skills = self.inherited()
        compatible = {key: item for key, item in skills.items()
                      if item["input_type"] == task.input_type and item["output_type"] == task.output_type}
        baseline_id = next((key for key in reversed(compatible) if self.store.get("skills", key)["task"] == task.key), None)
        baseline = skills.get(baseline_id)
        from ..learning import recipe_grounding

        # Read and repair recorded regression-repair targets before
        # the run reaches the regression gate: a missing-cases
        # record nobody reads blocks every later adoption forever.
        check_source()
        initial_regression_repairs = self.repair_regression_cases()
        experiential = task.key.startswith("experience:")
        available = {key: skill for key, skill in skills.items()
                     if not self.store.get("skills", key)["task"].startswith("telemetry:")}
        # Certified parts named at proposal acceptance.  Only
        # inherited, certified skills bind: naming anything else
        # cannot ground a composite claim, and the search below
        # must know the parts to reserve its dedicated budget.
        from ..learning.certification import is_certified as _is_certified
        requested_parts = list(dict.fromkeys(
            str(value) for value in part_skill_ids or []
            if isinstance(value, str) and value))
        named_parts = [skill_id for skill_id in requested_parts
            if skill_id in available
            and _is_certified(self.store.get("skills", skill_id, {}) or {})]
        # A named part that is not inherited or not certified cannot
        # bind the composite claim.  Dropping it silently would let
        # EVA believe the composite route ran; record every drop and
        # its reason so the learning result says what actually bound.
        dropped_parts = [
            {"skill_id": skill_id,
             "reason": ("not_inherited" if skill_id not in skills
                        else "not_available_as_part"
                        if skill_id not in available
                        else "not_certified")}
            for skill_id in requested_parts if skill_id not in named_parts]
        part_binding_base = (
            {"requested_part_skill_ids": requested_parts,
             "part_skill_ids": list(named_parts),
             "dropped_parts": dropped_parts,
             "bound": bool(named_parts),
             **({"reason": "all_named_parts_dropped"}
                if dropped_parts and not named_parts else {})}
            if requested_parts else None)
        method_trial = None
        method_trace=(policy_sample(self.store,"policy:method_search",
                     strategy_inputs(task,any(s["input_type"]==task.input_type for s in available.values()),explore),0.)[1]
                     if task.key not in BOOLEAN_POLICIES else {"status":"protected_method_evaluation"})
        reusable = any(skill["input_type"] == task.input_type for skill in available.values())
        # Method choice compares built-in and EVA-proposed methods on the
        # same recorded evidence; the receipt says why this one won.
        chosen_method, method_spec, method_receipt = select_method(
            self.store, task, reusable, explore)
        chosen = method_spec["stages"][0]
        revision = self.approved_learning_revision
        # Protected teachers, explicit research variants, and non-Daily callers
        # continue to select methods through their own existing authority.
        if (revision and experiential and cognition_origin and automatic_teacher is None
                and not typed_scope_ref and not component and not rejected_programs and not explore
                and not str(task.key).startswith("policy:")):
            revision_id, choose_revision = revision
            prior = chosen
            chosen = choose_revision(prior, reusable)
            if chosen != prior:
                chosen_method = chosen
            with self.store.local_experience():
                self.store.put("operational", "daily-learning-source:" + task.key,
                    {"kind":"daily_learning_source_use", "task":task.key, "revision":revision_id,
                     "baseline_strategy":prior,"strategy":chosen, "changed":prior!=chosen,
                     "parent":parent,"at":now()})
        stages = list(method_spec["stages"]) if chosen == method_spec["stages"][0] else [chosen]

        # Pre-learning inherited-skill check (山口さん, 2026-12-27):
        # after supply is fixed and before candidate search, prove
        # one inherited skill does not already solve this task.
        # Probe inputs are generated on the spot (answers computed
        # by the supply-side mechanism, disjoint from holdout), or
        # the training material itself when no generator covers the
        # kind.  All-exact by a single skill returns the task as
        # already covered, naming that skill and a different form
        # to choose instead; a task only two skills together solve
        # is not returned.  Failure to run the check never blocks
        # learning: the post-search holdout coverage check remains
        # the backstop.
        skill_precheck = None
        # Ordered pairs that could chain into this task's shape, for
        # behavioural-knownness measurement only.  A pair reproducing
        # every probe answer is never a return reason (that
        # combination is the composite capability to acquire); it
        # only records how known the combination already is, for
        # candidate presentation order and reason-burden strength.
        _chain_pairs = []
        if experiential and automatic_teacher is None:
            def _generation(ident):
                value = (self.store.get("skills", ident, {}) or {}).get(
                    "generation_acquired")
                return value if type(value) is int else -1
            # Every type-compatible ordered pair, not the top
            # twelve by generation: a pair outside that window was
            # never measured, so its knownness stayed absent and
            # presentation treated it as unmeasured forever.  The
            # measurement below batches second skills by their
            # first skill, so measuring all pairs costs one worker
            # batch per first skill, not one per pair.  Generation
            # order only decides measurement order; the record
            # states how many of the total were actually checked.

            from ..learning.skill_precheck import chain_pairs
            _chain_pairs = chain_pairs(
                skills, task.input_type, task.output_type,
                generation_of=_generation)
        if experiential and (compatible or _chain_pairs) \
                and automatic_teacher is None:
            from ..learning.skill_precheck import (
                combination_knownness as _combination_knownness,
                covered_by as _precheck_covered_by,
                knownness as _knownness,
                probe_pairs as _precheck_pairs,
                record as _precheck_record)
            try:
                _pairs, _source = _precheck_pairs(task)
                _inputs = [pair[0] for pair in _pairs]
                _expected = [pair[1] for pair in _pairs]
                from ..dsl import MAX_BATCH_EXECUTIONS as _MAX_BATCH
                _width = max(1, min(12, _MAX_BATCH // max(1, len(_inputs))))
                async def _run(programs, inputs):
                    entries = []
                    for _offset in range(0, len(programs), _width):
                        entries.extend(await evaluate_worker(
                            programs[_offset:_offset + _width], inputs,
                            skills, self.lab.scratch, stage="skill_precheck",
                            deadline=measurement_deadline(), **guarded))
                    return entries
                _entries = await _run(list(compatible.values()), _inputs)
                check_source()
                _single_outputs = [
                    (ident, entry.get("outputs"))
                    for ident, entry in zip(compatible, _entries)]
                _covered = _precheck_covered_by(
                    _single_outputs, _expected)
                _knownness = {
                    "single_best_rate": _knownness(
                        _single_outputs, _expected),
                    "combination_best_rate": None,
                    "combination_exact_pairs": [],
                    "pair_rates": [], "pairs_checked": 0,
                    "pairs_total": len(_chain_pairs),
                    "pairs_unmeasured": len(_chain_pairs),
                    "scope": "measurement_only_never_returns_task"}
                if not _covered and _chain_pairs:
                    # Actually chain: second skill on first outputs.
                    # Failure here only leaves knownness unmeasured;
                    # it never blocks learning or changes the
                    # single-skill return condition above.
                    try:
                        _first_ids = list(dict.fromkeys(
                            first for first, _second in _chain_pairs))
                        _first_entries = await _run(
                            [skills[ident] for ident in _first_ids],
                            _inputs)
                        check_source()
                        _first_outputs = {
                            ident: entry.get("outputs")
                            for ident, entry in zip(
                                _first_ids, _first_entries)}
                        _chain_outputs = []
                        _unmeasured_pairs = []
                        # Batch every second skill sharing one
                        # first skill into one worker run on that
                        # first skill's outputs: all pairs are
                        # measured, at one batch per first skill.
                        _seconds_by_first = {}
                        for _first, _second in _chain_pairs:
                            _seconds_by_first.setdefault(
                                _first, []).append(_second)
                        for _first, _seconds in \
                                _seconds_by_first.items():
                            _stage = _first_outputs.get(_first)
                            if not isinstance(_stage, list) or \
                                    len(_stage) != len(_inputs):
                                _unmeasured_pairs.extend(
                                    [_first, _second]
                                    for _second in _seconds)
                                continue
                            _second_entries = await _run(
                                [skills[_second]
                                 for _second in _seconds], _stage)
                            check_source()
                            for _second, _entry in zip(
                                    _seconds, _second_entries):
                                _outputs = _entry.get("outputs")
                                if not isinstance(_outputs, list) \
                                        or len(_outputs) != \
                                        len(_expected):
                                    _unmeasured_pairs.append(
                                        [_first, _second])
                                _chain_outputs.append(
                                    ((_first, _second), _outputs))
                            for _second in _seconds[
                                    len(_second_entries):]:
                                _unmeasured_pairs.append(
                                    [_first, _second])
                        _knownness.update(_combination_knownness(
                            _chain_outputs, _expected))
                        _knownness["pairs_total"] = len(_chain_pairs)
                        _knownness["pairs_unmeasured"] = (
                            len(_chain_pairs)
                            - _knownness["pairs_checked"])
                        _knownness["unmeasured_pairs"] = \
                            _unmeasured_pairs
                    except ReadDenied:
                        raise
                    except Exception as exc:
                        _knownness["combination_status"] = (
                            "unmeasured:" + type(exc).__name__)
                skill_precheck = _precheck_record(
                    _source, len(_pairs), _covered, len(compatible),
                    knownness_record=_knownness)
            except ReadDenied:
                raise
            except Exception as exc:
                skill_precheck = {
                    "kind": "skill_precheck", "status": "unmeasured",
                    "reason": type(exc).__name__, "at": now()}
                _covered = []
            if _covered:
                _names = []
                for _ident in _covered:
                    _skill = self.store.get("skills", _ident, {})
                    _names.append(_skill.get("description")
                                  or _skill.get("task") or _ident)
                _candidate = None
                _recommendation = ""
                try:
                    from ..cognition.learning_flow import (
                        composite_recommendation)
                    _shown = composite_recommendation(self.store, 1)
                    _candidate = _shown.get("composite_candidate")
                    _recommendation = _shown.get("detail") or ""
                except Exception:
                    _candidate, _recommendation = None, ""
                _summary = (
                    "学習前に試した結果、既存スキル「"
                    + "」「".join(_names)
                    + "」で試し問題を全件解けたため、既に持っている"
                      "能力として返す。違う形の課題を選ぶこと。"
                    + _recommendation)[:320]
                _result = {
                    "task": task.key, "status": "rejected",
                    "reason": "already_covered_by_inherited_skill",
                    "outcome_kind": "already_covered",
                    "holdout_score": None,
                    "used_skills": _covered,
                    **({"part_binding": part_binding_base}
                       if part_binding_base else {}),
                    "covered_skill_names": _names,
                    "skill_precheck": skill_precheck,
                    "summary": _summary,
                    "composite_candidate": _candidate,
                    "method": chosen_method, "attempts": 0}
                with guarded_commit():
                    check_source()
                    record_method(
                        self.store, task, chosen_method, False, 0,
                        {"outcome_kind": "already_covered",
                         "holdout_score": None,
                         "used_skills": _covered,
                         "evaluation_scope":
                             "pre_learning_skill_precheck",
                         "skill_precheck": skill_precheck},
                        admit_recipe=False)
                    self.store.put(
                        "operational", learned_key,
                        {**_result, "status": "already_covered",
                         "attempts": attempts_so_far()})
                    self.store.put(
                        "learning_results", uid(),
                        {**_result, "status": "already_covered",
                         "recorded_at": now()})
                return _result
        await measure_baseline()
        fit_record=None
        fit_choice=None
        fit_seal=None
        fit_seal_key=None
        if automatic_teacher is not None:
            identity=self.store.identity()["id"]
            teacher_epoch=self.store.genome_pointer_epoch(identity,parent)

        def teacher_lease_ready():
            return (teacher_epoch is not None and self.store.genome_pointer_epoch(identity,parent)==teacher_epoch
                    and (automatic_teacher_admitted is None or automatic_teacher_admitted())
                    and teacher_dispatch.authorized_to_commit(self.store,task,automatic_teacher)
                    and (fit_seal is None or self.store.get("operational",fit_seal_key)==fit_seal))

        def teacher_ready():
            check_source()
            return teacher_lease_ready()

        def stop_teacher(reason, *, interrupted=False, score=None):
            with self.store.local_experience(),self.store.transaction():
                check_source()
                refused={"task":task.key,"status":"interrupted" if interrupted else "abstained",
                         "reason":reason,"holdout_score":score,"teacher_fit":fit_record,
                         "failure_side":adoption_failure_kind(reason)[0],
                         "recorded_at":now()}
                if not interrupted and not teacher_ready():
                    refused.update(status="interrupted",reason="automatic_teacher_evidence_superseded",
                                   failure_side=adoption_failure_kind(
                                       "automatic_teacher_evidence_superseded")[0])
                if refused["status"]=="abstained":
                    # Only a candidate verdict consumes the bounded
                    # attempts; a system/authority teacher stop used
                    # to count one anyway and could seal the task.
                    counts = adoption_failure_kind(refused["reason"])[1]
                    self.store.put("operational",learned_key,
                                   {**refused,"attempts":attempts_so_far()
                                    + (1 if counts else 0)})
                self.store.put("learning_results",uid(),refused)
                return refused

        if automatic_teacher is not None:
            async def fit_visible(view,inherited,method,cap):
                return await asyncio.to_thread(
                    synthesize,view,inherited,method,cap,
                    deadline=measurement_deadline())
            async def check_visible(programs,inputs,inherited):
                return await evaluate_worker(programs,inputs,inherited,self.lab.scratch,
                                             stage="teacher_fit_check",
                                             deadline=measurement_deadline(),
                                             **worker_authority(source_check,teacher_lease_ready,transaction=self.store.transaction))
            fit_choice,fit_method,fit_record=await teacher_fit.select(training_only,available,stages,
                                                    fit_visible,check_visible,teacher_ready)
            if not teacher_ready():
                return stop_teacher("automatic_teacher_evidence_superseded",interrupted=True)
            if fit_choice is None:
                return stop_teacher("automatic_teacher_"+fit_record["fit_status"])
            # This local seal precedes opening the foreign data even for the
            # diagnostic/replay paths. The order was chosen on fit facts only.
            with self.store.local_experience(),self.store.transaction():
                fit_seal_key=teacher_fit.seal_key(automatic_teacher)
                if not teacher_ready() or self.store.get("operational",fit_seal_key):
                    return stop_teacher("automatic_teacher_evidence_superseded",interrupted=True)
                fit_seal={"origin":automatic_teacher,"fit":fit_record,"parent":parent,"epoch":teacher_epoch}
                self.store.put("operational",fit_seal_key,fit_seal)
            stages=[fit_method]
        recipe, recipe_proof, recipe_trace = recipe_grounding.prepare(self.store, training_only, available, dependencies)
        if recipe is not None:
            identity = self.store.identity()["id"]
            epoch = self.store.genome_pointer_epoch(identity,parent)

            def ready(frozen_recipe=recipe, frozen_proof=recipe_proof, frozen_policy=recipe_trace):
                return (epoch is not None and self.store.genome_pointer_epoch(identity,parent) == epoch
                        and (self.lab.resources is None or self.lab.resources.budget().experiment_workers >= 1)
                        and recipe_grounding.current_authority(self.store,training_only,frozen_recipe,frozen_proof,
                                                               frozen_policy,available,dependencies))

            async def fit(view, inherited, strategy, cap, seeds):
                check_source()
                return await asyncio.to_thread(synthesize,view,inherited,strategy,cap,seeds,deadline=measurement_deadline())

            async def check(programs, inputs, inherited):
                return await evaluate_worker(programs,inputs,inherited,self.lab.scratch,
                                             stage="recipe_contrast_check",
                                             deadline=measurement_deadline(),**guarded)

            recipe_trace = await recipe_grounding.contrast(training_only,available,chosen,recipe,recipe_trace,
                                                            fit=fit,check=check,ready=ready)
            check_source()
            # Record the measured work even when the optional recipe is not
            # used. No held-out input or result enters this retrospective.
            from ..learning import method_lifecycle
            def cost_ready():
                return cost_admitted is not None and cost_admitted() and ready()

            if cost_ready():
                method_lifecycle.record_visible_cost(self.store, training_only, parent, recipe_trace,
                                                     source_check=source_check, admitted=cost_ready)
            if recipe_trace["grounding"] != "supported":
                recipe = None
        # Only an explicit trusted embedding startup may install this offer.
        # Settings, model results and past diagnostics supply no trust.
        typed_offer = getattr(self, "_trusted_typed_nomination", None)
        nomination = None
        typed_attempt_bound = False

        def typed_budget_available():
            resources = self.lab.resources
            return (resources is not None and resources.storage_available()
                    and resources.pressure() < .98 and resources.budget().experiment_workers >= 1)

        def typed_runtime_current():
            # EVA supplies graph_runtime's live epoch guard to improve at
            # entry (cost_admitted). Do not mint a second token after awaits.
            return callable(cost_admitted) and cost_admitted()

        def typed_source():
            check_source()
            if not typed_runtime_current():
                raise ReadDenied("typed_method_runtime_epoch_changed")
            if not typed_budget_available():
                raise ReadDenied("typed_method_resources_unavailable")

        if (typed_offer is not None and standalone and experiential and source_check is not None
                and automatic_teacher is None and typed_scope_ref is not None and recipe is None
                and typed_runtime_current() and typed_budget_available()):
            from ..learning.typed_method_dispatch import DispatchRevoked, Nomination, Offer
            from ..learning.typed_method_inheritance import METHOD, SLOT
            from ..learning.typed_method_inventory import _features
            if SLOT in genome:
                try:
                    offered = await typed_offer(self.store, training_only, scope_ref=typed_scope_ref,
                                                source_check=bound_source(typed_source,self.store.transaction))
                except DispatchRevoked as exc:
                    raise ReadDenied("typed_method_source_revoked") from exc
                typed_source()
                if type(offered) is not Offer:
                    raise ValueError("typed_method_offer_invalid")
                if offered.nomination is not None:
                    nomination = offered.nomination
                    if offered.status != "typed_training_nomination" or type(nomination) is not Nomination:
                        raise ValueError("typed_method_offer_invalid")
                    members = [member for member in _features(genome)
                               if member["method_id"] == nomination.method_id]
                    installed = self.store.get("operational", METHOD + nomination.method_id, {})
                    if (len(members) != 1 or digest(installed) != members[0]["method_sha256"]
                            or digest(installed.get("plan")) != nomination.plan_sha256):
                        raise ReadDenied("typed_method_candidate_changed")
                    typed_attempt_bound = True

        def check_attempt_source():
            # Rejecting the optional nominee consumes its method-specific
            # offer, not the runtime lease of this mixed acquisition.
            if typed_attempt_bound:
                typed_source()
            else:
                check_source()

        def materialize_typed(nominee):
            typed_source()
            from ..learning.typed_method_dispatch import DispatchRevoked
            try:
                program = nominee.materialize()
            except DispatchRevoked as exc:
                raise ReadDenied("typed_method_source_revoked") from exc
            if (digest(program) != nominee.candidate_sha256
                    or (program.get("input_type"),program.get("output_type")) != (task.input_type,task.output_type)):
                raise ReadDenied("typed_method_candidate_changed")
            validate(program, {})
            return program

        previously_rejected = (frozenset(rejected_programs) if experiential and automatic_teacher is None
                               and experience_attempt and source_check else frozenset())
        component_program = component_trace = None
        if (component and experiential and automatic_teacher is None and source_check is not None
                and experience_attempt is not None and nomination is None):
            from ..cognition.learning_revision import build_candidate
            from ..cognition.parent_result import running_attempt
            if running_attempt(self.store,task.key,experience_attempt):
                component_program, component_trace = build_candidate(training_only,available,*component)
                if component_program and digest(component_program) in previously_rejected:
                    component_program=None
                    component_trace={**component_trace,"status":"previously_rejected_exact_program"}
                if component_program:
                    xs,ys = map(list,zip(*training_only.training))
                    fit = await evaluate_worker([component_program],xs,available,self.lab.scratch,
                                                stage="component_training_fit",
                                                deadline=measurement_deadline(),**guarded)
                    check_attempt_source()
                    exact = len(fit)==1 and fit[0].get("outputs")==ys and not fit[0].get("error")
                    component_trace={**component_trace,"status":"training_fit_only" if exact else "not_exact_on_training"}
                    if not exact:
                        component_program=None

        accepted = None
        accepted_typed = None
        comparison = None
        evaluated_incumbent = False
        ordinary_search = []
        trace_ordinary_search = bool(
            experiential and experience_attempt and source_check and automatic_teacher is None
            and nomination is None and not component and not previously_rejected and recipe is None
        )
        setback_proofs = []
        complete_setback_evidence = True
        performed = False
        last_rejection_reason = None
        # System-side adoption blockers (missing/unresolved regression
        # cases for an existing skill, regression worker failure) and
        # per-candidate evaluation worker errors.  Neither is evidence
        # against the candidate, so neither may consume the bounded
        # task attempts or seal the task.
        system_blocked = False
        deadline_blocked = False
        regression_repairs = []
        evaluation_errors = []
        evaluated_candidates = 0
        exploration = {}
        # Every judged candidate's verdict, in order.  The final
        # reason alone buried a holdout-passing candidate behind
        # later weaker candidates' holdout_failed (real DB
        # 2026-12-28: score 1.0, reason holdout_failed).
        candidate_rejections = []

        def current_rejection_reason():
            """The one reason this run did not adopt, or None.

            A candidate that passed holdout and was stopped by a
            candidate-independent gate outranks later weaker
            candidates: their holdout_failed must not overwrite
            why the passing candidate was not adopted.
            """
            if deadline_blocked:
                return "learning_evaluation_deadline_exceeded"
            passing = [row for row in candidate_rejections
                       if row.get("passed")]
            if passing:
                return passing[-1]["reason"]
            if previously_rejected and not performed:
                return "no_new_training_candidate"
            return (last_rejection_reason
                    or ("holdout_failed" if performed
                        else "exploration_budget_exhausted"
                        if exploration.get("budget_exhausted")
                        else "no_candidate_evaluated"))

        def note_system_block(reason):
            nonlocal system_blocked
            system_blocked = True
            kind, _, skill_id = reason.partition(":")
            if kind not in ("regression_cases_missing",
                            "regression_mismatch",
                            "protected_regression_unresolved"):
                skill_id = ""
            repair_kinds = ("regression_cases_missing",
                            "regression_mismatch",
                            "protected_regression_unresolved",
                            "regression_worker_error",
                            "principle_mismatch",
                            "regression_admission_changed",
                            "regression_failed")
            entry = {"kind": kind, "skill_id": skill_id or None,
                     "task": task.key, "reason": reason,
                     "status": ("repair_needed" if kind in repair_kinds
                                else "system_blocked"),
                     "at": now()}
            if all(old["reason"] != reason for old in regression_repairs):
                regression_repairs.append(entry)
            if kind in repair_kinds:
                with guarded_commit():
                    check_attempt_source()
                    self.store.put(
                        "operational",
                        "regression-repair:" + (skill_id or task.key),
                        {**entry, "kind": "regression_repair",
                         "blocker_kind": entry["kind"]})
                # Read the record back through the repair reader so
                # the result EVA sees carries the repair status
                # (repaired / awaiting evaluator / unrepairable),
                # not a bare repair_needed nobody acts on.
                for repair in self.repair_regression_cases(
                        skill_ids=[skill_id] if skill_id else None):
                    if repair.get("skill_id") == (skill_id or None) \
                            or repair.get("reason") == reason:
                        entry["repair_status"] = repair.get("status")
                        entry["repair_source"] = repair.get("source")
            return entry

        def setback_ready():
            return callable(founder_admitted) and founder_admitted()

        def check_pending_nomination():
            if nomination is not None:
                materialize_typed(nomination)
            else:
                check_attempt_source()

        total_attempts = 0
        stage_budget = max(1, min(400, int(method_spec.get("budget", 40))))
        # Best (holdout_score, used_skills) pair, kept together from
        # the same candidate across every stage of this one task.
        best_outcome = None
        for stage_index, strategy in enumerate(stages):
            pending_guarded = ({"source_check":bound_source(check_pending_nomination,self.store.transaction)}
                               if typed_attempt_bound else guarded)
            stage_recipe = recipe if strategy == chosen else None
            # The declared method decides recipe use and attempt budget;
            # a method that says no recipes runs without them.
            recipes = ((stage_recipe,) if stage_recipe is not None
                       and method_spec.get("recipes", True) else ())
            trace = {**recipe_trace,"seeded_search":bool(recipes)}
            def stop_unmeasured(reason, attempts):
                trace["holdout_eligibility"] = reason
                refused = {"task":task.key,"status":"rejected","reason":"independent_recipe_"+reason,
                           "failure_side": adoption_failure_kind(
                               "independent_recipe_"+reason)[0],
                           **({"part_binding": part_binding_base}
                              if part_binding_base else {}),
                           **baseline_fields(None, False),
                           "holdout_score":None,"recipe_policy":trace,"method":strategy,
                           "attempts":attempts,"recorded_at":now()}
                with guarded_commit():
                    check_attempt_source()
                    # Unmeasured stops (recipe unverified, eligibility
                    # failure) are not holdout failures: they must not
                    # consume the bounded attempts and seal the task.
                    self.store.put("operational",learned_key,{**refused,"attempts":attempts_so_far()})
                    self.store.put("learning_results",uid(),refused)
                return refused

            if recipes and not ready():
                trace["seeded_search"] = False
                return stop_unmeasured("unverified",0)
            check_pending_nomination()
            if fit_choice is not None:
                if not teacher_ready():
                    return stop_teacher("automatic_teacher_evidence_superseded",interrupted=True)
                if digest(fit_choice["program"])!=fit_record["candidate_hash"]:
                    return stop_teacher("automatic_teacher_fit_receipt_changed",interrupted=True)
                candidates,attempts=[fit_choice],fit_record["feature_attempts"]
            else:
                # Exploration budget exhaustion is not a verdict and
                # used to have no retry route: the run ended, the
                # attempt was not counted, and the next presentation
                # re-ran the identical search at the identical budget
                # to the identical stop.  Retry the same stage here
                # with a doubled budget, up to the same cap a
                # declared method may request (MAX_BUDGET), bounded
                # by the whole-learning deadline.  The retry policy
                # is the same for every method and is recorded in
                # exploration, so method evidence stays comparable;
                # adoption criteria do not move.  Re-running from
                # the stream start at a larger budget re-examines
                # the same candidates first, so the frontier is the
                # one a single search at the final budget produces
                # (which is what the recorded stage budget replays).
                from ..learning.method_evidence import MAX_BUDGET
                stage_budget = max(1, min(400, int(method_spec.get("budget", 40))))
                budget_retries = []
                while True:
                    stage_exploration = {}
                    candidates, stage_attempts = await asyncio.to_thread(
                        synthesize, training_only, available, strategy,
                        stage_budget, recipes,
                        method_spec if str(chosen_method).startswith("method:") else None,
                        named_parts, stage_exploration,
                        deadline=deadline_abs())
                    if not stage_exploration.get("budget_exhausted") \
                            or stage_exploration.get("time_exhausted") \
                            or stage_budget >= MAX_BUDGET \
                            or deadline_exceeded():
                        break
                    budget_retries.append(stage_budget)
                    stage_budget = min(MAX_BUDGET, stage_budget * 2)
                exploration = {**stage_exploration, "strategy": strategy,
                               **({"budget_retries": budget_retries,
                                   "initial_budget": budget_retries[0]}
                                  if budget_retries else {})}
                if stage_exploration.get("time_exhausted") \
                        and deadline_exceeded():
                    # Search stopped by the whole-learning deadline,
                    # not by its own budget: name it as the deadline
                    # so the final reason/failure_side say system.
                    deadline_blocked = True
                total_attempts += stage_attempts
                attempts = total_attempts
            check_pending_nomination()
            # Held-out overlap can make evaluation ineligible. It must not
            # choose a different search arm or report a correctness failure.
            if recipes:
                eligibility = (recipe_grounding.replay_eligibility(self.store,task,stage_recipe,recipe_proof)
                               if ready() else "unverified")
                trace["holdout_eligibility"] = eligibility
                if eligibility != "eligible":
                    return stop_unmeasured(eligibility,attempts)
            if not evaluated_incumbent:
                evaluated_incumbent = True
                # Neither equivalence nor the cold baseline can alter the
                # already-frozen recipe decision or its candidate search.
                if experiential and compatible:
                    inputs, expected = map(list, zip(*task.holdout))
                    # Checking all inherited abilities must not exceed a
                    # worker packet's program/execution budget.
                    from ..dsl import MAX_BATCH_EXECUTIONS
                    width = min(12, MAX_BATCH_EXECUTIONS // len(inputs))
                    programs = list(compatible.values())
                    equivalent = []
                    try:
                        for offset in range(0, len(programs), width):
                            equivalent.extend(await evaluate_worker(programs[offset:offset + width], inputs, skills,
                                                                   self.lab.scratch, stage="existing_skill_equivalence",
                                                                   deadline=measurement_deadline(),
                                                                   **pending_guarded))
                    except (ValueError,RuntimeError,TimeoutError,TypeError,ArithmeticError):
                        # Equivalence is a measurement, not the gate:
                        # its worker failure (including the
                        # measurement sub-budget) leaves coverage
                        # unproven and candidate evaluation proceeds;
                        # it must not abort the run unclassified.
                        equivalent = []
                    check_pending_nomination()
                    if any(score(entry.get("outputs",[]),expected) >= .999999999 for entry in equivalent):
                        covered_by = [ident for ident,entry in zip(compatible,equivalent)
                                      if entry.get("outputs")==expected]
                        result = {"status":"rejected","reason":"already_covered_by_inherited_skill","holdout_score":1.,
                                  "outcome_kind":"already_covered",
                                  **({"part_binding": part_binding_base}
                                     if part_binding_base else {}),
                                  "used_skills":covered_by,
                                  **baseline_fields(1., False),
                                  "recipe_policy":trace}
                        # Preserve the existing admission decision. A coverage
                        # receipt is stricter: exact, repeated, and unseen in the
                        # inherited skill's recorded lineage. Never claim benefit.
                        from ..learning.recipe_origin import cases, current_skill_origin, skill_disjoint
                        held=cases(task.input_type,task.holdout)
                        matched={}
                        for ident,entry in zip(compatible,equivalent):
                            if entry.get("outputs")==expected:
                                _,origin=current_skill_origin(self.store,ident)
                                if skill_disjoint(self.store,ident,origin,held):
                                    matched[ident]=origin
                        repeated={}
                        if matched and source_check is not None and experience_attempt is not None:
                            programs = [compatible[k] for k in matched]
                            reproduced = []
                            try:
                                for offset in range(0, len(programs), width):
                                    reproduced.extend(await evaluate_worker(programs[offset:offset + width], inputs,
                                                                            skills, self.lab.scratch,
                                                                            stage="existing_skill_reproduction",
                                                                            deadline=measurement_deadline(),
                                                                            **pending_guarded))
                            except (ValueError,RuntimeError,TimeoutError,TypeError,ArithmeticError):
                                reproduced = []
                            repeated={k:origin for (k,origin),entry in zip(matched.items(),reproduced)
                                      if entry.get("outputs")==expected}
                        verified=[]
                        with guarded_commit():
                            check_pending_nomination()
                            if self.store.genome()["genome_id"]==parent and self.inherited()==skills:
                                verified=[k for k,proof in repeated.items()
                                          if current_skill_origin(self.store,k)[1]==proof
                                          and skill_disjoint(self.store,k,proof,held)]
                                if verified:
                                    evidence={"kind":"independent_inherited_skill_holdout",
                                        "scope":"new_task_exact_holdout_reproduced",
                                        "task":task.key,"parent_genome":parent,
                                        "skill_ids":verified,"cases":len(expected),
                                        "holdout_digest":digest(task.holdout),
                                        "attempt_digest":digest(experience_attempt),
                                        "field_effect":"not_measured"}
                                    key="inherited-holdout:"+digest(evidence)
                                    with self.store.local_experience():
                                        self.store.put("operational",key,evidence)
                                    result["inherited_holdout"]={"receipt":key,
                                        **{k:evidence[k] for k in ("scope","skill_ids","cases","field_effect")}}
                            # Record the reuse achievement with the
                            # capability ids that covered the task.
                            # Method evidence keeps it distinct from a
                            # learning success, and the learned marker
                            # takes the task out of re-presentation
                            # without sealing it as a failure.
                            used_skills = verified or covered_by
                            result["used_skills"] = used_skills
                            if automatic_teacher is None:
                                record_method(self.store,task,chosen_method,False,attempts,
                                    {"outcome_kind":"already_covered",
                                     "holdout_score":1.,
                                     "used_skills":used_skills,
                                     "evaluation_scope":"already_covered_by_inherited_skill"},
                                    admit_recipe=False)
                            self.store.put("operational",learned_key,
                                           {**result,"status":"already_covered",
                                            "attempts":attempts_so_far()})
                            self.store.put("learning_results",uid(),
                                           {"task":task.key,"status":"already_covered",
                                            "reason":"already_covered_by_inherited_skill",
                                            "outcome_kind":"already_covered",
                                            "method":chosen_method,
                                            "used_skills":used_skills,
                                            **baseline_fields(1., False),
                                            "holdout_score":1.,"attempts":attempts,
                                            "recorded_at":now()})
                        return result
                if reusable and automatic_teacher is None:
                    cold, cold_attempts = await asyncio.to_thread(
                        synthesize,training_only,{},"compose",
                        deadline=measurement_deadline())
                    check_pending_nomination()
                    if cold:
                        try:
                            _, cold_result = await self.lab.evaluate(cold[0]["program"],task.holdout,{},policy=task.key in POLICY_SLOTS,
                                                        local_examples=standalone or experiential or task.key in BOOLEAN_POLICIES,
                                                        deadline=measurement_deadline(),
                                                        **pending_guarded,**local_record)
                        except EvaluationAdmissionChanged:
                            raise
                        except (ValueError,RuntimeError,TimeoutError,TypeError,ArithmeticError):
                            # The without-skill comparison is a
                            # measurement, not a gate: its worker
                            # failure leaves it unmeasured instead of
                            # aborting the real candidates.
                            cold_result = None
                        check_pending_nomination()
                        if cold_result is not None:
                            comparison = {"attempts":cold_attempts,"holdout_score":cold_result["score"],"steps":cold_result["steps"]}
            # The existing paired attribution has independent eligibility and
            # receives holdout only after the normal candidates are frozen.
            if method_trial is None and task.key not in BOOLEAN_POLICIES:
                try:
                    diagnostic_recipes = reusable_recipes(self.store,task,available)
                except recipe_grounding.SOFT_FAILURE:
                    diagnostic_recipes = ()
                if diagnostic_recipes:
                    try:
                        remaining = learning_deadline_remaining()
                        with learning_evaluation_deadline(
                                LEARNING_MEASUREMENT_LIMIT_SECONDS
                                if remaining is None else
                                min(remaining,
                                    LEARNING_MEASUREMENT_LIMIT_SECONDS)):
                            method_trial=await self.compare_acquisition_methods(task, available, diagnostic_recipes,
                                                                                 **pending_guarded,**local_record)
                    except EvaluationAdmissionChanged:
                        raise
                    except (ValueError,RuntimeError,TimeoutError,TypeError,ArithmeticError):
                        method_trial=None
                    check_pending_nomination()
                    if method_trial is not None:
                        method_trial.update(features=strategy_inputs(task,bool(diagnostic_recipes),False),family=task.features)
            outcome = {"holdout_score": best_outcome[0] if best_outcome else 0.,
                       **({"skill_precheck": skill_precheck}
                          if skill_precheck is not None else {}),
                       **({"model_baseline": model_baseline}
                          if model_baseline is not None else {}),
                       **({"used_skills": best_outcome[1]} if best_outcome else {}),
                       "comparison_without_inherited": comparison,
                       # With-skill vs without-skill on the same
                       # training frontier, so whether reuse helped
                       # is recorded even when the adopted candidate
                       # does not reuse anything.
                       "reuse_comparison": reuse_comparison(candidates),
                       **({"part_claim": named_part_claim(named_parts, None)}
                          if named_parts else {}),
                       **({"part_binding": part_binding_base}
                          if part_binding_base else {}),
                       **({"evaluation_errors": list(evaluation_errors)}
                          if evaluation_errors else {}),
                       **({"exploration": exploration} if exploration else {}),
                       **({"regression_repair_initial":
                           initial_regression_repairs}
                          if initial_regression_repairs else {}),
                       "acquisition_method_trial":method_trial,"strategy_policy":method_trace,"recipe_policy":trace,
                       **({"component_revision":component_trace} if component_trace else {}),
                       **({"teacher_fit":fit_record} if automatic_teacher is not None else {})}
            if recipes and not ready():
                return stop_unmeasured("unverified",attempts)
            work = [(proposal, None) for proposal in islice((p for p in candidates
                    if digest(p["program"]) not in previously_rejected), 0, 6)]
            if trace_ordinary_search:
                # Record per-stage attempts and the same frontier width
                # the matched replay examines, so a faithful replay
                # reproduces this trace exactly instead of diverging
                # on cumulative counts or unexamined finalists.
                ordinary_search.append({"strategy": strategy, "attempts": stage_attempts,
                                        **({"budget": stage_budget}
                                           if exploration.get("budget_retries")
                                           else {}),
                                        "frontier": [digest(item["program"]) for item, _ in work[:4]]})
            if component_program is not None:
                # The offer is fixed before evaluating any held-out input.
                # Use one existing frontier slot, not an expanded holdout budget.
                work = [(p,n) for p,n in work if p["program"]!=component_program]
                # Keep the reserved arms inside the three remaining
                # slots: taking work[:3] dropped the composed/direct
                # reuse candidate _finalists had reserved at the tail
                # of the frontier, so it never reached independent
                # evaluation whenever a component candidate existed.
                kept = []
                def keep(predicate):
                    for item in work:
                        if item not in kept and predicate(item[0]["program"]["ast"]):
                            kept.append(item)
                            return
                keep(lambda ast: True)
                # The named-part candidate keeps a slot here too:
                # truncating to three must not drop the very
                # candidate the composite claim rests on.
                keep(lambda ast: bool(named_parts) and
                     set(named_parts) <= set(dependencies(ast)))
                keep(lambda ast: bool(dependencies(ast)) and ast.get("op") != "call")
                keep(lambda ast: ast.get("op") == "call" and bool(dependencies(ast)))
                keep(lambda ast: not dependencies(ast))
                for item in work:
                    if len(kept) >= 3:
                        break
                    if item not in kept:
                        kept.append(item)
                kept.sort(key=work.index)
                work = [({"program":component_program,"train_score":1.,"recipe":None,
                          "component_revision":component_trace},None),*kept[:3]]
                component_program = None
            if nomination is not None:
                # The separately scoped nomination is precommitted from training
                # only. A real negative leaves all four incumbent slots intact.
                work.insert(0, ({"program":materialize_typed(nomination),"recipe":None,"train_score":None},nomination))
                nomination = None
            if named_parts:
                # Hard part binding (owner instruction 2026-12-27):
                # a proposal accepted as using named certified
                # parts may only be adopted through a candidate
                # calling every named part and reaching the
                # training-fit bar.  Candidates ignoring the parts,
                # calling only some, or substituting built-in
                # operations / uncertified skills are removed from
                # the adoption work list entirely (they remain in
                # the reuse-comparison measurement above).  If no
                # bound candidate reaches the bar, this learning
                # is not established and the reason is recorded
                # where EVA can see it; criteria are not relaxed
                # to let a substitute through.  Single proposals
                # (no named parts) keep the ordinary route.
                def _bound(item):
                    proposal = item[0]
                    score = proposal.get("train_score")
                    return (calls_all_named_parts(
                                proposal["program"]["ast"], named_parts)
                            and (score is None or score >= .999))
                named_scores = [p["train_score"] for p in candidates
                                if calls_all_named_parts(
                                    p["program"]["ast"], named_parts)
                                and isinstance(p.get("train_score"),
                                               (int, float))]
                ignoring_scores = [p["train_score"] for p in candidates
                                   if not calls_all_named_parts(
                                       p["program"]["ast"], named_parts)
                                   and isinstance(p.get("train_score"),
                                                  (int, float))]
                part_binding = {
                    **(part_binding_base or {}),
                    "part_skill_ids": list(named_parts),
                    "bound": True,
                    "best_named_train_score":
                        max(named_scores) if named_scores else None,
                    "best_ignoring_train_score":
                        max(ignoring_scores) if ignoring_scores else None,
                    "eligible_candidates":
                        sum(1 for item in work if _bound(item)),
                }
                work = [item for item in work if _bound(item)]
                if not work:
                    part_binding["reason"] = (
                        "named_part_candidate_below_training_bar"
                        if named_scores else
                        "no_candidate_calling_all_named_parts")
                    last_rejection_reason = part_binding["reason"]
                outcome = {**outcome, "part_binding": part_binding}
            if not work:
                complete_setback_evidence = False
            for proposal, typed in work:
                if deadline_exceeded():
                    # Whole-learning evaluation cap reached before
                    # this candidate could be judged: a system-side
                    # stop with a recorded reason and no task
                    # attempt consumed, not a candidate verdict and
                    # not an unbounded continuation.
                    deadline_blocked = True
                    last_rejection_reason = \
                        "learning_evaluation_deadline_exceeded"
                    outcome = {**outcome, "deadline_blocked": True}
                    break
                performed = True
                program = proposal["program"]

                def check_candidate():
                    check_attempt_source()
                    if typed is not None and materialize_typed(typed) != program:
                        raise ReadDenied("typed_method_candidate_changed")

                candidate_guarded = ({"source_check":bound_source(check_candidate,self.store.transaction)}
                                     if typed_attempt_bound else guarded)
                preview_private_result = (typed is None and not recipes and automatic_teacher is None
                                          and callable(founder_admitted) and founder_admitted())
                try:
                    experiment, result = await self.lab.evaluate(program,task.holdout,skills,baseline,
                        policy=task.key in POLICY_SLOTS,local_examples=standalone or experiential or task.key in BOOLEAN_POLICIES,
                        independent_replay=True,archive_task=task.key,
                        **({"parent_attempt":experience_attempt} if experience_attempt is not None else {}),
                        **candidate_guarded,**({"record_local":True} if preview_private_result else local_record),
                        **({"admitted":teacher_lease_ready} if automatic_teacher is not None else {}))
                    check_candidate()
                except ReadDenied:
                    raise
                except EvaluationAdmissionChanged:
                    if automatic_teacher is None:
                        raise
                    return stop_teacher("automatic_teacher_evidence_superseded",interrupted=True)
                except (ValueError,RuntimeError,TimeoutError,TypeError,ArithmeticError) as exc:
                    if automatic_teacher is not None:
                        return stop_teacher("automatic_teacher_foreign_replay_unavailable")
                    if isinstance(exc, EvaluationTimeout) and deadline_exceeded():
                        deadline_blocked = True
                        last_rejection_reason = \
                            "learning_evaluation_deadline_exceeded"
                        evaluation_errors.append(
                            {"error_type": type(exc).__name__,
                             "message": str(exc)[:200],
                             "program_digest": digest(program),
                             "stage": strategy})
                        outcome = {**outcome, "deadline_blocked": True,
                                   "evaluation_errors": list(evaluation_errors)}
                        break
                    # One candidate's evaluation worker failure is not
                    # a verdict on it or on the remaining candidates:
                    # record it and move to the next candidate.
                    evaluation_errors.append(
                        {"error_type": type(exc).__name__,
                         "message": str(exc)[:200],
                         "program_digest": digest(program),
                         "stage": strategy})
                    last_rejection_reason = (
                        "evaluation_worker_error:" + type(exc).__name__)
                    outcome = {**outcome,
                               "evaluation_errors": list(evaluation_errors)}
                    continue
                if not isinstance(result, dict) or not {
                        "score", "passed", "baseline_score", "steps",
                        "repeatable"} <= set(result):
                    evaluation_errors.append(
                        {"error_type": "evaluation_result_malformed",
                         "message": str(result)[:200],
                         "program_digest": digest(program),
                         "stage": strategy})
                    last_rejection_reason = "evaluation_result_malformed"
                    outcome = {**outcome,
                               "evaluation_errors": list(evaluation_errors)}
                    continue
                evaluated_candidates += 1
                if automatic_teacher is not None:
                    if not teacher_ready():
                        return stop_teacher("automatic_teacher_evidence_superseded",interrupted=True)
                    witness=self.store.get("operational","isolated-learning-check:"+experiment,{})
                    if (digest(program)!=fit_record["candidate_hash"]
                            or witness!={"experiment_hash":digest(result),"program_hash":fit_record["candidate_hash"],
                                         "skills_hash":digest(skills),"archive_task":task.key}
                            or result.get("repeatable") is not True or result.get("independent_replay") is not True
                            or result.get("local_examples") is not True or result.get("error") is not None):
                        return stop_teacher("automatic_teacher_foreign_replay_unavailable")
                if recipes and not ready():
                    return stop_unmeasured("unverified",attempts)
                key = uid()
                used = dependencies(program["ast"])
                if typed is None and (best_outcome is None
                                      or result["score"] > best_outcome[0]
                                      or (result["score"] == best_outcome[0]
                                          and used and not best_outcome[1])):
                    # Score and skills move together, from this same
                    # candidate; a later weaker candidate must not
                    # overwrite the skills behind the recorded score.
                    best_outcome = (result["score"], used)
                    outcome = {**outcome, "holdout_score": result["score"],
                               "used_skills": used,
                               **({"part_claim": named_part_claim(
                                   named_parts, program["ast"])}
                                  if named_parts else {})}
                with guarded_commit():
                    check_candidate()
                    archive_diagnostic = {}
                    try:
                        archived = self._archive(key,task,program,result,attempts,experiment=experiment,
                                                 skills=skills,diagnostic=archive_diagnostic)
                    except Exception as exc:
                        # The archive is bookkeeping beside the
                        # measured result, never an adoption gate:
                        # its failure is recorded as unscored
                        # instead of aborting the adoption interval
                        # with an unclassified crash.
                        archived = None
                        archive_diagnostic = {
                            "status": "unscored",
                            "reason": "archive_failed:"
                                      + type(exc).__name__}
                    candidate = {
                        "id": key, "parent_genome_id": parent, "target_capability": task.key,
                        "identified_problem": task.description, "proposed_structure": program,
                        "expected_improvement": (None if typed is not None else
                                                 proposal["train_score"] - result["baseline_score"]),
                        "experiment_ids": [experiment], "measured_results": result,
                        "compatibility": result["repeatable"], "archive": archived, "status": "evaluated",
                        **({"component_revision":proposal["component_revision"]} if "component_revision" in proposal else {}),
                        **({"ordinary_search": {
                            "format": "eva-ordinary-synthesis/1",
                            "attempt": digest(experience_attempt),
                            "training": digest(task.training),
                            "holdout": digest(task.holdout),
                            "available_in_order": list(available),
                            "available_sha256": digest(available),
                            "schedule": list(stages),
                            "budget": stage_budget,
                            "directives": (method_spec.get("directives")
                                           if str(chosen_method).startswith("method:") else None),
                            "part_skill_ids": list(named_parts),
                            "stages": list(ordinary_search),
                        }} if trace_ordinary_search else {}),
                        **({"archive_diagnostic": archive_diagnostic} if archive_diagnostic else {}),
                       **({"typed_method_id":typed.method_id,"typed_plan_sha256":typed.plan_sha256}
                          if typed is not None else {}),
                    }
                    self.store.put("evolution_candidates", key, candidate)
                    setback_proof = None
                    if (typed is None and not recipes and automatic_teacher is None
                            and source_check is not None and experience_attempt is not None and setback_ready()):
                        from ..learning.ordinary_setback import optional_proof, record
                        with optional_proof(self.store) as writable:
                            if writable:
                                setback_proof = record(self.store, task=task, parent=parent,
                                    experiment=experiment, result=result, program=program,
                                    skills=skills, attempt=experience_attempt)
                    if setback_proof is None:
                        complete_setback_evidence = False
                    else:
                        setback_proofs.append(setback_proof)
                try:
                    from ..learning.skill_identity import (
                        for_adoption as _for_adoption)
                    _candidate_skill_id = _for_adoption(
                        self.store, task.key, program,
                        standalone)[0]
                    preserved = result["passed"] and await self._regression(
                        genome,skills,**candidate_guarded,
                        candidate={"skill_id": _candidate_skill_id,
                                   "program": program},
                        **({"admitted":teacher_lease_ready} if automatic_teacher is not None else {}))
                    check_candidate()
                except ReadDenied:
                    # Keep a measurement that was valid when sealed; mark the
                    # subsequent candidate as unavailable, never as a failed score.
                    self.store.put("evolution_candidates",key,{**candidate,"status":"interrupted"})
                    raise
                except EvaluationAdmissionChanged:
                    if automatic_teacher is None:
                        raise
                    self.store.put("evolution_candidates",key,{**candidate,"status":"interrupted"})
                    return stop_teacher("automatic_teacher_evidence_superseded",interrupted=True)
                except (ValueError,RuntimeError,TimeoutError,TypeError,ArithmeticError) as exc:
                    # The regression gate re-runs existing skills, not
                    # the candidate: its worker failure is system-side
                    # and handled like a missing regression case below.
                    preserved = False
                    if isinstance(exc, EvaluationTimeout) \
                            and deadline_exceeded():
                        deadline_blocked = True
                        self._regression_reason = \
                            "learning_evaluation_deadline_exceeded"
                    else:
                        self._regression_reason = (
                            "regression_worker_error:" + type(exc).__name__)
                if automatic_teacher is not None and not teacher_ready():
                    self.store.put("evolution_candidates",key,{**candidate,"status":"interrupted"})
                    return stop_teacher("automatic_teacher_evidence_superseded",interrupted=True)
                if recipes and not ready():
                    self.store.put("evolution_candidates",key,{**candidate,"status":"interrupted"})
                    return stop_unmeasured("unverified",attempts)
                if typed is not None:
                    with self.store.transaction(), self.store.local_experience():
                        check_candidate()
                        self.store.put("operational", "typed-method-acquisition:" + key, {
                            "kind":"typed_method_acquisition","_local_experience":True,
                            "method_id":typed.method_id,"plan_sha256":typed.plan_sha256,
                            "program_sha256":typed.candidate_sha256,"experiment":experiment,
                            "attempts":typed.attempts,"training_wall_s":typed.elapsed_s,
                            "status":"evaluated" if preserved else "rejected","at":now()})
                # Pre-existing regression breakage found by the
                # gate is a repair target on the existing skill,
                # recorded whether or not this candidate is
                # adopted, and carried on the outcome so EVA sees
                # it beside the adoption it did not block.
                for _pre in getattr(
                        self, "_regression_preexisting", []) or []:
                    _entry = {
                        "kind": "regression_mismatch",
                        "skill_id": _pre["skill_id"],
                        "task": task.key,
                        "reason": "regression_mismatch:"
                                  + _pre["skill_id"],
                        "status": "repair_needed",
                        "attribution": "pre_existing",
                        "reproduced": _pre["reproduced"],
                        "cases": _pre["cases"],
                        "pre_score": _pre["pre_score"],
                        "post_score": _pre["post_score"],
                        "at": now()}
                    if all(old["reason"] != _entry["reason"]
                           for old in regression_repairs):
                        regression_repairs.append(_entry)
                        with guarded_commit():
                            check_attempt_source()
                            self.store.put(
                                "operational",
                                "regression-repair:"
                                + _pre["skill_id"],
                                {**_entry,
                                 "kind": "regression_repair",
                                 "blocker_kind":
                                     "regression_mismatch"})
                        for _repair in self.repair_regression_cases(
                                skill_ids=[_pre["skill_id"]]):
                            if _repair.get("skill_id") == _pre["skill_id"]:
                                _entry["repair_status"] = _repair.get("status")
                                _entry["repair_source"] = _repair.get("source")
                                if _repair.get("relearn_candidate"):
                                    _entry["relearn_candidate"] = _repair["relearn_candidate"]
                if preserved:
                    if regression_repairs:
                        outcome = {
                            **outcome,
                            "regression_repair": list(regression_repairs),
                            "regression_gate": {
                                "status": "passed_with_preexisting_mismatch",
                                "preexisting": [
                                    row for row in regression_repairs
                                    if row.get("attribution") == "pre_existing"]}}
                    # A success records the accepted candidate's own
                    # score/skills pair, not an earlier candidate's.
                    best_outcome = (result["score"], used)
                    outcome.update(holdout_score=result["score"], used_skills=used,
                                   **({"part_claim": named_part_claim(
                                       named_parts, program["ast"])}
                                      if named_parts else {}),
                                   # Regression gate confirmed prior
                                   # capabilities preserved; recorded on
                                   # the trial as method-adoption
                                   # no-degradation evidence.
                                   prior_capabilities_preserved=True)
                    outcome.update(recipe=proposal.get("recipe"), candidate_steps=result["steps"],
                                   reused_recipe=proposal.get("recipe") in recipes)
                    accepted = (key, candidate, outcome)
                    accepted_typed = typed
                    break
                candidate["status"] = "rejected"
                candidate["rejection_reason"] = (
                    "holdout_failed" if not result["passed"]
                    else getattr(self, "_regression_reason", None)
                    or "regression_failed")
                last_rejection_reason = candidate["rejection_reason"]
                candidate_rejections.append({
                    "reason": candidate["rejection_reason"],
                    "holdout_score": result["score"],
                    "passed": bool(result["passed"]),
                    "stage": strategy})
                system_reason = bool(result["passed"]) and (
                    candidate["rejection_reason"].split(":", 1)[0]
                    in SYSTEM_REGRESSION_REASONS
                    and candidate["rejection_reason"]
                    != "learning_evaluation_deadline_exceeded")
                if system_reason:
                    # The candidate passed holdout; adoption stopped
                    # because an existing skill's regression cases are
                    # missing/unresolved (or the gate worker failed).
                    # That is a repair target on the system side, not
                    # degradation evidence and not a task attempt.
                    note_system_block(candidate["rejection_reason"])
                    outcome = {**outcome, "system_blocked": True,
                               "regression_repair": list(regression_repairs),
                               "regression_gate": {
                                   "status": "unresolved_system_side",
                                   "reason": candidate["rejection_reason"]}}
                elif result["passed"]:
                    # Passed holdout but failed the regression gate:
                    # degradation evidence on the trial record. A
                    # later preserved candidate overwrites this.
                    outcome["prior_capabilities_preserved"] = False
                with guarded_commit():
                    check_attempt_source()
                    self.store.put("evolution_candidates", key, candidate)
                if deadline_blocked and candidate["rejection_reason"] \
                        == "learning_evaluation_deadline_exceeded":
                    outcome = {**outcome, "deadline_blocked": True}
                    if automatic_teacher is not None:
                        return stop_teacher(
                            candidate["rejection_reason"],
                            interrupted=True, score=result["score"])
                    break
                if automatic_teacher is not None:
                    if system_reason:
                        return stop_teacher(candidate["rejection_reason"],
                                            interrupted=True,
                                            score=result["score"])
                    why=("automatic_teacher_prior_capability_regression" if result["passed"]
                         else "automatic_teacher_frozen_candidate_failed_foreign_gate")
                    return stop_teacher(why,score=result["score"])
                if system_reason:
                    # The gate is candidate-independent: no later
                    # candidate or stage can be adopted until the
                    # missing cases are repaired.
                    break
            # One task, one method record: intermediate stages are
            # part of the same trial, so recording each stage would
            # count the task (and its cumulative attempts) once per
            # stage. Record on acceptance, or after the final stage.
            method = None
            learning = None
            result_id = None
            if accepted or system_blocked or deadline_blocked or stage_index == len(stages) - 1:
                with guarded_commit():
                    check_attempt_source()
                    no_candidate_judged = bool(evaluation_errors) and not evaluated_candidates
                    method = (None if ((automatic_teacher is not None or source_check is not None) and accepted)
                              or (not accepted and (system_blocked or deadline_blocked or no_candidate_judged)) else
                              record_method(self.store, task, chosen_method, accepted is not None, attempts, outcome,
                                            admit_recipe=False))
                    _reason = None if accepted else \
                        current_rejection_reason()
                    learning = {"task": task.key,
                                "method": ("typed_proposal" if accepted_typed is not None else chosen_method),
                                "attempts": (accepted_typed.attempts if accepted_typed is not None else attempts), **outcome,
                                **baseline_fields(outcome.get("holdout_score"),
                                                  accepted is not None),
                                # The learning record itself must say
                                # why: it used to carry no reason at
                                # all, so a score-1.0 rejection was
                                # indistinguishable from a failure.
                                "reason": _reason,
                                "failure_side": (
                                    adoption_failure_kind(_reason)[0]
                                    if _reason else None),
                                "candidate_rejections":
                                    list(candidate_rejections),
                                "status": "validated" if accepted else "rejected", "recorded_at": now()}
                    result_id = uid()
                    if source_check is None or not accepted:
                        self.store.put("learning_results", result_id, learning)
            if accepted:
                key, candidate, _ = accepted
                try:
                    with self.store.transaction():
                        check_attempt_source()
                        if automatic_teacher is not None and not teacher_ready():
                            self.store.put("evolution_candidates",key,{**candidate,"status":"interrupted"})
                            interrupted={**learning,"status":"interrupted","reason":"automatic_teacher_evidence_superseded"}
                            self.store.put("learning_results",result_id,interrupted)
                            return interrupted
                        if accepted_typed is not None:
                            if materialize_typed(accepted_typed) != candidate["proposed_structure"]:
                                raise ReadDenied("typed_method_candidate_changed")
                            sealed = self.store.get("operational", "isolated-learning-check:" + experiment,{})
                            if (sealed.get("experiment_hash") != digest(result)
                                    or sealed.get("program_hash") != accepted_typed.candidate_sha256
                                    or sealed.get("skills_hash") != digest(skills)
                                    or not result["repeatable"] or not result["all_examples_matched"]
                                    or not result["independent_replay"]):
                                raise ValueError("typed_method_independent_candidate_unverified")
                            generation = self._adopt(genome, task, candidate, accepted_typed.method_id, typed_method=True,
                                    evidence={k: learning.get(k) for k in ("capability_claim", "model_baseline", "skill_precheck", "holdout_score", "part_claim", "part_binding") if learning.get(k) is not None})
                            trace_key = "typed-method-acquisition:" + key
                            self.store.put("operational",trace_key,
                                {**self.store.get("operational",trace_key),"status":"adopted","generation":generation})
                            learning["typed_method_use"] = trace_key
                        else:
                            if automatic_teacher is not None or source_check is not None:
                                method=record_method(self.store,task,chosen_method,True,attempts,outcome,admit_recipe=False)
                            generation = self._adopt(genome, task, candidate, method,
                                    evidence={k: learning.get(k) for k in ("capability_claim", "model_baseline", "skill_precheck", "holdout_score", "part_claim", "part_binding") if learning.get(k) is not None})
                        from ..learning.recipe_origin import registered_adoption
                        registered_adoption(self.store,task,outcome.get("recipe"),candidate,recipes)
                        if accepted_typed is None:
                            commit_method_recipe(self.store,method,task,outcome)
                        from ..learning.method_evidence import capability_fingerprint
                        prior_learned=self.store.get("operational",learned_key,{})
                        self.store.put("operational", learned_key,
                                       {**prior_learned,"status": "adopted",
                                        "attempts": attempts_so_far() + 1,
                                        "capability_fingerprint":
                                            capability_fingerprint(self.store)})
                        self.store.put("learning_results", result_id,
                                       {**learning, "status": "adopted", "generation": generation})
                        event_id=self.store.emit(CognitiveEvent("laboratory", "learning_result",
                            {"text": task.description, "candidate": key, "generation": generation,
                             "gain": candidate["measured_results"]["score"]}, confidence=.99, novelty=.88,
                            provenance={"private": not task.key.startswith("lab:"), "local_document": experiential}))
                        from ..cognition.learning_origin import commit
                        commit(self.store,event_id,result_id,key,parent_session=cognition_origin)
                except ReadDenied:
                    self.store.put("evolution_candidates",key,{**candidate,"status":"interrupted"})
                    raise
                except Exception as exc:
                    # Commit-side failure after a passing evaluation:
                    # the transaction rolled back, so nothing was
                    # adopted, but the candidate received no verdict
                    # against it either.  Record a system-side block
                    # (no task attempt consumed, retryable) instead of
                    # propagating an unexplained crash that seals or
                    # kills the session.  Authority failures above
                    # still abort.
                    self.store.put("evolution_candidates", key, {**candidate, "status": "rolled_back", "error": str(exc)})
                    reason = "adoption_commit_error:" + type(exc).__name__
                    refused = {"status": "rejected", "task": task.key,
                               "reason": reason, "system_blocked": True,
                               "failure_side": adoption_failure_kind(reason)[0],
                               "holdout_score": outcome.get("holdout_score", 0.),
                               "adoption_error": {"error_type": type(exc).__name__,
                                                  "message": str(exc)[:200]},
                               **({k: outcome[k] for k in (
                                   "part_binding", "part_claim", "exploration")
                                   if outcome.get(k) is not None})}
                    with guarded_commit():
                        check_attempt_source()
                        prior = self.store.get("operational", learned_key, {})
                        self.store.put("operational", learned_key,
                                       {**prior, "status": "rejected",
                                        "attempts": attempts_so_far(),
                                        "reason": reason,
                                        "system_blocked": True})
                        self.store.put("learning_results", uid(),
                                       {**refused, "method": chosen_method,
                                        "attempts": attempts,
                                        "recorded_at": now()})
                    return refused
                return self.store.get("learning_results", result_id)
            if system_blocked or deadline_blocked:
                break
        with guarded_commit():
            check_attempt_source()
            from ..learning.method_evidence import capability_fingerprint
            prior_learned=self.store.get("operational",learned_key,{})
            rejection_reason=current_rejection_reason()
            failure_side, _counts = adoption_failure_kind(rejection_reason)
            current_fingerprint=capability_fingerprint(self.store)
            # Count a reopening past three rejections here too, unless
            # the experience path already counted it (it records the
            # current fingerprint before the run).  Without this, the
            # evolution-only path could reopen on every material change
            # and the cap in next_task would never bind.
            reopenings=prior_learned.get("reopen_count",0)
            # A system-side block, or a run where every candidate's
            # evaluation worker failed before any verdict, consumed no
            # task attempt: the task stays retryable once repaired.
            count_attempt = not system_blocked and not deadline_blocked and not (
                evaluation_errors and not evaluated_candidates) and \
                adoption_failure_kind(rejection_reason)[1]
            if (count_attempt
                    and prior_learned.get("status")=="rejected"
                    and prior_learned.get("attempts",0)>=3
                    and prior_learned.get("capability_fingerprint")
                    !=current_fingerprint):
                reopenings+=1
            task_attempts = attempts_so_far() + (1 if count_attempt else 0)
            self.store.put("operational", learned_key,
                           {**prior_learned,"status": "rejected",
                            "attempts": task_attempts,
                            "reopen_count": reopenings,
                            "reason": rejection_reason,
                            "failure_side": failure_side,
                            **({"adoption_failure_classification_missing":
                                rejection_reason.split(":", 1)[0]}
                               if failure_side == "unknown" else {}),
                            **({"deadline_blocked": True}
                               if deadline_blocked else {}),
                            **({"exploration": exploration}
                               if exploration else {}),
                            **({"system_blocked": True,
                                "regression_repair": list(regression_repairs)}
                               if system_blocked else {}),
                            **({"evaluation_errors": list(evaluation_errors)}
                               if evaluation_errors else {}),
                            "capability_fingerprint":
                                current_fingerprint})
            if complete_setback_evidence and setback_proofs and setback_ready():
                from ..learning.ordinary_setback import complete, optional_proof
                with optional_proof(self.store) as writable:
                    if writable:
                        complete(self.store, task=task, parent=parent, attempt=experience_attempt,
                                 measured=setback_proofs)
            self.store.emit(CognitiveEvent("laboratory", "experiment_result",
                           {"text": task.description, "gain": 0.0}, uncertainty=.81, confidence=.95,
                           provenance={"private": not task.key.startswith("lab:"), "local_document": experiential}))
        return {"status": "rejected", "task": task.key,
                **baseline_fields(outcome.get("holdout_score", 0.), False),
                "holdout_score": outcome.get("holdout_score", 0.),
                "task_attempts": task_attempts,
                **({k: outcome[k] for k in (
                    "part_binding", "part_claim", "used_skills",
                    "prior_capabilities_preserved", "exploration")
                    if outcome.get(k) is not None}),
                "failure_side": failure_side,
                **({"adoption_failure_classification_missing":
                    rejection_reason.split(":", 1)[0]}
                   if failure_side == "unknown" else {}),
                **({"deadline_blocked": True} if deadline_blocked else {}),
                **({"system_blocked": True,
                    "regression_repair": list(regression_repairs),
                    "regression_gate": outcome.get("regression_gate")}
                   if system_blocked else {}),
                **({"evaluation_errors": list(evaluation_errors)}
                   if evaluation_errors else {}),
                "recipe_policy":trace,**({"component_revision":component_trace} if component_trace else {}),
                # Only emitted after this ordinary search finished. A worker
                # exception/interruption never claims a completed assessment.
                **({"ordinary_candidate_evaluated":performed} if experience_attempt is not None else {}),
                # A regression blocker (protected cases only the evaluator
                # host can resolve, missing legacy cases) is named, not
                # collapsed into a generic rejection: adoption stops, and
                # the reason says exactly what would unblock it.
                # Budget exhaustion is named as itself: it is not
                # evidence the capability cannot be acquired, and
                # must not be read (or sealed) as an ability failure.
                "candidate_rejections": list(candidate_rejections),
                "reason": rejection_reason}

    def repair_regression_cases(self, skill_ids=None):
        """Read regression-repair records and act on them.

        A missing/unresolved regression case used to be written as
        a repair_needed record that nothing ever read, so every
        later adoption stopped at the same gate forever.  This is
        the reader: for each recorded target it restores the cases
        from the skill's own recorded evidence -- the independent
        experiment that adopted it (the exact inputs/outputs the
        regression gate originally held), else its recorded
        training examples -- verifying the skill still reproduces
        the outputs before writing anything.  Protected cases are
        never fabricated learner-side: they are marked
        awaiting_evaluator, the only side that can resolve them.
        A target with no recorded cases is marked
        unrepairable_no_recorded_cases so the stall is a visible
        terminal state, not a silent pending record.  Returns the
        repair entries with their resulting status; records whose
        status does not change are not rewritten.
        """
        wanted = set(skill_ids) if skill_ids is not None else None
        entries = []
        try:
            rows = self.store.rows(
                "operational", 500, kind="regression_repair",
                oldest=True)
        except Exception:
            return entries
        work = [(key, row) for key, row in rows
                if isinstance(row, dict)
                and (wanted is None or row.get("skill_id") in wanted)]
        if wanted is not None:
            # A skill whose cases are missing before any record was
            # written (the gate's first encounter) is repaired from
            # its recorded evidence directly; the record is only
            # written by note_system_block if repair fails.
            recorded = {row.get("skill_id") for _key, row in work}
            work += [(None, {"skill_id": skill_id,
                             "status": "repair_needed"})
                     for skill_id in sorted(wanted - recorded)]
        for key, row in work:
            skill_id = row.get("skill_id")
            entry = {"skill_id": skill_id, "task": row.get("task"),
                     "reason": row.get("reason"),
                     "blocker_kind": row.get("blocker_kind")
                     or row.get("kind"),
                     "status": row.get("status"), "source": None}
            skill = self.store.get("skills", skill_id) \
                if skill_id else None
            if not skill_id or not isinstance(skill, dict):
                entry["status"] = "unrepairable_skill_missing"
            elif skill.get("protected_regression_ref") is not None:
                entry["status"] = "awaiting_evaluator"
            elif skill.get("regression_inputs") \
                    and skill.get("regression_outputs") \
                    and len(skill["regression_inputs"]) \
                    == len(skill["regression_outputs"]) \
                    and self._reproduces(
                        skill, skill["regression_inputs"],
                        skill["regression_outputs"]):
                entry["status"] = "repaired"
                entry["source"] = "already_present"
            else:
                # Present-but-unreproduced cases are not repaired:
                # leaving them would blame the next candidate
                # (regression_mismatch) for corrupted system data.
                # Restore from recorded evidence instead; if no
                # recorded cases reproduce either, say so.
                had_cases = bool(skill.get("regression_inputs"))
                restored = self._restore_regression_cases(skill)
                if restored is not None:
                    inputs, outputs, source = restored
                    self.store.put("skills", skill_id, {
                        **skill, "regression_inputs": inputs,
                        "regression_outputs": outputs})
                    entry["status"] = "repaired"
                    entry["source"] = source
                else:
                    entry["status"] = (
                        "unrepairable_cases_unverified"
                        if had_cases else
                        "unrepairable_no_recorded_cases")
                    if had_cases:
                        # The skill no longer reproduces its own
                        # recorded cases and no recorded evidence
                        # restores a reproducing set: either the
                        # skill drifted or the cases went stale
                        # (e.g. an empty-answer semantics change
                        # after adoption).  The system must not
                        # fabricate fresh expected outputs, and
                        # relearning against stale cases would
                        # teach the stale semantics back, so the
                        # repair route is a fresh independent
                        # supply for the skill's own task.  Record
                        # that as the relearn candidate on the
                        # repair record the sweep reads, instead
                        # of a terminal status nobody can act on.
                        entry["relearn_candidate"] = {
                            "skill_id": skill_id,
                            "task": skill.get("task"),
                            "description": skill.get("description"),
                            "status": "awaiting_fresh_material",
                            "reason": "regression_cases_unverified",
                            "route": "fresh_independent_supply_for_skill_task"}
            entries.append(entry)
            if key is not None and (row.get("status") != entry["status"] \
                    or row.get("repair_source") != entry["source"]
                    or (entry.get("relearn_candidate")
                        and row.get("relearn_candidate")
                        != entry["relearn_candidate"])):
                self.store.put("operational", key, {
                    **row, "status": entry["status"],
                    "repair_source": entry["source"],
                    **({"relearn_candidate": entry["relearn_candidate"]}
                       if entry.get("relearn_candidate") else {}),
                    "repair_checked_at": now()})
        return entries

    def _reproduces(self, skill, inputs, outputs):
        """True when the skill still reproduces these cases."""
        program = skill.get("executable_representation")
        if not isinstance(program, dict) or not inputs:
            return False
        try:
            skills = self.inherited()
        except Exception:
            skills = {}
        try:
            observed = [execute(program, value, skills)[0]
                        for value in inputs]
        except Exception:
            return False
        return score(observed, outputs) >= .99999

    def _restore_regression_cases(self, skill):
        """Recorded (inputs, outputs, source) the skill reproduces."""
        candidates = []
        for experiment_id in skill.get("evaluation_results") or []:
            experiment = self.store.get(
                "experiments", experiment_id, {}) or {}
            inputs = experiment.get("inputs")
            outputs = experiment.get("outputs")
            if isinstance(inputs, list) and inputs \
                    and isinstance(outputs, list) \
                    and len(inputs) == len(outputs):
                candidates.append(
                    (inputs, outputs,
                     "experiment:" + str(experiment_id)))
        training = skill.get("training_examples") or []
        pairs = [(pair[0], pair[1]) for pair in training
                 if isinstance(pair, (list, tuple)) and len(pair) == 2]
        if pairs:
            candidates.append((
                [pair[0] for pair in pairs],
                [pair[1] for pair in pairs], "training_examples"))
        program = skill.get("executable_representation")
        if not isinstance(program, dict):
            return None
        try:
            skills = self.inherited()
        except Exception:
            skills = {}
        for inputs, outputs, source in candidates:
            try:
                observed = [execute(program, value, skills)[0]
                            for value in inputs]
            except Exception:
                continue
            if score(observed, outputs) >= .99999:
                return inputs, outputs, source
        return None

    async def _regression(self, genome, skills, *, source_check=None, admitted=None, protected_rows=None, candidate=None):
        """Adoption degradation gate, with attribution.

        Each inherited skill's recorded cases are run in the
        pre-adoption environment.  A mismatch there predates the
        candidate (the candidate is not installed yet), so it is
        recorded in ``_regression_preexisting`` as a repair
        target on the existing skill/case set and does not stop
        adoption -- unless installing the candidate makes it
        worse.  Installing the candidate can only change an
        existing skill's execution when the candidate's skill id
        shadows an id already in ``skills`` (the skill itself or
        one of its dependencies, resolved by id); only then is
        the post-installation environment run and compared case
        by case.  A case that reproduced before and fails after,
        or a reproduced-count drop, is candidate-caused
        degradation and stops adoption as before
        (``regression_mismatch``).  Missing/unresolved cases
        still stop adoption: without cases, degradation cannot
        be measured at all, which is unknown, not pre-existing.
        """
        self._regression_reason = None
        self._regression_preexisting = []
        if self.store.identity()["principle"] != PRINCIPLE:
            self._regression_reason = "principle_mismatch"
            return False
        for key in genome["inherited_skill_ids"]:
            if admitted is not None and not admitted():
                self._regression_reason = "regression_admission_changed"
                return False
            saved = self.store.get("skills", key)
            if saved.get("protected_regression_ref") is not None:
                # Only the evaluator host can supply resolved protected cases.
                # No file reads or receipt resolution in the learner process.
                cases = protected_rows.get(key) if protected_rows is not None else None
                if cases is None:
                    self._regression_reason = "protected_regression_unresolved:" + key
                    return False
                inputs, expected = cases
            else:
                inputs, expected = saved.get("regression_inputs"), saved.get("regression_outputs")
                if not inputs or not expected:
                    # Read the repair record and restore from the
                    # skill's recorded evidence before declaring
                    # the gate blocked; only a target the reader
                    # cannot repair stays missing.
                    self.repair_regression_cases(skill_ids=[key])
                    saved = self.store.get("skills", key) or {}
                    inputs = saved.get("regression_inputs")
                    expected = saved.get("regression_outputs")
            if not inputs or not expected:
                self._regression_reason = "regression_cases_missing:" + key
                return False
            result, = await evaluate_worker([skills[key]], inputs, skills, self.lab.scratch,
                                            stage="regression_check",
                                            **worker_authority(source_check,admitted,transaction=self.store.transaction))
            if admitted is not None and not admitted():
                # Admission lost during the gate is not a mismatch:
                # labelling it one recorded false degradation evidence.
                self._regression_reason = "regression_admission_changed"
                return False
            if score(result.get("outputs", []), expected) < .99999:
                # Present-but-unreproduced cases get the same
                # repair read as missing ones: restore the
                # recorded experiment/training cases (verified
                # against the skill) and re-run once.  Without
                # this, one corrupted or semantics-drifted case
                # set blocked every later adoption forever and
                # no repair record was ever created for it
                # (real DB 2026-12-28).
                if saved.get("protected_regression_ref") is None:
                    self.repair_regression_cases(skill_ids=[key])
                    repaired = self.store.get("skills", key) or {}
                    new_inputs = repaired.get("regression_inputs")
                    new_expected = repaired.get(
                        "regression_outputs")
                    if new_inputs and new_expected and (
                            new_inputs != inputs
                            or new_expected != expected):
                        inputs, expected = new_inputs, new_expected
                        result, = await evaluate_worker(
                            [skills[key]], inputs, skills,
                            self.lab.scratch,
                            stage="regression_check",
                            **worker_authority(
                                source_check, admitted,
                                transaction=self.store.transaction))
            # Attribution.  ``result`` is the pre-installation
            # reproduction: the candidate is not installed yet,
            # so any mismatch here predates it.  Installing the
            # candidate can only change this skill's execution
            # when the candidate's id shadows an id already in
            # ``skills`` (this skill or a dependency, resolved
            # by id); only then run the post-installation
            # environment and compare case by case, whether the
            # pre-installation run reproduced fully or not.
            pre_outputs = result.get("outputs", [])
            pre_score = score(pre_outputs, expected)
            reproduced = sum(
                1 for got, want in zip(pre_outputs, expected)
                if score([got], [want]) >= .99999)
            post_score = pre_score
            candidate_id = (candidate or {}).get("skill_id")
            if candidate and candidate_id in skills:
                post_skills = {**skills,
                               candidate_id: candidate["program"]}
                post_result, = await evaluate_worker(
                    [post_skills[key]], inputs, post_skills,
                    self.lab.scratch, stage="regression_check",
                    **worker_authority(
                        source_check, admitted,
                        transaction=self.store.transaction))
                if admitted is not None and not admitted():
                    self._regression_reason = "regression_admission_changed"
                    return False
                post_outputs = post_result.get("outputs", [])
                post_score = score(post_outputs, expected)
                post_reproduced = sum(
                    1 for got, want in zip(post_outputs, expected)
                    if score([got], [want]) >= .99999)
                newly_broken = [
                    index for index, (got, want)
                    in enumerate(zip(pre_outputs, expected))
                    if score([got], [want]) >= .99999
                    and (index >= len(post_outputs)
                         or score([post_outputs[index]],
                                  [want]) < .99999)]
                if newly_broken or post_reproduced < reproduced:
                    # Candidate-caused degradation: a case that
                    # reproduced before installation fails with
                    # the candidate installed, or fewer cases
                    # reproduce.  Adoption stops as before.
                    self._regression_reason = "regression_mismatch:" + key
                    self._regression_attribution = {
                        "skill_id": key,
                        "attribution": "candidate_caused",
                        "reproduced_before": reproduced,
                        "reproduced_after": post_reproduced,
                        "cases": len(expected),
                        "newly_broken_cases": newly_broken}
                    return False
            if pre_score < .99999:
                # Broken before the candidate existed, and
                # installing it does not make it worse: repair
                # target on the existing skill/case set, not a
                # stop for this candidate.
                self._regression_preexisting.append({
                    "skill_id": key,
                    "attribution": "pre_existing",
                    "reproduced": reproduced,
                    "cases": len(expected),
                    "pre_score": pre_score,
                    "post_score": post_score})
        return True

    def _adopt(self, previous, task, candidate, method, *, typed_method=False, evidence=None):
        experiment = self.store.get("experiments", candidate["experiment_ids"][0], {})
        if not experiment.get("passed") or not candidate["compatibility"]:
            raise ValueError("独立評価に合格していません")
        return self._commit_capability(previous, task, candidate, method, typed_method=typed_method,
            score_value=experiment["score"] if task.key in POLICY_SLOTS else None,
            regression={"regression_inputs": experiment["inputs"],
                        "regression_outputs": experiment["outputs"]},
            evidence=evidence)

    def _commit_capability(self, previous, task, candidate, method, *, typed_method=False,
                           score_value=None, regression, protected=False, observed_at=None,
                           evidence=None):
        """Shared persistence, not authorization; caller must verify evidence and own transaction."""
        from ..cognition import MODULES
        from ..memory.genome_scope import local_only
        from ..learning.skill_identity import for_adoption

        if typed_method and method not in previous["improvement_method_ids"]:
            raise ValueError("typed_method_not_inherited_at_capability_commit")
        if self.store.get("operational", "daily-protected-training-profile") and not protected:
            raise PermissionError("daily_protected_assessment_required")
        if protected and (not self.store.db.in_transaction or typed_method or not task.key.startswith("experience:")):
            raise PermissionError("daily_protected_commit_invalid")
        executable = candidate["proposed_structure"]
        validate(executable, self.inherited())
        private = protected or local_only(previous)
        skill_id,identity_scope = for_adoption(self.store,task.key,executable,private)
        if protected and self.store.get("skills", skill_id) is not None:
            raise PermissionError("daily_protected_skill_already_registered")
        # Provisional adoption: the skill is registered but is not
        # yet a certified capability, so the generation does not
        # rise here.  Certification (learning/certification.py)
        # raises it once, when the five gates pass.
        generation = previous["generation"]
        graph = {key: list(value) for key, value in previous["cognitive_graph"].items()}
        if any(name not in MODULES for route in graph.values() for name in route):
            raise ValueError("認知機構の接続先が無効です")
        signature = task.features
        from ..learning.typed_method_inventory import carry_validation
        validation = carry_validation(self.store, previous, candidate["experiment_ids"])
        # Only the isolated judge reconstitutes a previously signed transition.
        if observed_at is not None and not protected:
            raise ValueError("observed_transition_requires_protected_replay")
        genome = {**previous, "generation": generation, "created_at": now() if observed_at is None else observed_at,
            "parent_genome_ids": [previous["genome_id"]], "cognitive_graph": graph,
            "inherited_skill_ids": list(dict.fromkeys([*previous["inherited_skill_ids"], skill_id])),
            "improvement_method_ids": list(dict.fromkeys([*previous["improvement_method_ids"], *([method] if method is not None else [])])),
            "learning_policy": (previous["learning_policy"] if typed_method or (protected and method is None) else
                                   {**previous["learning_policy"], signature: method}),
            "validation_results": validation}
        if task.key in POLICY_SLOTS:
            policy, field, _ = POLICY_SLOTS[task.key]
            genome[policy] = {**previous.get(policy, {}), field: skill_id, "evaluated": score_value}
        if private:
            genome["_local_experience"] = True
        genome.pop("genome_id")
        target = digest(genome)
        # Record the canonical act form at adoption, read from the
        # executable pipeline (expanding part calls), so later
        # presentation and same-form judgement never have to parse
        # it back out of the description wording.
        try:
            from ..cognition.learning_flow import skill_form as _skill_form
            _form_acts, _form_source = _skill_form(
                {"description": task.description, "task": task.key,
                 "input_type": task.input_type,
                 "output_type": task.output_type,
                 "executable_representation": executable},
                self.inherited())
        except Exception:
            _form_acts, _form_source = [], "unknown"
        self.store.put("skills", skill_id, {
            "description": task.description,
            "id": skill_id, "task": task.key, "input_type": task.input_type, "output_type": task.output_type,
            "executable_representation": executable, "dependencies": dependencies(executable["ast"]),
            "form_acts": _form_acts, "form_source": _form_source,
            "training_examples": task.training, "evaluation_results": candidate["experiment_ids"],
            **regression,
            "generation_acquired": generation, "local_examples":task.key in BOOLEAN_POLICIES or task.key.startswith("experience:"),
            # Symbol proof adopted it; practical (real-data) use is a
            # separate gate, confirmed by the daily sweep.  Until then
            # the skill is 採用済み・実用未確認, never 実用確認済み.
            "practical_verification": {"status": "unverified"},
            "certification": {"status": "provisional",
                              "generation_counted": False},
            **({"certification_evidence": evidence}
               if evidence else {}),
            **({"_local_experience":True} if private else {}),
            **({"skill_identity_scope":identity_scope} if identity_scope else {}),
        })
        self.store.put("genomes", target, {"genome_id": target, **genome})
        if not self.store.move_genome(previous["genome_id"], target):
            raise RuntimeError("DNAの親世代が更新されています")
        self.store.put("generation_history", target, {
            "previous": previous["genome_id"], "generation": generation, "status": "adopted",
            "transition": "provisional",
            "created_at": genome["created_at"], "candidate": candidate["id"], "skills": [skill_id],
            **({"_local_experience":True} if private else {}),
        })
        self.store.put("evolution_candidates", candidate["id"], {**candidate, "status": "adopted",
                       **({"skill_identity_scope":identity_scope} if identity_scope else {})})
        return generation

    def _archive(self, key, task, program, result, attempts, *, experiment=None, skills=None, diagnostic=None):
        from . import archive_storage as storage

        # A single local transaction keeps incumbent and eviction checks
        # consistent with the scan; no await, sync event, or external access.
        with self.store.transaction():
            persisted = storage.scan(self.store)
            return self._archive_admission(key,task,program,result,attempts,persisted,experiment,skills,diagnostic)

    def _archive_admission(self,key,task,program,result,attempts,persisted,experiment,skills,diagnostic):
        from . import archive_evidence as evidence, archive_morphology as morphology_gate, archive_storage as storage

        def unscored(reason):
            if diagnostic is not None:
                diagnostic.update(status="unscored",reason=reason)
            return None

        if persisted is None:
            return unscored("archive_inventory_limit")
        retained_calls = morphology_gate.RetainedCalls(self.store)
        morphology = morphology_gate.validated_structure(program,skills if skills is not None else retained_calls)
        if morphology is None:
            return unscored("archive_candidate_structure_unverified")
        types = evidence.shape(program)
        history = [entry.comparison for entry in persisted[:72] if entry.quality is not None
                   and evidence.shape(entry.comparison.get("program"))==types]
        structures = [shape for row in history
                      if (shape:=morphology_gate.validated_structure(row.get("program"),retained_calls)) is not None]
        structural_measurement = statistics.fmean(x!=morphology for x in structures) if structures else None
        structural_prior = 1. if structural_measurement is None else None
        structural = structural_prior if structural_measurement is None else structural_measurement
        probe = evidence.measure(self.store,task,program,result,experiment,skills)
        differences = []
        if probe:
            seen = {probe.receipt["experiment"]}
            for row in history:
                marker = row.get("behavior_probe")
                if (row.get("task")!=task.key or not isinstance(marker,dict)
                        or marker.get("oracle")!=probe.receipt["oracle"]):
                    continue  # No need to read another task or oracle's expected values.
                try:
                    historical = evidence.archived(self.store,row)
                except (sqlite3.Error, RecursionError):
                    historical = None
                if historical and historical.receipt["experiment"] not in seen:
                    seen.add(historical.receipt["experiment"])
                    if (value:=evidence.discordance(probe,historical)) is not None:
                        differences.append(value)
        behavioral = statistics.fmean(differences) if differences else None
        novelty = .65*structural + (.35*behavioral if behavioral is not None else 0.)
        efficiency = 1 / (1 + result["steps"] / 8)
        # Separate structural axis from the measured behavioral comparison.
        # Legacy cells have a different axis and quality score; don't silently
        # reinterpret or overwrite them under the new descriptor contract.
        descriptor = [min(3,int(4*x)) for x in [result["score"],1/max(attempts,1),efficiency,structural]]
        cell = digest(["typed_archive",evidence.VERSION,types,descriptor])
        incumbent = next((row for row in persisted if row.key==cell),None)
        quality = .7*result["score"] + .2*efficiency + .1*novelty
        if not result["repeatable"]:
            return novelty
        if incumbent is not None and incumbent.quality is None:
            return unscored("archive_incumbent_unrankable")
        if incumbent is not None and quality<=incumbent.quality:
            return novelty

        fills = len(persisted)+(incumbent is None)
        ranks = {row.key:row.quality for row in persisted if row.quality is not None}
        if fills>storage.CAPACITY and len(ranks)!=len(persisted):
            # Don't discard old unrankable history or reinterpret it as a
            # low-quality victim. The measured learning result is independent.
            return unscored("archive_capacity_unrankable")
        artifact = {"structure":morphology,"behavior":result.get("outputs",[]),"cell":descriptor,
            "descriptor_version":evidence.VERSION,"novelty":novelty,
            "structural_novelty":structural_measurement,"structural_prior":structural_prior,
            "structural_status":"static_comparison" if structures else "unmeasured",
            "comparable_structure_runs":len(structures),"unverified_structure_runs":len(history)-len(structures),
            "behavioral_novelty":behavioral,"behavioral_status":"measured" if differences else "unmeasured",
            "comparable_behavior_runs":len(differences),
            "behavior_probe":probe.receipt if probe else None,
            "quality":quality,"candidate":key,"task":task.key,"program":program}
        if len(canonical(artifact).encode("utf-8"))>storage.ROW_BYTES:
            return unscored("archive_candidate_size_limit")
        self.store.put("archive",cell,artifact)
        if fills>storage.CAPACITY:
            ranks[cell]=quality
            order = [r["id"] for r in self.store.db.execute("SELECT id FROM archive ORDER BY updated DESC,id")]
            for old in sorted(order,key=lambda ident:-ranks[ident])[storage.CAPACITY:]:
                self.store.delete("archive",old)
        return novelty