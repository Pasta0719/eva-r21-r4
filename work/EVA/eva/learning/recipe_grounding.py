"""Admission evidence for recipe seeds; never an independent held-out outcome."""
from dataclasses import replace
from math import isclose

from ..dsl import typecheck
from ..kernel import digest
from . import BOOLEAN_POLICIES, input_signature, policy_sample, reusable_recipes, strategy_inputs
from .recipe_origin import SNAPSHOT, _skill_snapshot, cases, current_skill_origin, inspect
from .skill_identity import verified_registration

FIT_CAP = 12
MIN_DISTINCT = 8
MAX_FOLD = 8
SOFT_FAILURE = (AttributeError, KeyError, TypeError, ValueError, ArithmeticError)


def _capable(store, task, ast, available, dependencies):
    state, proof = inspect(store, task, ast)
    if state != "disjoint":
        return None
    origin = store.get("operational", SNAPSHOT+proof)
    saved_proof = origin.get("skill_origin")
    if type(saved_proof) is not str:
        return None
    snapshot = store.get("operational", "skill-origin-snapshot:"+saved_proof, {})
    source_skill = snapshot.get("id")
    if type(source_skill) is not str or _skill_snapshot(store, source_skill, saved_proof) != snapshot:
        return None
    exp = origin.get("experiment")
    if type(exp) is not str:
        return None
    result = store.get("experiments", exp, {})
    seal = store.get("operational", "isolated-learning-check:"+exp, {})
    skill=store.get("skills",source_skill,{})
    from ..memory.genome_scope import local_only
    if (origin.get("adopted_task") != snapshot.get("adopted_task") or snapshot.get("experiment") != exp
            or not verified_registration(skill,snapshot["adopted_task"],source_skill)
            or (skill.get("_local_experience") is True and not local_only(store.genome()))
            or snapshot.get("complete") is not True or snapshot.get("capped")
            or seal.get("archive_task") != snapshot["adopted_task"]
            or seal.get("program_hash") != snapshot.get("program_hash")
            or seal.get("experiment_hash") != digest(result) or result.get("repeatable") is not True
            or result.get("independent_replay") is not True or result.get("passed") is not True
            or result.get("all_examples_matched") is not True):
        return None
    # A recipe is fixed; newly supplied evidence must not simply repeat its
    # or its dependencies' earlier observed examples.
    seen = cases(task.input_type, task.training)
    if seen.intersection(origin["exposed"]):
        return None
    calls = []
    for key in dependencies(ast):
        parent, tag = current_skill_origin(store, key)
        if (not parent or parent.get("program_hash") != digest(available[key])
                or parent.get("complete") is not True or parent.get("capped")
                or seen.intersection(parent["exposed"])):
            return None
        calls.append((key, tag))
    return (proof, tuple(calls))


def _verified_gate(store, receipt):
    slot = "policy:recipe_use"
    key = receipt.get("skill_id")
    if type(key) is not str:
        return False
    skill = store.get("skills", key, {})
    if not verified_registration(skill,slot,key):
        return False
    proof, = skill.get("evaluation_results", [])
    measured = store.get("experiments",proof,{})
    seal = store.get("operational","isolated-learning-check:"+proof,{})
    return (seal.get("experiment_hash") == digest(measured)
            and seal.get("program_hash") == digest(skill["executable_representation"])
            and measured.get("repeatable") is True and measured.get("independent_replay") is True
            and measured.get("passed") is True and measured.get("all_examples_matched") is True)


def prepare(store, training, available, dependencies):
    """Return a separate policy intent and one proven seed, with no holdout read."""
    if training.holdout:
        raise ValueError("recipe admission input must be training only")
    if training.key in BOOLEAN_POLICIES:
        return None, None, {"slot": "policy:recipe_use", "status": "protected_method_evaluation",
                            "grounding": "not_requested"}
    try:
        inventory = reusable_recipes(store, training, available)
    except SOFT_FAILURE:
        inventory = ()
    # The policy can request a comparison, not validate a recipe.
    feature = strategy_inputs(training, bool(inventory), False)
    try:
        decision, receipt = policy_sample(store, "policy:recipe_use", feature, 0.)
    except SOFT_FAILURE:
        decision, receipt = 0., {"slot": "policy:recipe_use", "status": "fallback", "reason": "malformed_policy"}
    if receipt.get("status") != "evaluated" or type(decision) not in (int,float) or decision != 1.:
        return None, None, {**receipt, "grounding": "not_requested", "seeded_search": False}
    try:
        valid_gate = _verified_gate(store,receipt)
    except SOFT_FAILURE:
        valid_gate = False
    if not valid_gate:
        return None, None, {**receipt,"grounding":"unverified_policy","seeded_search":False}
    checked = None
    for ast in inventory:
        try:
            proof = _capable(store, training, ast, available, dependencies)
        except SOFT_FAILURE:
            continue
        if proof is not None:
            checked = (ast, proof)
            break
    if checked is None:
        return None, None, {**receipt, "grounding": "insufficient_provenance", "seeded_search": False}
    recipe, proof = checked
    return recipe, proof, {**receipt, "grounding": "unmeasured", "seeded_search": False}


def current_authority(store, training, recipe, proof, policy, available, dependencies):
    """Recheck only the frozen authorization/evidence, not its alternate."""
    try:
        return (_verified_gate(store,policy)
                and _capable(store,training,recipe,available,dependencies) == proof)
    except SOFT_FAILURE:
        return False


def folds(task):
    if task.holdout:
        raise ValueError("recipe admission input must be training only")
    unique = {}
    for x,y in task.training:
        key = digest(input_signature(x))
        if key in unique and unique[key][1] != y:
            return ()
        unique.setdefault(key,(x,y))
    if len(unique) < MIN_DISTINCT:
        return ()
    ordered = [unique[k] for k in sorted(unique)[:2*MAX_FOLD]]
    return ordered[::2], ordered[1::2]


def _match(result, expected, kind):
    if type(result) is not dict or "error" in result or type(result.get("outputs")) is not list:
        return None
    actual = result["outputs"]
    if len(actual) != len(expected) or any(not typecheck(x,kind) for x in actual):
        return None
    return all(isclose(x,y,rel_tol=1e-10,abs_tol=1e-9) if kind == "num" else x == y
               for x,y in zip(actual,expected))


async def contrast(training, available, strategy, recipe, trace, *, fit, check, ready):
    """Two cross-checks restricted to visible training; no new unboxed execution."""
    split = folds(training)
    if not split:
        return {**trace,"grounding":"insufficient_distinct_training"}
    measurements = []
    worker_calls = 0
    for example, probe in (split, split[::-1]):
        if not ready():
            break
        fit_task = replace(training, training=example)
        ref, seeded, n0, n1 = (), (), None, None
        try:
            ref, n0 = await fit(fit_task, available, strategy, FIT_CAP, ())
            if ready():
                seeded, n1 = await fit(fit_task, available, strategy, FIT_CAP, (recipe,))
        except SOFT_FAILURE:
            # This optional check may abstain; it does not turn a failed fit
            # into evidence or prevent the original unseeded learning attempt.
            pass
        status = "inconclusive"
        if ref and seeded and ready():
            try:
                reference, candidate = await check([ref[0]["program"],seeded[0]["program"]],
                                                    [x for x,_ in probe],available)
                worker_calls += 1
            except (*SOFT_FAILURE, RuntimeError, TimeoutError):
                # Worker cancellation is not swallowed. Missing/unexecuted proof
                # cannot label either method's correctness.
                worker_calls += 1
            else:
                expected = [y for _,y in probe]
                old = _match(reference,expected,training.output_type)
                new = _match(candidate,expected,training.output_type)
                if old is not None and new is not None:
                    if old and not new:
                        status = "correctness_harm"
                    elif not new:
                        status = "not_exact"
                    elif seeded[0].get("recipe") != recipe:
                        status = "no_recipe_contribution"
                    elif not old:
                        status = "correctness_benefit"
                    elif n1 < n0:
                        status = "exact_fewer_attempts"
                    elif n1 > n0:
                        status = "exact_more_attempts"
                    else:
                        status = "indistinguishable"
        measurements.append({"status":status,"incumbent_attempts":n0,"seeded_attempts":n1,
                             "fit_examples":len(example),"probe_examples":len(probe)})
    authority = ready()
    admitted = (len(measurements) == 2 and authority
                and all(m["status"] in {"correctness_benefit","exact_fewer_attempts"} for m in measurements))
    status = "supported" if admitted else "inconclusive" if authority else "authority_unavailable"
    return {**trace,"grounding":status,
            "strategy":strategy,"admission_fit_cap_per_arm":FIT_CAP,"admission_worker_calls":worker_calls,
            "training_checks":measurements}


def replay_eligibility(store, task, recipe, admitted):
    """Protected validation boundary (never called before intent/choice freeze)."""
    proof, calls = admitted
    try:
        state, current = inspect(store,task,recipe)
        if state == "overlap":
            return "overlap"
        if state != "disjoint" or current != proof:
            return "unverified"
        held = cases(task.input_type,task.holdout)
        for key,tag in calls:
            parent, active = current_skill_origin(store,key)
            if not parent or active != tag or parent.get("complete") is not True or parent.get("capped"):
                return "unverified"
            if held.intersection(parent["exposed"]):
                return "overlap"
    except SOFT_FAILURE:
        return "unverified"
    return "eligible"
