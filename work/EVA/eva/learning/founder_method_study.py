"""Detached, versioned measurement freeze for the first no-recipe study."""
from dataclasses import asdict, dataclass

from ..kernel import canonical, digest
from ..laboratory.guarded_input import TransactionalInput
from . import Task
from .method_lifecycle import _active, _hex, visible_training_fingerprint
from .method_outcomes import CAP, cases, _verified_regression
from .ordinary_setback_inventory import verified_inventory
from .proposal_worker_protocol import PLAN_LIMIT
from .recipe_origin import current_skill_origin, skill_disjoint

DOMAIN = "eva-founder-method-measurement/1"


@dataclass(frozen=True)
class FrozenFounderStudy:
    snapshot: str
    protocol_id: str


def freeze(store, seal, selected_plan, tasks, *, approved_documents, cohort_sha256,
           source_witnesses, founder_training, source_check, wall_seconds):
    """Pin corroborated origin and independently admitted labelled partitions.

    The caller authenticates evaluator/custody, supplies the verified source
    reader and retains the actual tasks privately. This helper is not a grant.
    """
    if (not isinstance(source_check, TransactionalInput) or not _hex(cohort_sha256) or
            type(wall_seconds) is not int or not 1 <= wall_seconds <= 90 or
            type(tasks) not in (tuple,list) or not 2 <= len(tasks) <= 8 or
            type(source_witnesses) is not tuple or len(source_witnesses) != len(tasks)
            or not all(_hex(w) for w in source_witnesses)
            or len(set(source_witnesses)) != len(source_witnesses)):
        raise PermissionError("founder_study_requires_frozen_sources")

    with source_check.transaction(), store.transaction():
        source_check()
        origin = verified_inventory(store, seal, approved_documents=approved_documents)
        if (origin is None or type(selected_plan) is not dict or
                canonical(selected_plan) not in {canonical(p) for p in origin["plans"]}):
            raise PermissionError("founder_study_unverified_plan")

        selected_shape = origin["type_shape"]
        target_inputs = set()
        keys = set()
        for task in tasks:
            if (type(task) is not Task or not task.key.startswith("experience:") or
                    task.key in keys or f"{task.input_type}>{task.output_type}" != selected_shape):
                raise PermissionError("founder_study_task_domain_mismatch")
            task.validate()
            keys.add(task.key)
            inputs = cases(task.input_type, task.training + task.holdout)
            if len(inputs) != len(task.training) + len(task.holdout) or inputs & target_inputs:
                raise PermissionError("founder_study_duplicate_cases")
            target_inputs.update(inputs)

        seal_row = store.get("operational",seal,{})
        input_type, output_type = selected_shape.split(">")
        if visible_training_fingerprint(input_type, output_type, founder_training) != origin["visible_training_sha256"]:
            raise PermissionError("founder_study_training_origin_changed")
        measured = cases(input_type, founder_training)
        for ref in seal_row["candidate_proofs"]:
            proof = store.get("operational",ref,{})
            original = store.get("experiments",proof["experiment"],{})
            measured.update(cases(selected_plan["input_type"],zip(original["inputs"],original["expected"])))
        if measured & target_inputs:
            raise PermissionError("founder_study_prior_observation_overlap")

        genome = store.genome()
        methods = genome.get("improvement_method_ids")
        if (type(methods) is not list or len(methods) > 128 or _active(store,genome) is not None or
                any(not _hex(key) or store.get("improvement_methods",key,{}).get("recipes") for key in methods)):
            raise PermissionError("founder_study_not_initial_no_recipe_repertoire")
        inherited = genome.get("inherited_skill_ids")
        if type(inherited) is not list or len(inherited) >= 24:
            raise PermissionError("founder_study_inheritance_out_of_scope")
        preserve = []
        for key in inherited:
            skill = store.get("skills",key,{})
            lineage, proof = current_skill_origin(store,key)
            if not lineage or not skill_disjoint(store,key,proof,target_inputs):
                raise PermissionError("founder_study_regression_unverified")
            regression = _verified_regression(store,skill,lineage,target_inputs)
            preserve.append([key,digest(skill["executable_representation"]),digest(regression),proof])
        snapshot = {
            "version":DOMAIN,"owner":origin["owner"],"parent":origin["parent"],"epoch":origin["epoch"],
            "source_catalog_sha256":digest(approved_documents),"setback_sha256":origin["seal_sha256"],
            "visible_training_sha256":origin["visible_training_sha256"],
            "typed_plan_sha256":digest(selected_plan),"inventory_sha256":origin["plan_inventory_sha256"],
            "cohort_sha256":cohort_sha256,"task_sha256":[digest(asdict(task)) for task in tasks],
            "witnesses":source_witnesses,"wall_seconds":wall_seconds,
            "incumbent":{"kind":"ordinary_unseeded_search","feature_attempt_limit":CAP,
                         "skills":inherited,"recipes":[]},
            "selected":{"kind":"bounded_typed_proposal","frontier_limit":PLAN_LIMIT},
            "regression":{"status":"required" if preserve else "not_applicable_empty_repertoire",
                          "commitments":preserve},
            "adoption_allowed":False,"teacher_evidence":False,
        }
        source_check()
        return FrozenFounderStudy(canonical(snapshot),digest(snapshot))


def verify(frozen, *args, **kwargs):
    """Refuse on any changed source/receipt/genome/plan/budget or invalid input."""
    if type(frozen) is not FrozenFounderStudy:
        return False
    try:
        return freeze(*args, **kwargs) == frozen
    except (AttributeError, KeyError, PermissionError, TypeError, ValueError, ArithmeticError):
        return False


async def observe(frozen, origin, seal, selected_plan, tasks, **contract):
    """Execute two native arms, with no authorization or final verdict.

    The incumbent and selected worker have distinct intrinsic search budgets
    and grammar. A shared per-worker cap therefore does not imply cost matching.
    """
    import json
    from contextlib import closing
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from ..laboratory import Laboratory
    from ..laboratory.guarded_input import bound_source
    from ..memory import Store
    from .composition_probe import TrainingProblem
    from .composition_worker import MAX_TIMEOUT, search_worker, train_plan_worker
    from .method_outcomes import _arm

    tasks = tuple(Task(**json.loads(canonical(asdict(task)))) for task in tasks)
    selected = json.loads(canonical(selected_plan))
    source_check = contract["source_check"]

    def current():
        if not verify(frozen, origin, seal, selected, tasks, **contract):
            raise PermissionError("founder_study_source_changed")

    guarded = bound_source(current, source_check.transaction)
    current()
    scope = json.loads(frozen.snapshot)
    inventory = []
    for key, executable_hash, regression_hash, proof in scope["regression"]["commitments"]:
        skill = origin.get("skills",key,{})
        expr = skill["executable_representation"]
        regression = list(zip(skill["regression_inputs"],skill["regression_outputs"]))
        if digest(expr) != executable_hash or digest(regression) != regression_hash:
            raise PermissionError("founder_study_regression_changed")
        inventory.append([key,skill["task"],expr,regression,proof])
    skills = {key:expr for key,task,expr,_,_ in inventory if not task.startswith("telemetry:")}
    timeout = min(MAX_TIMEOUT,scope["wall_seconds"])
    measurements = []
    for task in tasks:
        current()
        problem = TrainingProblem("", "", task.input_type,task.output_type,tuple(task.training))
        incumbent = await search_worker(problem, skills, (), source_check=guarded, timeout=timeout)
        alternate = await train_plan_worker(problem,selected,source_check=guarded,timeout=timeout)
        if alternate["training"]["plan_sha256"] != scope["typed_plan_sha256"]:
            raise PermissionError("founder_study_worker_plan_changed")
        measurements.append((incumbent["arms"][0],alternate["training"]))
    current()  # No oracle inputs to any training child, including later groups.
    results = []
    with TemporaryDirectory(prefix="eva-founder-native-observe-") as scratch:
        root = Path(scratch)
        with closing(Store(root/"measure.sqlite")) as temporary:
            lab = Laboratory(temporary,root/"lab")
            for group,(task,(baseline,challenger)) in enumerate(zip(tasks,measurements)):
                winner = challenger["winner"]
                base = await _arm(lab,baseline,task,skills,inventory,source_check=guarded)
                tested = await _arm(lab,{"candidate":winner["program"] if winner else None},task,{},
                                    inventory,source_check=guarded)
                for arm in (base,tested):
                    if not inventory:
                        arm["preservation"] = {
                            "matches":None,"total":0,"receipt_hash":None,
                            "status":"not_applicable_empty_repertoire",
                        }
                results.append({
                    "case_group":group, "holdout_cases":len(task.holdout),
                    "baseline":base, "selected":tested,
                    "paired_exact_delta":(tested["exact_matches"]-base["exact_matches"]
                        if tested["status"] == base["status"] == "reproduced" else None),
                    "baseline_training_cost":{k:baseline[k] for k in ("feature_attempts","dsl_calls","elapsed_search_s")},
                    "selected_training_cost":{k:challenger[k] for k in ("attempts","dsl_calls","elapsed_search_s")},
                })
    current()
    return {"scope":"private_native_no_recipe_observation/1","study_protocol_id":frozen.protocol_id,
            "training_worker_wall_cap_seconds":timeout,"budget_matched":False,"comparison_has_final_verdict":False,
            "adoption_allowed":False,"teacher_evidence":False,"results":results}
