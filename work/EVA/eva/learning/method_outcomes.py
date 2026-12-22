"""Offline recipe ablation: held-out correctness, preservation, and cost are separate.

This is not a scheduler, adoption criterion, or source of meta-learning labels.
Independent fixtures supply the predeclared outcomes; no model is consulted.
"""
from contextlib import closing
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
import tempfile
from time import perf_counter

from . import POLICY_SLOTS, Task, program, reusable_recipes, structure, synthesize
from .recipe_origin import SKILL_SNAPSHOT, SNAPSHOT, cases, current_skill_origin, inspect, skill_disjoint
from ..dsl import validate
from ..kernel import canonical, digest
from ..laboratory import Laboratory
from ..memory import Store


CAP = 24  # The existing paired acquisition's feature-attempt cap.


@dataclass(frozen=True)
class Study:
    snapshot: str
    protocol_id: str


def _committed_for_method(origin, lineage, method_id, task):
    skill_proof = lineage.get("skill_origin")
    skill_snapshot = origin.get("operational", SKILL_SNAPSHOT + skill_proof, {}) if isinstance(skill_proof, str) else {}
    if not skill_snapshot or digest(skill_snapshot) != skill_proof:
        return False
    skill_id = skill_snapshot.get("id")
    saved = origin.get("skills", skill_id, {}) if isinstance(skill_id, str) else {}
    generation = saved.get("generation_acquired")
    if (not saved or type(generation) is not int or saved.get("task") != lineage.get("adopted_task")
            or digest(saved.get("executable_representation")) != skill_snapshot.get("program_hash")
            or lineage.get("experiment") not in saved.get("evaluation_results", ())):
        return False
    # Bind source recipe to the policy method of the actual committed
    # generation; changing an improvement-method display row is insufficient.
    for genome_id, row in origin.rows("generation_history", 8, generation=generation, status="adopted"):
        recorded = origin.get("genomes", genome_id, {})
        if skill_id in row.get("skills", ()) and recorded.get("learning_policy", {}).get(task.features) == method_id:
            return True
    return False


def _verified_regression(origin, skill, lineage, target_inputs):
    # The skill row is editable metadata, not the independent evaluation.
    # Replay exactly the old worker's sealed inputs/outputs, with no target
    # cases inserted later even if the independently learned program agrees.
    experiment = lineage.get("experiment")
    if not isinstance(experiment, str) or experiment not in skill.get("evaluation_results", ()):
        raise ValueError("method_outcome_unverified_preservation_cases")
    measured = origin.get("experiments", experiment, {})
    seal = origin.get("operational", "isolated-learning-check:" + experiment, {})
    inputs, outputs = measured.get("inputs"), measured.get("outputs")
    if (not isinstance(inputs, list) or not isinstance(outputs, list) or not inputs
            or len(inputs) != len(outputs) or measured.get("error") is not None
            or any(measured.get(key) is not True for key in
                   ("independent_replay", "repeatable", "all_examples_matched", "passed"))
            or seal.get("experiment_hash") != digest(measured)
            or seal.get("program_hash") != lineage["program_hash"]
            or canonical(inputs) != canonical(skill.get("regression_inputs"))
            or canonical(outputs) != canonical(skill.get("regression_outputs"))):
        raise ValueError("method_outcome_unverified_preservation_cases")
    old_cases = list(zip(inputs, outputs))
    if cases(lineage["input_type"], old_cases) & target_inputs:
        raise ValueError("method_outcome_preservation_target_overlap")
    return old_cases


def freeze(origin, tasks, method_ids):
    """Bind exact typed problems, ancestry, seeds, budget and oracle before search.

    The caller supplies independently authored task labels. This function can
    verify their split and bind their content, not vouch for their authorship.
    """
    tasks = deepcopy(tuple(tasks))
    method_ids = tuple(method_ids)
    if (not 2 <= len(tasks) <= 8 or len({task.key for task in tasks}) != len(tasks)
            or not 1 <= len(method_ids) <= 8 or len(set(method_ids)) != len(method_ids)):
        raise ValueError("invalid_method_outcome_scope")
    target_inputs = set()
    for task in tasks:
        task.validate()
        if task.key in POLICY_SLOTS or task.key.startswith("telemetry:"):
            raise ValueError("method_outcome_not_for_live_policy")
        inputs = cases(task.input_type, task.training + task.holdout)
        if inputs & target_inputs:
            raise ValueError("method_outcome_reused_target_input")
        target_inputs.update(inputs)
    genome = origin.genome()
    methods = {key: origin.get("improvement_methods", key, {}) for key in method_ids}
    if any(key not in genome["improvement_method_ids"] or not row.get("recipes")
           or key != digest([row.get("features"), row.get("strategy")])
           for key, row in methods.items()):
        raise ValueError("method_outcome_requires_adopted_method")
    if not 1 <= len(genome["inherited_skill_ids"]) < 24:
        raise ValueError("method_outcome_requires_room_for_shadow_program")
    inventory = []
    # Match current acquisition availability, but test all stored skills for
    # preservation. Requiring provenance is a study eligibility check only.
    for key in genome["inherited_skill_ids"]:
        skill = origin.get("skills", key, {})
        lineage, proof = current_skill_origin(origin, key)
        if (not lineage or not skill_disjoint(origin, key, proof, target_inputs)
                or not skill.get("regression_inputs") or
                len(skill["regression_inputs"]) != len(skill.get("regression_outputs", ()))):
            raise ValueError("method_outcome_unverified_or_exposed_prior_skill")
        regression = _verified_regression(origin, skill, lineage, target_inputs)
        inventory.append([key, skill["task"], skill["executable_representation"], regression, proof])
    skills = {key: executable for key, task, executable, _, _ in inventory
              if not task.startswith("telemetry:")}
    designs = []
    for task in tasks:
        eligible = {}
        for method_id, row in methods.items():
            if row["features"] != task.features:
                continue
            for item in row["recipes"]:
                ast = item["ast"]
                status, proof = inspect(origin, task, ast)
                if status != "disjoint":
                    continue
                lineage = origin.get("operational", SNAPSHOT + proof)
                # Require a recipe actually from this method and an input split
                # unused even as an earlier training (not only holdout) case.
                if (lineage.get("adopted_task") == item["task"] and _committed_for_method(origin, lineage, method_id, task) and
                        not target_inputs.intersection(lineage["exposed"])):
                    eligible.setdefault(digest(ast), [ast, proof, method_id])
        seeds = [eligible[digest(ast)] for ast in reusable_recipes(origin, task, skills)
                 if digest(ast) in eligible]
        designs.append({"task": asdict(task), "seeds": seeds})
    if not any(d["seeds"] for d in designs):
        raise ValueError("method_outcome_no_usable_adopted_recipe")
    protocol = {"version": 1, "strategy": "compose", "search_cap": CAP, "genome": genome["genome_id"],
                "identity": origin.identity()["id"], "method_ids": method_ids, "inventory": inventory,
                "designs": designs}
    return Study(canonical(protocol), digest(protocol))


def _equal(observed, expected):
    if type(observed) in (int, float) and type(expected) in (int, float):
        return math.isclose(observed, expected, rel_tol=1e-10, abs_tol=1e-9)
    return type(observed) is type(expected) and observed == expected


async def _run_checked(lab, executable, holdout, skills, *, source_check=None, witness=None, subcheck=-1):
    guarded = {"source_check":source_check} if source_check is not None else {}
    receipt, result = await lab.evaluate(executable, holdout, skills, local_examples=True,
                                         independent_replay=True, **guarded)
    if source_check is not None:
        source_check()
    data = lab.store.get("operational", "isolated-learning-check:" + receipt)
    if (result["error"] is not None or not result["repeatable"] or not result["independent_replay"]
            or len(result["outputs"]) != len(holdout)
            or data != {"experiment_hash": digest(result), "program_hash": digest(executable),
                        "skills_hash": digest(skills)}):
        return {"status": "not_reproduced", "comparison_receipt": None, "exact_matches": None}
    exact=sum(_equal(actual, expected) for actual, (_, expected) in zip(result["outputs"], holdout))
    if witness is not None:
        with source_check.transaction():
            witness(subcheck,receipt,data,result,exact)
    return {"status": "reproduced", "comparison_receipt": digest([receipt, data]),
            "exact_matches": exact,
            "interpreter_steps": result["steps"]}


async def _arm(lab, selections, task, search_skills, inventory, *, source_check=None, witness=None):
    if source_check is not None:
        source_check()
    guarded = {"source_check":source_check} if source_check is not None else {}
    if selections["candidate"] is None:
        return {"status": "no_candidate", "program_hash": None, "exact_matches": 0,
                "comparison_receipt": None, "preservation": None}
    candidate = selections["candidate"]
    checked = await _run_checked(lab, candidate, task.holdout, search_skills, **guarded, witness=witness)
    # Re-run unchanged inherited implementations with the proposal present.
    # This checks regression over the stored oracle, not adoption/invocation by EVA.
    regression_skills = {key: expr for key, _, expr, _, _ in inventory}
    shadow_id = "offline:" + digest(candidate)
    regression_skills[shadow_id] = candidate
    passed, count = 0, 0
    recorded = []
    for ordinal, (key, _, expr, regression, _) in enumerate(inventory):
        check = await _run_checked(lab, expr, regression, regression_skills, **guarded,
                                  witness=witness, subcheck=ordinal)
        passed += check["exact_matches"] or 0
        count += len(regression)
        recorded.append(check["comparison_receipt"])
    return {**checked, "program_hash": digest(candidate),
            "program_structure": structure(candidate["ast"]),
            "preservation": {"matches": passed, "total": count, "receipt_hash": digest(recorded),
                             "status": "pass" if count and count == passed else "failed_or_unmeasured"}}


async def compare(origin, study):
    """Execute the production training-only synthesizer and real isolated evaluator.

    Keep all temporary experiments on a fresh, private offline database. No
    external final result, method switch, training input store, or result row is
    accepted as an authority, and nothing is written to the source EVA.
    """
    if not isinstance(study, Study) or digest(json.loads(study.snapshot)) != study.protocol_id:
        raise ValueError("method_outcome_protocol_changed")
    plan = json.loads(study.snapshot)
    tasks = [Task(**record["task"]) for record in plan["designs"]]
    if freeze(origin, tasks, plan["method_ids"]) != study:
        raise ValueError("method_outcome_source_changed")
    inventory = plan["inventory"]
    skills = {key: expr for key, owner, expr, _, _ in inventory if not owner.startswith("telemetry:")}
    results = []
    # Complete the selection in both arms for all tasks before a holdout is run.
    designs = []
    for task, design in zip(tasks, plan["designs"]):
        cases_ = []
        for seeds in ((), tuple(seed[0] for seed in design["seeds"])):
            for ast in seeds:
                validate({**program(task, ast), "output_type": ast["type"]}, skills)
            start = perf_counter()
            candidates, attempts = synthesize(replace(task, holdout=[]), skills, plan["strategy"], CAP, seeds)
            accepted = candidates[0]["program"] if candidates else None
            cases_.append({"feature_attempts": attempts, "search_seconds": perf_counter() - start,
                           "candidate": accepted,
                           "selected_seed": digest(candidates[0]["recipe"])
                               if candidates and candidates[0].get("recipe") in seeds else None})
        designs.append(cases_)
    with tempfile.TemporaryDirectory(prefix="eva-offline-method-") as tmp:
        directory = Path(tmp)
        with closing(Store(directory / "receipt.db")) as receipt_store:
            lab = Laboratory(receipt_store, directory / "lab")
            for task, design, (baseline, seeded) in zip(tasks, plan["designs"], designs):
                arms = []
                # Both arms are run even if the normal gate supplies no seed.
                for chosen in (baseline, seeded):
                    result = await _arm(lab, chosen, task, skills, inventory)
                    arms.append({**result, "feature_attempts": chosen["feature_attempts"],
                                 "search_seconds": chosen["search_seconds"], "selected_seed": chosen["selected_seed"]})
                base, inherited = arms
                comparable = all(arm["status"] == "reproduced" and arm["preservation"]["status"] == "pass" for arm in arms)
                results.append({"task": task.key, "type_shape": task.features, "oracle_cases": len(task.holdout),
                                "oracle_hash": digest(task.holdout),
                                "recipe_status": "available" if design["seeds"] else "no_verified_same_shape_recipe",
                                "seed_origins": [r[1] for r in design["seeds"]],
                                "baseline": base, "with_method": inherited,
                                "heldout_delta": inherited["exact_matches"] - base["exact_matches"] if comparable else None,
                                "attempt_savings": baseline["feature_attempts"] - seeded["feature_attempts"],
                                "evaluated_preservation": comparable})
    return {"scope": "offline_synthetic_method_ablation", "protocol_id": study.protocol_id,
            "feature_attempt_cap_per_arm": CAP, "results": results, "live_adoption_allowed": False}
