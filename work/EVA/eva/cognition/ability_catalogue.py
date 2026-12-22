"""Read-only skill menu for an actual set of calculation operand types.

A type match is not a claim of task applicability. The ordinary compiler and
worker still enforce operand provenance, types, step limits, and isolation.
"""
from ..dsl import SIGNATURES, TYPES, validate
from ..learning.skill_identity import verified_registration
from .session_calculation import MAP_OPERATIONS


def _typed_closure(types):
    types = set(types) & TYPES
    while True:
        extended = types | {
            result for operands, result in (*SIGNATURES.values(), *MAP_OPERATIONS.values())
            if all(t in types for t in operands)
        }
        if extended == types:
            return types
        types = extended


def _metadata(store, key):
    skill = store.get("skills", key, {})
    if type(skill) is not dict:
        return None
    task = skill.get("task")
    if (type(task) is not str or task.startswith(("policy:", "telemetry:"))
            or not verified_registration(skill, task, key)):
        return None
    proc = skill["executable_representation"]
    pair = skill.get("input_type"), skill.get("output_type")
    if any(type(t) is not str or t not in TYPES for t in pair):
        return None
    if pair != (proc.get("input_type"), proc.get("output_type")):
        return None
    dependencies, evidence = skill.get("dependencies"), skill.get("evaluation_results")
    if (type(dependencies) is not list or any(type(s) is not str for s in dependencies)
            or type(evidence) is not list or not evidence or any(type(e) is not str for e in evidence)):
        return None
    description = skill.get("description")
    return ({"id":key, "description":description if type(description) is str and description else task,
             "input_type":pair[0], "output_type":pair[1],
             "dependencies":tuple(dependencies), "evaluation_refs":tuple(evidence),
             "applicability":"typed_operand_and_reachable_dependencies; unseen_validity_not_inferred"},
            proc)


def for_operands(store, types, *, limit=10):
    """Take a bounded menu after checking applicability, not before."""
    if type(limit) is not int or not 1 <= limit <= 10:
        raise ValueError("capability_menu_limit")
    ids = tuple(store.genome()["inherited_skill_ids"])
    from ..evolution import dependencies as actual_dependencies

    metadata, programs = {}, {}
    for key in reversed(ids):
        checked = _metadata(store, key)
        if checked is None:
            continue
        row, program = checked
        # Reconstruct typed dependencies only after the bounded DSL validator
        # has verified the complete reachable program in the selection loop.
        metadata[key], programs[key] = row, program
    available = list(metadata.values())
    known = _typed_closure(types)
    result = []
    while available and len(result) < limit:
        selected = next((n for n, row in enumerate(available) if row["input_type"] in known), None)
        if selected is None:
            break
        row = available.pop(selected)
        try:
            program = programs[row["id"]]
            validate(program, programs)
            pending, checked = [row["id"]], set()
            while pending:
                key = pending.pop()
                if key in checked:
                    continue
                checked.add(key)
                linked = tuple(actual_dependencies(programs[key]["ast"]))
                if linked != metadata[key]["dependencies"]:
                    raise ValueError("skill_dependency_mismatch")
                pending.extend(linked)
        except (ValueError, TypeError, KeyError):
            continue
        result.append(row)
        known = _typed_closure(known | {row["output_type"]})
    return result
