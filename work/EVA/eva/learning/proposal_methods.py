"""Detached, data-only plans that compose *proposal operators*, not task answers.

The existing scalar/list DSL evaluates a proposed solution. It has no type for
a search frontier. This bounded planner adds that type only here, reusing the
existing DSL's operations and validation for every emitted candidate. It has
no task rows, holdout, provider, Store, executor, or selection/install path.
"""
from collections import deque
from dataclasses import dataclass

from ..dsl import SIGNATURES, TYPES, node, validate
from ..first_alternate_wire import MAX_STAGES, MAX_PLANS, STAGE_ROLES
from ..kernel import canonical


MAX_PLANNING_STATES = 1024
MAX_FRONTIER = 96
ROLE = "candidate_generation"
UNARY = tuple(sorted((op, params[0], result) for op, (params, result) in SIGNATURES.items()
                     if len(params) == 1))
ITEMS = {"nums": "num", "texts": "text"}
SEQUENCES = {item: seq for seq, item in ITEMS.items()}


@dataclass(frozen=True)
class Shape:
    scope: str
    kind: str
    focused: bool = False


def _names(values):
    if type(values) not in (tuple, list, frozenset, set) or len(values) > len(STAGE_ROLES):
        raise ValueError("proposal_method_roles")
    if any(type(x) is not str or x not in STAGE_ROLES for x in values):
        raise ValueError("proposal_method_roles")
    return frozenset(values)


def _types(ins, outs):
    if type(ins) is not str or type(outs) is not str or ins not in TYPES or outs not in TYPES:
        raise ValueError("proposal_method_types")


def _transitions(shape):
    unary = {out for _, ins, out in UNARY if ins == shape.kind}
    if shape.scope == "whole":
        for target in sorted(unary):
            yield "whole_unary", Shape("whole", target, shape.focused)
        if not shape.focused and shape.kind in ITEMS:
            yield "element_scope", Shape("element", ITEMS[shape.kind], True)
    else:
        for target in sorted(unary & SEQUENCES.keys()):
            yield "element_unary", Shape("element", target, True)
        yield "element_lift", Shape("whole", SEQUENCES[shape.kind], True)


def propose(input_type, output_type, *, available=STAGE_ROLES, require=()):
    """Compose compatible operators from a capability inventory, then abstain.

    The caller may supply only an inventory of known proposal operations, not
    an input/output table or executable. It is not a trust or adoption signal.
    Competing transformation sequences are preserved, not scored here.
    """
    _types(input_type, output_type)
    enabled, required = _names(available), _names(require)
    if not required <= enabled:
        return ()
    queue = deque([(Shape("whole", input_type), (), frozenset())])
    plans = []
    for _ in range(MAX_PLANNING_STATES):
        if not queue or len(plans) >= MAX_PLANS:
            break
        shape, path, used = queue.popleft()
        if (shape.scope == "whole" and shape.kind == output_type and required <= used
                and len(path) >= 2 and len(used - {"element_scope"}) >= 2):
            plans.append({"version": 1, "role": ROLE, "input_type": input_type, "output_type": output_type,
                          "stages": [{"op": op, "kind": kind} for op, kind in path]})
        if len(path) < MAX_STAGES:
            for operation, target in _transitions(shape):
                if operation in enabled:
                    queue.append((target, (*path, (operation, target.kind)), used | {operation}))
    return tuple(plans)


def _decode(plan, available):
    if (type(plan) is not dict or set(plan) != {"version", "role", "input_type", "output_type", "stages"}
            or type(plan["version"]) is not int or plan["version"] != 1
            or type(plan["role"]) is not str or plan["role"] != ROLE
            or type(plan["stages"]) is not list or not 2 <= len(plan["stages"]) <= MAX_STAGES):
        raise ValueError("proposal_method_schema")
    ins, outs = plan["input_type"], plan["output_type"]
    _types(ins, outs)
    enabled = _names(available)
    state = Shape("whole", ins)
    stages = []
    for row in plan["stages"]:
        if (type(row) is not dict or set(row) != {"op", "kind"} or type(row["op"]) is not str
                or type(row["kind"]) is not str or row["op"] not in enabled):
            raise ValueError("proposal_method_stage")
        successor = next(((op, s) for op, s in _transitions(state)
                          if op == row["op"] and s.kind == row["kind"]), None)
        if successor is None:
            raise ValueError("proposal_method_type_mismatch")
        operation, state = successor
        stages.append((operation, state.kind))
    if (state.scope != "whole" or state.kind != outs
            or len({op for op, _ in stages} - {"element_scope"}) < 2):
        raise ValueError("proposal_method_output")
    return ins, outs, stages


def _expand(anchor, expr, operation, expected):
    if operation == "element_scope":
        yield expr, node("item", expected)
    elif operation == "element_lift":
        yield None, node("map", expected, anchor, expr)
    else:
        for op, source, target in UNARY:
            if source == expr["type"] and target == expected:
                yield anchor, node(op, target, expr)


def generate(plan, *, available=STAGE_ROLES, limit=MAX_FRONTIER):
    """Expand one structural method under fixed caps; return proposals, not scores."""
    if type(limit) is not int or not 1 <= limit <= MAX_FRONTIER:
        raise ValueError("proposal_method_frontier_limit")
    ins, outs, stages = _decode(plan, available)
    frontier = [(None, node("input", ins))]
    truncated = False
    counts = []
    for operation, kind in stages:
        next_stage = {}
        visited = 0
        for anchor, expr in frontier:
            for entry in _expand(anchor, expr, operation, kind):
                visited += 1
                # Canonical equality, not a digest-only identity assumption.
                key = canonical(entry)
                if key in next_stage:
                    continue
                if len(next_stage) >= limit:
                    truncated = True
                    break
                next_stage[key] = entry
            else:
                continue
            break
        frontier = list(next_stage.values())
        counts.append({"stage": operation, "considered": visited, "retained": len(frontier)})
    proposals = []
    for _, expr in frontier:
        program = {"input_type": ins, "output_type": outs, "ast": expr}
        validate(program, {})  # No arbitrary supplied executable/dependency.
        proposals.append(program)
    return {"proposals": tuple(proposals), "stages": tuple(counts), "frontier_truncated": truncated}
