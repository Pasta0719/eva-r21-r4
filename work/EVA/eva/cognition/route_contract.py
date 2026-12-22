"""Typed advisory links between specialist roles, not an execution interface.

A route carries exactly one bounded, measured field. Validation does not change
the source roles, authenticated state, or tools available to the recipient.
"""
from collections import defaultdict

from ..dsl import typecheck

# Audited view: no goals, mode flags, external text, permissions or tool paths.
# (field, kind, conversion of the specialist's own projected value)
OUTPUTS = {
    "Association": ("related", "bool", bool),
    "Criticism": ("last_assessment", "text", lambda value: value or "non_independent"),
    "Reflection": ("recent_verified", "num", lambda value: value),
    "Prediction": ("recent_reproducible", "num", lambda value: value),
    "Curiosity": ("open_gap", "bool", lambda value: value),
    "Metacognition": ("stagnation", "num", lambda value: value),
    "Imagination": ("analogy_available", "bool", lambda value: value),
    "Learning": ("preparing", "bool", lambda value: value),
    "Planning": ("unresolved_dependencies", "num", lambda value: value),
}
# Each role accepts types on an advisory input only. The protected fields in
# the specialist frame are never assigned from this data.
ADVISORY_INPUTS = {
    "Association": {"bool"}, "Criticism": {"bool", "num"},
    "Curiosity": {"bool", "num"}, "Reflection": {"text", "num"},
    "Prediction": {"num"}, "Metacognition": {"bool", "num"},
    "Imagination": {"bool", "text"}, "Learning": {"bool", "num", "text"},
    "Planning": {"bool", "num", "text"},
}
MAX_LINKS = 12
MAX_INBOUND = 5


def validate(links):
    if type(links) not in (tuple, list) or len(links) > MAX_LINKS:
        raise ValueError("invalid_route_size")
    outgoing = defaultdict(set)
    incoming = defaultdict(set)
    result = []
    for edge in links:
        if type(edge) not in (tuple, list) or len(edge) != 2 or any(type(x) is not str for x in edge):
            raise ValueError("invalid_route_shape")
        src, dst = edge
        if src not in OUTPUTS or dst not in ADVISORY_INPUTS:
            raise ValueError("unknown_advisory_role")
        if src == dst or OUTPUTS[src][1] not in ADVISORY_INPUTS[dst]:
            raise ValueError("incompatible_advisory_link")
        if dst in outgoing[src]:
            raise ValueError("duplicate_advisory_link")
        incoming[dst].add(src)
        if len(incoming[dst]) > MAX_INBOUND:
            raise ValueError("advisory_fan_in_exceeded")
        outgoing[src].add(dst)
        result.append((src,dst))
    visited = set()
    visiting = set()

    def visit(role):
        if role in visiting:
            raise ValueError("advisory_cycle")
        if role in visited:
            return
        visiting.add(role)
        for dst in outgoing.get(role, ()):
            visit(dst)
        visiting.remove(role)
        visited.add(role)

    for role in OUTPUTS:
        visit(role)
    return tuple(result)


def signal(role, frame):
    field, kind, project = OUTPUTS[role]
    value = project(frame[role][field])
    if not typecheck(value, kind):
        raise ValueError("advisory_value_type_mismatch")
    return value


def deliver(links, frame):
    delivered = {}
    for src, dst in validate(links):
        delivered.setdefault(dst, {})[src] = signal(src,frame)
    return delivered


def available_additions(links):
    """Enumerate admissible new structures, without examples or any writes."""
    current = validate(links)
    for src in sorted(OUTPUTS):
        for dst in sorted(ADVISORY_INPUTS):
            if (src,dst) in current:
                continue
            try:
                candidate = validate((*current,(src,dst)))
            except ValueError:
                continue
            yield candidate
