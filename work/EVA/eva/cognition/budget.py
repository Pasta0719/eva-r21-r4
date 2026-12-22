"""Bound time in a single semantic pass; deterministic processing remains separate."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SemanticBudget:
    roles: tuple[str, ...]
    seconds: float


RELEVANT = {
    "observation": ("Association", "Curiosity"),
    "dialogue": ("Reflection", "Planning"),
    "contradiction": ("Criticism",),
    "prediction_error": ("Metacognition", "Prediction"),
    "stagnation": ("Metacognition", "Planning"),
    "research_result": ("Criticism", "Planning"),
    "research_followup": ("Criticism", "Reflection"),
    "activity_result": ("Reflection", "Learning"),
    "capability_discovered": ("Metacognition", "Association"),
}


def plan(kind, routes, backlog, pressure):
    available = tuple(dict.fromkeys(routes))
    ranked = (*RELEVANT.get(kind, ()), *available)
    roles = tuple(role for role in dict.fromkeys(ranked) if role in available)
    if backlog >= 7 or pressure >= .75:
        return SemanticBudget(roles[:1], 14.)
    return SemanticBudget(roles[:2], 26.)
