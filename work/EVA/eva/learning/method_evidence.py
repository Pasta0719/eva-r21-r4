"""Evidence-based learning-method selection and EVA-proposed methods.

A method is a declared search plan: an ordered list of stages
(reuse/compose/novelty), whether proven recipes may seed the search, and
the attempt budget. The three built-in methods are just three such plans;
EVA can propose new ones with ``method/1:stages=...;recipes=on|off;budget=N``
in a learning task. A proposed method is a candidate, not an adopted
conclusion: it earns adoption only from recorded outcomes.

Selection compares every available method on the same evidence: recorded
success/failure and attempts for this input>output shape, plus discounted
evidence from other shapes (so a method proven elsewhere can transfer).
The score is a Wilson lower bound on success rate, plus an exploration
bonus that shrinks with trials, minus a small cost term. No method is
chosen by a fixed threshold on one method's rate alone, and the receipt
records every method's evidence so the choice can be audited and changed
when the evidence changes.
"""
from __future__ import annotations

import math
import re

from ..kernel import digest

BUILTIN_METHODS = {
    "reuse": {"stages": ["reuse", "compose"], "recipes": True, "budget": 40},
    "compose": {"stages": ["compose"], "recipes": True, "budget": 40},
    "novelty": {"stages": ["novelty"], "recipes": False, "budget": 40},
}
STAGES = ("reuse", "compose", "novelty")
KIND = "proposed_learning_method"
_SPEC = re.compile(
    r"method/1:stages=([a-z>]+)(?:;recipes=(on|off))?(?:;budget=([0-9]{1,3}))?$")


def parse_method_spec(text):
    """Parse an EVA-declared method plan; None when not a valid declaration."""
    if not isinstance(text, str):
        return None
    match = _SPEC.fullmatch(text.strip())
    if not match:
        return None
    stages = match.group(1).split(">")
    if (not 1 <= len(stages) <= 3 or len(set(stages)) != len(stages)
            or any(stage not in STAGES for stage in stages)):
        return None
    budget = int(match.group(3)) if match.group(3) else 40
    if not 10 <= budget <= 120:
        return None
    # A plan identical to a built-in is that built-in, not a new method.
    spec = {"stages": stages, "recipes": match.group(2) != "off",
            "budget": budget}
    for name, builtin in BUILTIN_METHODS.items():
        if spec == builtin:
            return {"id": name, **spec, "builtin": True}
    return {"id": "method:" + digest(spec)[:16], **spec, "builtin": False}


def register_proposed_method(store, text, features=None):
    """Record an EVA-proposed method as a candidate. Returns its id or None.

    Registration is not adoption: the method must still earn its place
    through recorded outcomes under independent evaluation.
    """
    spec = parse_method_spec(text)
    if spec is None:
        return None
    if spec["builtin"]:
        return spec["id"]
    key = KIND + ":" + spec["id"]
    existing = store.get("operational", key, {})
    if not existing:
        store.put("operational", key, {
            "kind": KIND, "id": spec["id"], "stages": spec["stages"],
            "recipes": spec["recipes"], "budget": spec["budget"],
            "status": "candidate", "proposed_for": features,
        })
    return spec["id"]


def proposed_methods(store):
    out = {}
    try:
        rows = store.rows("operational", 100, kind=KIND)
    except Exception:
        return out
    for _, row in rows:
        if isinstance(row, dict) and row.get("id") and row.get("stages"):
            out[row["id"]] = {"stages": list(row["stages"]),
                              "recipes": bool(row.get("recipes", True)),
                              "budget": int(row.get("budget", 40)),
                              "status": row.get("status", "candidate")}
    return out


def _wilson_lower(successes, trials, z=1.0):
    if trials <= 0:
        return 0.0
    rate = successes / trials
    denom = 1 + z * z / trials
    centre = rate + z * z / (2 * trials)
    spread = z * math.sqrt(rate * (1 - rate) / trials
                           + z * z / (4 * trials * trials))
    return max(0.0, (centre - spread) / denom)


def method_evidence(store, features):
    """Per-method evidence: same-shape outcomes full weight, other shapes half."""
    evidence = {}
    try:
        rows = store.rows("improvement_methods", 200)
    except Exception:
        rows = []
    for _, row in rows:
        if not isinstance(row, dict) or not row.get("strategy"):
            continue
        weight = 1.0 if row.get("features") == features else 0.5
        entry = evidence.setdefault(row["strategy"], {
            "successes": 0.0, "trials": 0.0, "attempts": 0.0, "quality": 0.0,
            "shapes": set(), "same_shape_trials": 0})
        for result in row.get("evaluation_results", []):
            entry["trials"] += weight
            entry["successes"] += weight * bool(result.get("success"))
            entry["attempts"] += weight * float(result.get("attempts") or 0)
            # Quality, not only speed: holdout accuracy on unseen cases.
            # A success without a recorded score counts as full accuracy;
            # a failure counts its recorded partial score.
            score = result.get("holdout_score")
            entry["quality"] += weight * (
                float(score) if isinstance(score, (int, float))
                else float(bool(result.get("success"))))
            if weight == 1.0:
                entry["same_shape_trials"] += 1
        if row.get("evaluation_results"):
            entry["shapes"].add(row.get("features"))
    return evidence


def score_method(entry):
    """Wilson lower bound + exploration bonus - cost. Comparable across methods."""
    trials = entry["trials"] if entry else 0.0
    successes = entry["successes"] if entry else 0.0
    mean_attempts = (entry["attempts"] / trials) if entry and trials else 40.0
    exploration = 0.35 / math.sqrt(1.0 + trials)
    cost = 0.002 * min(mean_attempts, 120.0)
    # Accuracy on unseen cases weighs as much as the success bound, so a
    # fast method that answers poorly cannot beat a slower accurate one.
    quality = (entry["quality"] / trials) if entry and trials else 0.0
    return _wilson_lower(successes, trials) + quality + exploration - cost


def select_method(store, task, has_skills, stagnant=False):
    """Choose a method by comparing all available methods on recorded evidence.

    Returns (method_id, spec, receipt). The receipt carries every method's
    evidence and score, so why this method was chosen is auditable and the
    choice changes as evidence accumulates. Stagnation still forces the
    exploration stage first, but as an explicit, recorded override.
    """
    methods = {name: {**spec, "status": "builtin"}
               for name, spec in BUILTIN_METHODS.items()}
    methods.update(proposed_methods(store))
    if not has_skills:
        # Reuse needs an inherited capability to reuse; a plan whose first
        # stage is reuse cannot run, so it is not offered as a choice.
        methods = {name: spec for name, spec in methods.items()
                   if spec["stages"][0] != "reuse"}
    evidence = method_evidence(store, task.features)
    receipt = {"kind": "method_selection_evidence", "task": task.key,
               "features": task.features, "stagnant": bool(stagnant),
               "methods": {}}
    for name, spec in methods.items():
        entry = evidence.get(name)
        receipt["methods"][name] = {
            "status": spec.get("status", "builtin"),
            "trials": round(entry["trials"], 2) if entry else 0,
            "successes": round(entry["successes"], 2) if entry else 0,
            "shapes": len(entry["shapes"]) if entry else 0,
            "quality": round(entry["quality"] / entry["trials"], 4)
                       if entry and entry["trials"] else 0,
            "score": round(score_method(entry), 4),
        }
    if stagnant and "novelty" in methods:
        chosen = "novelty"
        receipt["reason"] = "stagnation_override"
    else:
        chosen = max(methods, key=lambda name: (
            receipt["methods"][name]["score"], name == "compose"))
        receipt["reason"] = "highest_evidence_score"
    receipt["chosen"] = chosen
    try:
        store.put("operational",
                  "method-selection:" + digest([task.key, task.features]),
                  receipt)
    except Exception:
        pass
    return chosen, methods[chosen], receipt


def refresh_method_status(store, method_id):
    """Adopt a proposed method only on cross-shape recorded evidence.

    Adoption needs at least 3 trials across at least 2 shapes and a Wilson
    lower bound above 0.3. Until then it stays a candidate that selection
    may still try through the exploration bonus.
    """
    if method_id in BUILTIN_METHODS:
        return "builtin"
    key = KIND + ":" + method_id
    row = store.get("operational", key, {})
    if not row:
        return None
    trials = successes = quality = 0.0
    shapes = set()
    for _, method in store.rows("improvement_methods", 200):
        if method.get("strategy") != method_id:
            continue
        for result in method.get("evaluation_results", []):
            trials += 1
            successes += bool(result.get("success"))
            score = result.get("holdout_score")
            quality += (float(score) if isinstance(score, (int, float))
                        else float(bool(result.get("success"))))
            shapes.add(method.get("features"))
    # Adoption requires verified quality: accurate on unseen cases,
    # usable on another shape, not merely fast or once lucky. Existing
    # capabilities are re-checked by the regression gate at adoption of
    # each capability, so a method that degrades them cannot pass there.
    adopted = (trials >= 3 and len(shapes) >= 2
               and _wilson_lower(successes, trials) > 0.3
               and quality / trials >= 0.8)
    status = "adopted" if adopted else "candidate"
    if row.get("status") != status:
        store.put("operational", key, {**row, "status": status,
                                       "evidence_trials": trials,
                                       "evidence_shapes": len(shapes)})
    return status
