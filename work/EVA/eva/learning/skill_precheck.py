"""Pre-learning check: can an inherited skill already solve this task?

Definition (山口さん, 2026-12-27): before learning starts -- after the
material supply is fixed -- prove that the task is not already
solvable by one inherited skill.  Probe inputs are generated on the
spot and their answers computed by the supply-side mechanism (the
document-act operations / authorised step semantics), never from the
holdout split, so the unseen evaluation is not touched or leaked.
When no probe can be generated for the task's kind, the training
material itself is the probe: it is already learner-visible, so
checking against it leaks nothing.

A task is returned as already covered only when one inherited skill
reproduces every probe answer exactly.  A task that only a
combination of two inherited skills solves is not returned: that is
the composite capability EVA is meant to acquire next.  Partial
matches never return a task, so a genuinely new capability is not
stopped by a near miss.  Only aggregates are recorded; probe inputs
and answers never enter EVA-visible records.

Behavioural knownness (担当B): the same probe run also measures how
much of the task inherited skills already reproduce behaviourally --
the best single-skill exact rate and, by actually chaining ordered
skill pairs (first skill's outputs feeding the second), the best
two-skill combination exact rate.  This is measurement only: it
never returns a task (the single-skill all-exact condition above is
unchanged), and it is recorded as aggregates (rates and skill ids)
so candidate presentation order and reason-burden strength can use
how known a combination already is, instead of judging novelty by
wording alone.

This check sits in front of candidate search.  The post-search
holdout coverage check in Evolution stays as the backstop for tasks
whose kind has no probe and whose training material a skill only
coincidentally fits.
"""
from __future__ import annotations

import re

from ..kernel import digest, now
from .model_baseline import exact_match

MAX_PROBE_CASES = 8
MIN_PROBE_CASES = 4

_TOKEN = re.compile(r"Z[A-Za-z0-9]+")
_DATASET_SUFFIX = re.compile(r"\s*\[[^\]]*\]\s*$")


def _criterion(task):
    """Task description without the trailing [dataset] tag."""
    text = task.description if isinstance(task.description, str) else ""
    return _DATASET_SUFFIX.sub("", text).strip()


def _input_key(value):
    return digest(value)


def _fresh_pairs(task, pairs):
    """Drop probe pairs colliding with training/holdout inputs."""
    seen = {_input_key(pair[0]) for pair in task.training}
    seen |= {_input_key(pair[0]) for pair in task.holdout}
    fresh = []
    for value, expected in pairs:
        key = _input_key(value)
        if key in seen:
            continue
        seen.add(key)
        fresh.append((value, expected))
    if len(fresh) < MIN_PROBE_CASES:
        return None
    if len({repr(expected) for _value, expected in fresh}) < 2:
        return None
    return fresh[:MAX_PROBE_CASES]


def _document_probe(task):
    """Probe pairs for a document act / act chain, or None.

    The probe worlds are the supply-side degeneracy worlds with every
    planted token renamed from a per-task seed, so the inputs are new
    strings that cannot collide with the supplied training or holdout
    material; expected answers are computed stage by stage by the
    same act operations the supply side uses.
    """
    from ..cognition.criterion_general import (
        DOCUMENT_ACTS, _apply_act, _probe_worlds, chain_from_wording)

    criterion = _criterion(task)
    acts, error = chain_from_wording(criterion)
    if error:
        return None
    if not acts:
        by_name = {name: act for act, (name, _src, _dst)
                   in DOCUMENT_ACTS.items()}
        act = by_name.get(criterion)
        if act is None:
            # An explicit plan/1:<family> declaration, or wording the
            # supply mapper assigns to one specific family, names the
            # act just as the canonical string does.  The universal
            # claims fallback is not used: it would probe a different
            # task than the one supplied.
            from ..cognition.criterion_general import general_from_wording
            reference, status = general_from_wording(
                criterion, "", task.input_type, task.output_type)
            if status in DOCUMENT_ACTS and (
                    status != "claims"
                    or "plan/1:claims" in criterion):
                act = status
            else:
                return None
        acts = [act]
    if DOCUMENT_ACTS[acts[0]][1] != task.input_type:
        return None
    if DOCUMENT_ACTS[acts[-1]][2] != task.output_type:
        return None
    worlds = _probe_worlds(acts[0])
    seed = digest([task.key, task.training])
    tokens = sorted({token for world in worlds
                     for text in (world if isinstance(world, list)
                                  else [world])
                     for token in _TOKEN.findall(text)})
    renamed = {}
    for index, token in enumerate(tokens):
        renamed[token] = "Zq" + digest([seed, token])[:10] + str(index)

    def rename(text):
        return _TOKEN.sub(lambda hit: renamed[hit.group()], text)

    pairs = []
    for world in worlds:
        value = ([rename(text) for text in world]
                 if isinstance(world, list) else rename(world))
        expected = value
        for act in acts:
            expected = _apply_act(act, expected)
        pairs.append((value, expected))
    fresh = _fresh_pairs(task, pairs)
    if fresh is None:
        return None
    return fresh, "generated_document_probe:" + "+".join(acts)


def _composition_probe(task):
    """Probe pairs for an authorised calculation step / composition."""
    from ..cognition.session_prompt import (
        AUTHORIZED_CRITERION_TRIPLES, _COMPOSE_PROBES, _composition_steps)

    criterion = _criterion(task)
    steps = _composition_steps(criterion)
    if steps is None:
        # Paraphrase wording the supply mapper resolves unambiguously
        # to a canonical step chain probes as that chain.
        from ..cognition.criterion_paraphrase import canonicalize_criterion
        canonical, _status = canonicalize_criterion(
            criterion, task.input_type, task.output_type,
            AUTHORIZED_CRITERION_TRIPLES)
        if canonical:
            steps = _composition_steps(canonical)
    if steps is None:
        return None
    if steps[0][1] != task.input_type or steps[-1][2] != task.output_type:
        return None
    if any(steps[i][2] != steps[i + 1][1]
           for i in range(len(steps) - 1)):
        return None
    pairs = []
    for value in _COMPOSE_PROBES.get(task.input_type, []):
        # Perturb the fixed probe inputs per task so they are not the
        # same strings/numbers for every task, while keeping the
        # generated-input distribution the supply side probes with.
        probe = _perturb(task, value)
        expected = probe
        try:
            for _part, _src, _dst, function in steps:
                expected = function(expected)
        except (ValueError, TypeError, KeyError, ArithmeticError):
            return None
        pairs.append((probe, expected))
    fresh = _fresh_pairs(task, pairs)
    if fresh is None:
        return None
    return fresh, "generated_composition_probe:" + "→".join(
        step[0] for step in steps)


def _perturb(task, value):
    seed = int(digest([task.key, repr(value)])[:8], 16)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value + (seed % 977) + 1
    if isinstance(value, str):
        return value + "-" + digest([task.key, value])[:6]
    if isinstance(value, list):
        return [_perturb(task, item) for item in value]
    if isinstance(value, dict):
        return {key: _perturb(task, item) for key, item in value.items()}
    return value


def probe_pairs(task):
    """(pairs, source) for the pre-learning check.

    Generated probes first; the training material is the fallback for
    kinds with no generator, so every supplied kind is checked.
    """
    for build in (_document_probe, _composition_probe):
        try:
            built = build(task)
        except Exception:
            built = None
        if built is not None:
            return built
    pairs = [(value, expected) for value, expected in task.training]
    return pairs[:MAX_PROBE_CASES], "training_material_probe"


def chain_pairs(skills, input_type, output_type, generation_of=None):
    """Every ordered skill pair that could chain into this shape.

    All of them, not a top-N window: a pair outside the window
    was never measured, so presentation treated it as unmeasured
    forever.  ``skills`` maps id -> program (input/output types);
    generation only orders measurement, never truncates it.
    """
    generation_of = generation_of or (lambda _ident: -1)
    return sorted(
        ((first, second) for first, first_item in skills.items()
         for second, second_item in skills.items()
         if first != second
         and first_item["input_type"] == input_type
         and first_item["output_type"] == second_item["input_type"]
         and second_item["output_type"] == output_type),
        key=lambda pair: (-max(generation_of(pair[0]),
                               generation_of(pair[1])), pair))


def covered_by(outputs_by_skill, expected):
    """Skill ids whose outputs match every expected answer exactly."""
    return [skill_id for skill_id, outputs in outputs_by_skill
            if isinstance(outputs, list)
            and len(outputs) == len(expected)
            and all(exact_match(got, want)
                    for got, want in zip(outputs, expected))]


def _exact_rate(outputs, expected):
    if not isinstance(outputs, list) or len(outputs) != len(expected) \
            or not expected:
        return None
    return sum(1 for got, want in zip(outputs, expected)
               if exact_match(got, want)) / len(expected)


def knownness(outputs_by_skill, expected):
    """Best single-skill behavioural knownness, 0..1 (or None).

    Fraction of probe answers the best inherited skill reproduces
    exactly.  Measurement only; the return condition stays
    all-exact by one skill (see covered_by).
    """
    rates = [rate for _skill_id, outputs in outputs_by_skill
             if (rate := _exact_rate(outputs, expected)) is not None]
    return max(rates) if rates else None


def combination_knownness(chain_outputs, expected):
    """Behavioural knownness of ordered two-skill combinations.

    ``chain_outputs`` is [((first_id, second_id), outputs), ...]
    where outputs came from actually running the second skill on
    the first skill's outputs for the probe inputs.  Returns the
    aggregate record: best rate, every pair's rate, and the pairs
    reproducing every probe answer.  An exact combination is known
    behaviour, not a return reason: acquiring that combination as
    one capability is exactly the composite growth being steered
    toward, so this only feeds presentation order and the strength
    of the reason burden for old-parts-only combinations.
    """
    pair_rates = []
    for pair, outputs in chain_outputs:
        rate = _exact_rate(outputs, expected)
        if rate is None:
            continue
        pair_rates.append([pair[0], pair[1], rate])
    return {
        "combination_best_rate": (
            max((rate for _a, _b, rate in pair_rates), default=None)),
        "combination_exact_pairs": [
            [first, second] for first, second, rate in pair_rates
            if rate == 1.0],
        "pair_rates": pair_rates,
        "pairs_checked": len(pair_rates),
    }


def record(source, cases, covered, checked, knownness_record=None):
    row = {
        "kind": "skill_precheck",
        "status": "already_covered" if covered else "not_covered",
        "probe_source": source,
        "probe_cases": cases,
        "skills_checked": checked,
        "covered_by": list(covered),
        "scope": "single_inherited_skill_exact_on_all_probe_cases",
        "at": now(),
    }
    if knownness_record is not None:
        # Aggregates only: rates and skill ids, never probe inputs
        # or answers.
        row["behavioral_knownness"] = knownness_record
    return row
