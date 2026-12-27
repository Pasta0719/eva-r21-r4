"""Pre-learning model-alone baseline for a learning task.

Definition (山口さん, 2026-12-27): 「モデルが元からできない範囲」 is a
task the bare model, measured before learning, cannot solve stably.
So before a task is learned, the model alone -- no inherited skills,
no training material, no expected answers -- is given the task
statement and unseen (holdout) inputs, several rounds, and its exact
correct rate is recorded.  After learning, the independent holdout
score is recorded beside it.  Only a low baseline followed by a high
post-learning score may be called a new capability; a high baseline
means the adopted skill sits inside what the model could already do,
however the adoption itself went.

Only aggregates are stored.  Holdout inputs and model answers never
enter EVA-visible records, so the measurement does not leak the
unseen evaluation into the learner.  The baseline is a measurement,
not a gate: failure to measure never blocks learning, and the
independent evaluation criteria are untouched.

Format wall: a zero score is only evidence the model cannot do the
task when the answers were readable in the requested form.  Answers
that differ only in representation (a number written as a string,
"true"/"false" for a boolean, surrounding whitespace, a lone value
where a one-element list was asked) are normalised before scoring
and counted as ``format_normalised``.  Answers whose shape cannot be
read as the requested type at all (missing answer, wrong container,
non-numeric text for a number) are counted as ``format_mismatch``;
when more than half the trials are unreadable the instrument, not
the model, failed, so the record is ``unmeasured`` instead of a
beyond-model zero.  The answering model is recorded by its real
model id / display name (the router returns a registry key, which
is a digest, not a name), and rounds answered by different models
are never averaged into one classification.
"""
from __future__ import annotations

from ..kernel import digest, now

# Exact-correct rate at or above this: the model already does it.
ALREADY_CAPABLE_RATE = 0.8
# Exact-correct rate at or below this: the model cannot do it stably.
BEYOND_MODEL_RATE = 0.5
ROUNDS = 3
MAX_EXAMPLES = 8

CLASSIFICATIONS = ("beyond_model", "already_capable", "unstable", "unmeasured")


def classify(rate):
    if type(rate) not in (int, float):
        return "unmeasured"
    if rate >= ALREADY_CAPABLE_RATE:
        return "already_capable"
    if rate <= BEYOND_MODEL_RATE:
        return "beyond_model"
    return "unstable"


def exact_match(observed, expected):
    if type(expected) in (int, float) and type(observed) in (int, float):
        return abs(observed - expected) <= 1e-6 * max(1.0, abs(expected))
    if isinstance(expected, list) and isinstance(observed, list):
        return len(observed) == len(expected) and all(
            exact_match(a, b) for a, b in zip(observed, expected))
    if isinstance(expected, dict) and isinstance(observed, dict):
        return set(observed) == set(expected) and all(
            exact_match(observed[k], expected[k]) for k in expected)
    return type(observed) is type(expected) and observed == expected


_BOOL_WORDS = {"true": True, "false": False, "yes": True, "no": False,
               "はい": True, "いいえ": False, "真": True, "偽": False}


def _normalise(observed, expected):
    """(value, readable, normalised) for one answer.

    Representation-only differences are folded to the expected
    type; anything that cannot be read as that type is unreadable
    (a format mismatch), which is not the same evidence as a
    readable wrong answer.
    """
    if isinstance(expected, bool):
        if isinstance(observed, bool):
            return observed, True, False
        if isinstance(observed, str) and \
                observed.strip().lower() in _BOOL_WORDS:
            return _BOOL_WORDS[observed.strip().lower()], True, True
        return None, False, False
    if type(expected) in (int, float):
        if type(observed) in (int, float) and \
                not isinstance(observed, bool):
            return observed, True, False
        if isinstance(observed, str):
            try:
                return float(observed.strip().replace(",", "")), \
                    True, True
            except ValueError:
                return None, False, False
        return None, False, False
    if isinstance(expected, str):
        if isinstance(observed, str):
            return observed.strip(), True, observed != observed.strip()
        return None, False, False
    if isinstance(expected, list):
        if not isinstance(observed, list):
            if len(expected) == 1:
                value, readable, _n = _normalise(observed, expected[0])
                return ([value] if readable else None), readable, True
            return None, False, False
        if len(observed) != len(expected):
            return None, False, False
        values, normalised = [], False
        for got, want in zip(observed, expected):
            value, readable, folded = _normalise(got, want)
            if not readable:
                return None, False, False
            values.append(value)
            normalised = normalised or folded
        return values, True, normalised
    if isinstance(expected, dict):
        if not isinstance(observed, dict) or \
                set(observed) != set(expected):
            return None, False, False
        values, normalised = {}, False
        for key, want in expected.items():
            value, readable, folded = _normalise(observed[key], want)
            if not readable:
                return None, False, False
            values[key] = value
            normalised = normalised or folded
        return values, True, normalised
    if observed is None:
        return None, False, False
    return observed, type(observed) is type(expected), False


def _model_identity(deliberation, returned):
    """Real model identity behind the router's registry key.

    The router returns the model_registry row key (a digest of
    backend + model id).  Saving that as "model" records a hash,
    not which model answered, so a later reader cannot tell a
    Glimmer baseline from a Qwen fallback baseline.  Resolve it
    through the registry; an unknown returned value (tests, other
    deliberations) is kept as the name it claims to be.
    """
    if not returned:
        return {"model": None, "model_id": None, "model_key": None,
                "backend_id": None}
    store = getattr(deliberation, "store", None)
    row = None
    if store is not None:
        try:
            row = store.get("model_registry", returned, None)
        except Exception:
            row = None
    if isinstance(row, dict) and row.get("model_id"):
        return {"model": row.get("display_name") or row["model_id"],
                "model_id": row["model_id"],
                "model_key": returned,
                "backend_id": row.get("backend_id")}
    return {"model": str(returned), "model_id": str(returned),
            "model_key": None, "backend_id": None}


def capability_claim(baseline, post_score, adopted):
    """What may be claimed, given baseline and post-learning score.

    Returns a small record; ``claim`` is one of ``new_capability``
    (low baseline, adopted with a high unseen score),
    ``already_within_model`` (baseline already high),
    ``inconclusive`` (unstable or unmeasured baseline, or the
    post-learning score is not high), or ``not_adopted``.
    """
    baseline = baseline if isinstance(baseline, dict) else {}
    classification = baseline.get("classification") or classify(
        baseline.get("exact_rate"))
    # A baseline whose answers were mostly unreadable in the
    # requested form measured the format, not the model; it must
    # not support a new-capability claim even if an older record
    # labelled the zero beyond_model.
    mismatch = baseline.get("format_mismatch_rate")
    if type(mismatch) in (int, float) and mismatch > 0.5:
        classification = "unmeasured"
    record = {
        "baseline_exact_rate": baseline.get("exact_rate"),
        "baseline_classification": classification,
        "post_holdout_score": post_score,
    }
    if not adopted:
        record["claim"] = "not_adopted"
    elif classification == "already_capable":
        record["claim"] = "already_within_model"
    elif (classification == "beyond_model"
            and type(post_score) in (int, float)
            and post_score >= ALREADY_CAPABLE_RATE):
        record["claim"] = "new_capability"
    else:
        record["claim"] = "inconclusive"
    return record


def _answer_schema(output_type, count):
    item = {
        "num": {"type": "number"},
        "bool": {"type": "boolean"},
        "text": {"type": "string", "maxLength": 2000},
        "nums": {"type": "array", "items": {"type": "number"},
                 "maxItems": 64},
        "texts": {"type": "array",
                  "items": {"type": "string", "maxLength": 500},
                  "maxItems": 64},
        "graph": {"type": "object",
                  "additionalProperties": {
                      "type": "array",
                      "items": {"type": "string", "maxLength": 200},
                      "maxItems": 64}},
    }.get(output_type, {"type": "string", "maxLength": 2000})
    return {"type": "object",
            "properties": {"answers": {"type": "array", "items": item,
                                       "minItems": count,
                                       "maxItems": count}},
            "required": ["answers"], "additionalProperties": False}


async def measure(deliberation, task, *, rounds=ROUNDS,
                  max_examples=MAX_EXAMPLES):
    """Measure the bare model on unseen inputs of ``task``.

    ``deliberation`` is the cognition Deliberation (model inference
    only; the packet carries the task statement and inputs, nothing
    else).  Returns an aggregate record; never raises for ordinary
    inference failure -- that is ``unmeasured``, not a zero.
    """
    pairs = list(task.holdout)[:max_examples]
    if not pairs:
        return {"status": "unmeasured", "reason": "no_unseen_examples",
                "classification": "unmeasured", "exact_rate": None,
                "at": now()}
    inputs = [pair[0] for pair in pairs]
    expected = [pair[1] for pair in pairs]
    schema = _answer_schema(task.output_type, len(pairs))
    tokens = min(2048, 256 + 192 * len(pairs))
    correct = 0
    trials = 0
    completed = 0
    readable = 0
    format_mismatch = 0
    format_normalised = 0
    identities = []
    failures = []
    for _ in range(rounds):
        try:
            response, returned_model = await deliberation.infer(
                "学習前ベースライン測定",
                "次の課題を、既存スキルや教材なしで、素の推論だけで解いてください。"
                "inputsの各入力に対する答えを、同じ順序でanswersに入れてください。"
                "答えの型はoutput_typeに従ってください。分からなくても最善の答えを入れてください。",
                # Preset current_eva so the lean contract does not
                # attach inherited-skill names: model alone means no
                # skills, not even their descriptions.
                {"current_eva": {"status": "baseline_measurement"},
                 "task": task.description,
                 "input_type": task.input_type,
                 "output_type": task.output_type,
                 "inputs": inputs},
                schema, tokens=tokens, timeout=120, report_failure=True,
                lean_contract=True)
        except Exception as exc:  # measurement must not block learning
            failures.append(type(exc).__name__)
            continue
        answers = response.get("answers") if isinstance(response, dict) else None
        if not isinstance(answers, list):
            failures.append("invalid_response")
            continue
        completed += 1
        identities.append(_model_identity(deliberation,
                                          returned_model))
        for index, want in enumerate(expected):
            trials += 1
            got = answers[index] if index < len(answers) else None
            value, is_readable, folded = _normalise(got, want)
            if not is_readable:
                format_mismatch += 1
                continue
            readable += 1
            format_normalised += int(folded)
            if exact_match(value, want):
                correct += 1
    identity = identities[0] if identities else _model_identity(
        deliberation, None)
    models_seen = sorted({item["model_id"] for item in identities
                          if item.get("model_id")})
    aggregate = {"correct": correct, "trials": trials,
                 "readable": readable,
                 "format_mismatch": format_mismatch,
                 "format_normalised": format_normalised,
                 "format_mismatch_rate": (
                     round(format_mismatch / trials, 4)
                     if trials else None),
                 "content_rate": (round(correct / readable, 4)
                                  if readable else None),
                 "models": models_seen, **identity}
    if completed < 2 or not trials:
        return {"status": "unmeasured",
                "reason": "model_unavailable:" + ",".join(failures[:3])
                if failures else "insufficient_rounds",
                "classification": "unmeasured", "exact_rate": None,
                "rounds_completed": completed,
                "examples": len(pairs), "at": now(), **aggregate}
    if len(models_seen) > 1 or not models_seen:
        # Rounds answered by different models (fallback swap) or by
        # an unnamed model cannot be averaged into one model's
        # baseline; remeasure instead of misattributing the score.
        return {"status": "unmeasured",
                "reason": "mixed_models" if len(models_seen) > 1
                else "model_unknown",
                "classification": "unmeasured", "exact_rate": None,
                "rounds_completed": completed,
                "examples": len(pairs), "at": now(), **aggregate}
    if format_mismatch * 2 > trials:
        return {"status": "unmeasured", "reason": "format_mismatch",
                "classification": "unmeasured", "exact_rate": None,
                "rounds_completed": completed,
                "examples": len(pairs), "at": now(), **aggregate}
    rate = correct / trials
    return {"status": "measured", "exact_rate": round(rate, 4),
            "rounds": completed, "examples": len(pairs),
            "classification": classify(rate),
            "scope": "model_alone_no_skills_no_material_unseen_inputs",
            "at": now(), **aggregate}


def cache_key(task):
    return "model-baseline:" + digest(
        [task.key, task.input_type, task.output_type,
         [pair[0] for pair in list(task.holdout)[:MAX_EXAMPLES]]])


def _cache_usable(store, cached):
    """A cached baseline is reusable only for the same model.

    Records from before model names were saved carry a registry
    digest (or nothing) as ``model`` and no ``model_id``: which
    model they measured is unknown, so they are remeasured once.
    When a model is configured for thinking, a baseline measured
    by a different model (e.g. the fallback during a swap) is not
    silently reused as the configured model's baseline.
    """
    if not cached.get("model_id"):
        return False
    mismatch = cached.get("format_mismatch_rate")
    if type(mismatch) in (int, float) and mismatch > 0.5:
        return False
    try:
        settings = store.get("operational", "inference", {}) or {}
    except Exception:
        return True
    routes = settings.get("routes") or {}
    configured = routes.get("think") or routes.get("chat")
    if not configured:
        return True
    known = {cached.get("model_id"), cached.get("model"),
             cached.get("model_key")}
    return configured in known


async def cached_measure(store, deliberation, task):
    """Measure once per task revision; reuse the pre-learning record.

    A cached record was still measured before this task was learned,
    so reuse keeps the definition while sparing repeated inference
    on every retry.  Unmeasured results are not cached, so a later
    attempt can measure when the model is back.
    """
    key = cache_key(task)
    cached = store.get("operational", key, {})
    if cached.get("status") == "measured" and _cache_usable(
            store, cached):
        return {**cached, "reused": True}
    record = await measure(deliberation, task)
    if record.get("status") == "measured":
        with store.local_experience():
            store.put("operational", key,
                      {**record, "kind": "model_baseline", "task": task.key})
    return record
