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
task when the answers were readable in the requested form.  Reading
an answer is type-directed canonicalisation, not a list of allowed
spellings: the expected value's type says how to parse the observed
value (NFKC width folding, JSON text for a container, a separated
string for a list, ``key=value`` lines for a mapping, a fraction /
percent / kanji numeral for a number, 0/1 or a truth word for a
boolean, a scalar rendered as text), and only value-preserving
readings fold.  A readable answer with the wrong content -- a list
of the wrong length, a mapping with missing or extra keys -- is a
wrong answer, not a format mismatch: shape that can be read is
evidence about the task.  Only what cannot be read as the requested
type at all (missing answer, non-numeric text for a number) counts
as ``format_mismatch``; when more than half the trials are
unreadable the instrument, not the model, failed, so the record is
``unmeasured`` instead of a beyond-model zero -- and that is not a
dead end: a format-mismatch or mixed-model measurement is retried
once inside ``measure`` (the retry states the answer form
explicitly, derived from the output type alone, never from the
expected answers), and a still-unmeasured record is kept as a
pending re-measurement with its attempt count and recheck
condition, so the next learning attempt measures again instead of
the skill staying undetermined forever.  The answering model is
recorded by its real model id / display name (the router returns a
registry key, which is a digest, not a name), and rounds answered
by different models are never averaged into one classification.
"""
from __future__ import annotations

import json
import re
import unicodedata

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
               "y": True, "n": False, "on": True, "off": False,
               "はい": True, "いいえ": False, "真": True, "偽": False,
               "○": True, "◯": True, "×": False, "✕": False,
               "正": True, "誤": False}

_KANJI_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "三": 3,
                 "四": 4, "五": 5, "六": 6, "七": 7, "八": 8,
                 "九": 9}
_KANJI_UNITS = {"十": 10, "百": 100, "千": 1000}
_KANJI_BIG = {"万": 10000, "億": 100000000}


def _fold_text(value):
    """NFKC-fold and strip: width and spacing are not content."""
    return unicodedata.normalize("NFKC", str(value)).strip()


def _parse_kanji_number(text):
    """Kanji numeral (三百五, 二万) as a number, or None.

    Algorithmic place-value reading, not a spelling list: digits,
    small units and big units compose the same way for any value.
    The grammar is enforced, not just the alphabet: a digit may
    not follow a digit (一二), a small unit may not repeat or
    ascend within a section (十十, 十百), and big units descend
    (億 before 万).  A malformed numeral is unreadable, never a
    different number.
    """
    if not text or any(ch not in _KANJI_DIGITS
                       and ch not in _KANJI_UNITS
                       and ch not in _KANJI_BIG for ch in text):
        return None
    total = section = digit = 0
    seen = False
    last_small = None
    last_big = None
    digit_pending = False
    for ch in text:
        if ch in _KANJI_DIGITS:
            if digit_pending:
                return None
            digit = _KANJI_DIGITS[ch]
            digit_pending = True
            seen = True
        elif ch in _KANJI_UNITS:
            unit = _KANJI_UNITS[ch]
            if last_small is not None and unit >= last_small:
                return None
            last_small = unit
            section += (digit if digit_pending else 1) * unit
            digit = 0
            digit_pending = False
            seen = True
        else:
            big = _KANJI_BIG[ch]
            if last_big is not None and big >= last_big:
                return None
            last_big = big
            last_small = None
            section = (section + digit) or 1
            total += section * big
            section = digit = 0
            digit_pending = False
            seen = True
    return float(total + section + digit) if seen else None


def _parse_number(value):
    """A number read from any value-preserving representation."""
    if isinstance(value, bool):
        return None
    if type(value) in (int, float):
        return float(value)
    if not isinstance(value, str):
        return None
    # Sentence punctuation may trail the number, but a leading
    # decimal point is content: ".5" is 0.5, never 5.
    text = _fold_text(value).rstrip("。．、,，;；:：")
    if text.endswith(".") and not text[:-1].replace(".", "").isdigit():
        text = text.rstrip(".")
    elif text.count(".") == 1 and text.endswith("."):
        text = text[:-1]
    text = text.replace("_", "").replace(" ", "")
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", text):
        text = text.replace(",", "")  # thousands separators
    elif re.fullmatch(r"[+-]?\d+,\d+", text):
        text = text.replace(",", ".")  # decimal comma
    if not text:
        return None
    percent = text.endswith("%")
    if percent:
        text = text[:-1]
    number = None
    if "/" in text:
        head, _sep, tail = text.partition("/")
        try:
            denominator = float(tail)
            number = float(head) / denominator if denominator else None
        except ValueError:
            number = None
    if number is None:
        try:
            number = float(text)
        except ValueError:
            number = _parse_kanji_number(text)
    if number is None:
        return None
    return number / 100.0 if percent else number


def _parse_bool(value):
    if isinstance(value, bool):
        return value
    if type(value) in (int, float) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        text = _fold_text(value).strip("。．.、,，!！?？").lower()
        if text in _BOOL_WORDS:
            return _BOOL_WORDS[text]
        number = _parse_number(text)
        if number in (0.0, 1.0):
            return bool(number)
    return None


def _scalar_text(value):
    """A scalar rendered as the text it denotes (3 -> "3")."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if type(value) in (int, float):
        return str(int(value)) if float(value).is_integer() \
            else repr(float(value))
    return None


def _parse_container_text(text, expected):
    """JSON / separated / key=value text read as a container.

    Returns the parsed container or None.  Which reading applies is
    decided by the expected container type, so the same string is
    not guessed at in the abstract.
    """
    folded = _fold_text(text)
    try:
        parsed = json.loads(folded)
    except (ValueError, TypeError):
        parsed = None
    if isinstance(expected, list) and isinstance(parsed, list):
        return parsed
    if isinstance(expected, dict) and isinstance(parsed, dict):
        return parsed
    if isinstance(expected, list):
        # "a、b" / "a,b" / one item per line, when the expected
        # elements are scalars a separator cannot be content of
        # the reading itself.  The item count is not forced to the
        # expected count: a wrong count is a readable wrong answer.
        if expected and all(not isinstance(item, (list, dict))
                            for item in expected):
            parts = [part.strip() for part in
                     re.split(r"[、,\n;；]", folded)]
            parts = [part for part in parts if part != ""]
            if len(parts) > 1:
                return parts
        return None
    if isinstance(expected, dict):
        pairs = {}
        for line in re.split(r"[\n;；]", folded):
            match = re.fullmatch(r"\s*([^=:：]+)\s*[=:：]\s*(.*)\s*",
                                 line)
            if not match:
                return None
            pairs[match.group(1).strip()] = match.group(2).strip()
        return pairs or None
    return None


def _normalise(observed, expected):
    """(value, readable, normalised) for one answer.

    Type-directed canonicalisation: representation-only
    differences fold to the expected type, readable-but-wrong
    content (wrong list length, missing/extra mapping keys) stays
    readable and simply scores wrong, and only what cannot be
    read as the expected type at all is unreadable (a format
    mismatch), which is not the same evidence as a readable wrong
    answer.
    """
    if expected is None:
        if observed is None:
            return None, True, False
        if isinstance(observed, str) and _fold_text(observed) \
                .lower() in ("null", "none", "なし", "無し"):
            return None, True, True
        return observed, True, False
    if isinstance(expected, bool):
        value = _parse_bool(observed)
        if value is None:
            return None, False, False
        return value, True, not isinstance(observed, bool)
    if type(expected) in (int, float):
        value = _parse_number(observed)
        if value is None:
            return None, False, False
        return value, True, type(observed) not in (int, float)
    if isinstance(expected, str):
        if isinstance(observed, str):
            if observed == expected:
                return observed, True, False
            folded = _fold_text(observed)
            # Fold only when folding reaches the expected text;
            # otherwise the observed text is the answer as given.
            if folded == _fold_text(expected):
                return expected, True, True
            return observed.strip(), True, \
                observed != observed.strip()
        text = _scalar_text(observed)
        if text is not None:
            return text, True, True
        return None, False, False
    if isinstance(expected, list):
        was_text = isinstance(observed, str)
        if isinstance(observed, str):
            parsed = _parse_container_text(observed, expected)
            if parsed is not None:
                observed = parsed
            elif len(expected) == 1:
                value, readable, _n = _normalise(observed,
                                                 expected[0])
                return ([value] if readable else None), readable, True
            else:
                return None, False, False
        if isinstance(observed, tuple):
            observed = list(observed)
        if not isinstance(observed, list):
            if len(expected) == 1:
                value, readable, _n = _normalise(observed,
                                                 expected[0])
                return ([value] if readable else None), readable, True
            return None, False, False
        # Element types are read from the expected element at the
        # same position; extra elements have no expected type and
        # are kept as they are.  A length difference is content,
        # not form, so the answer stays readable either way.
        values, normalised = [], was_text
        for index, got in enumerate(observed):
            if index < len(expected):
                value, readable, folded = _normalise(
                    got, expected[index])
                if not readable:
                    return None, False, False
                values.append(value)
                normalised = normalised or folded
            else:
                values.append(got)
        return values, True, normalised
    if isinstance(expected, dict):
        was_text = isinstance(observed, (str, list))
        if isinstance(observed, str):
            parsed = _parse_container_text(observed, expected)
            if parsed is None:
                return None, False, False
            observed = parsed
        if isinstance(observed, list) and all(
                isinstance(pair, (list, tuple)) and len(pair) == 2
                for pair in observed):
            observed = {str(pair[0]): pair[1] for pair in observed}
        if not isinstance(observed, dict):
            return None, False, False
        # Missing/extra keys are readable wrong content; the keys
        # that are present are read against their expected types.
        values, normalised = {}, was_text
        for key, got in observed.items():
            if key in expected:
                value, readable, folded = _normalise(got,
                                                     expected[key])
                if not readable:
                    return None, False, False
                values[key] = value
                normalised = normalised or folded
            else:
                values[key] = got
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
    # The classification is re-derived from the recorded rate,
    # never trusted as a label: a record whose label contradicts
    # its own exact_rate, whose status is not measured, or whose
    # answers were mostly unreadable in the requested form
    # measured something other than the model, and supports no
    # claim in either direction.
    rate = baseline.get("exact_rate")
    derived = classify(rate) if type(rate) in (int, float) \
        and 0.0 <= rate <= 1.0 else "unmeasured"
    classification = derived
    if baseline.get("classification") not in (None, derived) or \
            baseline.get("status") not in (None, "measured"):
        classification = "unmeasured"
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


_FORMAT_HINTS = {
    "num": "answersの各要素は数値そのもの（文字列にしない）",
    "bool": "answersの各要素はtrueまたはfalseそのもの",
    "text": "answersの各要素は文字列そのもの",
    "nums": "answersの各要素は数値の配列そのもの",
    "texts": "answersの各要素は文字列の配列そのもの",
    "graph": "answersの各要素は、文字列をキーとし文字列の配列を値とするオブジェクトそのもの",
}


async def _measure_once(deliberation, task, *, rounds=ROUNDS,
                        max_examples=MAX_EXAMPLES,
                        explicit_format=False):
    """One measurement attempt; see ``measure`` for the contract."""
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
            instruction = (
                "次の課題を、既存スキルや教材なしで、素の推論だけで解いてください。"
                "inputsの各入力に対する答えを、同じ順序でanswersに入れてください。"
                "答えの型はoutput_typeに従ってください。分からなくても最善の答えを入れてください。")
            if explicit_format:
                # The first attempt measured the form, not the
                # model.  State the form exactly -- derived from
                # the output type alone, carrying no answer.
                instruction += (
                    "形式の指定: answersは入力と同数の要素を持つ配列で、"
                    + _FORMAT_HINTS.get(
                        task.output_type,
                        "answersの各要素はoutput_typeの型そのもの")
                    + "にしてください。説明文や単位を付けないでください。")
            response, returned_model = await deliberation.infer(
                "学習前ベースライン測定", instruction,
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


async def measure(deliberation, task, *, rounds=ROUNDS,
                  max_examples=MAX_EXAMPLES):
    """Measure the bare model on unseen inputs of ``task``.

    ``deliberation`` is the cognition Deliberation (model inference
    only; the packet carries the task statement and inputs, nothing
    else).  Returns an aggregate record; never raises for ordinary
    inference failure -- that is ``unmeasured``, not a zero.

    An unmeasured result is not a dead end.  When the instrument
    failed (answers mostly unreadable in form, or rounds split
    across models), the measurement is retried once here -- with
    the answer form stated explicitly after a format failure --
    because the model was never actually measured.  When the
    model itself was unavailable, immediate retries would only
    spend the learning session waiting, so the record carries a
    recheck condition and ``cached_measure`` keeps it pending for
    the next attempt instead of caching it as a result.
    """
    record = await _measure_once(
        deliberation, task, rounds=rounds,
        max_examples=max_examples)
    if record.get("status") == "measured":
        return {**record, "measurement_attempts": 1}
    reason = record.get("reason") or ""
    if reason == "format_mismatch" or reason in (
            "mixed_models", "model_unknown"):
        retry = await _measure_once(
            deliberation, task, rounds=rounds,
            max_examples=max_examples,
            explicit_format=reason == "format_mismatch")
        retry = {**retry, "measurement_attempts": 2,
                 "remeasured_after": reason}
        if retry.get("status") == "measured":
            return retry
        record = retry
    else:
        record = {**record, "measurement_attempts": 1}
    return {**record, "retryable": True,
            "recheck_condition":
                "next_learning_attempt_or_model_return"}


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
    on every retry.  An unmeasured result is kept as a pending
    re-measurement (status ``unmeasured``, attempt count, recheck
    condition) -- never reused as a result, and visible instead of
    silently absent -- so the next attempt measures again when the
    model is back, and a later measured record replaces it.
    """
    key = cache_key(task)
    cached = store.get("operational", key, {})
    if cached.get("status") == "measured" and _cache_usable(
            store, cached):
        return {**cached, "reused": True}
    record = await measure(deliberation, task)
    attempts = (cached.get("pending_attempts") or 0) + 1 \
        if cached.get("status") == "unmeasured" else 1
    stored = {**record, "kind": "model_baseline",
              "task": task.key,
              **({"pending_attempts": attempts}
                 if record.get("status") != "measured" else {})}
    with store.local_experience():
        store.put("operational", key, stored)
    return record
