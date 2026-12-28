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


def is_complete_baseline(baseline):
    """Whether a baseline record is complete certification evidence.

    The same ruler gate 3 (beyond_prior) judges by: measured
    status, an exact rate the classification re-derives from, the
    one model that answered named by its real model id, and a
    format-mismatch rate showing the answers were readable.  A
    record missing any of those (for example the pre-version-6
    records that carry only a registry digest in ``model``) is
    incomplete evidence: undetermined, never a pass, and eligible
    for re-measurement instead of standing forever.
    """
    if not isinstance(baseline, dict):
        return False
    rate = baseline.get("exact_rate")
    mismatch = baseline.get("format_mismatch_rate")
    if not (baseline.get("status") == "measured"
            and type(rate) in (int, float) and 0.0 <= rate <= 1.0
            and isinstance(baseline.get("model_id"), str)
            and bool(baseline.get("model_id"))
            and baseline.get("models") == [baseline.get("model_id")]
            and type(mismatch) in (int, float)
            and 0.0 <= mismatch <= 0.5):
        return False
    return baseline.get("classification") == classify(rate)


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


# Route-transient inference failures (2026-12-28, real machine):
# one connection reset from the local model server flips the
# backend offline (transport_lost clears availability), so for
# the seconds until discovery refresh restores it every
# background think request is rejected instantly with
# no_viable_route -- no generation is even attempted.  The
# transport circuit breaker (circuit_open, 60s) and a full
# background queue (queue_full) reject the same way, and a
# dispatched attempt that dies on the wire is transport_failure.
# Dialogue waits for the route to return; background measurement
# did not, so its three rounds all failed inside one outage
# window (13:15:51-13:16:15 JST) or in the startup window before
# discovery first restored availability (13:05, 11s after start),
# and the one-hour re-measure cooldown then buried the skill.
# These codes are therefore waited out, bounded, inside the
# measurement instead of being counted as failed rounds.  The
# classification thresholds do not move: a waited-out round is
# still answered by the bare model on the same unseen inputs, or
# it is not measured at all.
TRANSIENT_ROUTE_CODES = ("no_viable_route", "circuit_open",
                         "queue_full", "transport_failure")
ROUTE_WAIT_SECONDS = 120.0
ROUTE_POLL_SECONDS = 5.0


def _failure_code(exc):
    for code in TRANSIENT_ROUTE_CODES:
        if getattr(exc, code, None):
            return code
    return None


def _failure_label(exc):
    code = _failure_code(exc) or getattr(exc, "failure_kind", None)
    return (type(exc).__name__ + ":" + code if code
            else type(exc).__name__)


# A round that produced no readable answers at all (schema
# validation failed, empty content, generation truncated) is
# instrument failure, not evidence about the model: on the real
# machine (2026-12-28 13:33 JST) one of three rounds answered
# (8/8 readable) and two died that way, so the measurement was
# discarded as unmeasured despite a clean round.  Such rounds
# are retried, bounded, until the required rounds have actually
# answered or the extra attempts run out.  The rate is still
# over answered trials only, thresholds unchanged; a model
# that never produces a readable answer still ends unmeasured.
MAX_EXTRA_ROUND_ATTEMPTS = 4
# Certification-evidence measurement queues ahead of ordinary
# background cognition (priority 14) instead of behind every
# session turn: one measured round waited 71s in queue on the
# real machine, and a two-skill sweep at that pace cannot
# drain.  Dialogue (priority <= 2) still preempts it.
MEASUREMENT_PRIORITY = 6


async def _measure_once(deliberation, task, *, rounds=ROUNDS,
                        max_examples=MAX_EXAMPLES,
                        explicit_format=False, budget_seconds=None,
                        prior=None, checkpoint=None,
                        route_wait_seconds=ROUTE_WAIT_SECONDS,
                        route_poll_seconds=ROUTE_POLL_SECONDS,
                        sleep=None):
    """One measurement attempt; see ``measure`` for the contract.

    Budgeted calls are resumable: completed rounds (and, when the
    budget is smaller than one full round can fit, completed
    chunks of a round) are checkpointed as aggregates only, and a
    later call with ``prior`` continues from there instead of
    restarting.  Three sequential full rounds cannot fit the
    learning run's 60-second measurement arm; cancelling the whole
    measurement discarded every completed round, so the baseline
    timed out on every attempt and never completed.
    """
    import time as _time
    deadline = (None if budget_seconds is None
                else _time.monotonic() + max(0.0, budget_seconds))
    pairs = list(task.holdout)[:max_examples]
    if not pairs:
        return {"status": "unmeasured", "reason": "no_unseen_examples",
                "classification": "unmeasured", "exact_rate": None,
                "at": now()}
    state = {
        "correct": 0, "trials": 0, "readable": 0,
        "format_mismatch": 0, "format_normalised": 0,
        "completed_rounds": 0, "failed_rounds": 0,
        "chunk_index": 0, "failures": [],
        "route_waits": 0, "round_retries": 0,
        "identities": [], "chunk_size": None,
        "explicit_format": bool(explicit_format)}
    if isinstance(prior, dict) and prior.get(
            "explicit_format") == bool(explicit_format) and \
            (prior.get("completed_rounds") or 0) < rounds:
        # A prior that already spent every round (all failed, or
        # format-mismatched) is not resumable progress; start
        # fresh instead of returning its verdict forever.
        for field in state:
            if field in prior:
                state[field] = prior[field]
    chunk_size = state.get("chunk_size") or (
        2 if budget_seconds is not None and budget_seconds < 120
        and len(pairs) > 2 else len(pairs))
    state["chunk_size"] = chunk_size
    chunks = [pairs[i:i + chunk_size]
              for i in range(0, len(pairs), chunk_size)]
    budget_spent = False
    failures_this_call = 0
    route_waited = 0.0
    if sleep is None:
        import asyncio as _asyncio
        sleep = _asyncio.sleep
    while state["completed_rounds"] < rounds:
        while state["chunk_index"] < len(chunks):
            if deadline is not None and \
                    deadline - _time.monotonic() <= 0.1:
                budget_spent = True
                break
            chunk = chunks[state["chunk_index"]]
            inputs = [pair[0] for pair in chunk]
            expected = [pair[1] for pair in chunk]
            schema = _answer_schema(task.output_type, len(chunk))
            tokens = min(2048, 256 + 192 * len(chunk))
            timeout = 120
            if deadline is not None:
                timeout = max(1.0, min(
                    120.0, deadline - _time.monotonic()))
            try:
                instruction = (
                    "次の課題を、既存スキルや教材なしで、素の推論だけで解いてください。"
                    "inputsの各入力に対する答えを、同じ順序でanswersに入れてください。"
                    "答えの型はoutput_typeに従ってください。分からなくても最善の答えを入れてください。")
                if explicit_format:
                    instruction += (
                        "形式の指定: answersは入力と同数の要素を持つ配列で、"
                        + _FORMAT_HINTS.get(
                            task.output_type,
                            "answersの各要素はoutput_typeの型そのもの")
                        + "にしてください。説明文や単位を付けないでください。")
                response, returned_model = await deliberation.infer(
                    "学習前ベースライン測定", instruction,
                    {"current_eva": {"status": "baseline_measurement"},
                     "task": task.description,
                     "input_type": task.input_type,
                     "output_type": task.output_type,
                     "inputs": inputs},
                    schema, tokens=tokens, timeout=timeout,
                    report_failure=True, lean_contract=True,
                    priority=MEASUREMENT_PRIORITY)
            except Exception as exc:  # measurement must not block
                # A route-transient rejection measured the outage,
                # not the model: wait for the route (bounded, and
                # inside any budget deadline) and retry the same
                # chunk instead of spending a round on it.
                if _failure_code(exc) is not None and \
                        route_waited < route_wait_seconds:
                    wait = min(
                        route_wait_seconds - route_waited,
                        max(route_poll_seconds,
                            float(getattr(exc, "retry_after_s", 0)
                                  or 0) + 0.5))
                    if deadline is not None:
                        # Leave room to actually infer afterwards;
                        # a wait that eats the whole budget arm
                        # only defers to the checkpoint resume.
                        wait = min(wait, deadline
                                   - _time.monotonic() - 15.0)
                    if wait > 0:
                        route_waited += wait
                        state["route_waits"] = \
                            state.get("route_waits", 0) + 1
                        if checkpoint is not None:
                            checkpoint(dict(state))
                        await sleep(wait)
                        continue
                if _failure_code(exc) is None and \
                        type(exc).__name__ in (
                        "InferenceUnavailable",
                        "IncompleteGeneration") and \
                        state.get("round_retries", 0) < \
                        MAX_EXTRA_ROUND_ATTEMPTS and \
                        (deadline is None or deadline
                         - _time.monotonic() > 20.0):
                    state["round_retries"] = \
                        state.get("round_retries", 0) + 1
                    state["failures"] = [
                        *state["failures"],
                        _failure_label(exc)][-12:]
                    if checkpoint is not None:
                        checkpoint(dict(state))
                    continue
                state["failures"] = [
                    *state["failures"], _failure_label(exc)][-12:]
                failures_this_call += 1
                if checkpoint is not None:
                    checkpoint(dict(state))
                # A failing model is retried on the next attempt,
                # not hammered inside this one; without a budget
                # the historical three tries still happen.
                if budget_seconds is not None and \
                        failures_this_call >= 2:
                    budget_spent = True
                    break
                if budget_seconds is None:
                    # Count this as a spent round, as before.
                    state["completed_rounds"] += 0
                    state["chunk_index"] = len(chunks)
                    break
                continue
            answers = response.get("answers") \
                if isinstance(response, dict) else None
            if not isinstance(answers, list):
                if state.get("round_retries", 0) < \
                        MAX_EXTRA_ROUND_ATTEMPTS and \
                        (deadline is None or deadline
                         - _time.monotonic() > 20.0):
                    state["round_retries"] = \
                        state.get("round_retries", 0) + 1
                    state["failures"] = [
                        *state["failures"],
                        "invalid_response"][-12:]
                    if checkpoint is not None:
                        checkpoint(dict(state))
                    continue
                state["failures"] = [
                    *state["failures"], "invalid_response"][-12:]
                failures_this_call += 1
                if checkpoint is not None:
                    checkpoint(dict(state))
                if budget_seconds is not None:
                    if failures_this_call >= 2:
                        budget_spent = True
                        break
                    continue
                state["chunk_index"] = len(chunks)
                break
            identity = _model_identity(deliberation, returned_model)
            if identity not in state["identities"]:
                state["identities"] = [*state["identities"], identity]
            for index, want in enumerate(expected):
                state["trials"] += 1
                got = answers[index] if index < len(answers) else None
                value, is_readable, folded = _normalise(got, want)
                if not is_readable:
                    state["format_mismatch"] += 1
                    continue
                state["readable"] += 1
                state["format_normalised"] += int(folded)
                if exact_match(value, want):
                    state["correct"] += 1
            state["chunk_index"] += 1
            if checkpoint is not None:
                checkpoint(dict(state))
        if budget_spent:
            break
        if state["chunk_index"] >= len(chunks):
            # A round only counts when every chunk answered; a
            # failed round (chunk_index forced to the end without
            # answers) is tracked through failures instead.
            answered = state["trials"] >= (
                state["completed_rounds"] + 1) * len(pairs)
            if answered:
                state["completed_rounds"] += 1
            else:
                state["completed_rounds"] += 1
                state["failed_rounds"] = \
                    state.get("failed_rounds", 0) + 1
            state["chunk_index"] = 0
            if checkpoint is not None:
                checkpoint(dict(state))
    completed = state["completed_rounds"] - \
        state.get("failed_rounds", 0)
    identities = state["identities"]
    identity = identities[0] if identities else _model_identity(
        deliberation, None)
    models_seen = sorted({item["model_id"] for item in identities
                          if item.get("model_id")})
    trials = state["trials"]
    aggregate = {"failures": list(state["failures"]),
                 "correct": state["correct"], "trials": trials,
                 "readable": state["readable"],
                 "format_mismatch": state["format_mismatch"],
                 "format_normalised": state["format_normalised"],
                 "format_mismatch_rate": (
                     round(state["format_mismatch"] / trials, 4)
                     if trials else None),
                 "content_rate": (
                     round(state["correct"] / state["readable"], 4)
                     if state["readable"] else None),
                 "route_waits": state.get("route_waits", 0),
                 "round_retries": state.get("round_retries", 0),
                 "models": models_seen, **identity}
    partial = {"partial": dict(state),
               "rounds_completed": completed,
               "rounds_required": rounds}
    if completed < rounds and budget_spent:
        return {"status": "unmeasured",
                "reason": "measurement_budget_exhausted",
                "classification": "unmeasured", "exact_rate": None,
                "examples": len(pairs), "at": now(),
                **aggregate, **partial}
    if completed < 2 or not trials:
        return {"status": "unmeasured",
                "reason": "model_unavailable:" + ",".join(
                    state["failures"][:3])
                if state["failures"] else "insufficient_rounds",
                "classification": "unmeasured", "exact_rate": None,
                "examples": len(pairs), "at": now(),
                **aggregate, **partial}
    if len(models_seen) > 1 or not models_seen:
        return {"status": "unmeasured",
                "reason": "mixed_models" if len(models_seen) > 1
                else "model_unknown",
                "classification": "unmeasured", "exact_rate": None,
                "examples": len(pairs), "at": now(),
                **aggregate, **partial}
    if state["format_mismatch"] * 2 > trials:
        return {"status": "unmeasured", "reason": "format_mismatch",
                "classification": "unmeasured", "exact_rate": None,
                "examples": len(pairs), "at": now(),
                **aggregate, **partial}
    rate = state["correct"] / trials
    return {"status": "measured", "exact_rate": round(rate, 4),
            "rounds": completed, "examples": len(pairs),
            "classification": classify(rate),
            "scope": "model_alone_no_skills_no_material_unseen_inputs",
            "at": now(), **aggregate}


async def measure(deliberation, task, *, rounds=ROUNDS,
                  max_examples=MAX_EXAMPLES, budget_seconds=None,
                  prior=None, checkpoint=None,
                  route_wait_seconds=ROUTE_WAIT_SECONDS,
                  route_poll_seconds=ROUTE_POLL_SECONDS,
                  sleep=None):
    """Measure the bare model on unseen inputs of ``task``.

    ``deliberation`` is the cognition Deliberation (model inference
    only; the packet carries the task statement and inputs, nothing
    else).  Returns an aggregate record; never raises for ordinary
    inference failure -- that is ``unmeasured``, not a zero.

    An unmeasured result is not a dead end.  When the instrument
    failed (answers mostly unreadable in form, rounds split
    across models, or a round timed out), the measurement is
    retried once here -- with the answer form stated explicitly
    after a format failure, and with half the inputs per call
    after a timeout -- because the model was never actually
    measured.  When the budget ran out mid-measurement, the
    partial aggregates are returned (and checkpointed) so the
    next attempt resumes the remaining rounds instead of
    restarting; when the model itself was unavailable, the
    record carries a recheck condition and ``cached_measure``
    keeps it pending for the next attempt instead of caching it
    as a result.
    """
    import time as _time
    started = _time.monotonic()
    record = await _measure_once(
        deliberation, task, rounds=rounds,
        max_examples=max_examples, budget_seconds=budget_seconds,
        prior=prior, checkpoint=checkpoint,
        route_wait_seconds=route_wait_seconds,
        route_poll_seconds=route_poll_seconds, sleep=sleep)
    if record.get("status") == "measured":
        return {**record, "measurement_attempts": 1}
    reason = record.get("reason") or ""
    # A timeout under a budget is already handled by chunking
    # and checkpoint resume: the partial rounds are the exit,
    # and a split retry here would discard them and restart
    # from zero inside the same budget.  The split retry is
    # the exit for an unbudgeted measurement, which has no
    # checkpoint to resume from.
    timed_out = budget_seconds is None and any(
        "timeout" in str(name).lower()
        for name in record.get("failures") or [])
    if reason == "format_mismatch" or reason in (
            "mixed_models", "model_unknown") or timed_out:
        remaining = None
        if budget_seconds is not None:
            remaining = budget_seconds - (
                _time.monotonic() - started)
            if remaining <= 1.0:
                return {**record, "measurement_attempts": 1,
                        "retryable": True,
                        "recheck_condition":
                            "next_learning_attempt_or_model_return"}
        # A timeout measured the wait, not the model.  Retry once
        # with half the inputs per call (never below the four
        # unseen examples a task must carry, taken in the same
        # deterministic order): a shorter answer is the split
        # that can finish inside the same per-round timeout.
        # The thresholds do not move -- the rate is still over
        # every trial of the retry, read the same way.  A split
        # retry measures a different example set, so it does not
        # write into the full measurement's checkpoint.
        retry_examples = max_examples
        if timed_out and reason not in (
                "format_mismatch", "mixed_models",
                "model_unknown"):
            retry_examples = max(4, max_examples // 2)
        retry = await _measure_once(
            deliberation, task, rounds=rounds,
            max_examples=retry_examples,
            explicit_format=reason == "format_mismatch",
            budget_seconds=remaining,
            checkpoint=(checkpoint
                        if retry_examples == max_examples
                        else None),
            route_wait_seconds=route_wait_seconds,
            route_poll_seconds=route_poll_seconds, sleep=sleep)
        retry = {**retry, "measurement_attempts": 2,
                 "remeasured_after": (
                     "timeout_split" if timed_out
                     and retry_examples != max_examples
                     else "timeout" if timed_out else reason)}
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


async def cached_measure(store, deliberation, task,
                         budget_seconds=None):
    """Measure once per task revision; reuse the pre-learning record.

    A cached record was still measured before this task was learned,
    so reuse keeps the definition while sparing repeated inference
    on every retry.  An unmeasured result is kept as a pending
    re-measurement (status ``unmeasured``, attempt count, recheck
    condition, and the partial round aggregates) -- never reused
    as a result, and visible instead of silently absent -- so the
    next attempt resumes the remaining rounds when the model is
    back, and a later measured record replaces it.  Partial rounds
    are checkpointed as they complete, so even a cancelled call
    does not lose the rounds already measured.
    """
    key = cache_key(task)
    cached = store.get("operational", key, {})
    if cached.get("status") == "measured" and _cache_usable(
            store, cached):
        return {**cached, "reused": True}
    attempts = (cached.get("pending_attempts") or 0) + 1 \
        if cached.get("status") == "unmeasured" else 1

    def checkpoint(partial):
        stored = {"status": "unmeasured",
                  "reason": "measurement_in_progress",
                  "classification": "unmeasured",
                  "exact_rate": None, "kind": "model_baseline",
                  "task": task.key, "partial": partial,
                  "rounds_completed":
                      partial.get("completed_rounds", 0)
                      - partial.get("failed_rounds", 0),
                  "pending_attempts": attempts,
                  "retryable": True,
                  "recheck_condition":
                      "next_learning_attempt_or_model_return",
                  "at": now()}
        with store.local_experience():
            store.put("operational", key, stored)

    record = await measure(
        deliberation, task, budget_seconds=budget_seconds,
        prior=cached.get("partial"), checkpoint=checkpoint)
    stored = {**record, "kind": "model_baseline",
              "task": task.key,
              **({"pending_attempts": attempts}
                 if record.get("status") != "measured" else {})}
    if record.get("status") == "measured":
        stored.pop("partial", None)
    with store.local_experience():
        store.put("operational", key, stored)
    return record
