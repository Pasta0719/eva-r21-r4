"""Local observer history across permission revisions; never stores source bodies."""
from ..kernel import digest

GROUPS = ("context", "observation_pipeline", "activities", "growth")
ROW_LISTS = ("concepts", "relations", "concept_history", "experience_access")
TELEMETRY = ("inference", "emotion")


def revision_token(value):
    if (isinstance(value, (list, tuple)) and len(value) == 3
            and all(type(v) is int and v >= 0 for v in value[:2])
            and type(value[2]) is str and len(value[2]) == 64
            and all(c in "0123456789abcdef" for c in value[2])):
        return tuple(value)
    return None


def _hash(value):
    try:
        return digest(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _reference(value):
    if isinstance(value, list):
        return ("list", tuple(_hash(row) for row in value))
    return ("value", _hash(value))


def _authorized(reference, current):
    kind, expected = reference
    if kind == "list":
        if not isinstance(current, list):
            return []
        live = {key: row for row in current if (key := _hash(row)) is not None}
        return [live[key] for key in expected if key in live]
    return current if expected is not None and expected == _hash(current) else None


def telemetry(frame):
    # These sampler fields carry operational counts/models and numeric affect
    # only; provider text is handled by the separately epoch-bound feed.
    return {name: frame[name] for name in TELEMETRY if name in frame}


def references(frame):
    """Digest only, never a second hidden copy of previously displayed text."""
    return (
        {key: _reference(frame[key]) for key in ROW_LISTS if key in frame},
        {key: {part: _reference(value) for part, value in frame[key].items()}
         for key in GROUPS if isinstance(frame.get(key), dict)},
    )


def reproject(redacted, old_refs, current):
    # Exact rows newly authorized by the sampler may be restored in their
    # historical frame. Never reconstruct old content from a string/ID match.
    rows, groups = old_refs
    result = dict(redacted)
    for key, ref in rows.items():
        if (value := _authorized(ref, current.get(key))) is not None:
            result[key] = value
    for key, parts in groups.items():
        view = current.get(key, {})
        if isinstance(view, dict):
            result[key] = {part: value for part, ref in parts.items()
                           if (value := _authorized(ref, view.get(part))) is not None}
    return result
