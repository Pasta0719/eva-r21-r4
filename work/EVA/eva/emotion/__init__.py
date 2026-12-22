import math
from datetime import UTC, datetime

from ..interest_record import fraction
from ..kernel import unit

BASELINE = {
    "valence": .55, "arousal": .35, "perceived_control": .60, "curiosity": .65,
    "satisfaction": .45, "frustration": .20, "social_interest": .56,
}


def fractions(state, keys=tuple(BASELINE)):
    """Project stored model state onto bounded channels, without a write."""
    record = state if isinstance(state, dict) else {}
    return {key: fraction(record.get(key), BASELINE[key]) for key in keys}


def read_fractions(store, keys=tuple(BASELINE)):
    return fractions(store.get("emotion_states", "current"), keys)


def _elapsed(at, timestamp):
    # An old record can have no trustworthy clock. Retain valid current
    # values rather than inventing decay toward the baseline.
    if isinstance(timestamp, str):
        try:
            prior = datetime.fromisoformat(timestamp)
            if prior.utcoffset() is not None and at.utcoffset() is not None:
                return max(0., (at - prior).total_seconds())
        except (ValueError, OverflowError):
            pass
    return 0.


def update(store, *, success=.5, novelty=0., social=0., error=0., pressure=0., stagnation=0.,
           intensity=1., at=None):
    previous = store.get("emotion_states", "current")
    at = at or datetime.now(UTC)
    if not isinstance(previous, dict):
        previous = {}
    dt = _elapsed(at, previous.get("timestamp"))
    success, novelty, social, error, pressure, stagnation = map(unit, (success, novelty, social, error, pressure, stagnation))
    delta = 2 * (success - .5)
    stimuli = {
        "valence": .22 * delta - .08 * pressure,
        "arousal": .12 * novelty + .16 * error + .09 * pressure - .08 * stagnation,
        "perceived_control": .18 * delta - .12 * error - .06 * pressure,
        "curiosity": .16 * novelty + .07 * error - .16 * stagnation,
        "satisfaction": .24 * delta + .05 * novelty,
        "frustration": -.16 * delta + .17 * error + .12 * stagnation + .05 * pressure,
        "social_interest": .20 * social + .04 * delta,
    }
    recovery = math.exp(-dt / 720)
    state = store.get("operational", "emotion_response", {})
    receptivity = fraction(state.get("receptivity"), 1.) if isinstance(state, dict) else 1.
    available = 1 - (1 - receptivity) * math.exp(-dt / 32)
    strength = unit(intensity) * max(abs(delta), novelty, social, error, pressure, stagnation)
    step = min(.20, .11 * available * strength + .10 * (-math.expm1(-dt / 95)) * strength)
    response = {}
    channels = fractions(previous)
    for key, change in stimuli.items():
        # Prior versions allowed exact saturation. Bring legacy values into the recovery range once.
        value = min(.94, max(.06, channels[key]))
        recovered = BASELINE[key] + (value - BASELINE[key]) * recovery
        target = min(.88, max(.12, BASELINE[key] + change * unit(intensity)))
        response[key] = recovered + step * (target - recovered)
    response["timestamp"] = at.isoformat()
    with store.transaction():
        store.put("operational", "emotion_response", {"receptivity": max(.0, available - .16 * strength)})
        store.put("emotion_states", "current", response)
    return response
