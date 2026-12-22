"""Bounds for the keyless continuation only; independent evaluator deadlines are unchanged."""
MIN_SECONDS = 10
MAX_SECONDS = 3660
SHUTDOWN_SECONDS = 20
PROTECTED_PHASE_MAX = 900


def valid(seconds):
    return type(seconds) is int and MIN_SECONDS <= seconds <= MAX_SECONDS


def supervisor_deadline(seconds):
    if not valid(seconds):
        raise ValueError("preview_continuation_deadline")
    return seconds + SHUTDOWN_SECONDS


def frames(deadline):
    return 2048 if deadline > PROTECTED_PHASE_MAX else 128
