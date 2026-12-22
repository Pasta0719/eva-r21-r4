"""Host-only status projection; not a reader, verifier, launcher or admission path."""
import re
from dataclasses import dataclass
from enum import Enum


class Milestone(Enum):
    A = "a_protected_adoption"
    B = "b_inherited_acquisition"
    COMPARISON = "same_b_comparison"
    C = "c_outcome_use"
    SECOND_TYPED_METHOD = "second_typed_method"


_ALLOWED = {
    Milestone.A: frozenset(("verified", "not_adopted", "unavailable")),
    Milestone.B: frozenset(("verified", "not_observed", "unavailable")),
    Milestone.COMPARISON: frozenset(("positive", "negative", "tie", "inconclusive",
                                    "outside_scope", "unavailable")),
    Milestone.C: frozenset(("verified", "not_observed", "unavailable")),
    Milestone.SECOND_TYPED_METHOD: frozenset(("measured_declined", "measured_not_qualified",
                                             "adopted_verified", "both_reopened_verified", "unavailable")),
}


@dataclass(frozen=True)
class VerifiedObservation:
    """Issued by the trusted caller from its completed protected readback."""
    run: str
    milestone: Milestone
    status: str


def project(*, run, read_verified, current):
    """Expose only fixed strings for the exact live supervisor run.

    read_verified is a bounded, side-effect-free host callback. The upstream
    supervisor, not this module, checks evaluator authority, deployed model,
    protected records and their cross-role lineage. No disk access here.
    """
    if (type(run) is not str or re.fullmatch(r"[0-9a-f]{64}",run) is None
            or run == "0"*64 or not callable(read_verified) or not callable(current)):
        raise PermissionError("growth_status_unbound")
    if current(run) is not True:
        raise PermissionError("growth_status_not_current")
    items=read_verified(run)
    if type(items) is not tuple or len(items)>len(_ALLOWED):
        raise PermissionError("growth_status_bad_observation")
    output={}
    for item in items:
        if (type(item) is not VerifiedObservation or type(item.run) is not str
                or item.run != run or type(item.milestone) is not Milestone
                or type(item.status) is not str or item.status not in _ALLOWED[item.milestone]
                or item.milestone.value in output):
            raise PermissionError("growth_status_bad_observation")
        output[item.milestone.value]=item.status
    if current(run) is not True:
        raise PermissionError("growth_status_not_current")
    return output
