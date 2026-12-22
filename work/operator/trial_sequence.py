"""Trusted owner-side launch order; no evaluator/candidate policy change."""
from dataclasses import dataclass
import os

from supervise_phase import _supervise_phase


@dataclass(frozen=True)
class _Launch:
    command: tuple[str, ...]
    executable: str
    home: str
    uid: int
    gid: int
    deadline: int


def _trial_sequence(warm, cold, *, await_published_handoff):
    """The evaluator reaches the original trial, closes, and publishes first.

    The owner-controlled launcher supplies immutable commands. Warm's entry
    must publish only from the existing stopped-profile corroborator and root
    outside the cold profile. The handoff callback is trusted provisioning,
    not stdout, the candidate database, or an externally supplied path.
    """
    if (type(warm) is not _Launch or type(cold) is not _Launch
            or warm.uid == cold.uid or warm.gid == cold.gid or warm.home == cold.home
            or not callable(await_published_handoff)):
        raise PermissionError("preview_distinct_launch_required")
    _supervise_phase(argv=warm.command, role_executable=warm.executable, home=warm.home,
                     uid=warm.uid, gid=warm.gid, isolated=True, deadline=warm.deadline)
    result = await_published_handoff()
    if type(result) is not tuple or len(result) != 2:
        raise PermissionError("preview_no_corroborated_handoff")
    fd, pin = result
    if type(fd) is not int or fd <= 2:
        raise PermissionError("preview_no_corroborated_handoff")
    try:
        if type(pin) is not str or len(pin) != 64 or any(c not in "0123456789abcdef" for c in pin):
            raise PermissionError("preview_no_corroborated_handoff")
        _supervise_phase(argv=(*cold.command, pin), role_executable=cold.executable, home=cold.home,
                         uid=cold.uid, gid=cold.gid, isolated=False, deadline=cold.deadline,
                         receipt_fd=fd)
    finally:
        os.close(fd)
