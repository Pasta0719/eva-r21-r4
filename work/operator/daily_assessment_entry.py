"""Fixed WSL evaluator entry; no file arguments and nothing private before GO."""
import asyncio
import os
from pathlib import Path
import socket
import sys

_INPUT = Path("/daily-input")
_STATE = Path("/daily-state")
_VAULT = Path("/daily-retention")


def run(channel, inputs, state, retention):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from eva.evolution import Evolution
    from eva.learning import Task
    from eva.learning.daily_nomination_transfer import LIMIT
    from eva.memory import Store
    from daily_assessment_channel import Client
    from daily_assessment_reservation import _unique, assess_reserved
    from daily_protected_assessment import AssessmentBinding
    from daily_retention_vault import Vault, _guard
    import json
    import stat
    import time

    client = Client(channel)
    if not client.closed(None):
        raise PermissionError("daily_assessment_stop_unavailable")

    def read(name, limit):
        with (inputs / name).open("rb") as stream:
            data = stream.read(limit + 1)
        if not 0 < len(data) <= limit:
            raise ValueError("daily_assessment_material_size")
        return data

    raw = read("assignment.json", 262144)
    body = json.loads(raw, object_pairs_hook=_unique)
    if type(body) is not dict or body.keys() != {"binding", "task", "baseline", "learner_uid"}:
        raise ValueError("daily_assessment_assignment_shape")
    binding = AssessmentBinding(**body["binding"])
    task = Task(**body["task"])
    database = state / "judge.sqlite"
    _guard(database)
    scratch = state / "scratch"
    st = scratch.lstat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise PermissionError("daily_assessment_scratch_permissions")
    vault = Vault(retention)
    signer = Ed25519PrivateKey.from_private_bytes(read("signer.bin", 32))
    pin = read("verdict-public.bin", 32)
    if signer.public_key().public_bytes_raw() != pin:
        raise PermissionError("daily_assessment_signer_mismatch")
    store = Store(database)
    try:
        result = asyncio.run(assess_reserved(Evolution(store, scratch), binding, task,
            read("nomination.json", LIMIT), approval=read("approval.json", 8192),
            approval_signature=read("approval.bin", 64), reviewer_key=read("reviewer-public.bin", 32),
            closed=client.closed, clock=lambda: int(time.time()), pinned_public_key=pin,
            vault=vault, evaluator_uid=os.getuid(), learner_uid=body["learner_uid"],
            sign=signer.sign, baseline=body["baseline"]))
    finally:
        store.close()
    if not client.closed(binding):
        raise PermissionError("daily_assessment_stop_lost")
    client.verdict(result)


def main(args):
    if (len(args) != 2 or args[0] != "assess" or not args[1].isascii() or not args[1].isdecimal()
            or not 1 <= len(args[1]) <= 9 or int(args[1]) <= 2
            or os.getuid() <= 0 or os.getuid() != os.geteuid() or os.getgid() != os.getegid()):
        raise PermissionError("daily_assessment_invalid_entry")
    sys.path.insert(0, "/eva/operator")
    from launch_ready import _ready_then_wait
    with socket.socket(fileno=int(args[1])) as channel:
        _ready_then_wait(channel)
        sys.path[:0] = ["/eva/EVA", "/deps"]
        run(channel, _INPUT, _STATE, _VAULT)


if __name__ == "__main__":
    main(sys.argv[1:])
