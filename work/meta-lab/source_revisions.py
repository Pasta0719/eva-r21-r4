"""Render bounded source mutations. Never import candidate-supplied Python."""
from pathlib import Path

MODES = ("scan", "reverse", "split", "shuffle")
GOAL = "人類を助け、ともに歩む"
SCORES = {
    0: "(minority, 0, 0)",
    1: "(minority / cost, 0, 0)",
    # Prefer any split that keeps worst remaining hypothesis depth in the
    # smallest binary bucket, then favor cheaper measurements.
    3: "(minority, 0, 0)",
    2: "(-((total - minority - 1).bit_length()), -cost, minority)",
}


def source(rank=(), bias=0):
    if type(bias) is not int or bias not in SCORES:
        raise ValueError("unknown_edit")
    rank = tuple(rank)
    if rank and sorted(rank) != sorted(MODES):
        raise ValueError("unknown_order")
    acquisition = "min(default, alternate)" if bias == 3 else "default"
    return (f"GOAL = {GOAL!r}\n"
            f"PRIORITY = {rank!r}\n"
            "def place(mode):\n"
            "    return PRIORITY.index(mode) if PRIORITY else 0\n"
            "def measure(minority, total, cost):\n"
            f"    return {SCORES[bias]}\n"
            "def acquisition_cost(default, alternate):\n"
            f"    return {acquisition}\n")


def execution(rank=(), bias=0, revision=None):
    """Only this renderer's exact bytes are executable, never a proposed blob."""
    right = source(rank, bias)
    if revision is not None and Path(revision).read_bytes() != right.encode("utf-8"):
        raise ValueError("source_revision_mismatch")
    scope = {"__builtins__": {"min": min}}
    exec(compile(right, "<bounded-lab-revision>", "exec"), scope, scope)
    return scope


def publish(path, rank=(), bias=0):
    with Path(path).open("x", encoding="utf-8", newline="\n") as out:
        out.write(source(rank, bias))
