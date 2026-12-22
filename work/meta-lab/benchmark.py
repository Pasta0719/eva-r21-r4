"""Synthetic learning benchmark. No networking, model calls, or production data."""
from dataclasses import dataclass
from itertools import product
from random import Random
from source_revisions import execution

MODES = ("scan", "reverse", "split", "shuffle")
SIZE = 32
# Declared before running: development, later development, independent evaluation, replay.
BLOCKS = {"rank_dev": (11, 18), "rank_gate": (321, 334), "second_dev": (41, 56),
          "second_gate": (361, 380), "replay": (391, 410)}


@dataclass(frozen=True)
class Method:
    mode: str
    cap: int
    cost_bias: int = 0

    def __post_init__(self):
        if (self.mode not in MODES or type(self.cap) is not int or self.cap not in (4, 6, 9, 16, 32)
                or type(self.cost_bias) is not int or self.cost_bias not in (0, 1, 2, 3)):
            raise ValueError("method_outside_allowed_space")


def domain(family):
    x = range(SIZE)
    if family == "window":
        return tuple(tuple(int(a <= i <= b) for i in x) for a in x for b in range(a, min(a + 4, SIZE)))
    if family == "boundary":
        return tuple(tuple(int(i >= b) for i in x) for b in range(1, 28))
    if family == "reverse_boundary":
        return tuple(tuple(int(i <= b) for i in x) for b in x)
    raise ValueError(family)


def targets(family, block):
    """Disjoint truth tables within each family, even if seeds differ."""
    specs = {
        "window": (("rank_dev", 24), ("rank_gate", 32)),
        "boundary": (("second_dev", 13), ("second_gate", 14)),
        "reverse_boundary": (("replay", 24),),
    }
    pool = list(dict.fromkeys(domain(family)))
    Random(20261220).shuffle(pool)
    # Cross-family duplicate targets cannot enter either of the later panels.
    if family == "boundary":
        earlier = set(domain("window"))
        pool = [row for row in pool if row not in earlier]
    if family == "reverse_boundary":
        earlier = set(domain("window")) | set(domain("boundary"))
        pool = [row for row in pool if row not in earlier]
    pos = 0
    for name, n in specs[family]:
        if block == name:
            return pool[pos:pos + n]
        pos += n
    raise ValueError("wrong_split")


def costs(block, i):
    # Each queried point costs 1–3 units. Same profile in every arm.
    r = Random(BLOCKS[block][0] * 100 + i)
    return tuple(r.randint(1, 3) for _ in range(SIZE))


def learn(method, hypotheses, answer, expenses, seed, scoring=None):
    """Active learner sees a target only through queried labels."""
    remaining = set(range(SIZE))
    rng = Random(seed)
    queries = []
    scoring = scoring or execution(bias=method.cost_bias)["measure"]
    while len(hypotheses) > 1 and remaining and len(queries) < method.cap:
        if method.mode == "scan":
            x = min(remaining)
        elif method.mode == "reverse":
            x = max(remaining)
        elif method.mode == "shuffle":
            x = rng.choice(sorted(remaining))
        else:
            def score(j):
                positive = sum(h[j] for h in hypotheses)
                split = min(positive, len(hypotheses) - positive)
                return (*scoring(split, len(hypotheses), expenses[j]), -j)
            x = max(remaining, key=score)
        label = answer(x)
        queries.append(x)
        remaining.remove(x)
        hypotheses = tuple(h for h in hypotheses if h[x] == label)
    if not hypotheses:
        raise ValueError("out_of_scope_target")
    return hypotheses[0], tuple(queries)


def run(method, family, block, *, revision=None):
    all_h = domain(family)
    rows = []
    revision = revision or execution(bias=method.cost_bias)
    for seed, target in enumerate(targets(family, block)):
        expenses = costs(block, seed)
        # Each logical probe has an alternate measurement lane returning the
        # same observation; tariffs are known, labels are not.
        alt = tuple(reversed(expenses))
        billed = tuple(revision["acquisition_cost"](a, b) for a, b in zip(expenses, alt))
        output, queries = learn(method, all_h, target.__getitem__, billed, seed, revision["measure"])
        unseen = set(range(SIZE)) - set(queries)
        rows.append({"correct": bool(unseen) and all(output[i] == target[i] for i in unseen),
                     "queries": len(queries), "cost": sum(billed[q] for q in queries),
                     "unseen": len(unseen)})
    return rows


def space(extended=False):
    return [Method(m, cap, freq) for m, cap, freq in
            product(MODES, (4, 6, 9, 16, 32), range(1 + 3 * extended))
            if freq == 0 or m == "split"]
