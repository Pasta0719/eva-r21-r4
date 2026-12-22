"""Reference data only for the disposable, non-networked synthetic pilot.

This module does not create authority, read a profile or take candidate input.
Call only in the protected material process, after the host pins the scope.
Never mount its seed or returned private partitions into a model/runtime role.
"""
from hashlib import sha256
from secrets import SystemRandom
from statistics import median

from eva.dsl import node, validate
from eva.kernel import canonical
from eva.perception.example_manifest import parse_table

_PHASES = {"initial": 0, "trial": 1, "later": 2, "followup-trial": 3, "followup-later": 4}
_LATER = {"later", "followup-later"}
_SPLITS = ("training", "holdout", "replay")
_COUNT = 8
_MAX_ROUND = 64


def _bytes(value):
    return canonical(value).encode("utf-8")


def _target(phase, group):
    # These are independently specified, benign list-processing tasks within
    # a supported plan family. The previous scalar tasks had no typed plans.
    op, aggregate = (("max", max) if phase in _LATER else
                     (("sum", sum), ("median", median))[group])
    v = node("input", "nums")
    item = node("item", "num")
    program = {"input_type": "nums", "output_type": "num",
               "ast": node(op, "num", node("map", "nums", v, node("abs", "num", item)))}
    validate(program, {})
    return program, lambda xs: aggregate(abs(v) for v in xs)


def _round_base(round_number):
    if type(round_number) is not int or not 3 <= round_number <= _MAX_ROUND:
        raise ValueError("synthetic continuation round out of bounds")
    return 30000 + 10000 * (round_number - 3)


def _anchor_start(phase,group,split,*,round_number=None):
    if round_number is None:
        return 1000 * (1 + 6 * _PHASES[phase] + 3 * group + _SPLITS.index(split))
    if phase not in {"followup-trial", "followup-later"}:
        raise ValueError("only a signed continuation may use an indexed partition")
    if type(round_number) is int and round_number == 2:
        return _anchor_start(phase,group,split)
    return _round_base(round_number) + 1000 * (
        (6 if phase == "followup-later" else 0) + 3 * group + _SPLITS.index(split))


def is_followup_trial_input(group,split,values,*,round_number=2):
    """Server-side check against the designated disjoint partition, not a manifest claim."""
    if (type(group) is not int or group not in (0,1) or split not in _SPLITS
            or type(values) not in (list,tuple) or len(values)!=5
            or not all(type(x) in (int,float) for x in values)):
        return False
    anchors=sorted(map(abs,values))
    try:
        if round_number is None:
            return False
        start=_anchor_start("followup-trial",group,split,round_number=round_number)
    except ValueError:
        return False
    return anchors[-2]<600 and start<=anchors[-1]<start+1000


def synthetic_cohort(phase, *, round_number=None):
    """Return canonical manifest and exact input bytes; no signing or authority."""
    if type(phase) is not str or phase not in _PHASES:
        raise ValueError("unknown synthetic phase")
    coordinate = phase if round_number in (None, 2) else f"{phase}-r{round_number}"
    groups, files = [], {}
    for group in range(1 if phase in _LATER else 2):
        reference, answer = _target(phase, group)
        schema = {"dataset": f"synthetic-{coordinate}-{group}", "input_type": "nums",
                  "output_type": "num", "criterion": "Exact numeric equality",
                  "context": "Synthetic signed-list aggregation after absolute value; no external or user data."}
        entries = {}
        for split in _SPLITS:
            # Coordinates reserve disjoint domains across phases, groups and
            # splits, even when each phase is generated in its own process.
            start = _anchor_start(phase,group,split,round_number=round_number)
            random = SystemRandom()
            xs = []
            # ReplayReader accepts at most four sealed input-only cases.
            count = 4 if split == "replay" else _COUNT
            for ordinal, anchor in enumerate(random.sample(range(start, start+1000), count)):
                # The disjoint anchor dominates by magnitude, with balanced
                # signs and cycling positions. max(raw), abs(max(raw)), and
                # fixed-position selection cannot satisfy the later controls.
                tail = random.sample(range(1, 600), 4)
                row = [-tail[0], tail[1], -tail[2], tail[3]]
                random.shuffle(row)
                row.insert(ordinal % 5, -anchor if ordinal % 2 else anchor)
                xs.append(row)
            rows = [[x] if split == "replay" else [x, answer(x)] for x in xs]
            body = _bytes({"format": "eva-observed-examples/1",
                           "split": split, "schema": schema, "rows": rows})
            if parse_table(body.decode("utf-8")) != (schema, split, rows):
                raise ValueError("generated material is not an observation table")
            name = f"{coordinate}-{group}-{split}.json"
            files[name] = body
            entries[split] = {"name": name, "sha256": sha256(body).hexdigest()}
        groups.append({"files": entries, "reference": reference})
    return {"format": "eva-preview-cohort-inputs/1", "groups": groups}, files
