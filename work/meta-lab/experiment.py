"""Bounded metasearch: learn how to search for a better way of learning."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
from random import Random
import subprocess
import sys

from benchmark import MODES, Method, run, space
from source_revisions import execution, publish
from meta_challenge import compare

SCHEMA = "eva-meta-lab/1"


def aggregate(rows):
    return {"tasks": len(rows), "correct": sum(r["correct"] for r in rows),
            "queries": sum(r["queries"] for r in rows), "cost": sum(r["cost"] for r in rows)}


def order(trace):
    """Avoid leaking any task answers into inherited search state."""
    by_mode = {mode: [] for mode in MODES}
    for method, measured in trace:
        by_mode[method.mode].append(measured)
    return sorted(MODES, key=lambda mode: (
        -sum(m["correct"] for m in by_mode[mode]),
        sum(m["cost"] for m in by_mode[mode]),
        mode))


def candidates(phase, rank=None, seed=0, revision=None):
    options = space(phase == 2)
    Random(seed).shuffle(options)
    if rank is not None:
        # Stable sort: prior only changes ordering, not candidate space.
        place = execution(rank, revision=revision)["place"]
        options.sort(key=lambda option: place(option.mode))
    return options


def valid_rank(rank):
    return isinstance(rank, list) and sorted(rank) == sorted(MODES)


def search(options, family, block, *, limit, cost_ceiling, query_ceiling=None):
    trace = []
    for method in options[:limit]:
        result = aggregate(run(method, family, block))
        trace.append((method, result))
        if result["correct"] == result["tasks"] and result["cost"] <= cost_ceiling and (query_ceiling is None or result["queries"] <= query_ceiling):
            return method, trace
    return None, trace


def report(trace):
    return {"candidates": len(trace), "label_queries": sum(r["queries"] for _, r in trace),
            "label_cost": sum(r["cost"] for _, r in trace),
            "attempts": [[asdict(m), stats] for m, stats in trace]}


def write_new(path, item):
    with path.open("x", encoding="utf-8") as out:
        json.dump(item, out, ensure_ascii=False, indent=2, sort_keys=True)
        out.write("\n")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_state(state):
    if state.get("schema") != SCHEMA or not valid_rank(state.get("rank")):
        raise ValueError("invalid_state")
    if state.get("generation") != 1 or state.get("scope") != "synthetic_benchmark":
        raise ValueError("invalid_state")
    if state.get("gate") != validate_rank(state["rank"], state["per_task_ceiling"]):
        raise ValueError("rank_evidence_mismatch")
    if not state["gate"]["accept"]:
        raise ValueError("rank_not_adopted")
    return state["rank"]


def validate_rank(rank, per_task_ceiling):
    if not valid_rank(rank):
        raise ValueError("invalid_rank")
    if type(per_task_ceiling) is not int or not 1 <= per_task_ceiling <= 96:
        raise ValueError("invalid_cost_ceiling")
    ceiling = per_task_ceiling * 32
    # Repeat matched candidate-order comparisons, not one specially chosen order.
    pairs = []
    for seed in range(12):
        a, at = search(candidates(1, rank, seed), "window", "rank_gate", limit=20, cost_ceiling=ceiling)
        b, bt = search(candidates(1, None, seed), "window", "rank_gate", limit=20, cost_ceiling=ceiling)
        pairs.append({"seed": seed, "rank_found": a is not None, "base_found": b is not None,
                      "rank": len(at), "base": len(bt), "rank_cost": report(at)["label_cost"],
                      "base_cost": report(bt)["label_cost"]})
    return {"pairs": pairs, "accept": all(x["rank_found"] and x["base_found"] for x in pairs)
            and sum(x["rank"] for x in pairs) < sum(x["base"] for x in pairs)
            and sum(x["rank_cost"] for x in pairs) < sum(x["base_cost"] for x in pairs)}


def gate_method(current, nominee, family, block, *, revision=None):
    baseline = aggregate(run(current, family, block))
    candidate = aggregate(run(nominee, family, block, revision=revision))
    return {"baseline": baseline, "candidate": candidate, "accept":
            candidate["correct"] == candidate["tasks"] and candidate["correct"] >= baseline["correct"]
            and candidate["queries"] <= baseline["queries"] and candidate["cost"] < baseline["cost"]}


def phase_a(out):
    trace = [(m, aggregate(run(m, "window", "rank_dev"))) for m in space()]
    learned = order(trace)
    # V2: ceiling is 150% of the cheapest fully correct development cost per task.
    # No heldout answers or measured scores inform the threshold.
    from math import ceil
    per_task_ceiling = ceil(1.5 * min(r["cost"]/r["tasks"] for _, r in trace if r["correct"] == r["tasks"]))
    evaluated = subprocess.check_output([sys.executable, __file__, "gate-rank",
                       json.dumps([learned, per_task_ceiling])], text=True)
    gate = json.loads(evaluated)
    write_new(out / "rank-evidence.json", {"training": report(trace), "rank": learned, "heldout": gate})
    if not gate["accept"]:
        raise SystemExit("rank did not meet immutable gate")
    publish(out / "revision-a.py", learned)
    write_new(out / "adopted-a.json", {"schema": SCHEMA, "scope": "synthetic_benchmark", "generation": 1,
                                     "rank": learned, "per_task_ceiling": per_task_ceiling, "gate": gate})


def phase_b(out):
    rank = check_state(load(out / "adopted-a.json"))
    execution(rank, revision=out / "revision-a.py")
    current = Method("split", 9)  # Strong baseline: ordinary uncertainty split, not naive scan.
    pairs = []
    proposed = []
    fixed = aggregate(run(current, "boundary", "second_dev"))
    # Threshold is based only on the baseline's development cost, never on holdout scores.
    ceiling = fixed["cost"] - 1
    for seed in range(12):
        use, ut = search(candidates(2, rank, seed, out / "revision-a.py"), "boundary", "second_dev", limit=35, cost_ceiling=ceiling, query_ceiling=fixed["queries"])
        no, nt = search(candidates(2, None, seed), "boundary", "second_dev", limit=35, cost_ceiling=ceiling, query_ceiling=fixed["queries"])
        _, st = search(candidates(2, list(MODES[2:3] + MODES[:2] + MODES[3:]), seed),
                       "boundary", "second_dev", limit=35, cost_ceiling=ceiling,
                       query_ceiling=fixed["queries"])
        pairs.append({"seed": seed, "with": report(ut), "without": report(nt), "fixed_split_first": report(st),
                      "with_candidate": asdict(use) if use else None,
                      "without_candidate": asdict(no) if no else None})
        proposed.append(use)
    # Predeclared: nominate from the first order only; no replacement once gate has run.
    nominee = proposed[0]
    gate = (json.loads(subprocess.check_output([sys.executable, __file__, "gate-method",
             json.dumps(asdict(nominee))], text=True)) if nominee else {"accept": False})
    eff = (all(pair["with_candidate"] and pair["without_candidate"] for pair in pairs)
           and sum(x["with"]["candidates"] for x in pairs) < sum(x["without"]["candidates"] for x in pairs)
           and sum(x["with"]["label_cost"] for x in pairs) < sum(x["without"]["label_cost"] for x in pairs))
    write_new(out / "second-evidence.json", {"pairs": pairs, "ceiling": ceiling, "heldout": gate,
                                           "positive_rank_contribution": bool(eff)})
    if not eff:
        raise SystemExit("inherited search method did not contribute")
    if not gate["accept"]:
        raise SystemExit("method did not meet immutable gate")
    publish(out / "revision-b.py", rank, nominee.cost_bias)
    write_new(out / "adopted-b.json", {"schema": SCHEMA, "generation": 2, "inherits_rank": rank,
                                     "baseline": asdict(current), "method": asdict(nominee), "gate": gate})


def phase_c(out):
    rank = check_state(load(out / "adopted-a.json"))
    state = load(out / "adopted-b.json")
    if (state.get("schema") != SCHEMA or state.get("generation") != 2 or state.get("inherits_rank") != rank
            or state["baseline"] != asdict(Method("split", 9))):
        raise ValueError("invalid_successor")
    current, nominee = Method(**state["baseline"]), Method(**state["method"])
    if state["gate"] != gate_method(current, nominee, "boundary", "second_gate") or not state["gate"]["accept"]:
        raise ValueError("method_evidence_mismatch")
    actual = execution(rank, nominee.cost_bias, out / "revision-b.py")
    gate = gate_method(current, nominee, "reverse_boundary", "replay", revision=actual)
    write_new(out / "cold-replay.json", gate)
    subsequent = compare(execution(rank), actual)
    write_new(out / "next-meta-cycle.json", subsequent)
    if not gate["accept"] or not subsequent["accept"]:
        raise SystemExit("cold reuse or third-stage learning did not meet gate")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("all", "a", "b", "c", "gate-rank", "gate-method"))
    p.add_argument("arg")
    c = p.parse_args()
    if c.command == "gate-rank":
        print(json.dumps(validate_rank(*json.loads(c.arg))))
        return
    if c.command == "gate-method":
        print(json.dumps(gate_method(Method("split", 9), Method(**json.loads(c.arg)), "boundary", "second_gate")))
        return
    out = Path(c.arg).absolute()
    if c.command == "all":
        out.mkdir()
        for stage in "abc":
            subprocess.run([sys.executable, __file__, stage, str(out)], check=True)
    else:
        {"a": phase_a, "b": phase_b, "c": phase_c}[c.command](out)

if __name__ == "__main__":
    main()
