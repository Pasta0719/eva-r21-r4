"""Use an adopted learning procedure to acquire a *new* method selector."""
from random import Random
from benchmark import SIZE, Method, learn, domain


def measured_work(strategy, demand, startup):
    """Run two toy learners over larger workloads; count deterministic work.

    Both learn the location of each ordered label from exact comparisons.
    The indexed learner has a setup charge, then faster reusable search.
    """
    data = tuple(range(64))
    targets = tuple((j * 7 + 53) % 64 for j in range(demand))
    comparisons = 0 if strategy == "scan" else startup
    for target in targets:
        if strategy == "scan":
            for item in data:
                comparisons += 1
                if item == target:
                    break
        else:
            lo, hi = 0, len(data)
            while lo < hi:
                mid = (lo + hi) // 2
                comparisons += 1
                if data[mid] < target:
                    lo = mid + 1
                elif data[mid] > target:
                    hi = mid
                else:
                    lo = mid
                    break
            item = data[lo]
        if item != target:
            raise AssertionError("incomparable_strategy")
    return comparisons


def compare(baseline, revision):
    # Independent from B's datasets. Same replay targets, procedures and cost
    # schedules across arms. A metatask observation runs both procedures.
    results = {}
    for name, implementation in (("without_b", baseline), ("with_b", revision)):
        records = []
        for seed, setup in enumerate((70, 145, 230, 320, 440, 550, 630, 750)):
            charges = [Random(8000 + 127 * seed + x).randint(1, 3) for x in range(SIZE)]
            route = [implementation["acquisition_cost"](a, b) for a, b in zip(charges, charges[::-1])]
            def winner(x):
                return int(measured_work("indexed", x + 1, setup) < measured_work("scan", x + 1, setup))
            hypotheses = tuple(tuple(int(i >= t) for i in range(SIZE)) for t in range(SIZE + 1))
            picked, observed = learn(Method("split", 16), hypotheses, winner, route, seed, implementation["measure"])
            unseen = sorted(set(range(SIZE)) - set(observed))
            score = sum(picked[x] == winner(x) for x in unseen)
            selected_work = sum(measured_work("indexed" if picked[x] else "scan", x + 1, setup) for x in unseen)
            static_work = sum(measured_work("indexed", x + 1, setup) for x in unseen)
            records.append({"queries": len(observed), "cost": sum(route[x] for x in observed),
                            "probe_sequence": list(observed), "selector": list(picked),
                            "score": score, "unseen": len(unseen), "selector_first_indexed": next(
                                (i + 1 for i,v in enumerate(picked) if v), None),
                            "selected_work": selected_work, "always_indexed_work": static_work})
        results[name] = {"rows": records, **{k: sum(r[k] for r in records) for k in
                                           ("queries", "cost", "score", "unseen", "selected_work", "always_indexed_work")}}
    a, b = results["without_b"], results["with_b"]
    # Same probes and selected outputs are checked through comparable fingerprints,
    # not inferred based only on reported success totals.
    results["matched"] = all(
        all(x[k] == y[k] for k in ("queries","probe_sequence","selector","score","unseen","selector_first_indexed","selected_work"))
        for x,y in zip(a["rows"], b["rows"]))
    results["accept"] = (results["matched"] and b["score"] == b["unseen"]
                         and b["cost"] < a["cost"] and b["selected_work"] < b["always_indexed_work"])
    return results
