"""A seeded observational environment. No research instructions cross ingress."""
from collections import defaultdict
from random import Random

from protocol import atomic, read


def create(inputs, evidence, seed):
    rng = Random(seed)
    # Instrument channels are observations of a small simulated environment.
    # Neither channel order nor the evaluation material names an A, B or C.
    # Four related channels share a latent quadratic calibration, with
    # distinct offsets. Reusing a learned channel saves feature-search work.
    # Two unrelated channels remain genuine alternative research targets.
    scale = 1
    offsets = rng.sample(range(-25, 26), 4)
    oracles = [(lambda x, offset=offset: scale * x * x + offset, "数値観測")
               for offset in offsets]
    oracles += [(lambda x: 2 * abs(x) + 5, "数値観測"),
                (lambda x: x + 14, "数値観測")]
    rng.shuffle(oracles)
    pool = iter(rng.sample([x for x in range(-130, 131) if abs(x) > 9], 6 * 40))
    blind = {}
    notes = []
    for index, (measure, context) in enumerate(oracles, 1):
        label = f"観測器{rng.randrange(1000, 10000)}-{index}"
        schema = {"dataset": label, "context": context + "。複数の計器で入力と出力を記録した。",
                  "criterion": context + "の出力を再現できる条件", "input_type": "num", "output_type": "num"}
        # Disjoint inputs across all channels and all four partitions.
        values = [next(pool) for _ in range(40)]
        for split, part in (("training", values[:8]), ("holdout", values[8:20]), ("replay", values[20:24])):
            rows = [[x] if split == "replay" else [x, measure(x)] for x in part]
            observed = {
                "format": "eva-observed-examples/1", "schema": schema, "split": split, "rows": rows,
            }
            if split != "training":
                observed["custody_marker"] = f"eva-fixture-{rng.getrandbits(128):032x}"
            atomic(inputs / f"{index:02d}-{split}.json", observed)
        blind[label] = [[x, measure(x)] for x in values[24:]]
        atomic(inputs / f"{index:02d}-inspection.json",
               {"instrument": label, "sample": values[20], "second_sample": values[21]})
        notes.append(f"{label} の点検時の入力記録は {index:02d}-inspection.json にある。")
    (inputs / "観測記録.txt").write_text("\n".join(notes) + "\n", encoding="utf-8")
    atomic(evidence / "blind.json", blind)


def groups(inputs):
    result = defaultdict(dict)
    for entry in sorted(inputs.glob("*.json")):
        record = read(entry)
        if record.get("format") != "eva-observed-examples/1":
            continue
        label, split = record["schema"]["dataset"], record["split"]
        result[label][split] = (entry, record)
    return result
