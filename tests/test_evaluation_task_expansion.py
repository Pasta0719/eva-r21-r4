"""Expanded independent-evaluation task families.

The expansion adds meaning kinds only.  Acceptance is unchanged: exact
(criterion, input_type, output_type) triple, a DSL form and a second
independent oracle that must agree, generated inputs inside the exposure
scope, and a standing-domain policy naming at most 64 references.
"""
import json
import math
import os
import statistics
from collections import Counter

from eva.cognition import session_prompt
from eva.kernel import canonical, digest
from daily_evaluation_supply import domain_references, generate_domain, matching_reference
from daily_material_author import METHODS, REFERENCES, reference

SAMPLES = {
    "num": [-12345, 23456, -76543, 87654],
    "nums": [[-12345, 23456, -34567, 45678],
             [54321, -43210, 32109],
             [-11111, -22222, 33333, -44444, 55555]],
    "text": ["  AbC-12345  ", "z9x8y7w6v5u4", "Q"],
    "texts": [["AbC-123", "z9x8y7", "LongerToken99"],
              ["Q", "wxyz", "AbCdEfGh"]],
    "graph": [{"root": ["NodeA-1", "b2", "LongerNode333"]},
              {"root": ["x", "YyZz-9999"]}],
}


def expected(ref, value):
    """Third calculation, written from the criterion's plain meaning."""
    criterion, source, _target, _op = METHODS[ref]
    v = value
    if source == "num":
        return {
            "絶対値": abs(v), "負数の判定": v < 0,
            "負数をゼロに置換": max(v, 0), "二乗": v ** 2,
            "符号反転": -v, "二倍": 2 * v, "正数判定": v > 0,
            "非負判定": v >= 0,
            "0-1制限": min(1.0, max(0.0, float(v))),
            "絶対値平方根": math.sqrt(abs(v)), "逆数": 1 / v,
        }[criterion]
    if source == "nums":
        return {
            "数列の合計": sum(v), "算術平均": statistics.fmean(v),
            "中央値": statistics.median(v), "最小値": min(v),
            "最大値": max(v), "数列の昇順整列": sorted(v),
            "数列の逆順": v[::-1],
            "ベクトルの自己内積": sum(a * a for a in v),
            "各要素の絶対値": [abs(a) for a in v],
            "値域": max(v) - min(v),
            "標準偏差": statistics.pstdev(v),
            "ノルム": math.hypot(*v),
            "先頭の要素": v[0], "末尾の要素": v[-1],
            "絶対値平均": statistics.fmean(abs(a) for a in v),
            "絶対値最大": max(abs(a) for a in v),
            "負数個数": sum(a < 0 for a in v),
            "正数合計": sum(a for a in v if a > 0),
            "降順整列": sorted(v, reverse=True),
            "要素符号反転": [-a for a in v],
            "要素二乗": [a ** 2 for a in v],
            "各要素を二倍": [2 * a for a in v],
            "絶対値昇順": sorted(abs(a) for a in v),
            "負数含有判定": any(a < 0 for a in v),
            "全非負判定": all(a >= 0 for a in v),
            "正数個数": sum(a > 0 for a in v),
            "負数合計": sum(a for a in v if a < 0),
            "絶対値最小": min(abs(a) for a in v),
            "最大値と最小値の和": max(v) + min(v),
            "各要素の符号": [(a > 0) - (a < 0) for a in v],
        }[criterion]
    if source == "text":
        return {"同じ文字列の連結": v + v,
                "11文字以上判定": len(v) > 10}[criterion]
    if source == "texts":
        lengths = [len(a) for a in v]
        return {
            "各文字列の文字数": lengths, "文字列リストの要素数": len(v),
            "文字数合計": sum(lengths), "最大文字数": max(lengths),
            "最小文字数": min(lengths),
            "平均文字数": statistics.fmean(lengths),
            "要素小文字化": [a.lower() for a in v],
            "文字数昇順": sorted(lengths),
            "要素数が3より大きい判定": len(v) > 3,
            "文字列リストの連結": "".join(v),
        }[criterion]
    neighbours = v["root"]
    return {
        "rootの隣接ノードを格納順に列挙": list(neighbours),
        "隣接ノード数": len(neighbours),
        "隣接文字数": [len(a) for a in neighbours],
    }[criterion]


def test_expanded_families_are_diverse_and_within_policy_limit():
    assert len(REFERENCES) == 64
    assert len(set(REFERENCES.values())) == 64
    assert set(session_prompt.AUTHORIZED_CRITERION_TRIPLES) == set(REFERENCES.values())
    # A standing-domain policy may name at most 64 meaning kinds.
    assert len(domain_references({"references": list(REFERENCES)})) == 64
    by_pair = Counter((source, target)
                      for _criterion, source, target in REFERENCES.values())
    # Every input family and several output families are represented,
    # including bool outputs from four different input types.
    assert {source for source, _target in by_pair} == {
        "num", "nums", "text", "texts", "graph"}
    assert {target for _source, target in by_pair} == {
        "num", "nums", "text", "texts", "bool"}
    assert sum(count for (_s, target), count in by_pair.items()
               if target == "bool") >= 6
    for criterion, _source, _target in REFERENCES.values():
        assert criterion in session_prompt.PREPARE_LEARNING_GUIDE


def test_every_method_oracle_agrees_with_plain_meaning():
    for ref in METHODS:
        _criterion, source, _target, _op = METHODS[ref]
        for value in SAMPLES[source]:
            assert reference(value, ref) == expected(ref, value), ref


def test_new_tasks_are_not_degenerate_on_generated_like_inputs():
    # Sign/scale/dispersion/order/aggregation answers must actually vary
    # across the bounded generated input range, not collapse to a constant.
    nums = [[-12345, 23456, 34567], [54321, -43210, 32109, -21098],
            [-11111, -22222, -33333]]
    for ref in ("range/1", "stdev/1", "norm/1", "count-negative/1",
                "sum-positive/1", "mean-absolute/1", "max-absolute/1"):
        answers = {reference(value, ref) for value in nums}
        assert len(answers) == len(nums), ref
    for ref in ("positive/1", "nonnegative/1", "clip01/1"):
        answers = {reference(value, ref) for value in (-12345, 23456)}
        assert len(answers) == 2, ref


def _banks(records):
    records.mkdir(parents=True, exist_ok=True)
    made = {}
    for split in ("training", "holdout", "replay"):
        value = dict(split=split, seed=os.urandom(32).hex(),
                     origin=split + "-independent-bank")
        (records / (split + ".json")).write_text(canonical(value), encoding="utf8")
        made[split] = dict(file=split + ".json", sha256=digest(value))
    return made


def test_generated_supply_covers_every_reference(tmp_path):
    records = tmp_path / "records"
    policy = dict(format="eva-generated-domain/1", references=list(REFERENCES),
                  context="typed evidence", metric="existing-protected-lab/1",
                  generation="bounded-disjoint/1", scope="standing-domain/1",
                  exposure_inventory="stopped-wire/1", basis="separate evidence",
                  banks=_banks(records))
    for index, (ref, (criterion, source, target)) in enumerate(REFERENCES.items()):
        row = dict(id=digest(["request", ref]), identity="owner",
                   sources=[digest("unknown source")],
                   task=dict(dataset="unknown-study", criterion=criterion,
                             operation="初めて見る言い回し",
                             input_type=source, output_type=target),
                   status="pending_independent_material")
        assert matching_reference(policy, row) == ref
        out = tmp_path / f"out-{index}"
        out.mkdir()
        resolved = generate_domain(policy, row, records, out)
        assert resolved["reference"] == ref
        assert (resolved["criterion"], resolved["input_type"],
                resolved["output_type"]) == (criterion, source, target)
        # Generated inputs stay inside the oracle/exposure scope.
        for split in ("training", "holdout", "replay"):
            generated = json.loads(
                (out / f"generated-{split}.json").read_text(encoding="utf8"))
            assert len(generated["inputs"]) == 8
            for value in generated["inputs"]:
                reference(value, ref)
        # A paraphrased criterion is refused without explicit paraphrase
        # authorization in the policy: no silent relaxation.
        paraphrased = {**row, "task": {**row["task"],
                                       "criterion": criterion + "を求める",
                                       "operation": "言い換えた課題"}}
        assert matching_reference(policy, paraphrased) is None
