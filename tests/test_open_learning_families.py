"""Open-learning families and declaration-only mapping (stages 2-3).

New document acts -- table aggregation, state/action decisions,
dialogue intent, procedure records, record consolidation -- each
with its own planted world, dual-oracle answers and chain behaviour,
instead of unknown tasks being folded into claims/summarize.
Unknown free wording is no longer silently converted by cue words or
a claims fallback: without a declaration (plan/1:<family>, the exact
canonical name, or spec/1 on its own path) it stays held with the
reason, and with a declaration it reaches material generation in its
original structure.  Degenerate calculation compositions are held on
the supply side with the same gate as learner acceptance, and answer
diversity is one predicate on both sides, judged by the answer space
where that space is intrinsically small.
"""
import json

from eva.cognition import session_prompt
from eva.cognition.criterion_general import (
    DOCUMENT_ACTS, FAMILIES, _probe_worlds, chain_nondegenerate,
    general_from_wording)
from eva.cognition.criterion_research import research_from_wording
from eva.cognition.daily_wire_exposure import general_atoms, typed_atoms
from eva.dsl import OPERATIONS, SIGNATURES
from eva.kernel import canonical
from daily_evaluation_supply import (
    _derive_canonical, generate_domain, matching_reference)
from daily_material_author import (
    answers_diverse, answer_space_size, reference, reference_triple)
from test_general_evaluation import _policy, _row

NEW_FAMILIES = ("table", "state_action", "dialogue",
                "procedure_record", "record")

# Unknown tasks as EVA would state them, with the family each one
# declares.  The criterion wording is the original structure; only
# the operation carries the plan/1 declaration.
UNKNOWN_TASKS = (
    ("対話の意図を推測する", "発話の手がかりから意図を読む",
     "dialogue"),
    ("PC手順の実行記録を点検する", "手順の実施記録と順序を確かめる",
     "procedure_record"),
    ("表を分類ごとに集計する", "行を分類でまとめて件数と合計を出す",
     "table"),
    ("状態を見て次の行動を決める", "現在の状態と目標から行動を選ぶ",
     "state_action"),
)


def test_new_families_are_complete_document_acts():
    for family in NEW_FAMILIES:
        criterion, source, target = FAMILIES[family]
        assert (source, target) == ("texts", "texts")
        assert DOCUMENT_ACTS[family] == FAMILIES[family]
        assert SIGNATURES[f"general_{family}"] == (("texts",), "texts")
        assert callable(OPERATIONS[f"general_{family}"])
        assert reference_triple(f"general/1:{family}") == FAMILIES[family]
        # Declaration forms: plan/1, exact canonical name, exact id.
        for wording in (f"plan/1:{family}", criterion,
                        f"general/1:{family}"):
            assert general_from_wording(
                wording, "未知の課題", source, target) == \
                (f"general/1:{family}", family), wording
        # Dual-oracle agreement on every probe world; answers vary.
        answers = [reference(world, f"general/1:{family}")
                   for world in _probe_worlds(family)]
        assert len({canonical(answer) for answer in answers}) >= 3
        # Probe worlds pass the exposure-atom sentence forms.
        for world in _probe_worlds(family):
            assert general_atoms(world), (family, world)


def test_unknown_tasks_reach_material_generation_when_declared(tmp_path):
    records = tmp_path / "records"
    policy = _policy(records)
    for criterion, operation, family in UNKNOWN_TASKS:
        declared = operation + f" plan/1:{family}"
        acceptance = session_prompt.criterion_acceptance(
            {"criterion": criterion, "operation": declared,
             "input_type": "texts", "output_type": "texts"})
        assert acceptance["status"] == "criterion_triple_authorized"
        assert acceptance["canonical_criterion"] == \
            f"general/1:{family}"
        # The original wording is carried, not rewritten.
        assert acceptance["criterion"] == criterion
        row = _row(f"general/1:{family}", declared, "texts", "texts",
                   criterion_original=criterion,
                   paraphrase_mapped_from="criterion")
        assert matching_reference(policy, row) == f"general/1:{family}"
        tmp = tmp_path / family
        tmp.mkdir()
        resolved = generate_domain(policy, row, records, tmp)
        assert resolved["reference"] == f"general/1:{family}"
        assert resolved["criterion"] == FAMILIES[family][0]
        for split in ("training", "holdout", "replay"):
            data = json.loads(
                (tmp / resolved["records"][split]["file"]).read_text(
                    encoding="utf8"))
            assert len(data["inputs"]) == 8
            for value in data["inputs"]:
                assert general_atoms(value), (family, value)
                assert typed_atoms(value)
            answers = [reference(value, f"general/1:{family}")
                       for value in data["inputs"]]
            assert answers_diverse(
                f"general/1:{family}",
                [canonical(answer) for answer in answers])


def test_unknown_free_wording_is_held_not_converted():
    for criterion, operation, _family in UNKNOWN_TASKS:
        assert general_from_wording(
            criterion, operation, "texts", "texts") == \
            (None, "undeclared"), criterion
        acceptance = session_prompt.criterion_acceptance(
            {"criterion": criterion, "operation": operation,
             "input_type": "texts", "output_type": "texts"})
        assert acceptance["status"] == \
            "criterion_triple_outside_approved_references"
        assert acceptance["general_mapping"] == "undeclared"
        assert "plan/1:<family>" in acceptance["reason"]
        # Supply derivation agrees: no neighbouring kind is supplied.
        assert _derive_canonical(
            criterion, operation, "texts", "texts") == (None, False)
        row = _row(criterion, operation)
        assert matching_reference(_policy(), row) is None
    # Cue-heavy wording for old families is held the same way, and a
    # plan naming no known family is held with its own reason.
    assert general_from_wording(
        "論文の要約", "要点をまとめて報告する", "texts", "texts") == \
        (None, "undeclared")
    assert general_from_wording(
        "未知の現象の調査報告", "資料を調べて報告する",
        "texts", "texts") == (None, "undeclared")
    assert general_from_wording(
        "plan/1:unknown_family", "新しい課題", "texts", "texts") == \
        (None, "unknown_plan_family")
    # Research cue words do not convert either.
    assert research_from_wording(
        "資料を照合して一致と分岐を判定する", "条件を抽出する",
        "texts", "texts") == (None, "undeclared")
    assert research_from_wording(
        "資料の照合", "plan/1:compare", "texts", "texts") == \
        ("research/1:texts>texts:compare", "compare")
    # Taste keeps its own held reason.
    assert general_from_wording(
        "論述の質", "良い文章を書く", "texts", "texts") == \
        (None, "taste")


def test_degenerate_calculation_composition_held_on_supply_side():
    cases = (
        # (criterion, operation, source, target)
        ("絶対値→0-1制限", "組み合わせる", "num", "num"),
        ("未知の計算", "絶対値→0-1制限", "num", "num"),
        ("空白区切りの文字列リスト→文字列リストの要素数",
         "組み合わせる", "text", "num"),
        ("絶対値→絶対値", "組み合わせる", "num", "num"),
        ("絶対値→数列の合計", "組み合わせる", "num", "num"),
        # Paraphrase landing on a degenerate composition.
        ("絶対値を取ってから0-1制限する", "計算する", "num", "num"),
    )
    for criterion, operation, source, target in cases:
        acceptance = session_prompt.criterion_acceptance(
            {"criterion": criterion, "operation": operation,
             "input_type": source, "output_type": target})
        assert acceptance["status"] == \
            "criterion_triple_outside_approved_references", criterion
        # Supply derivation holds it too: not claims, not any other
        # neighbouring kind.
        assert _derive_canonical(
            criterion, operation, source, target) == (None, False), \
            criterion
        row = _row(criterion, operation, source, target)
        assert matching_reference(_policy(), row) is None, criterion
    # A non-degenerate composition still derives on both sides.
    assert _derive_canonical(
        "絶対値→二乗", "組み合わせる", "num", "num")[0] == "絶対値→二乗"


def test_answer_diversity_judged_by_answer_space():
    sign_ref = "compose/1:sign-list/1+first/1"
    assert answer_space_size(sign_ref) == 2
    assert answer_space_size("negative/1") == 2
    assert answer_space_size("general/1:dialogue") is None
    # Both signs appearing is the whole standard for a sign space.
    assert answers_diverse(sign_ref, ["-1", "1", "1", "1",
                                      "1", "1", "1", "1"])
    assert not answers_diverse(sign_ref, ["1"] * 8)
    assert answers_diverse("negative/1",
                           ["true", "false"] + ["true"] * 6)
    # Ordinary spaces still need three distinct, none over six.
    assert not answers_diverse("general/1:table",
                               ["a", "b"] + ["a"] * 6)
    assert answers_diverse("general/1:table",
                           ["a", "b", "c"] + ["a"] * 5)
    assert not answers_diverse("general/1:table",
                               ["a"] * 7 + ["b", "c"][:1])


def test_sign_composition_generates_both_signs(tmp_path):
    records = tmp_path / "records"
    policy = _policy(records)
    criterion = "各要素の符号→先頭の要素"
    row = _row(criterion, "組み合わせる", "nums", "num")
    ref = matching_reference(policy, row)
    assert ref == "compose/1:sign-list/1+first/1"
    tmp = tmp_path / "sign"
    tmp.mkdir()
    resolved = generate_domain(policy, row, records, tmp)
    for split in ("training", "holdout", "replay"):
        data = json.loads(
            (tmp / resolved["records"][split]["file"]).read_text(
                encoding="utf8"))
        answers = [reference(value, ref) for value in data["inputs"]]
        assert set(answers) == {-1, 1}, (split, answers)
        assert answers_diverse(ref, [canonical(a) for a in answers])


def _chains(length):
    acts = list(DOCUMENT_ACTS)
    if length == 2:
        return [(a, b) for a in acts for b in acts
                if a != b
                and DOCUMENT_ACTS[a][2] == DOCUMENT_ACTS[b][1]]
    return [(a, b, c) for a in acts for b in acts for c in acts
            if a != b and b != c
            and DOCUMENT_ACTS[a][2] == DOCUMENT_ACTS[b][1]
            and DOCUMENT_ACTS[b][2] == DOCUMENT_ACTS[c][1]]


def test_two_step_chains_degeneracy_and_dual_agreement():
    pairs = _chains(2)
    valid = [pair for pair in pairs if chain_nondegenerate(list(pair))]
    # Every new family heads and tails at least one supplyable chain.
    for family in NEW_FAMILIES:
        assert any(pair[0] == family for pair in valid), family
        assert any(pair[1] == family for pair in valid), family
    for first, second in valid:
        ref = f"general/1:{first}+{second}"
        for world in _probe_worlds(first):
            # reference() cross-checks learner vs oracle stage by
            # stage and raises on any drift.
            answer = reference(world, ref)
            assert isinstance(answer, list) and answer


def test_three_step_chains_degeneracy_and_dual_agreement():
    triples = _chains(3)
    valid = [triple for triple in triples
             if chain_nondegenerate(list(triple))]
    assert len(valid) >= 100
    for family in NEW_FAMILIES:
        assert any(family in triple for triple in valid), family
    for first, second, third in valid:
        ref = f"general/1:{first}+{second}+{third}"
        answer = reference(_probe_worlds(first)[0], ref)
        assert isinstance(answer, list) and answer


def test_representative_new_family_chains_generate_material(tmp_path):
    records = tmp_path / "records"
    policy = _policy(records)
    chains = (
        "表の集計（分類ごとの件数と合計）→不足情報の特定",
        "状態に応じた行動の決定→資料間の条件一致・分岐の列挙",
        "対話の意図の推測→資料間の条件一致・分岐の列挙",
        "手順記録の整理と点検→記録の整理（重複と更新の統合）",
        "記録の整理（重複と更新の統合）→表の集計（分類ごとの件数と合計）",
        "不足情報の特定→対話の意図の推測",
        "資料ごとの条件値の抽出→記録の整理（重複と更新の統合）",
    )
    for criterion in chains:
        row = _row(criterion, "組み合わせる")
        ref = matching_reference(policy, row)
        assert ref and "+" in ref, criterion
        tmp = tmp_path / ref.replace("/", "_").replace(":", "_")
        tmp.mkdir()
        resolved = generate_domain(policy, row, records, tmp)
        seen = set()
        for split in ("training", "holdout", "replay"):
            data = json.loads(
                (tmp / resolved["records"][split]["file"]).read_text(
                    encoding="utf8"))
            assert len(data["inputs"]) == 8
            assert all(len(canonical(value).encode()) <= 1024
                       for value in data["inputs"]), criterion
            answers = [reference(value, ref) for value in data["inputs"]]
            assert answers_diverse(
                ref, [canonical(answer) for answer in answers]), \
                (criterion, split)
            inputs = {canonical(value) for value in data["inputs"]}
            assert not seen & inputs
            seen |= inputs
