"""General evaluation for every task that is not decided by taste.

Principle (user, 2026-12-23): everything that cannot be called
sensibility/preference should be evaluable.  Calculation kinds, paraphrase
mapping, authored specs and research extraction/comparison each cover a
slice; this module is the general mechanism underneath them, so a new kind
of task does not need a new catalogue entry before it can be evaluated.

How a task becomes evaluable here, without relaxing any criterion:

* The independent side builds an unseen synthetic *world* (entities with
  attributes, rules, a state with actions, a sequence, options under
  constraints, a glossary, ...), renders it as free-text prose, and asks
  the question the proposal states.  The correct answer is computed from
  the planted structure by two independent implementations; no answer,
  example or wording from the learner participates.
* The answer form is a list of checkable lines (facts with their source,
  derived facts with their rule chain, a plan whose steps are simulated,
  entities satisfying a condition, ...), so coverage and unsupported
  claims are both visible in exact comparison against the planted answer.
* Wording maps to a *family* only by declaration: an explicit
  ``plan/1:<family>`` evaluation plan, the family's exact canonical
  name, or its exact ``general/1:<family>`` reference id.  Free wording
  is never silently converted by cue words or a claims fallback: an
  undeclared task stays held with the reason recorded, however
  checkable it looks, until the proposer declares how it is to be
  checked (``plan/1:<family>`` here, or a ``spec/1`` expression on the
  authored-spec path).  The original structure of the proposal is
  therefore the structure that gets evaluated, not a neighbouring kind
  the mapper guessed.
* Sensibility/preference wording (quality of an essay, which
  conclusion feels right, what is interesting) does not map either,
  and stays held with its own reason.  A mixed proposal (declared
  checkable act + taste) maps its declared part; the taste part is
  recorded as excluded, not silently evaluated and not a reason to
  refuse the rest.
* Document acts compose with ``→``: ``不足情報の特定→資料間の矛盾の特定``
  is a two-step task whose supplied material is a document world, whose
  intermediate answer lines are the second act's only input, and whose
  final answer is computed stage by stage by two independent
  implementations.  A chain is accepted only when probe worlds show it
  is not constant and is reproduced by neither stage alone; a chain
  that one act already solves (summarize then contradict, say) stays
  held with that reason instead of being silently supplied as a single
  kind.  Research extraction/comparison are document acts too, so a
  chain may mix them with general families.
"""
from __future__ import annotations

import hashlib
import itertools
import re

from ..dsl import MAX_DEPTH as _DSL_MAX_DEPTH

GRAMMAR_ID = "general/1"

# family -> (canonical criterion, input_type, output_type)
FAMILIES = {
    "claims": ("根拠付き事実の列挙", "texts", "texts"),
    "summarize": ("資料の要約（事実の網羅と根拠）", "texts", "texts"),
    "infer": ("規則と事実からの推論", "texts", "texts"),
    "explain": ("原因の説明（根拠の連鎖）", "text", "texts"),
    "verify": ("主張の真偽と根拠の判定", "text", "texts"),
    "contradict": ("資料間の矛盾の特定", "texts", "texts"),
    "missing": ("不足情報の特定", "texts", "texts"),
    "plan": ("目標達成の手順の作成", "text", "texts"),
    "procedure": ("手順の順序と不足の点検", "text", "texts"),
    "predict": ("規則に基づく次の状態の予測", "text", "texts"),
    "select": ("条件を満たす対象の抽出と順序付け", "texts", "texts"),
    "choose": ("制約下での選択肢の決定", "text", "texts"),
    "translate": ("用語対応に基づく翻訳・変換", "text", "text"),
    # Open-learning families (stage 2): kinds a proposal actually
    # states -- aggregating a table, deciding the next action from a
    # state, guessing dialogue intent, checking a procedure record,
    # and consolidating records -- each with its own planted world
    # instead of being folded into claims/summarize.  All texts->texts
    # so they compose with the other document acts.
    "table": ("表の集計（分類ごとの件数と合計）", "texts", "texts"),
    "state_action": ("状態に応じた行動の決定", "texts", "texts"),
    "dialogue": ("対話の意図の推測", "texts", "texts"),
    "procedure_record": ("手順記録の整理と点検", "texts", "texts"),
    "record": ("記録の整理（重複と更新の統合）", "texts", "texts"),
}

# Act cues per family.  These no longer convert wording into a family
# (declaration only, above); they only tell taste_only() that a
# checkable act is stated alongside taste wording, so the held reason
# is "undeclared" rather than "taste".
_CUES = (
    ("contradict", ("矛盾", "食い違", "不一致", "衝突する記述")),
    ("missing", ("不足", "欠け", "未入手", "未確認の項目", "情報が足り")),
    ("verify", ("真偽", "正しいかどうか", "成り立つか", "主張を検証",
                "裏付け", "反証")),
    ("plan", ("計画", "手順を作成", "達成する手順", "段取り", "進め方を決",
              "どう進める", "実行計画")),
    ("procedure", ("手順の順序", "作業手順", "手順を点検", "順序を正",
                   "マニュアル", "操作手順")),
    ("predict", ("予測", "次に何が", "次の状態", "今後どうなる",
                 "将来の結果", "見通し")),
    ("choose", ("選択肢", "どれを選", "最適な案", "制約を満たす案",
                "意思決定", "選定")),
    ("translate", ("翻訳", "用語を置き換", "形式を変換", "書き換え（対応表",
                   "対応表で変換")),
    ("explain", ("なぜ", "原因を説明", "理由を説明", "仕組みを説明",
                 "説明できる", "因果")),
    ("infer", ("推論", "導く", "帰結", "規則から", "条件から結論",
               "論理的に")),
    ("select", ("条件を満たす", "該当する対象", "分類", "順序付け",
                "並べ替え", "ランキング", "絞り込")),
    ("summarize", ("要約", "まとめ", "概要", "要点", "整理して報告",
                   "報告文", "分析結果を述べ")),
    ("table", ("集計", "表の合計", "分類ごとの件数")),
    ("state_action", ("状態に応じた行動", "次の行動を決", "行動の決定")),
    ("dialogue", ("意図の推測", "発話の意図", "対話の意図")),
    ("procedure_record", ("手順記録", "実施記録", "手順の記録")),
    ("record", ("記録の整理", "重複を統合", "記録を統合")),
)

# Sensibility/preference: success is decided by the reader's taste, so no
# independent answer exists.  This is the only exclusion.
_TASTE = ("感性", "好み", "論述の質", "文章の質", "質が高い", "質の良さ", "良い文章", "よい文章", "面白", "感想",
          "美し", "感動", "優れた文章", "どちらが好き", "センス",
          "魅力", "味わい", "詩的")
_PLAN = re.compile(r"plan/1:([a-z_]+)")


def general_reference_id(family):
    return f"{GRAMMAR_ID}:{family}"


def is_general(reference_id):
    return isinstance(reference_id, str) and reference_id.startswith(
        GRAMMAR_ID + ":")


def general_family(reference_id):
    if not is_general(reference_id):
        return None
    family = reference_id[len(GRAMMAR_ID) + 1:]
    return family if family in FAMILIES else None


# Every document act that can stand in a ``→`` chain: the general
# families plus research extraction/comparison (canonical names and
# types mirror criterion_research).  A chain reference id is
# ``general/1:<act>+<act>`` (two to MAX_CHAIN_ACTS acts); its
# canonical criterion is the act names joined by ``→``.
DOCUMENT_ACTS = {
    **FAMILIES,
    "compare": ("資料間の条件一致・分岐の列挙", "texts", "texts"),
    "extract": ("資料ごとの条件値の抽出", "texts", "texts"),
}
_ACT_BY_NAME = {canonical: act
                for act, (canonical, _src, _dst) in DOCUMENT_ACTS.items()}
# The chain cap is the DSL depth bound, not a presentation choice:
# the direct candidate for a chain is one mechanism op nested per
# act over the input node, so an N-act chain is an AST of depth N
# (input at depth N) and validate() refuses depth over MAX_DEPTH.
# A chain longer than that cannot be expressed as one candidate
# program at all (a skill call nests the part's AST depth too);
# its exit is to split it into sub-chains within the bound and
# learn/use those in sequence, which the held reason now states.
# The previous cap of
# seven had no such basis: 8-16 act chains are expressible,
# supplyable and learnable, and were held with no exit.
MAX_CHAIN_ACTS = _DSL_MAX_DEPTH


def chain_acts(reference_id):
    """Act list of a document-chain reference id, or None."""
    if not is_general(reference_id):
        return None
    body = reference_id[len(GRAMMAR_ID) + 1:]
    if "+" not in body:
        return None
    acts = body.split("+")
    if not 2 <= len(acts) <= MAX_CHAIN_ACTS:
        return None
    if any(act not in DOCUMENT_ACTS for act in acts):
        return None
    if any(a == b for a, b in zip(acts, acts[1:])):
        return None
    if any(DOCUMENT_ACTS[a][2] != DOCUMENT_ACTS[b][1]
           for a, b in zip(acts, acts[1:])):
        return None
    return acts


def chain_reference_id(acts):
    return GRAMMAR_ID + ":" + "+".join(acts)


def general_triple(reference_id):
    family = general_family(reference_id)
    if family:
        return FAMILIES[family]
    acts = chain_acts(reference_id)
    if acts:
        return ("→".join(DOCUMENT_ACTS[act][0] for act in acts),
                DOCUMENT_ACTS[acts[0]][1],
                DOCUMENT_ACTS[acts[-1]][2])
    return None


def _act_from_part(part):
    """One chain part -> document act, or None."""
    part = part.strip().strip("「」『』")
    if part in _ACT_BY_NAME:
        return _ACT_BY_NAME[part]
    if part in DOCUMENT_ACTS:
        return part
    plan = _PLAN.fullmatch(part)
    if plan and plan.group(1) in DOCUMENT_ACTS:
        return plan.group(1)
    return None


def chain_from_wording(text):
    """(acts, error) when the wording states a document chain.

    ``acts`` is the act list when every ``→`` part names a document
    act; ``error`` names why that stated chain cannot be supplied
    (type mismatch, adjacent identical act, or degenerate on probe
    worlds).  (None, None) when the wording states no document chain
    at all, so other mappings keep their existing behaviour.
    """
    if not isinstance(text, str) or not text.strip():
        return None, None
    stripped = text.strip()
    if is_general(stripped) and "+" in stripped:
        acts = chain_acts(stripped)
        if acts is None:
            # Name the actual defect, not a generic type mismatch:
            # the held reason is EVA's only guidance for rewriting
            # the proposal, and a wrong reason sends the rewrite
            # in a direction that cannot reopen the task.
            body = stripped[len(GRAMMAR_ID) + 1:].split("+")
            if len(body) > MAX_CHAIN_ACTS:
                return None, "composite_too_many_steps"
            if any(act not in DOCUMENT_ACTS for act in body):
                return None, "composite_unknown_step"
            if any(a == b for a, b in zip(body, body[1:])):
                return None, "composite_adjacent_identical_step"
            return None, "composite_type_mismatch"
        return (acts, None) if chain_nondegenerate(acts) else \
            (None, "composite_degenerate")
    if "→" not in stripped:
        return None, None
    parts = [part for part in stripped.split("→") if part.strip()]
    if len(parts) < 2:
        return None, None
    acts = [_act_from_part(part) for part in parts]
    if any(act is None for act in acts):
        return None, None
    if len(acts) > MAX_CHAIN_ACTS:
        return None, "composite_too_many_steps"
    if any(a == b for a, b in zip(acts, acts[1:])):
        return None, "composite_adjacent_identical_step"
    if any(DOCUMENT_ACTS[a][2] != DOCUMENT_ACTS[b][1]
           for a, b in zip(acts, acts[1:])):
        return None, "composite_type_mismatch"
    if not chain_nondegenerate(acts):
        return None, "composite_degenerate"
    return acts, None


def _probe_worlds(first_act):
    """Deterministic probe inputs in the first act's native form.

    Rich enough that both stages can bite: a fact matrix with missing
    cells, conflicts, a required-items sentence and a selection
    condition for prose acts; labelled documents with varying field
    sets for research acts; native templates for the text acts.
    """
    if first_act in ("compare", "extract"):
        worlds = []
        label_sets = (
            (("温度", "圧力", "所属"), ("温度", "圧力"),
             ("温度", "所属")),
            (("温度", "圧力", "所属", "状態"), ("圧力", "状態"),
             ("圧力", "所属", "状態")),
            (("温度", "所属"), ("圧力", "所属", "状態"),
             ("所属", "状態")),
            (("温度", "状態"), ("圧力", "状態"), ("所属", "状態")),
        )
        agreeing = ("温度", "圧力", "所属", "状態")
        for variant, docs in enumerate(label_sets):
            rendered = []
            for doc_index, labels in enumerate(docs):
                fields = []
                for label in labels:
                    # One label agrees in every document (rotating);
                    # other labels differ or are missing, so verdicts
                    # vary instead of being uniformly 分岐.
                    value = (f"Zagree{variant}v"
                             if label == agreeing[variant]
                             else f"Zp{variant}{doc_index}{labels.index(label)}val")
                    fields.append(f"{label}={value}")
                rendered.append(" ".join(fields))
            worlds.append(rendered)
        return worlds
    if first_act in ("claims", "summarize", "contradict", "missing",
                     "select"):
        # (presence per entity, conflicts, required, condition)
        matrices = (
            (({"温度": "Zvala0", "圧力": "30"},
              {"温度": "Zvala0", "所属": "Zvalb0"},
              {"所属": "Zvalc0"}),
             ((0, "温度", "Zvala9"), (2, "所属", "Zvalc9")),
             ("温度", "圧力", "所属"),
             ("温度", "Zvala0")),
            (({"温度": "Zvala1", "圧力": "40", "所属": "Zvalb1"},
              {"圧力": "50"},
              {"温度": "Zvalc1", "所属": "Zvald1"}),
             ((1, "圧力", "55"), (0, "所属", "Zvalb9")),
             ("温度", "圧力"),
             ("所属", "Zvalb1")),
            (({"所属": "Zvala2"},
              {"温度": "Zvalb2", "圧力": "20"},
              {"温度": "Zvalc2", "圧力": "20", "所属": "Zvald2"}),
             ((2, "所属", "Zvald9"), (1, "温度", "Zvalb9")),
             ("圧力", "所属"),
             ("圧力", "20")),
            (({"温度": "Zvala3", "所属": "Zvalb3"},
              {"所属": "Zvalb3"},
              {"圧力": "60", "所属": "Zvalc3"}),
             ((0, "所属", "Zvalb9"), (2, "圧力", "65")),
             ("温度", "圧力", "所属"),
             ("所属", "Zvalb3")),
        )
        worlds = []
        for variant, (rows, conflict, required, condition) in \
                enumerate(matrices):
            entities = [f"Zent{variant}{index}" for index in range(3)]
            head = (f"必要な項目は{'、'.join(required)}である。"
                    f"条件は{condition[0]}が{condition[1]}であること。"
                    "並び順は圧力の小さい順。")
            facts = "".join(
                f"{entities[index]}の{attr}は{value}である。"
                for index, row in enumerate(rows)
                for attr, value in row.items())
            other = "".join(
                f"{entities[index]}の{attr}は{value}である。"
                for index, attr, value in conflict)
            other += f"{entities[0]}については別の記録もある。"
            worlds.append([head + facts, other])
        return worlds
    if first_act in ("table", "state_action", "dialogue",
                     "procedure_record", "record"):
        # Native worlds for the open-learning families, four
        # structural shapes each (not token variants of one shape):
        # a following stage judges counts, agreement, missing items
        # and verdict patterns, so the pattern itself must rotate --
        # equal group sums, a goal-reaching action that is not the
        # cheapest, tied intent votes, a skipped procedure step, a
        # record whose latest entry is not the last document, and
        # the sentinel shape where the act reports nothing.
        worlds = []
        for v in range(4):
            if first_act == "table":
                # (category index, quantity) per row; categories are
                # tokens so group lines carry planted values.
                rows = (
                    ((0, 10), (0, 20), (1, None)),
                    ((0, 7), (1, 7), (1, 7)),
                    ((0, 3), (1, None), (2, 9), (2, 1)),
                    ((0, 6), (0, 6), (0, 6), (1, 18)),
                )[v]
                cats = [f"Zcat{v}{j}x" for j in range(3)]
                parts = ["集計は分類ごとの件数と数量の合計である。"]
                for j, (cat, qty) in enumerate(rows):
                    parts.append(f"Zrow{v}{j}xの分類は{cats[cat]}である。")
                    if qty is not None:
                        parts.append(f"Zrow{v}{j}xの数量は{qty}である。")
                worlds.append(["".join(parts)])
            elif first_act == "state_action":
                # (actions: (name, from, to, cost), current, goal)
                shapes = (
                    (((0, 0, 1, 9), (1, 0, 2, 1), (2, 1, 3, 1)), 0, 1),
                    (((0, 0, 1, 5),), 0, 1),
                    (((0, 0, 1, 4), (1, 0, 2, 4), (2, 0, 3, 7)), 0, 3),
                    (((0, 1, 2, 3), (1, 2, 3, 3)), 0, 3),
                )[v]
                actions, current, goal = shapes
                states = [f"Zsta{v}{j}x" for j in range(4)]
                parts = [f"現在は{states[current]}である。",
                         f"目標は{states[goal]}である。"]
                for name, pre, eff, cost in actions:
                    parts.append(
                        f"行動Zact{v}{name}xは{states[pre]}のときに"
                        f"{states[eff]}にする。")
                    parts.append(f"Zact{v}{name}xの費用は{cost}である。")
                worlds.append(["".join(parts)])
            elif first_act == "dialogue":
                # (utterance cues, cue -> intent); votes majority,
                # tie, unknown cue, and a shared intent across
                # utterances so a following compare stage can agree.
                shapes = (
                    (((0, 1, 2), (3,)), ((0, 0), (1, 0), (2, 1), (3, 1))),
                    (((0, 1), (0, 1)), ((0, 0), (1, 0), (2, 1), (3, 1))),
                    (((9,), (1,)), ((0, 0), (1, 1))),
                    (((0,), (1,), (2, 3)),
                     ((0, 0), (1, 0), (2, 1), (3, 1))),
                )[v]
                utterances, mapping = shapes
                parts = []
                for j, cues in enumerate(utterances):
                    for cue in cues:
                        parts.append(
                            f"Zutt{v}{j}xの手がかりはZcue{v}{cue}xである。")
                for cue, intent in mapping:
                    parts.append(
                        f"Zcue{v}{cue}xの意図はZint{v}{intent}xである。")
                worlds.append(["".join(parts)])
            elif first_act == "procedure_record":
                # (completed step -> timestamp); in order, a skipped
                # middle step, a timestamp inversion, none completed.
                done = (
                    {0: 10, 1: 20, 2: 30},
                    {0: 10, 2: 30},
                    {0: 30, 1: 20, 2: 40},
                    {},
                )[v]
                steps = [f"Zstp{v}{j}x" for j in range(3)]
                parts = [f"手順は{'、'.join(steps)}である。"]
                for j, stamp in sorted(done.items()):
                    parts.append(f"{steps[j]}の記録は完了である。")
                    parts.append(f"{steps[j]}の時刻は{stamp}である。")
                worlds.append(["".join(parts)])
            else:  # record
                # Entries as separate documents with explicit record
                # order; the latest entry wins per entity/attribute,
                # and it is not always the last document.
                entries = (
                    ((2, ((0, 0, "b"),)), (1, ((0, 0, "a"), (0, 1, "c"))),
                     (3, ((1, 0, "d"),))),
                    ((1, ((0, 0, "a"), (1, 0, "a"))),
                     (2, ((0, 0, "a"), (1, 1, "b")))),
                    ((1, ((0, 0, "a"),)), (2, ((0, 1, "b"),)),
                     (3, ((0, 0, "c"), (1, 0, "d")))),
                    ((1, ((0, 0, "a"), (0, 1, "b"))),
                     (1, ((0, 0, "c"),))),
                )[v]
                attrs = ("温度", "所属")
                docs = []
                for seq, facts in entries:
                    parts = [f"記録順は{seq}である。"]
                    for entity, attr, tag in facts:
                        parts.append(
                            f"Zent{v}{entity}xの{attrs[attr]}は"
                            f"Zval{v}{tag}xである。")
                    docs.append("".join(parts))
                worlds.append(docs)
        return worlds
    templates = {
        # Four derivation shapes, not two token variants of one
        # shape: chain+branch, converging, branching from one
        # premise, and no derivation.  With one shape repeated,
        # a following missing/compare stage answered constantly
        # (same roots/leaves pattern) and infer looked
        # degenerate into those acts; the shape is what those
        # stages judge.
        "infer": [
            "Zvala{v}である。Zvala{v}ならばZvalb{v}である。"
            "Zvalb{v}ならばZvalc{v}である。Zvald{v}である。"
            "Zvald{v}ならばZvale{v}である。",
            "Zvala{v}である。Zvala{v}ならばZvalc{v}である。"
            "Zvalb{v}ならばZvalc{v}である。Zvalc{v}ならばZvald{v}である。",
            "Zvala{v}である。Zvala{v}ならばZvalb{v}である。"
            "Zvala{v}ならばZvalc{v}である。Zvald{v}ならばZvale{v}である。",
            "Zvala{v}である。Zvalb{v}ならばZvalc{v}である。"
            "Zvald{v}ならばZvale{v}である。",
        ],
        "explain": [
            "Zvala{v}が起きるとZvalb{v}が起きる。Zvalb{v}が起きるとZvalc{v}が起きる。"
            "質問はZvalc{v}の原因である。",
            "Zvala{v}が起きるとZvalc{v}が起きる。Zvalb{v}が起きるとZvalc{v}が起きる。"
            "質問はZvalc{v}の原因である。",
        ],
        "verify": [
            "Zentity{v}の温度はZvalue{v}である。"
            "主張はZentity{v}の温度がZvalue{v}であること。",
            "Zentity{v}の温度はZvalue{v}である。"
            "主張はZentity{v}の温度がZother{v}であること。",
        ],
        "plan": [
            "現在はZstate{v}aである。目標はZstate{v}cである。"
            "行動Zact{v}aはZstate{v}aのときにZstate{v}bにする。"
            "行動Zact{v}bはZstate{v}bのときにZstate{v}cにする。",
            "現在はZstate{v}aである。目標はZstate{v}dである。"
            "行動Zact{v}aはZstate{v}aのときにZstate{v}bにする。",
        ],
        "procedure": [
            "手順はZstate{v}c、Zstate{v}a、Zstate{v}bである。"
            "Zstate{v}aはZstate{v}bより前に行う。Zstate{v}bはZstate{v}cより前に行う。",
            "手順はZstate{v}b、Zstate{v}aである。Zstate{v}aはZstate{v}bより前に行う。",
        ],
        "predict": [
            "規則は前の値に3000を加えることである。"
            "履歴は12000、15000、18000である。",
            "規則は前の値を2倍することである。"
            "履歴は11000、22000、44000である。",
        ],
        "choose": [
            "案Zvala{v}の費用は30、効果は80である。"
            "案Zvalb{v}の費用は60、効果は90である。"
            "制約は費用が50以下であること。",
            "案Zvala{v}の費用は20、効果は40である。"
            "案Zvalb{v}の費用は25、効果は70である。"
            "制約は費用が50以下であること。",
        ],
        "translate": [
            "用語対応はZvala{v}がZvalx{v}、Zvalb{v}がZvaly{v}である。"
            "文はZvalb{v} Zvala{v}である。",
            "用語対応はZvala{v}がZvalx{v}である。文はZvala{v} Zvalc{v}である。",
        ],
    }
    worlds = []
    for variant in range(4):
        template = templates[first_act][
            variant % len(templates[first_act])]
        worlds.append([template.format(v=variant)]
                      if DOCUMENT_ACTS[first_act][1] == "texts"
                      else template.format(v=variant))
    return worlds


_CHAIN_PROBE_CACHE = {}
# Shared across chains: enumerating accepted chains re-applies the
# same act to the same rich worlds and intermediate values, and a
# per-call cache made that enumeration minutes-slow.  Bounded by
# clearing when full (results are pure functions of act+value).
_ACT_APPLY_CACHE = {}


def _apply_act(act, value):
    from ..dsl import OPERATIONS
    if act in ("compare", "extract"):
        from .criterion_research import research_op
        op = research_op(act, "texts", "texts")
    else:
        op = f"general_{act}"
    return OPERATIONS[op](value)


def chain_nondegenerate(acts):
    """Probe worlds: the chain varies and no single act reproduces it.

    This is the supply-side degeneracy gate for document chains, the
    counterpart of the calculation composition probe: a chain whose
    answer is constant, or equals one of its acts alone on the same
    inputs, would only report "already able" for a skill of that
    single kind, so it is not supplied as a composite.  The
    evaluation criteria themselves are unchanged.

    The witnesses are searched over the four native probe worlds
    first and then over the rich shape worlds (the same enumerated
    shape space chain_two_valued measures over), stopping as soon
    as the evidence is complete: at least two distinct composite
    answers, and at least two worlds where the composite differs
    from each distinct act that could stand alone on these inputs.
    Judging on the four probe worlds alone held chains that no
    single act reproduces in general -- infer+contradict and
    select+claims+select both look reproduced on the four probe
    worlds and differ from every single act on rich worlds -- with
    no route back, because the held reason said the combination
    itself was degenerate.  A chain is degenerate here only when
    the whole rich shape space fails to produce the witnesses,
    the same measurement standard as the two-valued probe.  The
    criterion (two distinct answers, two differing worlds per
    single act) is not relaxed; only the evidence search widens.
    """
    key = tuple(acts)
    if key in _CHAIN_PROBE_CACHE:
        return _CHAIN_PROBE_CACHE[key]
    result = False
    if acts and all(act in DOCUMENT_ACTS for act in acts) and all(
            DOCUMENT_ACTS[a][2] == DOCUMENT_ACTS[b][1]
            for a, b in zip(acts, acts[1:])):
        # One comparison per distinct act, aligned to the same
        # world as the composite answer.  Iterating ``acts`` itself
        # would count a repeated act once per occurrence and let
        # chains pass that a single act actually reproduces.
        singles = [act for act in dict.fromkeys(acts)
                   if DOCUMENT_ACTS[act][1]
                   == DOCUMENT_ACTS[acts[0]][1]]
        differences = {act: 0 for act in singles}
        composite = set()

        def apply(act, value):
            marker = (act, repr(value))
            if marker not in _ACT_APPLY_CACHE:
                if len(_ACT_APPLY_CACHE) >= 200000:
                    _ACT_APPLY_CACHE.clear()
                _ACT_APPLY_CACHE[marker] = _apply_act(act, value)
            return _ACT_APPLY_CACHE[marker]

        try:
            worlds = _probe_worlds(acts[0]) + _rich_worlds(acts[0])
        except Exception:
            worlds = []
        for world in worlds:
            try:
                value = world
                for act in acts:
                    value = apply(act, value)
                answer = repr(value)
                composite.add(answer)
                for act in singles:
                    if differences[act] < 2 and \
                            repr(apply(act, world)) != answer:
                        differences[act] += 1
            except Exception:
                continue
            if len(composite) >= 2 and all(
                    count >= 2 for count in differences.values()):
                result = True
                break
    _CHAIN_PROBE_CACHE[key] = result
    return result


# --- Rich shape probe: intrinsically two-valued chains ------------------
# Acceptance (chain_nondegenerate) passes a chain whose probe answers
# take two distinct values, while supply diversity normally requires
# three distinct answers per split.  Some chains cannot reach a third
# answer however the world is shaped: infer+compare, for example, can
# only answer [根拠=分岐, 帰結=分岐] or 判定なし, because a derivation
# root never carries 根拠 and a leaf never carries 帰結, so 一致 is
# unreachable.  Requiring three answers there does not test diversity;
# it makes an accepted chain unsupplyable, which is a form refusal.
#
# chain_two_valued() recognises that situation by measuring the
# reachable answer set over rich probe worlds, not over supply
# generator draws.  The probe worlds enumerate, deterministically and
# exhaustively at small sizes, every structural dimension the first
# act reads: entity/attribute/document counts, presence matrices,
# value sharing (fresh / shared per attribute / numeric, including
# numeric for only some attributes), conflicts, required items and
# selection conditions, graph edges and known sets, causal edges and
# goals, moves and costs, vote and intent patterns, completion and
# timestamp patterns, record order, and the report-nothing sentinel.
# Larger pattern families (chains, stars, full matrices) cover count
# dependence beyond the exhaustive bound.  Planted tokens are fresh
# distinct atoms except where a sharing pattern identifies them, the
# same planting discipline supply material uses, so an equality that
# only a token collision could produce is not counted as a shape.
#
# Three further passes vary what a shape enumeration with fixed
# tokens cannot see: fresh token identities (an answer carrying a
# planted token is then a new answer), reversed token order (sorted
# answer lines and tie-breaking read token order), and label
# rotation through the other half of the label pool (an answer
# carrying a label name changes with the label).  A chain is
# two-valued only when all passes together reach exactly two answers.
#
# That is what distinguishes "the generator is poor" from
# "intrinsically two-valued": a poor generator fixes a few shapes and
# re-rolls tokens, so the probe -- which varies the shape itself,
# including extremes the generator draws rarely or never -- finds a
# third answer.  Only when every shape, token identity, token order
# and label rotation still gives the same two answers is the answer
# space itself two-valued under the current act output forms.  No
# chain list is consulted; the same measurement judges any chain.

_RICH_ENTITIES = ("Za", "Zb", "Zc", "Zd", "Ze")
_RICH_ATTRS = ("温度", "圧力", "所属", "状態")
_RICH_LABEL_ROTATION = {"温度": "種類", "圧力": "期間",
                        "所属": "所在地", "状態": "評価尺度"}
_RICH_TOKEN = re.compile(r"Z[a-z]+[0-9]*")


def _rich_fact_worlds(act):
    """Fact-matrix worlds: presence x value sharing x conflicts."""
    worlds = [["Zxは沈黙である。"]]
    for entities in range(1, 4):
        for attrs in range(1, 4):
            cells = [(e, a) for e in range(entities)
                     for a in range(attrs)]
            for mask in range(1, 1 << len(cells)):
                present = [cells[i] for i in range(len(cells))
                           if mask >> i & 1]
                for mode in range(6):
                    def value(e, a, mode=mode):
                        if mode == 0:
                            return f"Zv{e}{a}"
                        if mode == 1:
                            return f"Zs{a}"
                        if mode == 2:
                            return str(20 + 10 * e)
                        if mode == 3:
                            return str(20 + 10 * a)
                        if mode == 4:
                            return str(20 + 10 * e) if a == 0 \
                                else f"Zv{e}{a}"
                        return str(20 + 10 * e) if a == 2 \
                            else f"Zs{a}"

                    def rival(e, a):
                        # A conflict rival keeps the value's kind:
                        # numeric rivals stay numeric, so a following
                        # table stage can sum one attribute and not
                        # another.
                        original = value(e, a)
                        return str(int(original) + 5) \
                            if original.isdigit() else f"Zr{e}{a}"

                    facts = "".join(
                        f"{_RICH_ENTITIES[e]}の{_RICH_ATTRS[a]}は"
                        f"{value(e, a)}である。" for e, a in present)
                    for conflict in range(3):
                        docs = [facts]
                        if conflict:
                            targets = present[:1] if conflict == 1 \
                                else present
                            docs.append("".join(
                                f"{_RICH_ENTITIES[e]}の{_RICH_ATTRS[a]}は"
                                f"{rival(e, a)}である。"
                                for e, a in targets))
                        heads = [""]
                        if act == "missing":
                            heads = [
                                "必要な項目は"
                                + "、".join(_RICH_ATTRS[:attrs])
                                + "である。",
                                f"必要な項目は{_RICH_ATTRS[0]}である。",
                                "必要な項目は"
                                + "、".join(_RICH_ATTRS[:attrs + 1])
                                + "である。"]
                        elif act == "select":
                            e0, a0 = present[0]
                            order = _RICH_ATTRS[1] if attrs > 1 \
                                else _RICH_ATTRS[0]
                            heads = [
                                f"条件は{_RICH_ATTRS[a0]}が"
                                f"{value(e0, a0)}であること。"
                                f"並び順は{order}の小さい順。",
                                f"条件は{_RICH_ATTRS[0]}がZabsentである"
                                f"こと。並び順は{order}の小さい順。"]
                        for head in heads:
                            worlds.append([head + docs[0]] + docs[1:])
    return worlds


def _rich_research_worlds(act):
    """Labelled-document worlds: presence x agreement per label."""
    worlds = [["Zxは沈黙である。"], []]
    for docs_count in range(1, 4):
        for labels in range(1, 4):
            cells = [(d, label) for d in range(docs_count)
                     for label in range(labels)]
            for mask in range(1, 1 << len(cells)):
                present = [cells[i] for i in range(len(cells))
                           if mask >> i & 1]
                if any(not any(d == doc for d, _ in present)
                       for doc in range(docs_count)):
                    continue
                for mode in range(6):
                    def value(d, label, mode=mode):
                        if mode == 0:
                            return f"Zv{d}{label}"
                        if mode == 1:
                            return f"Zs{label}"
                        if mode == 2:
                            return str(10 + 10 * d + label)
                        if mode == 3:
                            return str(10 + 10 * label)
                        if mode == 4:
                            return str(10 + 10 * d) if label == 0 \
                                else f"Zv{d}{label}"
                        return str(10 + 10 * d) if label == 2 \
                            else f"Zs{label}"

                    worlds.append([
                        " ".join(f"{_RICH_ATTRS[label]}={value(d, label)}"
                                 for doc, label in present if doc == d)
                        for d in range(docs_count)])
    return worlds


def _rich_graph_worlds(act):
    """infer / explain worlds: edges x known set / goal."""
    worlds = []
    for nodes_count in range(2, 5):
        nodes = [f"Zn{i}" for i in range(nodes_count)]
        pairs = [(a, b) for a in range(nodes_count)
                 for b in range(nodes_count) if a < b]
        for mask in range(1 << len(pairs)):
            edges = [pairs[i] for i in range(len(pairs))
                     if mask >> i & 1]
            if act == "infer":
                for known_mask in range(1 << nodes_count):
                    parts = [f"{nodes[i]}である。"
                             for i in range(nodes_count)
                             if known_mask >> i & 1]
                    parts += [f"{nodes[a]}ならば{nodes[b]}である。"
                              for a, b in edges]
                    worlds.append(["".join(parts)])
            else:
                for goal in range(nodes_count):
                    parts = [f"{nodes[a]}が起きると{nodes[b]}が起きる。"
                             for a, b in edges]
                    parts.append(f"質問は{nodes[goal]}の原因である。")
                    worlds.append("".join(parts))
    for nodes_count in range(5, 8):
        nodes = [f"Zn{i}" for i in range(nodes_count)]
        edge_sets = ([(i, i + 1) for i in range(nodes_count - 1)],
                     [(0, i) for i in range(1, nodes_count)],
                     [(i, nodes_count - 1)
                      for i in range(nodes_count - 1)],
                     [],
                     [(a, b) for a in range(nodes_count)
                      for b in range(a + 1, nodes_count)])
        for edges in edge_sets:
            if act == "infer":
                for known in ([0], [nodes_count - 1],
                              list(range(nodes_count)), [],
                              [0, nodes_count - 1]):
                    parts = [f"{nodes[i]}である。" for i in known]
                    parts += [f"{nodes[a]}ならば{nodes[b]}である。"
                              for a, b in edges]
                    worlds.append(["".join(parts)])
            else:
                parts = [f"{nodes[a]}が起きると{nodes[b]}が起きる。"
                         for a, b in edges]
                parts.append(f"質問は{nodes[-1]}の原因である。")
                worlds.append("".join(parts))
    if act == "explain":
        worlds.append("Zxは沈黙である。")
    return worlds


def _rich_text_worlds(act):
    """verify / plan / procedure / predict / choose / translate."""
    worlds = []
    if act == "verify":
        for entities in range(1, 3):
            for attrs in range(1, 3):
                cells = [(e, a) for e in range(entities)
                         for a in range(attrs)]
                for mask in range(1 << len(cells)):
                    present = [cells[i] for i in range(len(cells))
                               if mask >> i & 1]
                    facts = "".join(
                        f"{_RICH_ENTITIES[e]}の{_RICH_ATTRS[a]}は"
                        f"Zv{e}{a}である。" for e, a in present)
                    claims = ((_RICH_ENTITIES[0], _RICH_ATTRS[0], "Zv00"),
                              (_RICH_ENTITIES[0], _RICH_ATTRS[0], "Zother"),
                              ("Zfresh", _RICH_ATTRS[0], "Zv00"),
                              (_RICH_ENTITIES[0], "状態", "Zv00"))
                    for entity, attr, val in claims:
                        worlds.append(
                            facts + f"主張は{entity}の{attr}が{val}"
                                    "であること。")
    elif act == "plan":
        for states_count in range(2, 5):
            states = [f"Zs{i}" for i in range(states_count)]
            pairs = [(a, b) for a in range(states_count)
                     for b in range(states_count) if a != b]
            if states_count <= 3:
                move_sets = [[pairs[i] for i in range(len(pairs))
                              if mask >> i & 1]
                             for mask in range(1 << len(pairs))]
            else:
                move_sets = ([(i, i + 1)
                              for i in range(states_count - 1)],
                             [(0, i) for i in range(1, states_count)],
                             [(i, 0) for i in range(1, states_count)],
                             [], pairs,
                             [(0, 1), (0, 2), (1, 3), (2, 3)],
                             [(0, 1), (2, 3)])
            for moves in move_sets:
                for goal in range(states_count):
                    parts = [f"現在は{states[0]}である。",
                             f"目標は{states[goal]}である。"]
                    for index, (pre, eff) in enumerate(moves):
                        parts.append(
                            f"行動Zact{index}は{states[pre]}のときに"
                            f"{states[eff]}にする。")
                    worlds.append("".join(parts))
    elif act == "procedure":
        for steps_count in range(1, 5):
            steps = [f"Zs{i}" for i in range(steps_count)]
            pairs = [(a, b) for a in range(steps_count)
                     for b in range(steps_count) if a < b]
            for mask in range(1 << len(pairs)):
                edges = [pairs[i] for i in range(len(pairs))
                         if mask >> i & 1]
                for order in (steps, list(reversed(steps))):
                    parts = [f"手順は{'、'.join(order)}である。"]
                    parts += [f"{steps[a]}は{steps[b]}より前に行う。"
                              for a, b in edges]
                    worlds.append("".join(parts))
            if steps_count > 1:
                worlds.append(
                    f"手順は{'、'.join(steps)}である。"
                    f"{steps[-1]}は{steps[0]}より前に行う。"
                    f"{steps[0]}は{steps[-1]}より前に行う。")
    elif act == "predict":
        for rule in ("規則は前の値に3000を加えることである。",
                     "規則は前の値を2倍することである。",
                     "規則は前の値に-1000を加えることである。", ""):
            for history in ("12000、15000、18000",
                            "11000、22000、44000",
                            "10000", "10000、20000"):
                worlds.append(rule + f"履歴は{history}である。")
    elif act == "choose":
        patterns = ([(30, 80), (60, 90)], [(20, 40), (25, 70)],
                    [(10, 10)], [(90, 10), (80, 20)],
                    [(10, 50), (20, 50), (30, 50)],
                    [(10, 30), (10, 20)],
                    [(5, 5), (6, 6), (7, 7), (8, 8)], [])
        for options in patterns:
            for limit in (5, 15, 50, 100):
                parts = [f"案Zopt{index}の費用は{cost}、効果は{effect}"
                         "である。"
                         for index, (cost, effect) in enumerate(options)]
                parts.append(f"制約は費用が{limit}以下であること。")
                worlds.append("".join(parts))
    else:  # translate
        for count in range(1, 4):
            words = [f"Zw{i}" for i in range(count)]
            mapped = [f"Zm{i}" for i in range(count)]
            glossary = "、".join(f"{a}が{b}"
                                 for a, b in zip(words, mapped))
            for sentence in (words, words[:1], words + ["Zunknown"],
                             list(reversed(words)), ["Zunknown"]):
                worlds.append(
                    f"用語対応は{glossary}である。"
                    f"文は{' '.join(sentence)}である。")
    worlds.append("Zxは沈黙である。")
    return worlds


def _rich_open_worlds(act):
    """table / state_action / dialogue / procedure_record / record."""
    worlds = [["Zxは沈黙である。"]]
    if act == "table":
        for categories in range(1, 4):
            cats = [f"Zcat{i}" for i in range(categories)]
            for rows in range(1, 5):
                assignments = {tuple(0 for _ in range(rows)),
                               tuple(i % categories for i in range(rows)),
                               tuple(min(i, categories - 1)
                                     for i in range(rows))}
                if categories ** rows <= 81:
                    assignments.update(itertools.product(
                        range(categories), repeat=rows))
                for assignment in assignments:
                    for mode in range(4):
                        parts = ["集計は分類ごとの件数と数量の合計である。"]
                        for index in range(rows):
                            parts.append(
                                f"Zrow{index}の分類は"
                                f"{cats[assignment[index]]}である。")
                            quantity = (None, 10, 10 * (index + 1),
                                        10 if index % 2 == 0 else None
                                        )[mode]
                            if quantity is not None:
                                parts.append(
                                    f"Zrow{index}の数量は{quantity}"
                                    "である。")
                        worlds.append(["".join(parts)])
    elif act == "state_action":
        for states_count in range(2, 5):
            states = [f"Zsta{i}" for i in range(states_count)]
            candidates = list(dict.fromkeys(
                [(0, i) for i in range(states_count)]
                + [(1, 0), (1, states_count - 1)]))
            for mask in range(1 << len(candidates)):
                moves = [candidates[i] for i in range(len(candidates))
                         if mask >> i & 1]
                if len(moves) > 4:
                    continue
                for goal in range(states_count):
                    for mode in range(4):
                        parts = [f"現在は{states[0]}である。",
                                 f"目標は{states[goal]}である。"]
                        for index, (pre, eff) in enumerate(moves):
                            parts.append(
                                f"行動Zact{index}は{states[pre]}のときに"
                                f"{states[eff]}にする。")
                            cost = (None, 5, index + 1,
                                    5 if index % 2 == 0 else None)[mode]
                            if cost is not None:
                                parts.append(
                                    f"Zact{index}の費用は{cost}である。")
                        worlds.append(["".join(parts)])
    elif act == "dialogue":
        for utterances in range(1, 4):
            for cue_counts in itertools.product(
                    range(4), repeat=utterances):
                if not 1 <= sum(cue_counts) <= 6:
                    continue
                cues, cue_utterance, parts = [], [], []
                for utterance, count in enumerate(cue_counts):
                    for _ in range(count):
                        cue = f"Zcue{len(cues)}"
                        cues.append(cue)
                        cue_utterance.append(utterance)
                        parts.append(
                            f"Zutt{utterance}の手がかりは{cue}である。")
                # Vote patterns, then which utterances have a known
                # intent at all (an utterance without one lacks the
                # 根拠 line a following missing stage judges).
                intent_sets = []
                for mode in range(5):
                    intent_sets.append([
                        ("Zint0", f"Zint{index % 2}", f"Zint{index}",
                         None,
                         "Zint0" if index % 2 == 0 else None)[mode]
                        for index in range(len(cues))])
                for known_mask in range(1 << utterances):
                    for same in (True, False):
                        intent_sets.append([
                            ("Zint0" if same
                             else f"Zint{cue_utterance[index]}")
                            if known_mask >> cue_utterance[index] & 1
                            else None
                            for index in range(len(cues))])
                for intents in intent_sets:
                    world = list(parts)
                    for cue, intent in zip(cues, intents):
                        if intent is not None:
                            world.append(f"{cue}の意図は{intent}である。")
                    worlds.append(["".join(world)])
    elif act == "procedure_record":
        for steps_count in range(1, 5):
            steps = [f"Zstp{i}" for i in range(steps_count)]
            for mask in range(1 << steps_count):
                done = [i for i in range(steps_count) if mask >> i & 1]
                for mode in range(4):
                    parts = [f"手順は{'、'.join(steps)}である。"]
                    for index in done:
                        parts.append(f"{steps[index]}の記録は完了である。")
                        stamp = (10 * (index + 1), 10,
                                 10 * (steps_count - index), None)[mode]
                        if stamp is not None:
                            parts.append(
                                f"{steps[index]}の時刻は{stamp}である。")
                    worlds.append(["".join(parts)])
    else:  # record
        for entities in range(1, 4):
            for attrs in range(1, 4):
                cells = [(e, a) for e in range(entities)
                         for a in range(attrs)]
                for mask in range(1, 1 << len(cells)):
                    present = [cells[i] for i in range(len(cells))
                               if mask >> i & 1]
                    for mode in range(3):
                        def value(e, a, mode=mode):
                            if mode == 0:
                                return f"Zv{e}{a}"
                            if mode == 1:
                                return f"Zs{a}"
                            return str(20 + 10 * e)

                        def render(cells_subset):
                            return "".join(
                                f"{_RICH_ENTITIES[e]}の{_RICH_ATTRS[a]}は"
                                f"{value(e, a)}である。"
                                for e, a in cells_subset)

                        worlds.append(["記録順は1である。"
                                       + render(present)])
                        half = len(present) // 2
                        worlds.append([
                            "記録順は1である。"
                            + render(present[:half]),
                            "記録順は2である。" + render(present[half:])])
                        e0, a0 = present[0]
                        worlds.append([
                            "記録順は1である。" + render(present),
                            f"記録順は2である。{_RICH_ENTITIES[e0]}の"
                            f"{_RICH_ATTRS[a0]}はZnewである。"])
    return worlds


_RICH_BUILDERS = {
    "claims": _rich_fact_worlds, "summarize": _rich_fact_worlds,
    "contradict": _rich_fact_worlds, "missing": _rich_fact_worlds,
    "select": _rich_fact_worlds,
    "compare": _rich_research_worlds, "extract": _rich_research_worlds,
    "infer": _rich_graph_worlds, "explain": _rich_graph_worlds,
    "verify": _rich_text_worlds, "plan": _rich_text_worlds,
    "procedure": _rich_text_worlds, "predict": _rich_text_worlds,
    "choose": _rich_text_worlds, "translate": _rich_text_worlds,
    "table": _rich_open_worlds, "state_action": _rich_open_worlds,
    "dialogue": _rich_open_worlds,
    "procedure_record": _rich_open_worlds, "record": _rich_open_worlds,
}
_RICH_WORLDS_CACHE = {}
_RICH_FIRST_OUTPUTS_CACHE = {}
_CHAIN_TWO_VALUED_CACHE = {}


def _rich_worlds(act):
    """Rich probe worlds for a first act, hash-ordered.

    The deterministic hash order interleaves parameter combinations,
    so a chain with a reachable third answer usually reaches it in
    the first few worlds; only a two-valued candidate exhausts the
    enumeration.
    """
    if act not in _RICH_WORLDS_CACHE:
        worlds = _RICH_BUILDERS[act](act)
        worlds.sort(key=lambda world: hashlib.sha256(
            repr(world).encode()).hexdigest())
        _RICH_WORLDS_CACHE[act] = worlds
    return _RICH_WORLDS_CACHE[act]


def _rich_variant_world(world, variant):
    """One probe world under a token/label variant pass."""
    def transform(text):
        if variant == 1:
            # Fresh token identities, order preserved.
            return _RICH_TOKEN.sub(
                lambda match: "Zq" + match.group(0)[1:], text)
        if variant == 2:
            # Token order reversed.
            tokens = sorted(set(_RICH_TOKEN.findall(text)))
            mapping = {token: f"Zr{99 - index:02d}"
                       for index, token in enumerate(tokens)}
            return _RICH_TOKEN.sub(
                lambda match: mapping[match.group(0)], text)
        # Label rotation through the other half of the label pool.
        return re.sub("|".join(_RICH_LABEL_ROTATION),
                      lambda match: _RICH_LABEL_ROTATION[match.group(0)],
                      text)

    if variant == 2 and isinstance(world, list):
        # Rank tokens across the whole world, not per document, so
        # the reversal is one consistent renaming.
        tokens = sorted(set(_RICH_TOKEN.findall(" ".join(world))))
        mapping = {token: f"Zr{99 - index:02d}"
                   for index, token in enumerate(tokens)}
        return [_RICH_TOKEN.sub(lambda match: mapping[match.group(0)],
                                doc) for doc in world]
    if isinstance(world, list):
        return [transform(doc) for doc in world]
    return transform(world)


def _rich_first_outputs(act, variant):
    """Deduplicated first-act outputs over one variant pass, cached."""
    key = (act, variant)
    if key not in _RICH_FIRST_OUTPUTS_CACHE:
        seen, outputs = set(), []
        for world in _rich_worlds(act):
            value = _apply_act(act, _rich_variant_world(world, variant))
            marker = repr(value)
            if marker not in seen:
                seen.add(marker)
                outputs.append(value)
        _RICH_FIRST_OUTPUTS_CACHE[key] = outputs
    return _RICH_FIRST_OUTPUTS_CACHE[key]


def chain_reachable_answers(acts, limit=3):
    """Final answers reachable over the rich probe, up to ``limit``.

    Stops as soon as ``limit`` distinct answers are reached; a
    smaller returned set means the whole probe (every shape, token
    identity, token order and label rotation) was exhausted.
    """
    answers = set()
    first_outputs = _RICH_FIRST_OUTPUTS_CACHE.get((acts[0], 0))
    if first_outputs is None:
        seen, collected = set(), []
        for world in _rich_worlds(acts[0]):
            value = _apply_act(acts[0], world)
            marker = repr(value)
            if marker in seen:
                continue
            seen.add(marker)
            collected.append(value)
            for act in acts[1:]:
                value = _apply_act(act, value)
            answers.add(repr(value))
            if len(answers) >= limit:
                return answers
        # Exhausted: the collected outputs are the whole base pass,
        # reusable by the next chain with this first act.
        _RICH_FIRST_OUTPUTS_CACHE[(acts[0], 0)] = collected
    else:
        for first in first_outputs:
            value = first
            for act in acts[1:]:
                value = _apply_act(act, value)
            answers.add(repr(value))
            if len(answers) >= limit:
                return answers
    for variant in (1, 2, 3):
        for first in _rich_first_outputs(acts[0], variant):
            value = first
            for act in acts[1:]:
                value = _apply_act(act, value)
            answers.add(repr(value))
            if len(answers) >= limit:
                return answers
    return answers


def chain_two_valued(acts):
    """True when the chain's reachable answer set is exactly two.

    Measured by the rich shape probe above; see its comment for why
    exhausting that probe distinguishes an intrinsically two-valued
    answer space from a poor supply generator.  A constant chain
    (one reachable answer) is not two-valued: acceptance already
    holds those degenerate, and diversity must not pass them.
    """
    if not acts or any(act not in DOCUMENT_ACTS for act in acts):
        return False
    key = tuple(acts)
    if key not in _CHAIN_TWO_VALUED_CACHE:
        _CHAIN_TWO_VALUED_CACHE[key] = \
            len(chain_reachable_answers(list(acts))) == 2
    return _CHAIN_TWO_VALUED_CACHE[key]


def chain_witness_worlds(acts, per_answer=4):
    """Smallest witness worlds per reachable answer, for supply.

    Returns [(answer_repr, [world, ...]), ...] with up to
    ``per_answer`` smallest worlds (by world+answer size) for each
    distinct final answer found over the probe worlds and the rich
    shape worlds, plus the token/label variant passes when the
    base pass reaches fewer than three answers and the chain is
    not measured two-valued (the third answer then lives in a
    variant pass, by the same measurement chain_two_valued uses).

    This is the constructive half of the supply guarantee: an
    accepted chain is non-degenerate over this shape space, so
    witnesses for at least two answers exist here by construction,
    and a chain that is not two-valued reaches a third answer here
    too.  Supply generation renames a witness world's planted
    tokens from its bank stream and verifies the renamed row
    (reference answer, entry bound, exposure atoms, diversity)
    before emitting it, so a witness is a shape template, never
    material itself: no token, answer or row from this probe
    reaches the learner.
    """
    if not acts or any(act not in DOCUMENT_ACTS for act in acts) \
            or any(DOCUMENT_ACTS[a][2] != DOCUMENT_ACTS[b][1]
                   for a, b in zip(acts, acts[1:])):
        return []
    witnesses = {}
    cache = {}

    def apply(act, value):
        marker = (act, repr(value))
        if marker not in cache:
            cache[marker] = _apply_act(act, value)
        return cache[marker]

    def scan(worlds):
        # Group by first-act output first: the final answer is a
        # function of that output, so per output only the smallest
        # worlds can be smallest witnesses for its answer.
        grouped = {}
        for world in worlds:
            try:
                first = apply(acts[0], world)
            except Exception:
                continue
            marker = repr(first)
            size = len(repr(world))
            rows = grouped.setdefault(marker, [])
            if all(existing != world
                   for _size, existing, _first in rows):
                rows.append((size, world, first))
                rows.sort(key=lambda row: row[0])
                del rows[per_answer:]
        for rows in grouped.values():
            for size, world, first in rows:
                try:
                    value = first
                    for act in acts[1:]:
                        value = apply(act, value)
                except Exception:
                    continue
                answer = repr(value)
                kept = witnesses.setdefault(answer, [])
                if all(existing != world for _size, existing in kept):
                    kept.append((size + len(answer), world))
                    kept.sort(key=lambda row: row[0])
                    del kept[per_answer:]

    scan(_probe_worlds(acts[0]))
    scan(_rich_worlds(acts[0]))
    if len(witnesses) < 3 and not chain_two_valued(acts):
        for variant in (1, 2, 3):
            scan([_rich_variant_world(world, variant)
                  for world in _rich_worlds(acts[0])])
            if len(witnesses) >= 3:
                break
    return [(answer, [world for _size, world in rows])
            for answer, rows in sorted(
                witnesses.items(),
                key=lambda item: item[1][0][0] if item[1] else 0)]


def taste_only(criterion, operation):
    """True when the wording states taste and no checkable act."""
    joined = " ".join(t for t in (criterion, operation)
                      if isinstance(t, str) and t.strip())
    if not any(word in joined for word in _TASTE):
        return False
    return not any(word in joined for _family, cues in _CUES
                   for word in cues)


def general_from_wording(criterion, operation, source, target):
    """Map declared wording to a general reference id; hold the rest.

    Returns (reference_id, status) where status is the family when the
    wording declares its evaluation -- ``plan/1:<family>``, the exact
    canonical name, the exact ``general/1:<family>`` id, or a stated
    document chain of exact act names -- and (None, reason) otherwise:
    "taste" for sensibility/preference wording, "undeclared" for free
    wording that states no evaluation plan (cue words and a claims
    fallback no longer convert it silently into a neighbouring kind),
    "unknown_plan_family" for a plan naming no known family, and
    "unmapped" when there is no wording at all.  Held is not refused:
    the reason is recorded and declaring the plan reopens the task in
    its original structure.  The declared input/output types do not
    gate acceptance: the family fixes the evaluated form, and the
    original wording is carried and re-derived operator-side.
    """
    texts = [t for t in (criterion, operation)
             if isinstance(t, str) and t.strip()]
    if not texts:
        return None, "unmapped"
    # A stated document chain is judged as a chain first: mapping it
    # onto its first family alone supplied single-kind material that
    # one inherited skill reproduced, however the proposal declared
    # the combination.  A degenerate chain is held with its reason,
    # never silently remapped.
    for text in texts:
        acts, error = chain_from_wording(text)
        if acts:
            return chain_reference_id(acts), "composite"
        if error:
            return None, error
    joined = " ".join(texts)
    # An explicitly stated evaluation plan is how a new kind of task
    # declares its check; it is honoured for any family.
    plan = _PLAN.search(joined)
    if plan:
        if plan.group(1) in FAMILIES:
            return general_reference_id(plan.group(1)), plan.group(1)
        return None, "unknown_plan_family"
    # Exact canonical wording, or the exact reference id, is itself a
    # declaration of the family.
    for family, (canonical, _src, _dst) in FAMILIES.items():
        if canonical in texts \
                or general_reference_id(family) in texts:
            return general_reference_id(family), family
    if taste_only(criterion, operation):
        return None, "taste"
    return None, "undeclared"
