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
* Wording maps to a *family* by the act it states (summarize, infer,
  explain, verify, plan, order, predict, select, choose, translate, find
  contradictions, find what is missing).  A non-taste task that matches no
  family still maps: to the claims family, where the output is decomposed
  into cited fact lines.  Form alone never refuses a task.
* A proposal may also state its evaluation plan explicitly,
  ``plan/1:<family>``, which is how a genuinely new kind of task declares
  how it is to be checked instead of waiting for a catalogue entry.
* Only sensibility/preference wording (quality of an essay, which
  conclusion feels right, what is interesting) does not map, and stays
  held with a reason.  A mixed proposal (checkable act + taste) maps its
  checkable part; the taste part is recorded as excluded, not silently
  evaluated and not a reason to refuse the rest.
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

import re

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
}

# Act cues per family, most specific first.  Matching is by the act the
# wording states, not by topic: the same family serves any subject matter.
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
)

# Sensibility/preference: success is decided by the reader's taste, so no
# independent answer exists.  This is the only exclusion.
_TASTE = ("感性", "好み", "論述の質", "文章の質", "質が高い", "質の良さ", "良い文章", "よい文章", "面白", "感想",
          "美し", "感動", "優れた文章", "どちらが好き", "センス",
          "魅力", "味わい", "詩的")
_NEGATION = ("ではない", "でない", "以外", "除く", "含まない")
_PLAN = re.compile(r"plan/1:([a-z]+)")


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
# ``general/1:<act>+<act>`` (two to seven acts); its canonical
# criterion is the act names joined by ``→``.
DOCUMENT_ACTS = {
    **FAMILIES,
    "compare": ("資料間の条件一致・分岐の列挙", "texts", "texts"),
    "extract": ("資料ごとの条件値の抽出", "texts", "texts"),
}
_ACT_BY_NAME = {canonical: act
                for act, (canonical, _src, _dst) in DOCUMENT_ACTS.items()}
# Seven acts: two certified skills used whole (up to three stages
# each) plus one not-yet-owned act between/around them.  A shorter
# cap made a certified x certified candidate unwritable by
# construction once the adopted skills themselves became two- and
# three-stage forms, however the presentation layer combined them.
MAX_CHAIN_ACTS = 7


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
    answer is constant, or equals the first act alone, or equals the
    last act alone on the same inputs, would only report "already
    able" for a skill of that single kind, so it is not supplied as a
    composite.  The evaluation criteria themselves are unchanged.
    """
    key = tuple(acts)
    if key in _CHAIN_PROBE_CACHE:
        return _CHAIN_PROBE_CACHE[key]
    result = False
    try:
        worlds = _probe_worlds(acts[0])
        composite = []
        singles = {act: [] for act in acts}
        for world in worlds:
            value = world
            for act in acts:
                value = _apply_act(act, value)
            composite.append(repr(value))
            for act in acts:
                if DOCUMENT_ACTS[act][1] == DOCUMENT_ACTS[acts[0]][1]:
                    singles[act].append(repr(_apply_act(act, world)))
                else:
                    singles[act].append(None)
        result = len(set(composite)) >= 2 and all(
            sum(1 for mine, theirs in zip(composite, rows)
                if theirs is not None and mine != theirs) >= 2
            for rows in singles.values()
            if any(row is not None for row in rows))
    except Exception:
        result = False
    _CHAIN_PROBE_CACHE[key] = result
    return result


def taste_only(criterion, operation):
    """True when the wording states taste and no checkable act."""
    joined = " ".join(t for t in (criterion, operation)
                      if isinstance(t, str) and t.strip())
    if not any(word in joined for word in _TASTE):
        return False
    return not any(word in joined for _family, cues in _CUES
                   for word in cues)


def general_from_wording(criterion, operation, source, target):
    """Map any non-taste wording to a general reference id.

    Returns (reference_id, status) where status is the family, or
    "claims" for the universal decomposition fallback, or (None, "taste")
    / (None, "unmapped") when the wording is taste-only or carries no
    text task at all.  The declared input/output types of the proposal do
    not gate acceptance: the family fixes the evaluated form, and the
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
    if plan and plan.group(1) in FAMILIES:
        return general_reference_id(plan.group(1)), plan.group(1)
    # Exact canonical wording always maps.
    for family, (canonical, _src, _dst) in FAMILIES.items():
        if canonical in texts:
            return general_reference_id(family), family
    for family, cues in _CUES:
        if any(word in joined for word in cues):
            return general_reference_id(family), family
    if any(word in joined for word in _TASTE):
        return None, "taste"
    if any(word in joined for word in _NEGATION) and len(joined) < 12:
        return None, "unmapped"
    # Universal fallback: decompose the output into cited fact lines.
    # Any analysis, report, description or investigation over material
    # can be checked this way; refusing it for its form (including the
    # declared types) would break the principle.  Taste-only wording
    # above is the only refusal.
    return general_reference_id("claims"), "claims"
