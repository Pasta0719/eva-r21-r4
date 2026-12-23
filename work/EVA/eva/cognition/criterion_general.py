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


def general_triple(reference_id):
    family = general_family(reference_id)
    return FAMILIES[family] if family else None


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
    joined = " ".join(texts)
    if len(joined) > 1200:
        return None, "unmapped"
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
    # can be checked this way; refusing it for its form would break the
    # principle.  Only a task with no text side at all stays unmapped
    # here (calculation/spec families cover those).
    if source in ("text", "texts") or target in ("text", "texts"):
        return general_reference_id("claims"), "claims"
    return None, "unmapped"
