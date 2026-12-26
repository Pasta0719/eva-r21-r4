"""Research extraction/comparison tasks as supply-able learning tasks.

EVA's real proposals are often not calculations: extract conditions from
several documents and list where they agree or diverge.  Those cannot be
evaluated against the original papers (the answer would be whatever the
learner claims), but the *capability* can: the independent side generates
unseen synthetic documents with planted labelled fields, and the correct
extraction / agreement list is computed from the planted structure by two
independent implementations.  The learner never sees the holdout documents
or their answers in advance, and no answer from the learner participates.

This module is only the deterministic wording -> canonical-kind mapping,
shared by the learner side (feedback) and re-derived operator-side before
anything is supplied.  Only sensibility/preference wording (quality of an essay, which
conclusion feels right) does not map and stays held with a reason.
Everything else that can be stated as extraction/comparison over
documents is evaluable here; form alone is not a reason to refuse.
"""
from __future__ import annotations

import re

GRAMMAR_ID = "research/1"

# Canonical criterion strings (what the material schema carries).
COMPARE_CRITERION = "資料間の条件一致・分岐の列挙"
EXTRACT_CRITERION = "資料ごとの条件値の抽出"

# Wording cues.  A research task must mention documents/sources and an
# extraction or comparison act; a bare calculation wording never maps.
_DOCUMENT_CUES = ("資料", "論文", "記事", "文書", "原文", "各資料", "2資料",
                  "複数資料", "条件", "結論")
_COMPARE_CUES = ("一致", "分岐", "衝突", "照合", "対比", "対応表", "分かれる",
                 "共通", "相違", "比べ", "比較", "判定", "推論")
_EXTRACT_CUES = ("抽出", "抜き出", "埋め", "列挙", "取り出", "条件値",
                 "条件語", "項目", "特定", "見つけ", "答える", "確認する")
# Subjective / open-ended judgement cannot be independently answered.
_SUBJECTIVE = ("論述の質", "文章の質", "質が高い", "良い文章", "よい文章", "優れた文章", "面白", "感想", "意見の良さ",
               "正しい結論", "どちらが正しい", "評価が高い")
_NEGATION = ("ではない", "でない", "以外", "除く", "含まない")


def research_reference_id(kind, source, target="texts"):
    return f"{GRAMMAR_ID}:{source}>{target}:{kind}"


# The one place that names the DSL mechanism op for each
# (act, input type, output type) form: 2 acts x 4 type pairs.
# Every other site (material author, learner search, practical
# verification) derives its op from here or from SIGNATURES, so a
# form cannot exist in the grammar while missing its op elsewhere
# -- that drift is what stranded text>text compare requests.
RESEARCH_OPS = {
    (kind, source, target): "research_" + kind
    + ("_text" if source == "text" else "")
    + ("_join" if target == "text" else "")
    for kind in ("compare", "extract")
    for source in ("text", "texts")
    for target in ("text", "texts")
}


def research_op(kind, source, target):
    """DSL op name for one research form, or None if not a form."""
    return RESEARCH_OPS.get((kind, source, target))


def research_forms():
    """Every supply-able research form as reference ids (8)."""
    return [research_reference_id(kind, source, target)
            for kind, source, target in sorted(RESEARCH_OPS)]


def is_research(reference_id):
    return isinstance(reference_id, str) and reference_id.startswith(
        GRAMMAR_ID + ":")


def research_triple(reference_id):
    """(criterion, source, target) for a research reference id, or None."""
    if not is_research(reference_id):
        return None
    match = re.fullmatch(r"research/1:(text|texts)>(text|texts):(compare|extract)",
                         reference_id)
    if not match:
        return None
    criterion = COMPARE_CRITERION if match.group(3) == "compare" \
        else EXTRACT_CRITERION
    return criterion, match.group(1), match.group(2)


def research_from_wording(criterion, operation, source, target):
    """Map research wording to a canonical reference id.

    Returns (reference_id, status) with status compare/extract, or
    (None, "unmapped").  Both the criterion and the operation wording are
    considered together, because EVA often puts the extraction act in the
    operation and a compressed label in the criterion (or vice versa).
    """
    # Declared types are form, not meaning: a research act stated with
    # numeric or missing types is still extraction/comparison over
    # documents, evaluated in the family's text form.
    if source not in ("text", "texts"):
        source = "texts"
    if target not in ("text", "texts"):
        target = "texts"
    texts = [t for t in (criterion, operation)
             if isinstance(t, str) and t.strip()]
    if not texts:
        return None, "unmapped"
    joined = " ".join(texts)
    # Exact canonical wording always maps.
    for kind, canonical in (("compare", COMPARE_CRITERION),
                            ("extract", EXTRACT_CRITERION)):
        if canonical in texts:
            return research_reference_id(kind, source, target), kind
    if any(word in joined for word in _SUBJECTIVE):
        return None, "unmapped"
    if not any(word in joined for word in _DOCUMENT_CUES):
        return None, "unmapped"
    compare = any(word in joined for word in _COMPARE_CUES)
    extract = any(word in joined for word in _EXTRACT_CUES)
    if compare:
        # Comparison proposals usually also say 抽出; the evaluated act is
        # the agreement/divergence list, which subsumes extraction.
        return research_reference_id("compare", source, target), "compare"
    if extract:
        return research_reference_id("extract", source, target), "extract"
    return None, "unmapped"
