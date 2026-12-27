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
anything is supplied.  Mapping is by declaration only -- the exact
canonical name, the exact ``research/1:...`` reference id, or
``plan/1:compare`` / ``plan/1:extract``.  Free wording that merely
mentions documents and a comparison/extraction cue is not silently
converted into one of these kinds; it stays held with the reason
recorded until the proposer declares the evaluation, so an unknown
task keeps its original structure instead of becoming a neighbouring
kind the mapper guessed.
"""
from __future__ import annotations

import re

GRAMMAR_ID = "research/1"

# Canonical criterion strings (what the material schema carries).
COMPARE_CRITERION = "資料間の条件一致・分岐の列挙"
EXTRACT_CRITERION = "資料ごとの条件値の抽出"

_PLAN = re.compile(r"plan/1:(compare|extract)")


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
    """Map declared research wording to a canonical reference id.

    Returns (reference_id, status) with status compare/extract when
    the wording declares the act -- exact canonical name, exact
    ``research/1:...`` id, or ``plan/1:compare`` / ``plan/1:extract``
    in either the criterion or the operation -- and
    (None, "undeclared") for free wording, however strongly it cues
    extraction/comparison.  Cue words no longer convert an unknown
    task into a research kind silently.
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
    plan = _PLAN.search(joined)
    if plan:
        kind = plan.group(1)
        return research_reference_id(kind, source, target), kind
    for kind, canonical in (("compare", COMPARE_CRITERION),
                            ("extract", EXTRACT_CRITERION)):
        if canonical in texts:
            return research_reference_id(kind, source, target), kind
    for text in texts:
        triple = research_triple(text)
        if triple is not None:
            return text, text.rsplit(":", 1)[1]
    return None, "undeclared"
