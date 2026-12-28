"""Evidence-based learning-method selection and EVA-proposed methods.

EVA may write in any learning method, in any form: free prose, a list of
steps, key=value declarations, JSON, or a ``method/1:...`` plan. Writing a
method in is never rejected for its form or for being a kind nobody has
seen before. The declaration is kept verbatim, turned into an executable
search plan (stage order, recipe use, attempt budget, preferred/excluded
operations, candidate ordering, depth), and registered as a candidate.

The plan is not limited to recognised keywords. The declaration is also
split into its steps (phases): each step keeps its own focus terms and,
when its wording names a way of working (observe, hypothesise, verify
against counterexamples, decompose, contrast, prune, work backwards,
iterate, ...), that mode. The executor orders candidates by those
phases in sequence, so a method whose steps differ runs a different
search. Focus terms the interpreter cannot map to an operation still
shape the ordering deterministically (derived from the terms, not from
the whole wording), so an unheard-of method is tried and measured as
itself instead of collapsing into the default plan or into another
method's candidate. A proposed method is a candidate, not an adopted
conclusion: it earns adoption only from recorded outcomes under
independent evaluation.

Selection compares every available method on the same evidence: recorded
success/failure and attempts for this input>output shape, plus discounted
evidence from other shapes (so a method proven elsewhere can transfer).
Quality counts as much as success: holdout accuracy on unseen cases is
part of the score, so a fast but inaccurate method cannot beat a slower
accurate one. The receipt records every method's evidence so the choice
can be audited and changed when the evidence changes.
"""
from __future__ import annotations

import json
import math
import re

from ..kernel import digest, now

BUILTIN_METHODS = {
    "reuse": {"stages": ["reuse", "compose"], "recipes": True, "budget": 40},
    "compose": {"stages": ["compose"], "recipes": True, "budget": 40},
    "novelty": {"stages": ["novelty"], "recipes": False, "budget": 40},
}
STAGES = ("reuse", "compose", "novelty")
KIND = "proposed_learning_method"
# Evidence must not silently fall off the end of a newest-first read:
# with more shape x method rows than the old 200-row cap, a candidate's
# recorded trials vanished from selection and adoption alike. Read the
# whole table; it is one row per shape x method, each holding at most
# the last 30 results, so this stays proportional to real evidence.
EVIDENCE_ROW_LIMIT = 1000000
# A candidate that already had its initial trials but did not reach
# adoption quality is not frozen out forever: it earns a recovery
# trial slot on every Nth selection (when no candidate still needs
# its initial evidence), so its evidence can change. Bounded, so a
# poor method cannot take over selection.
RECOVERY_SLOT_EVERY = 8
# Resource guard for one search, not a limit on what may be declared:
# a larger requested budget is recorded and run at this ceiling.
MAX_BUDGET = 400

_STAGE_WORDS = (
    ("reuse", ("reuse", "再利用", "既存能力", "身につけた能力", "習得済み",
               "過去の能力", "既存のやり方", "覚えたやり方")),
    ("compose", ("compose", "組み合わせ", "組合せ", "合成", "組み立て",
                 "組み立てる", "つなげる", "連結して解く")),
    ("novelty", ("novelty", "新規探索", "新規", "探索", "一から",
                 "新しい組み合わせ", "未知のやり方", "試行錯誤")),
)
_OP_WORDS = {
    "sum": ("sum", "合計", "全部足す", "総和"), "mean": ("mean", "平均"),
    "abs": ("abs", "絶対値"), "max": ("max", "最大"), "min": ("min", "最小"),
    "median": ("median", "中央値"), "stdev": ("stdev", "標準偏差"),
    "sort": ("sort", "並べ替え", "並び替え", "整列"),
    "reverse": ("reverse", "逆順に並べ", "反転"),
    "lower": ("lower", "小文字"), "upper": ("upper", "大文字"),
    "text_len": ("text_len", "文字数"), "list_len": ("list_len", "要素数", "個数"),
    "sqrt": ("sqrt", "平方根"), "mul": ("mul", "掛け算", "乗算"),
    "add": ("add", "足し算", "加算"), "sub": ("sub", "引き算", "減算"),
    "div": ("div", "割り算", "除算"), "mod": ("mod", "余り", "剰余"),
    "first": ("first", "先頭", "最初"), "last": ("last", "末尾", "最後"),
    "concat": ("concat", "文字列連結", "つなげて文字列"),
    "strip": ("strip", "空白除去", "前後の空白"),
    "norm": ("norm", "ノルム"), "dot": ("dot", "内積"),
}
_NEGATION = ("使わない", "使わず", "除外", "避け", "禁止", "なしで", "without",
             "avoid", "exclude", "never", "no ")

# Ways of working a step can name, beyond stage/operation keywords.
# Each mode is an executable candidate-ordering criterion in
# ``eva.learning._method_ordered``; a step naming none of them still
# contributes its focus terms (see ``_focus_terms``).
_PHASE_MODES = (
    ("verify", ("反例", "検証", "確かめ", "裏付け", "反証", "テストで",
                "verify", "counterexample", "check against")),
    ("decompose", ("分解", "場合分け", "部分ごと", "分けて考え", "切り分け",
                   "decompose", "case split", "break down")),
    ("contrast", ("対照", "比較して", "違いを見", "差分", "contrast",
                  "compare")),
    ("analogy", ("類推", "似た例", "似た課題", "過去の例", "analogy",
                 "similar case")),
    ("backward", ("逆向き", "答えから", "逆算", "backward", "work back")),
    ("prune", ("絞り込", "候補を絞", "削って", "切り捨て", "prune",
               "narrow down")),
    ("enumerate", ("列挙", "網羅", "全部試", "片っ端", "enumerate",
                   "exhaustive")),
    ("iterate", ("繰り返し改善", "改善を重ね", "何度も直", "iterate",
                 "refine repeatedly")),
    ("hypothesise", ("仮説", "予想を立て", "見立て", "hypothes",
                     "conjecture")),
    ("observe", ("観察", "失敗例を集", "例を集", "共通点を抜", "observe",
                 "collect examples")),
    ("simplify", ("単純化", "簡単にして", "小さくして", "simplify")),
)
# Words that carry no method-specific focus: request form, sequence
# markers and the interpreter's own vocabulary. Everything else that
# looks like a content term is kept as focus, so two methods about
# different things do not collapse into one plan, while a paraphrase
# keeping the same content terms still does.
_FOCUS_STOPWORDS = frozenset((
    "方法", "やり方", "学習", "候補", "課題", "問題", "答え", "結果",
    "まず", "次に", "最後", "その後", "そして", "から", "まで", "こと",
    "もの", "ため", "よう", "試す", "試し", "使う", "使って", "行う",
    "する", "して", "なる", "ある", "いる", "method", "learning",
    "candidate", "task", "first", "then", "last", "using", "use",
))
_SEQUENCE_MARKERS = ("まず", "最初に", "次に", "つぎに", "その後", "続いて",
                     "最後に", "そして", "first", "then", "finally")


_STAGE_NEGATION_AFTER = ("を使わない", "は使わない", "を使わず", "は使わず",
                         "使わない", "使わず", "を避け", "は避け", "避ける",
                         "を除外", "除外する", "なしで", "禁止",
                         "not ", "never", "avoid", "exclude", "without")
_STAGE_NEGATION_BEFORE = ("without", "avoid", "exclude", "never", "not ", "no ")


def _mention_negated(text, start, end):
    before = text[max(0, start - 14):start].lower()
    after = text[end:end + 9].lower()
    return (any(mark in after for mark in _STAGE_NEGATION_AFTER)
            or any(mark in before for mark in _STAGE_NEGATION_BEFORE))


def _stage_interpretation(text):
    """Stages in mention order, with negated mentions excluded.

    "既存能力を使わないで探索する" must not run reuse first merely
    because the word appears first: a stage whose every mention is
    negated is excluded, and the interpretation is returned so the
    reading can be audited.  A stage with at least one plain mention
    stays, even if another mention negates it.
    """
    positive, negated = {}, set()
    for stage, words in _STAGE_WORDS:
        for word in words:
            start = 0
            while True:
                at = text.find(word, start)
                if at < 0:
                    break
                if _mention_negated(text, at, at + len(word)):
                    negated.add(stage)
                elif stage not in positive or at < positive[stage]:
                    positive[stage] = at
                start = at + len(word)
    excluded = sorted(negated - set(positive))
    stages = [stage for stage, _ in sorted(positive.items(),
                                           key=lambda item: item[1])]
    fallback = None
    if not stages:
        stages = [stage for stage in ("compose", "novelty")
                  if stage not in excluded]
        if not stages:
            # Every stage was negated; something must still run for the
            # candidate to be measured, and the fallback is recorded.
            stages, fallback = ["compose"], "compose"
    return stages, {"stages": list(stages), "excluded_stages": excluded,
                    "fallback_stage": fallback}


def _stage_order(text):
    """Executable stages in the order the declaration mentions them."""
    return _stage_interpretation(text)[0]


def _op_directives(text):
    low = text.lower()
    preferred, excluded = [], []
    for op, words in _OP_WORDS.items():
        for word in words:
            at = low.find(word.lower())
            if at < 0:
                continue
            window = low[max(0, at - 16):at + len(word) + 16]
            target = excluded if any(mark in window for mark in _NEGATION) else preferred
            if op not in target:
                target.append(op)
            break
    return preferred, excluded


def _focus_terms(text):
    """Content terms of a declaration/step, in mention order.

    Kanji compounds, katakana words and latin words, minus request
    form and the interpreter's own vocabulary. These are what a
    method is *about*; keeping them in the plan is what stops two
    different unrecognised methods from becoming the same candidate,
    while a paraphrase with the same content terms still bundles.
    """
    known = set(_FOCUS_STOPWORDS)
    for _stage, words in _STAGE_WORDS:
        known.update(words)
    for words in _OP_WORDS.values():
        known.update(words)
    for _mode, words in _PHASE_MODES:
        known.update(words)
    terms = []
    for token in re.findall(r"[一-龯々]{2,}|[ァ-ヶー]{2,}|[a-z][a-z0-9_]{2,}",
                            text.lower()):
        if token in known or token in terms:
            continue
        if any(token in word or word in token for word in known
               if len(word) >= 2):
            continue
        terms.append(token)
        if len(terms) >= 24:
            break
    return terms


def _phases(text):
    """The declaration's steps, each with mode, ops and focus terms.

    Steps are split on sentence/clause separators, arrows and
    sequence markers (まず/次に/最後に/...), and on JSON step lists.
    A declaration with no separator is one phase. Every phase is
    executable: the executor applies the phases' ordering criteria
    in sequence, so step structure and step content both change
    what actually runs.
    """
    clauses = []
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            for key in ("steps", "phases", "手順", "段階"):
                steps = parsed.get(key)
                if isinstance(steps, list) and steps:
                    clauses = [str(step) for step in steps]
                    break
    if not clauses:
        marked = text
        for marker in _SEQUENCE_MARKERS:
            marked = marked.replace(marker, "\n" + marker)
        clauses = re.split(r"[。；;\n]|→|->", marked)
    phases = []
    for clause in clauses:
        label = " ".join(str(clause).split()).strip(" 、,・")
        if not label:
            continue
        low = label.lower()
        mode = next((name for name, words in _PHASE_MODES
                     if any(word in low for word in words)), None)
        preferred, excluded = _op_directives(label)
        focus = _focus_terms(label)
        phases.append({
            "label": label[:80], "mode": mode,
            "preferred_ops": preferred, "excluded_ops": excluded,
            "focus_terms": focus,
            "seed": digest([mode, preferred, sorted(excluded),
                            focus])[:16]})
        if len(phases) >= 8:
            break
    if not phases:
        phases = [{"label": text[:80], "mode": None, "preferred_ops": [],
                   "excluded_ops": [], "focus_terms": _focus_terms(text),
                   "seed": digest([None, [], [], _focus_terms(text)])[:16]}]
    return phases


def _directives(text):
    low = text.lower()
    preferred, excluded = _op_directives(text)
    ordering = None
    for name, words in (
            ("simple_first", ("簡単なものから", "単純なものから", "小さいものから",
                              "simple first", "simplest")),
            ("complex_first", ("複雑なものから", "大きいものから", "深いものから",
                               "complex first")),
            ("reverse", ("逆順で試", "後ろから試", "reverse order")),
            ("skill_first", ("能力を優先", "既存能力から", "skill first")),
            ("primitive_first", ("基本操作から", "基本操作を優先", "primitive first")),
            ("diverse", ("多様", "ばらつ", "ランダム", "random", "diverse"))):
        if any(word in low for word in words):
            ordering = name
            break
    depth = None
    match = re.search(r"(?:深さ|段数|depth)\s*[=:]?\s*([0-9]{1,2})", low)
    if match:
        depth = max(1, int(match.group(1)))
    phases = _phases(text)
    focus_terms = _focus_terms(text)
    # The seed belongs to the executable plan, not the wording: two
    # declarations with the same directives, phases and focus terms
    # run identically (and are the same candidate), whatever prose
    # carried them. Different steps or different focus run a
    # different search and stay different candidates.
    return {"preferred_ops": preferred, "excluded_ops": excluded,
            "ordering": ordering, "max_depth": depth,
            "phases": phases, "focus_terms": focus_terms,
            "seed": digest([preferred, sorted(excluded), ordering, depth,
                            [(phase["mode"], phase["preferred_ops"],
                              sorted(phase["excluded_ops"]),
                              phase["focus_terms"]) for phase in phases],
                            focus_terms])[:16]}


def _budget(text):
    match = re.search(
        r"(?:budget|試行数|試行|attempts?|回まで|回試)\D{0,4}([0-9]{1,6})", text.lower())
    if not match:
        match = re.search(r"([0-9]{1,6})\s*(?:回|attempts?)", text.lower())
    if not match:
        return 40, 40
    requested = int(match.group(1))
    return max(1, min(requested, MAX_BUDGET)), requested


def _recipes(text):
    low = text.lower()
    if re.search(r"recipes?\s*=\s*(off|false|no|0)", low) or any(
            word in low for word in ("レシピを使わない", "レシピなし", "no recipes",
                                     "without recipes", "断片を使わない")):
        return False
    return True


def plan_fingerprint(spec):
    """Identity of what a method would actually execute.

    Stage order, recipe use, attempt budget and search directives,
    including the declaration's phases and focus terms: those order
    the candidates the executor tries, so methods differing there
    execute differently and are different candidates. Stage labels
    and requested (uncapped) budget never change what runs.
    """
    directives = spec.get("directives") or {}
    phases = directives.get("phases") or []
    return digest([
        list(spec.get("stages") or []), bool(spec.get("recipes", True)),
        int(spec.get("budget", 40)),
        list(directives.get("preferred_ops") or []),
        sorted(directives.get("excluded_ops") or []),
        directives.get("ordering"), directives.get("max_depth"),
        [(phase.get("mode"), list(phase.get("preferred_ops") or []),
          sorted(phase.get("excluded_ops") or []),
          list(phase.get("focus_terms") or [])) for phase in phases],
        list(directives.get("focus_terms") or []),
        directives.get("seed")])


def parse_method_spec(text):
    """Turn any EVA-written method declaration into an executable plan.

    Never rejects for form: free prose, unknown stage names, extra
    key=value pairs, JSON and plain sentences all become candidates.
    Returns None only for an empty declaration.
    """
    if not isinstance(text, str) or not text.strip():
        return None
    declaration = " ".join(text.split())
    if declaration in BUILTIN_METHODS:
        stages = list(BUILTIN_METHODS[declaration]["stages"])
        return {"id": declaration, **BUILTIN_METHODS[declaration],
                "builtin": True, "declaration": declaration,
                "stage_labels": stages,
                "interpretation": {"stages": stages,
                                   "excluded_stages": [],
                                   "fallback_stage": None},
                "directives": _directives(declaration)}
    # Structured declarations keep every field as part of the method text,
    # so unknown keys still shape the plan instead of being dropped.
    plan_text = declaration
    if declaration.startswith("{"):
        try:
            parsed = json.loads(declaration)
            plan_text = json.dumps(parsed, ensure_ascii=False, sort_keys=True)
        except ValueError:
            pass
    # Explicit stage lists may name stages nobody has seen; keep the
    # labels, and run each through the nearest executable stage.
    labels = []
    match = re.search(r"stages?\s*=\s*([^;\s]+)", plan_text)
    if match:
        labels = [part for part in re.split(r"[>→,、/]", match.group(1)) if part]
    stages = []
    for label in labels:
        mapped = next((stage for stage, words in _STAGE_WORDS
                       if label.lower() in words or label in words), None)
        stages.append(mapped or ("novelty" if not stages else "compose"))
    if stages:
        interpretation = {"stages": list(stages), "excluded_stages": [],
                          "fallback_stage": None}
    else:
        stages, interpretation = _stage_interpretation(plan_text)
        labels = list(stages)
    budget, requested = _budget(plan_text)
    spec = {"stages": stages, "stage_labels": labels,
            "recipes": _recipes(plan_text), "budget": budget,
            "requested_budget": requested, "declaration": declaration,
            "interpretation": interpretation,
            "directives": _directives(plan_text)}
    spec["plan_fingerprint"] = plan_fingerprint(spec)
    for name, builtin in BUILTIN_METHODS.items():
        if (spec["stages"] == builtin["stages"]
                and spec["recipes"] == builtin["recipes"]
                and spec["budget"] == builtin["budget"]
                and declaration.startswith("method/1:")):
            return {"id": name, **spec, "builtin": True}
    # Identity is the executable plan, not the wording: declarations
    # that would run identically are one candidate, so their trial
    # evidence accumulates together instead of splitting across
    # paraphrases.
    return {"id": "method:" + spec["plan_fingerprint"][:16], **spec,
            "builtin": False}


METHOD_CANDIDATE_LIFETIME_DAYS = 30


def retire_stale_candidates(store, moment=None):
    """Retire method candidates untouched past their lifetime.

    A candidate earns adoption from evidence; one that sat 30 days
    without a status/evidence change (never selected, or measured
    and not adopted with no new evidence since) leaves the pool
    with the reason recorded instead of accumulating forever.
    Re-proposing the same plan revives it as a candidate.
    Returns retired ids.
    """
    from datetime import datetime, timedelta, timezone
    moment = moment or datetime.now(timezone.utc)
    db = getattr(store, "db", None)
    if db is None:
        return []
    retired = []
    try:
        rows = db.execute(
            "SELECT id,body,updated FROM operational "
            "WHERE json_extract(body,'$.kind')=?", (KIND,)).fetchall()
    except Exception:
        return []
    for key, body_text, updated in rows:
        try:
            row = json.loads(body_text)
        except (TypeError, ValueError):
            continue
        if not isinstance(row, dict) or row.get("status") != "candidate":
            continue
        try:
            at = datetime.fromisoformat(str(updated).replace("Z", "+00:00"))
            if at.tzinfo is None:
                at = at.replace(tzinfo=timezone.utc)
        except (TypeError, ValueError):
            continue
        if moment - at <= timedelta(days=METHOD_CANDIDATE_LIFETIME_DAYS):
            continue
        with store.transaction():
            current = store.get("operational", key, {})
            if current.get("status") != "candidate":
                continue
            store.put("operational", key, {
                **current, "status": "retired", "retired_at": now(),
                "closed_reason": "candidate_lifetime_exceeded"})
        retired.append(row.get("id") or key)
    return retired


def register_proposed_method(store, text, features=None):
    """Record an EVA-proposed method as a candidate. Returns its id or None.

    Registration is not adoption: the method must still earn its place
    through recorded outcomes under independent evaluation.
    """
    spec = parse_method_spec(text)
    if spec is None:
        return None
    if spec["builtin"]:
        return spec["id"]
    # Bundle with an already-registered candidate whose executable
    # plan is identical, including rows written under the old
    # wording-based identity, so evidence is not split.
    for existing_id, existing_spec in proposed_methods(store).items():
        if existing_spec.get("plan_fingerprint") == spec["plan_fingerprint"]:
            key = KIND + ":" + existing_id
            row = store.get("operational", key, {})
            declarations = list(row.get("declarations")
                                or [row.get("declaration") or existing_id])
            if spec["declaration"] not in declarations:
                store.put("operational", key, {
                    **row, "declarations": declarations + [spec["declaration"]]})
            return existing_id
    key = KIND + ":" + spec["id"]
    existing = store.get("operational", key, {})
    if existing.get("status") == "retired":
        # Re-proposing a retired plan revives it as a candidate.
        store.put("operational", key, {
            **existing, "status": "candidate",
            "revived_at": now(), "closed_reason": None})
        return spec["id"]
    if not existing:
        store.put("operational", key, {
            "kind": KIND, "id": spec["id"], "stages": spec["stages"],
            "stage_labels": spec["stage_labels"], "recipes": spec["recipes"],
            "budget": spec["budget"], "requested_budget": spec["requested_budget"],
            "declaration": spec["declaration"],
            "declarations": [spec["declaration"]],
            "interpretation": spec["interpretation"],
            "plan_fingerprint": spec["plan_fingerprint"],
            "directives": spec["directives"],
            "status": "candidate", "proposed_for": features,
        })
    return spec["id"]


def proposed_methods(store):
    out = {}
    try:
        rows = store.rows("operational", EVIDENCE_ROW_LIMIT, kind=KIND)
    except Exception:
        return out
    for _, row in rows:
        if isinstance(row, dict) and row.get("id") \
                and row.get("status") != "retired":
            # Rows written before free-form declarations have no
            # declaration/directives; rebuild them from what is stored
            # instead of dropping the method.
            declaration = row.get("declaration") or row["id"]
            spec = {
                "stages": list(row.get("stages") or ["compose", "novelty"]),
                "stage_labels": list(row.get("stage_labels")
                                     or row.get("stages") or []),
                "recipes": bool(row.get("recipes", True)),
                "budget": int(row.get("budget", 40)),
                "requested_budget": int(row.get("requested_budget",
                                                 row.get("budget", 40))),
                "declaration": declaration,
                "declarations": list(row.get("declarations")
                                     or [declaration]),
                "directives": row.get("directives") or _directives(declaration),
                "status": row.get("status", "candidate"),
                **{field: row.get(field) for field in (
                    "evidence_trials", "evidence_shapes",
                    "evidence_successes", "evidence_quality",
                    "evidence_wilson_lower",
                    "evidence_preserved_successes",
                    "evidence_degraded_successes")
                   if row.get(field) is not None}}
            # Rows written before phases/focus terms entered the plan
            # carry directives with neither; rebuild them from the
            # declaration so an old candidate runs its own steps and
            # focus instead of the shared default plan it used to
            # collapse into. Its id and recorded evidence stay put.
            directives = spec["directives"]
            if "phases" not in directives and "focus_terms" not in directives:
                spec["directives"] = _directives(declaration)
            spec["interpretation"] = row.get("interpretation") or {
                "stages": list(spec["stages"]), "excluded_stages": [],
                "fallback_stage": None}
            spec["plan_fingerprint"] = plan_fingerprint(spec)
            out[row["id"]] = spec
    # Identical executable plans registered under different wording
    # are one candidate: keep a single representative (adopted first,
    # then lowest id, deterministically) so selection cannot spend
    # two trial slots on the same plan.
    representatives = {}
    for method_id in sorted(out, key=lambda name: (
            out[name].get("status") != "adopted", name)):
        representatives.setdefault(
            out[method_id]["plan_fingerprint"], method_id)
    keep = set(representatives.values())
    bundled = {}
    for method_id, spec in out.items():
        representative = representatives[spec["plan_fingerprint"]]
        if method_id != representative:
            bundled.setdefault(representative, []).append(method_id)
    return {name: {**spec, "aliases": sorted(bundled.get(name, []))}
            for name, spec in out.items() if name in keep}


def _wilson_lower(successes, trials, z=1.0):
    if trials <= 0:
        return 0.0
    rate = successes / trials
    denom = 1 + z * z / trials
    centre = rate + z * z / (2 * trials)
    spread = z * math.sqrt(rate * (1 - rate) / trials
                           + z * z / (4 * trials * trials))
    return max(0.0, (centre - spread) / denom)


def _empty_evidence():
    return {
        "successes": 0.0, "trials": 0.0, "attempts": 0.0, "quality": 0.0,
        "quality_trials": 0.0, "raw_trials": 0, "reuse_successes": 0,
        "reuse_skill_ids": set(), "shapes": set(), "same_shape_trials": 0,
        # Trials whose candidate was made but whose independent verdict
        # has not returned yet. They are real trials of the method and
        # must count for allocation, or the same candidate keeps being
        # handed slots while its verdicts are outstanding and its
        # evidence looks like zero. They never count for adoption.
        "pending_trials": 0, "pending_shapes": set(),
        # No-degradation evidence: successes where the regression gate
        # confirmed prior capabilities were preserved, and successes
        # recorded despite a degradation failure.
        "preserved_successes": 0, "degraded_successes": 0,
        "degradation_failures": 0}


def method_evidence(store, features):
    """Per-method evidence: same-shape outcomes full weight, other shapes half."""
    evidence = {}
    try:
        rows = store.rows("improvement_methods", EVIDENCE_ROW_LIMIT)
    except Exception:
        rows = []
    for _, row in rows:
        if not isinstance(row, dict) or not row.get("strategy"):
            continue
        weight = 1.0 if row.get("features") == features else 0.5
        entry = evidence.setdefault(row["strategy"], _empty_evidence())
        counted = False
        for result in row.get("evaluation_results", []):
            if result.get("outcome_kind") == "already_covered":
                # Reuse achievement, recorded with the skills that
                # covered the task. It is neither a method success
                # nor a trial: the method did not have to learn
                # anything, so it must not earn adoption or a failure.
                entry["reuse_successes"] += 1
                entry["reuse_skill_ids"].update(
                    result.get("used_skills") or [])
                continue
            counted = True
            entry["trials"] += weight
            entry["raw_trials"] += 1
            entry["successes"] += weight * bool(result.get("success"))
            entry["attempts"] += weight * float(result.get("attempts") or 0)
            # Quality, not only speed: holdout accuracy on unseen cases.
            # A success without a recorded score counts as full accuracy;
            # a failure counts its recorded partial score. An outcome
            # whose quality was never measured (training_no_fit: no
            # candidate reached evaluation) is a failed trial, but it
            # does not enter the quality average as a measured zero.
            score = result.get("holdout_score")
            if result.get("quality_measured") is not False and not (
                    "holdout_score" in result and score is None):
                entry["quality_trials"] += weight
                entry["quality"] += weight * (
                    float(score) if isinstance(score, (int, float))
                    else float(bool(result.get("success"))))
            if weight == 1.0:
                entry["same_shape_trials"] += 1
            preserved = result.get("prior_capabilities_preserved")
            if preserved is True and result.get("success"):
                entry["preserved_successes"] += 1
            elif preserved is False:
                entry["degradation_failures"] += 1
                if result.get("success"):
                    entry["degraded_successes"] += 1
        if counted:
            entry["shapes"].add(row.get("features"))
    # Pending independent verdicts: the daily path records the trial
    # only when the signed verdict returns, so a candidate that was
    # made and is awaiting judgement left no trace in the evidence
    # above. The nomination row itself is that trace; count it here
    # for allocation until its status moves off pending_evaluation,
    # at which point the verdict record replaces it (no double count).
    try:
        pending_rows = store.rows(
            "operational", EVIDENCE_ROW_LIMIT,
            kind="daily-protected-nomination")
    except Exception:
        pending_rows = []
    for _, row in pending_rows:
        if not isinstance(row, dict) or row.get("status") != "pending_evaluation":
            continue
        measured = row.get("ordinary_training") or {}
        method_id = measured.get("method") or measured.get("strategy")
        nomination = row.get("nomination") or {}
        if not method_id:
            continue
        entry = evidence.setdefault(method_id, _empty_evidence())
        entry["pending_trials"] += 1
        if nomination.get("input_type") and nomination.get("output_type"):
            entry["pending_shapes"].add(
                f"{nomination['input_type']}>{nomination['output_type']}")
    return evidence


def score_method(entry, total_trials=0.0):
    """Wilson lower bound + quality + exploration bonus - cost.

    The exploration term is UCB-shaped: it grows with the total
    evidence gathered across methods, so a method that has never been
    tried eventually earns a trial slot instead of losing every tie to
    the incumbent forever, and it shrinks as that method's own trials
    accumulate.  Accuracy on unseen cases weighs as much as the success
    bound, so a fast method that answers poorly cannot beat a slower
    accurate one.
    """
    trials = entry["trials"] if entry else 0.0
    successes = entry["successes"] if entry else 0.0
    mean_attempts = (entry["attempts"] / trials) if entry and trials else 40.0
    exploration = 0.45 * math.sqrt(
        math.log(2.0 + total_trials) / (1.0 + trials))
    cost = 0.002 * min(mean_attempts, 120.0)
    quality_trials = (entry.get("quality_trials", trials)
                      if entry else 0.0)
    quality = (entry["quality"] / quality_trials) if quality_trials else 0.0
    return _wilson_lower(successes, trials) + quality + exploration - cost


def _score_parts(entry, total_trials):
    trials = entry["trials"] if entry else 0.0
    successes = entry["successes"] if entry else 0.0
    mean_attempts = (entry["attempts"] / trials) if entry and trials else 40.0
    quality_trials = entry.get("quality_trials", trials) if entry else 0.0
    return {
        "wilson_lower": round(_wilson_lower(successes, trials), 4),
        "quality": round(entry["quality"] / quality_trials, 4)
                   if quality_trials else 0,
        "exploration": round(0.45 * math.sqrt(
            math.log(2.0 + total_trials) / (1.0 + trials)), 4),
        "mean_attempts": round(mean_attempts, 2),
        "cost": round(0.002 * min(mean_attempts, 120.0), 4),
    }


def _effective_spec(name, spec, has_skills):
    """The plan as it will actually run for this task's shape.

    With no compatible inherited capability a reuse stage can only
    find nothing, so it is skipped instead of spending attempts (and
    cost evidence) on an empty stage. The declared stages and the
    skipped ones stay on the returned spec for audit.
    """
    declared = list(spec.get("stages") or [])
    if has_skills:
        return {**spec, "declared_stages": declared, "skipped_stages": []}
    stages = [stage for stage in declared if stage != "reuse"]
    skipped = [stage for stage in declared if stage == "reuse"]
    if not stages:
        stages = ["compose"]
    return {**spec, "stages": stages, "declared_stages": declared,
            "skipped_stages": skipped}


def select_method(store, task, has_skills, stagnant=False):
    """Choose a method by comparing all available methods on recorded evidence.

    Returns (method_id, spec, receipt). The receipt carries every method's
    evidence and score, so why this method was chosen is auditable and the
    choice changes as evidence accumulates. Stagnation adds a recorded
    exploration bonus instead of forcing one built-in method.

    A successful incumbent's Wilson bound plus quality permanently
    outscores the UCB term of an untried candidate, so score alone
    never gives a proposed method its first trials. Trial slots are
    therefore allocated deterministically: a candidate with fewer
    than 3 recorded trials (pending verdicts included), or with
    fewer than 2 shapes when this task's shape is new to it, takes
    the slot. Candidates closest to completing their initial
    evidence go first, so a stream of newly written candidates
    cannot keep pushing a partly measured one back forever; fresh
    candidates follow once no partial evidence is outstanding.
    Allocation counts every slot a candidate has consumed, including
    ones that ended "already covered": those are not trials and earn
    no evidence, but they did spend the slot. A candidate that has
    spent at least its initial quota on already-covered outcomes
    without completing its initial evidence therefore goes behind
    candidates that have not, or partial-first ordering would
    reselect it forever and never reach the untried ones behind it.
    A candidate that completed its initial trials without reaching
    adoption quality earns a bounded recovery slot every
    RECOVERY_SLOT_EVERY selections instead of being frozen out.
    One that is already within a few perfect trials of every
    adoption condition (quality, the Wilson bound, or the recorded
    no-degradation confirmation) also needs measuring: while any
    unexplored candidate exists the recovery slot never opens, so
    however close it is it would never get another slot. One slot
    in four goes to the closest such candidate; with nothing left
    to explore it takes the slot outright, since its remaining
    evidence is the only measurement still outstanding. Each
    recorded candidate outcome, already-covered included, advances
    the rotation, and a candidate whose shortfall grows beyond a
    few perfect trials drops out of the near slot on its own.
    Adoption conditions are unchanged; this only decides who gets
    measured.
    """
    try:
        retire_stale_candidates(store)
    except Exception:
        pass  # retirement must not break selection
    methods = {name: {**spec, "status": "builtin"}
               for name, spec in BUILTIN_METHODS.items()}
    methods.update(proposed_methods(store))
    # No proposed method is removed from the choice for its form. The
    # built-in reuse plan is the one exception when no compatible
    # capability exists: run without its reuse stage it would be the
    # compose plan credited to the wrong method.
    evidence = method_evidence(store, task.features)
    # Evidence recorded under a bundled duplicate's old id belongs to
    # the same executable plan: fold it into the representative.
    for name, spec in methods.items():
        for alias in spec.get("aliases") or []:
            other = evidence.pop(alias, None)
            if not other:
                continue
            entry = evidence.setdefault(name, _empty_evidence())
            for field in ("successes", "trials", "attempts", "quality",
                          "quality_trials", "raw_trials",
                          "reuse_successes", "same_shape_trials",
                          "pending_trials", "preserved_successes",
                          "degraded_successes", "degradation_failures"):
                entry[field] += other.get(field, 0)
            entry["shapes"] |= other["shapes"]
            entry["pending_shapes"] |= other.get("pending_shapes", set())
            entry["reuse_skill_ids"] |= other["reuse_skill_ids"]
    total_trials = sum(entry["trials"] for entry in evidence.values())
    receipt = {"kind": "method_selection_evidence", "task": task.key,
               "features": task.features, "stagnant": bool(stagnant),
               "has_skills": bool(has_skills), "methods": {}}
    for name, spec in methods.items():
        entry = evidence.get(name)
        effective = _effective_spec(name, spec, has_skills)
        quality_trials = (entry.get("quality_trials", entry["trials"])
                          if entry else 0)
        receipt["methods"][name] = {
            "status": spec.get("status", "builtin"),
            "declaration": spec.get("declaration", name),
            "interpretation": spec.get("interpretation"),
            "eligible": bool(has_skills or name != "reuse"),
            "trials": round(entry["trials"], 2) if entry else 0,
            "raw_trials": entry["raw_trials"] if entry else 0,
            "successes": round(entry["successes"], 2) if entry else 0,
            "reuse_successes": entry["reuse_successes"] if entry else 0,
            # Every slot consumed, counted trials and pending
            # verdicts and already-covered outcomes alike.
            "allocations": (entry["raw_trials"]
                            + entry.get("pending_trials", 0)
                            + entry["reuse_successes"]) if entry else 0,
            "reuse_skill_ids": sorted(entry["reuse_skill_ids"])
                               if entry else [],
            "shapes": len(entry["shapes"]) if entry else 0,
            "quality": round(entry["quality"] / quality_trials, 4)
                       if quality_trials else 0,
            "quality_trials": round(quality_trials, 2),
            "same_shape_trials": entry["same_shape_trials"] if entry else 0,
            "pending_trials": entry.get("pending_trials", 0) if entry else 0,
            "pending_shapes": len(entry.get("pending_shapes", ()))
                              if entry else 0,
            "preserved_successes": entry.get("preserved_successes", 0)
                                   if entry else 0,
            "degraded_successes": entry.get("degraded_successes", 0)
                                  if entry else 0,
            "stages": effective["stages"],
            "declared_stages": effective["declared_stages"],
            "skipped_stages": effective["skipped_stages"],
            "budget": spec.get("budget"),
            **_score_parts(entry, total_trials),
            "score": round(score_method(entry, total_trials), 4),
        }
    if stagnant:
        # Stagnation favours exploration-leaning methods, including
        # EVA-written ones, but does not force a single built-in: the
        # evidence still decides among them.
        for name, spec in methods.items():
            if "novelty" in spec["stages"] or name.startswith("method:"):
                receipt["methods"][name]["score"] = round(
                    receipt["methods"][name]["score"] + 0.15, 4)
    exploration = []
    recovery = []
    near_adoption = {}
    candidate_allocations = 0
    for name, spec in methods.items():
        if not name.startswith("method:"):
            continue
        if spec.get("status", "candidate") != "candidate":
            continue
        entry = evidence.get(name)
        raw_trials = entry["raw_trials"] if entry else 0
        pending = entry.get("pending_trials", 0) if entry else 0
        shapes = set(entry["shapes"]) if entry else set()
        if entry:
            shapes |= entry.get("pending_shapes", set())
        candidate_allocations += receipt["methods"][name]["allocations"]
        # Pending verdicts are trials already spent: they count
        # toward the initial-evidence quota so allocation does not
        # keep handing the same candidate slots while judgement is
        # outstanding.
        if raw_trials + pending < 3 or (len(shapes) < 2 and raw_trials >= 3):
            exploration.append(name)
        elif raw_trials >= 3 and len(entry["shapes"]) >= 2:
            # Initial evidence complete but adoption not reached:
            # eligible for the bounded recovery slot below.
            recovery.append(name)
            # Past the exploration floor, one reachable condition
            # short of adoption: quality within a few perfect trials
            # of 0.8 with the Wilson bound already met, quality
            # already at 0.8 with only the Wilson bound outstanding,
            # or both met with only the recorded no-degradation
            # confirmation missing. A success recorded despite a
            # degradation failure blocks adoption outright, so such
            # a candidate is never near, however good its quality.
            # The shortfall is recomputed from recorded evidence
            # each time, so a candidate that stops improving drops
            # out by itself.
            if entry.get("degraded_successes", 0):
                continue
            quality_trials = entry.get("quality_trials", 0.0)
            quality = (entry["quality"] / quality_trials
                       if quality_trials else 0.0)
            wilson = _wilson_lower(entry["successes"], entry["trials"])
            if wilson > 0.3 and quality_trials and quality < 0.8:
                needed = math.ceil(
                    (0.8 * quality_trials - entry["quality"]) / 0.2
                    - 1e-9)
                if 1 <= needed <= 3:
                    near_adoption[name] = needed
            elif quality >= 0.8 and wilson <= 0.3:
                near_adoption[name] = 1
            elif (quality >= 0.8 and wilson > 0.3
                  and not entry.get("preserved_successes", 0)):
                near_adoption[name] = 1
    receipt["exploration_candidates"] = sorted(exploration)
    receipt["recovery_candidates"] = sorted(recovery)
    receipt["near_adoption_candidates"] = dict(sorted(
        near_adoption.items()))
    receipt["candidate_allocations"] = candidate_allocations
    # Selection counter drives the recovery slot; it is recorded in
    # the receipt so the allocation stays auditable.
    try:
        counter_row = store.get("operational", "method-selection-counter", {})
        selection_count = int(counter_row.get("count", 0)) + 1
        store.put("operational", "method-selection-counter",
                  {"kind": "method_selection_counter",
                   "count": selection_count})
    except Exception:
        selection_count = 0
    receipt["selection_count"] = selection_count
    if near_adoption and (not exploration
                          or candidate_allocations % 4 == 3):
        # Closest to adoption first, so the bounded slot is spent
        # where a few more trials can actually settle the outcome.
        chosen = min(near_adoption, key=lambda name: (
            near_adoption[name],
            -receipt["methods"][name]["quality"], name))
        receipt["reason"] = "near_adoption_trial_slot"
    elif exploration and selection_count % 4 in (1, 2):
        # Ratio allocation: exploration gets half the slots, so an
        # adopted method (or the best-scoring one) is actually used
        # in the other half instead of being shelved forever while
        # unmeasured candidates keep arriving.
        # Finish partly measured candidates before starting fresh
        # ones: most trials first, then most shapes. A fresh
        # candidate (0 trials) still gets its slot as soon as no
        # partial evidence is outstanding, and new candidates
        # arriving cannot starve an older partial one. The one
        # exception is a candidate stuck on already-covered tasks:
        # once it has spent at least its initial quota of slots
        # that way without completing its initial evidence, it goes
        # behind candidates that have not, least allocations first
        # among the stuck, so the slot rotates instead of being
        # held forever by outcomes that earn no evidence.
        def exploration_key(name):
            method = receipt["methods"][name]
            stuck = method["reuse_successes"] >= 3
            return (
                stuck,
                method["allocations"] if stuck else 0,
                -(method["raw_trials"] + method["pending_trials"]),
                -len((evidence.get(name) or {}).get("shapes", set())
                     | (evidence.get(name) or {}).get(
                         "pending_shapes", set())),
                -method["score"], name)

        chosen = min(exploration, key=exploration_key)
        receipt["reason"] = "exploration_trial_slot"
    elif recovery and selection_count % RECOVERY_SLOT_EVERY == 0:
        # Closest to adoption quality first, so recovery evidence is
        # spent where it can actually change the outcome.
        chosen = min(recovery, key=lambda name: (
            -receipt["methods"][name]["quality"],
            receipt["methods"][name]["raw_trials"], name))
        receipt["reason"] = "exploration_recovery_slot"
    else:
        receipt["reason"] = ("stagnation_exploration_bonus" if stagnant
                             else "highest_evidence_score")
        # On an exact tie an untried EVA-proposed method goes first,
        # then the compose incumbent among built-ins.
        chosen = max(
            (name for name in methods
             if receipt["methods"][name]["eligible"]),
            key=lambda name: (receipt["methods"][name]["score"],
                              name.startswith("method:"),
                              name == "compose"))
    receipt["chosen"] = chosen
    receipt["total_trials"] = round(total_trials, 2)
    receipt["chosen_evidence"] = receipt["methods"][chosen]
    try:
        store.put("operational",
                  "method-selection:" + digest([task.key, task.features]),
                  receipt)
    except Exception:
        pass
    return chosen, _effective_spec(chosen, methods[chosen], has_skills), receipt


def refresh_method_status(store, method_id):
    """Adopt a proposed method only on cross-shape recorded evidence.

    Adoption needs at least 3 trials across at least 2 shapes, a Wilson
    lower bound above 0.3, measured quality at least 0.8, and recorded
    no-degradation evidence: at least one success where the regression
    gate confirmed prior capabilities were preserved, and no success
    recorded despite a degradation failure. Evidence recorded under a
    bundled duplicate's old id (alias) belongs to the same executable
    plan and counts here exactly as it does in selection; otherwise
    selection would treat the candidate as measured while adoption
    never saw the trials. Pending verdicts never count. Until then it
    stays a candidate that selection may still try.
    """
    if method_id in BUILTIN_METHODS:
        return "builtin"
    key = KIND + ":" + method_id
    row = store.get("operational", key, {})
    if not row:
        return None
    # Resolve the alias group: representative plus bundled duplicates,
    # whichever of them was asked about.
    group = {method_id}
    for representative, spec in proposed_methods(store).items():
        aliases = set(spec.get("aliases") or [])
        if method_id == representative or method_id in aliases:
            group = {representative} | aliases
            break
    trials = successes = quality = quality_trials = 0.0
    preserved_successes = degraded_successes = degradation_failures = 0
    shapes = set()
    for _, method in store.rows("improvement_methods", EVIDENCE_ROW_LIMIT):
        if method.get("strategy") not in group:
            continue
        for result in method.get("evaluation_results", []):
            if result.get("outcome_kind") == "already_covered":
                continue
            trials += 1
            successes += bool(result.get("success"))
            score = result.get("holdout_score")
            # Unmeasured quality (training_no_fit) counts as a failed
            # trial but does not dilute the measured quality average.
            if result.get("quality_measured") is not False and not (
                    "holdout_score" in result and score is None):
                quality_trials += 1
                quality += (float(score) if isinstance(score, (int, float))
                            else float(bool(result.get("success"))))
            preserved = result.get("prior_capabilities_preserved")
            if preserved is True and result.get("success"):
                preserved_successes += 1
            elif preserved is False:
                degradation_failures += 1
                if result.get("success"):
                    degraded_successes += 1
            shapes.add(method.get("features"))
    # Adoption requires verified quality: accurate on unseen cases,
    # usable on another shape, not merely fast or once lucky, and a
    # recorded regression-gate confirmation that existing capabilities
    # were preserved. A comment claiming the gate runs elsewhere is
    # not evidence; the confirmation must be on the trial record.
    adopted = (trials >= 3 and len(shapes) >= 2
               and _wilson_lower(successes, trials) > 0.3
               and quality_trials > 0 and quality / quality_trials >= 0.8
               and preserved_successes >= 1 and degraded_successes == 0)
    # A retired candidate stays retired unless the recorded
    # evidence actually earns adoption: refreshing evidence must
    # not silently revive it (that undid lifetime retirement on
    # every verification sweep, so a hypothesis could trial
    # forever with no terminal outcome).
    status = ("adopted" if adopted else
              "retired" if row.get("status") == "retired"
              else "candidate")
    evidence_fields = {
        "status": status,
        "evidence_trials": trials,
        "evidence_shapes": len(shapes),
        "evidence_successes": successes,
        "evidence_quality": round(quality / quality_trials, 4)
                            if quality_trials else 0,
        "evidence_wilson_lower": round(_wilson_lower(successes, trials), 4),
        "evidence_preserved_successes": preserved_successes,
        "evidence_degraded_successes": degraded_successes,
        "evidence_degradation_failures": degradation_failures,
    }
    # Keep every row of the alias group in the same state, so the
    # representative selection sees is never behind the alias whose
    # trials earned (or lost) adoption.
    for member in sorted(group):
        member_key = KIND + ":" + member
        member_row = store.get("operational", member_key, {})
        if member_row and any(member_row.get(field) != value
                              for field, value in evidence_fields.items()):
            store.put("operational", member_key,
                      {**member_row, **evidence_fields})
    return status


def capability_fingerprint(store):
    """What could change a rejected task's outcome, as one digest.

    Inherited skills and learning methods (adopted and EVA-proposed
    candidates alike).  Re-running a sealed task is justified only when
    this changed; otherwise it only mines the same holdout.
    """
    genome = store.genome()
    proposed = sorted((method_id, spec.get("status"))
                      for method_id, spec in proposed_methods(store).items())
    return digest([sorted(genome.get("inherited_skill_ids", [])),
                   sorted(genome.get("improvement_method_ids", [])),
                   proposed])
