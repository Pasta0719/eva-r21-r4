"""Evidence-based learning-method selection and EVA-proposed methods.

EVA may write in any learning method, in any form: free prose, a list of
steps, key=value declarations, JSON, or a ``method/1:...`` plan. Writing a
method in is never rejected for its form or for being a kind nobody has
seen before. The declaration is kept verbatim, turned into an executable
search plan (stage order, recipe use, attempt budget, preferred/excluded
operations, candidate ordering, depth), and registered as a candidate.
Anything the interpreter does not recognise still runs: it becomes a
distinct deterministic search ordering derived from the declaration, so
the method is tried and measured rather than dropped. A proposed method
is a candidate, not an adopted conclusion: it earns adoption only from
recorded outcomes under independent evaluation.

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

from ..kernel import digest

BUILTIN_METHODS = {
    "reuse": {"stages": ["reuse", "compose"], "recipes": True, "budget": 40},
    "compose": {"stages": ["compose"], "recipes": True, "budget": 40},
    "novelty": {"stages": ["novelty"], "recipes": False, "budget": 40},
}
STAGES = ("reuse", "compose", "novelty")
KIND = "proposed_learning_method"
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


def _stage_order(text):
    """Executable stages in the order the declaration mentions them."""
    hits = []
    for stage, words in _STAGE_WORDS:
        positions = [text.find(word) for word in words if word in text]
        if positions:
            hits.append((min(positions), stage))
    stages = [stage for _, stage in sorted(hits)]
    return stages or ["compose", "novelty"]


def _directives(text):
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
    return {"preferred_ops": preferred, "excluded_ops": excluded,
            "ordering": ordering, "max_depth": depth,
            "seed": digest(text)[:16]}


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
        return {"id": declaration, **BUILTIN_METHODS[declaration],
                "builtin": True, "declaration": declaration,
                "stage_labels": list(BUILTIN_METHODS[declaration]["stages"]),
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
    if not stages:
        stages = _stage_order(plan_text)
        labels = list(stages)
    budget, requested = _budget(plan_text)
    spec = {"stages": stages, "stage_labels": labels,
            "recipes": _recipes(plan_text), "budget": budget,
            "requested_budget": requested, "declaration": declaration,
            "directives": _directives(plan_text)}
    for name, builtin in BUILTIN_METHODS.items():
        if (spec["stages"] == builtin["stages"]
                and spec["recipes"] == builtin["recipes"]
                and spec["budget"] == builtin["budget"]
                and declaration.startswith("method/1:")):
            return {"id": name, **spec, "builtin": True}
    return {"id": "method:" + digest(declaration)[:16], **spec, "builtin": False}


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
    key = KIND + ":" + spec["id"]
    existing = store.get("operational", key, {})
    if not existing:
        store.put("operational", key, {
            "kind": KIND, "id": spec["id"], "stages": spec["stages"],
            "stage_labels": spec["stage_labels"], "recipes": spec["recipes"],
            "budget": spec["budget"], "requested_budget": spec["requested_budget"],
            "declaration": spec["declaration"], "directives": spec["directives"],
            "status": "candidate", "proposed_for": features,
        })
    return spec["id"]


def proposed_methods(store):
    out = {}
    try:
        rows = store.rows("operational", 500, kind=KIND)
    except Exception:
        return out
    for _, row in rows:
        if isinstance(row, dict) and row.get("id"):
            # Rows written before free-form declarations have no
            # declaration/directives; rebuild them from what is stored
            # instead of dropping the method.
            declaration = row.get("declaration") or row["id"]
            out[row["id"]] = {
                "stages": list(row.get("stages") or ["compose", "novelty"]),
                "stage_labels": list(row.get("stage_labels")
                                     or row.get("stages") or []),
                "recipes": bool(row.get("recipes", True)),
                "budget": int(row.get("budget", 40)),
                "requested_budget": int(row.get("requested_budget",
                                                 row.get("budget", 40))),
                "declaration": declaration,
                "directives": row.get("directives") or _directives(declaration),
                "status": row.get("status", "candidate")}
    return out


def _wilson_lower(successes, trials, z=1.0):
    if trials <= 0:
        return 0.0
    rate = successes / trials
    denom = 1 + z * z / trials
    centre = rate + z * z / (2 * trials)
    spread = z * math.sqrt(rate * (1 - rate) / trials
                           + z * z / (4 * trials * trials))
    return max(0.0, (centre - spread) / denom)


def method_evidence(store, features):
    """Per-method evidence: same-shape outcomes full weight, other shapes half."""
    evidence = {}
    try:
        rows = store.rows("improvement_methods", 200)
    except Exception:
        rows = []
    for _, row in rows:
        if not isinstance(row, dict) or not row.get("strategy"):
            continue
        weight = 1.0 if row.get("features") == features else 0.5
        entry = evidence.setdefault(row["strategy"], {
            "successes": 0.0, "trials": 0.0, "attempts": 0.0, "quality": 0.0,
            "shapes": set(), "same_shape_trials": 0})
        for result in row.get("evaluation_results", []):
            entry["trials"] += weight
            entry["successes"] += weight * bool(result.get("success"))
            entry["attempts"] += weight * float(result.get("attempts") or 0)
            # Quality, not only speed: holdout accuracy on unseen cases.
            # A success without a recorded score counts as full accuracy;
            # a failure counts its recorded partial score.
            score = result.get("holdout_score")
            entry["quality"] += weight * (
                float(score) if isinstance(score, (int, float))
                else float(bool(result.get("success"))))
            if weight == 1.0:
                entry["same_shape_trials"] += 1
        if row.get("evaluation_results"):
            entry["shapes"].add(row.get("features"))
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
    quality = (entry["quality"] / trials) if entry and trials else 0.0
    return _wilson_lower(successes, trials) + quality + exploration - cost


def _score_parts(entry, total_trials):
    trials = entry["trials"] if entry else 0.0
    successes = entry["successes"] if entry else 0.0
    mean_attempts = (entry["attempts"] / trials) if entry and trials else 40.0
    return {
        "wilson_lower": round(_wilson_lower(successes, trials), 4),
        "quality": round(entry["quality"] / trials, 4)
                   if entry and trials else 0,
        "exploration": round(0.45 * math.sqrt(
            math.log(2.0 + total_trials) / (1.0 + trials)), 4),
        "mean_attempts": round(mean_attempts, 2),
        "cost": round(0.002 * min(mean_attempts, 120.0), 4),
    }


def select_method(store, task, has_skills, stagnant=False):
    """Choose a method by comparing all available methods on recorded evidence.

    Returns (method_id, spec, receipt). The receipt carries every method's
    evidence and score, so why this method was chosen is auditable and the
    choice changes as evidence accumulates. Stagnation adds a recorded
    exploration bonus instead of forcing one built-in method.
    """
    methods = {name: {**spec, "status": "builtin"}
               for name, spec in BUILTIN_METHODS.items()}
    methods.update(proposed_methods(store))
    # No method is removed from the choice for its form. A reuse-first
    # plan with no inherited capability simply finds nothing in that
    # stage and moves to its next stage; the outcome is recorded either
    # way, so the evidence, not the programme, decides its worth.
    evidence = method_evidence(store, task.features)
    total_trials = sum(entry["trials"] for entry in evidence.values())
    receipt = {"kind": "method_selection_evidence", "task": task.key,
               "features": task.features, "stagnant": bool(stagnant),
               "methods": {}}
    for name, spec in methods.items():
        entry = evidence.get(name)
        receipt["methods"][name] = {
            "status": spec.get("status", "builtin"),
            "declaration": spec.get("declaration", name),
            "trials": round(entry["trials"], 2) if entry else 0,
            "successes": round(entry["successes"], 2) if entry else 0,
            "shapes": len(entry["shapes"]) if entry else 0,
            "quality": round(entry["quality"] / entry["trials"], 4)
                       if entry and entry["trials"] else 0,
            "same_shape_trials": entry["same_shape_trials"] if entry else 0,
            "stages": list(spec.get("stages") or []),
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
        receipt["reason"] = "stagnation_exploration_bonus"
    else:
        receipt["reason"] = "highest_evidence_score"
    # On an exact tie an untried EVA-proposed method goes first (that is
    # the trial slot), then the compose incumbent among built-ins.
    chosen = max(methods, key=lambda name: (
        receipt["methods"][name]["score"], name.startswith("method:"),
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
    return chosen, methods[chosen], receipt


def refresh_method_status(store, method_id):
    """Adopt a proposed method only on cross-shape recorded evidence.

    Adoption needs at least 3 trials across at least 2 shapes and a Wilson
    lower bound above 0.3. Until then it stays a candidate that selection
    may still try through the exploration bonus.
    """
    if method_id in BUILTIN_METHODS:
        return "builtin"
    key = KIND + ":" + method_id
    row = store.get("operational", key, {})
    if not row:
        return None
    trials = successes = quality = 0.0
    shapes = set()
    for _, method in store.rows("improvement_methods", 200):
        if method.get("strategy") != method_id:
            continue
        for result in method.get("evaluation_results", []):
            trials += 1
            successes += bool(result.get("success"))
            score = result.get("holdout_score")
            quality += (float(score) if isinstance(score, (int, float))
                        else float(bool(result.get("success"))))
            shapes.add(method.get("features"))
    # Adoption requires verified quality: accurate on unseen cases,
    # usable on another shape, not merely fast or once lucky. Existing
    # capabilities are re-checked by the regression gate at adoption of
    # each capability, so a method that degrades them cannot pass there.
    adopted = (trials >= 3 and len(shapes) >= 2
               and _wilson_lower(successes, trials) > 0.3
               and quality / trials >= 0.8)
    status = "adopted" if adopted else "candidate"
    if row.get("status") != status:
        store.put("operational", key, {**row, "status": status,
                                       "evidence_trials": trials,
                                       "evidence_shapes": len(shapes),
                                       "evidence_successes": successes,
                                       "evidence_quality":
                                           round(quality / trials, 4)
                                           if trials else 0,
                                       "evidence_wilson_lower": round(
                                           _wilson_lower(successes, trials),
                                           4)})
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
