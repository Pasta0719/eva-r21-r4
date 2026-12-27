from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from decimal import Decimal
from statistics import fmean

import numpy as np
from sklearn.linear_model import LinearRegression

from ..dsl import SIGNATURES, execute, node, typecheck
from ..kernel import canonical, digest
from ..laboratory import score

POLICY_SLOTS = {
    "policy:activity_rank": ("activity_policy", "outcome_skill_id", 12),
    "policy:memory_rank": ("memory_processing_policy", "rank_skill_id", 3),
    "policy:interest_gain": ("interest_policy", "interest_skill_id", 6),
    "policy:cognition_edge": ("cognition_policy", "edge_skill_id", 6),
    "policy:method_search": ("learning_policy", "search_skill_id", 6),
    "policy:recipe_use": ("learning_policy", "recipe_skill_id", 6),
}

BOOLEAN_POLICIES = frozenset({"policy:cognition_edge", "policy:method_search", "policy:recipe_use"})


def input_signature(value):
    # 1, 1.0, -0.0 and re-serialized graph/list values cannot disguise split overlap.
    if type(value) in (float,int):
        return ("num",str(Decimal(str(value)).normalize()) if value else "0")
    if isinstance(value,list):
        return ("list",tuple(input_signature(v) for v in value))
    if isinstance(value,dict):
        return ("graph",tuple((k,input_signature(v)) for k,v in sorted(value.items())))
    return ("atom",value)


def task_description(spec):
    """Canonical learner-facing description for an observed-example task.

    Every path that reconstructs the same task (ordinary acquisition,
    matched comparison, research dispatch) must present the identical
    description; hand-copying a generic string in some paths made the
    same task_key compare unequal across paths.  The criterion is the
    declared operation, so it is what the learner is shown.
    """
    spec = spec or {}
    return ((spec.get("criterion") or "観測された例からの限定操作")
            + " [" + str(spec.get("dataset") or "") + "]")


@dataclass(frozen=True)
class Task:
    key: str
    description: str
    input_type: str
    output_type: str
    training: list
    holdout: list

    def validate(self):
        if not isinstance(self.key, str) or not 1 <= len(self.key) <= 120 or not isinstance(self.description, str):
            raise ValueError("学習課題の識別子や説明が無効です")
        if not (4 <= len(self.training) <= 60 and 4 <= len(self.holdout) <= 60):
            raise ValueError("学習例と評価例には各4～60件が必要です")
        for x, y in self.training + self.holdout:
            if not typecheck(x, self.input_type) or not typecheck(y, self.output_type):
                raise ValueError("学習例または評価例の型が宣言と一致しません")
        if {input_signature(x) for x, _ in self.training} & {input_signature(x) for x, _ in self.holdout}:
            raise ValueError("学習用入力と未知評価用入力が重複しています")
        if min(len({input_signature(x) for x, _ in group}) for group in (self.training, self.holdout)) < 4:
            raise ValueError("学習用入力と評価用入力にはそれぞれ異なる入力が4件以上必要です")
        if self.key.startswith("policy:"):
            slot = POLICY_SLOTS.get(self.key)
            if (not slot or self.input_type != "nums" or self.output_type != ("bool" if self.key in BOOLEAN_POLICIES else "num") or
                    any(len(x) != slot[2] or not 0 <= y <= 1 for x, y in self.training + self.holdout)):
                raise ValueError("進化対象の方策または特徴量の形式が無効です")

    @property
    def features(self):
        return f"{self.input_type}>{self.output_type}"


def constant(value, kind="num"):
    return node("const", kind, value=value)


def program(task, ast):
    return {"input_type": task.input_type, "output_type": task.output_type, "ast": ast}


def structure(ast):
    return (ast["op"], ast["type"], tuple(structure(child) for child in ast.get("args", [])))


def affine(feature, predictions, targets):
    values = np.asarray(predictions).reshape(-1, 1)
    estimator = LinearRegression().fit(values, targets)
    slope = round(float(estimator.coef_[0]), 10)
    offset = round(float(estimator.intercept_), 10)
    if abs(slope) < 1e-10:
        return constant(offset)
    expression = feature if slope == 1 else node("mul", "num", feature, constant(slope))
    return node("add", "num", expression, constant(offset)) if offset else expression


def _round_robin_by_used(entries):
    """Interleave entries so each dependency set takes turns.

    Generation order groups every chain through the first inherited
    skill before the second skill appears at all, so a bounded agenda
    or a bounded attempt budget only ever reached the earliest skills
    however many had accumulated.  Bucketing by the exact set of
    skills used and taking one entry per bucket in turn gives every
    skill (and the no-skill bridges) a parent slot and a yield slot
    before any one of them gets a second.
    """
    buckets = {}
    for entry in entries:
        buckets.setdefault(entry[1], []).append(entry)
    ordered = []
    queues = list(buckets.values())
    while queues:
        remaining = []
        for queue in queues:
            ordered.append(queue.pop(0))
            if queue:
                remaining.append(queue)
        queues = remaining
    return ordered


def composed_features(arg, output, skills):
    """Search bounded chains with inherited behavior and typed primitive adapters."""
    unary = [(op, params[0], kind) for op, (params, kind) in SIGNATURES.items() if len(params) == 1]
    agenda = [(arg, frozenset(), 0)]
    visited = {digest(arg)}
    # The agenda bound grows with the catalogue: a fixed 40 parents
    # meant chains through any skill past the first few were never
    # generated once skills accumulated (measured: with 30 same-type
    # skills, depth-3 chains only passed through the first two).
    agenda_limit = max(40, min(240, 40 + 4 * len(skills)))
    for depth in range(1, 4):
        layer = []
        yields = []
        for expr, used, _ in agenda:
            edges = [(node("call", known["output_type"], expr, skill=key), used | {key})
                     for key, known in skills.items() if key not in used and known["input_type"] == expr["type"]]
            edges.extend((node(op, target, expr), used) for op, source, target in unary if source == expr["type"])
            for candidate, dependencies in edges:
                key = digest(candidate)
                if key in visited:
                    continue
                visited.add(key)
                if depth >= 2 and dependencies and candidate["type"] == output:
                    yields.append((candidate, dependencies, depth))
                layer.append((candidate, dependencies, depth))
        # Yield and carry forward interleaved by dependency set, so
        # every inherited skill's chains are reached within a bounded
        # attempt budget instead of only the earliest skills' chains.
        # Single-skill and multi-skill chains alternate: bucketing by
        # exact dependency set alone let the hundreds of two-skill
        # buckets consume the whole agenda before most single-skill
        # parents (op over one inherited skill) were carried forward.
        def alternating(entries):
            single = _round_robin_by_used(
                [entry for entry in entries if len(entry[1]) <= 1])
            multi = _round_robin_by_used(
                [entry for entry in entries if len(entry[1]) >= 2])
            ordered = []
            for index in range(max(len(single), len(multi))):
                if index < len(single):
                    ordered.append(single[index])
                if index < len(multi):
                    ordered.append(multi[index])
            return ordered

        for candidate, _dependencies, _depth in alternating(yields):
            yield candidate
        agenda = alternating(layer)[:agenda_limit]


def _legacy_features(task):
    """Hand-shaped primitive features kept as one candidate family.

    The typed search (typed_search) is the general mechanism; these
    regression-flavoured shapes (hinge pivots, moments) remain available
    in their own budget slot instead of heading the whole stream.
    """
    arg = node("input", task.input_type)
    yield arg
    if task.input_type == "num":
        yield node("abs", "num", arg)
        yield node("mul", "num", arg, arg)
        yield node("mul", "num", node("mul", "num", arg, arg), arg)
        yield node("sqrt", "num", node("abs", "num", arg))
        for x, _ in task.training[1:-1:2]:
            yield node("abs", "num", node("sub", "num", arg, constant(x)))
    if task.input_type == "nums":
        item = node("item", "num")
        yield node("sum", "num", node("map", "nums", arg, node("abs", "num", item)))
        yield node("mean", "num", node("map", "nums", arg, node("mul", "num", item, item)))
        yield node("map", "nums", arg, node("abs", "num", item))
        yield node("map", "nums", arg, node("mul", "num", item, item))
    if task.input_type == "texts":
        item = node("item", "text")
        yield node("map", "texts", arg, node("lower", "text", node("strip", "text", item)))
        yield node("sum", "num", node("map", "nums", arg, node("text_len", "num", item)))
    for op, (params, output_type) in SIGNATURES.items():
        if params == (task.input_type,):
            first = node(op, output_type, arg)
            yield first
            for outer, (outer_params, final_type) in SIGNATURES.items():
                if outer != op and outer_params == (output_type,) and final_type == task.output_type:
                    yield node(outer, final_type, first)


def _native_features(task, skills, strategy, recipes=()):
    """Candidate families interleaved round-robin, one slot each per round.

    A growing skill catalogue, recipe list, or primitive stream can no
    longer starve the other families out of the attempt budget: every
    family presents its next candidate in turn, so the typed search's
    best candidate, a direct skill call, a recipe, and a mechanism op
    are all reached within the first few attempts however large any one
    family grows.
    """
    arg = node("input", task.input_type)

    def direct_skills():
        for skill_id, known in skills.items():
            if known["input_type"] == task.input_type and (
                    known["output_type"] == task.output_type
                    or task.output_type == "num"):
                yield node("call", known["output_type"], arg, skill=skill_id)

    def mechanism_ops():
        # Mechanism ops (research/general evaluation families) are single
        # candidates; their own slot keeps a growing catalogue from
        # starving them out of the attempt budget.
        for op, (params, output_type) in SIGNATURES.items():
            if params == (task.input_type,) and output_type == task.output_type \
                    and op.startswith(("research_", "general_")):
                yield node(op, output_type, arg)

    def mechanism_pairs():
        # Document chains: the stated chain (within the chain cap) first, then
        # two-step pairs -- a mechanism op over a mechanism
        # op.  Without its own slot the pair stream (legacy features,
        # signature order) never reaches e.g. missing->contradict
        # inside the attempt budget, so supplied two-step material
        # could not be learned however well it was supplied.  The
        # pair the stated criterion names comes first -- the same
        # form-level cue mechanism_ops uses for single families --
        # then every other pair; training/holdout still decide.
        ops = [op for op, (params, output_type) in SIGNATURES.items()
               if params == (task.input_type,)
               and output_type == task.output_type
               and op.startswith(("research_", "general_"))]
        pairs = [(inner, outer) for inner in ops for outer in ops
                 if inner != outer]
        try:
            from ..cognition.criterion_general import chain_from_wording
            acts, _error = chain_from_wording(task.description)
        except Exception:
            acts = None
        if acts and len(acts) >= 2:
            # The stated chain itself, any length the supply side
            # accepts (within the chain cap), is the first candidate: pairs alone
            # could never express a 4+-stage chain, so supplied
            # material for one was unlearnable however well it was
            # generated.  Intermediate types come from the shared
            # act table; training/holdout still decide.
            from ..cognition.criterion_general import DOCUMENT_ACTS
            expr = arg
            valid = DOCUMENT_ACTS[acts[0]][1] == task.input_type
            for act in acts:
                _name, source, target = DOCUMENT_ACTS[act]
                if expr["type"] != source:
                    valid = False
                    break
                if act in ("compare", "extract"):
                    from ..cognition.criterion_research import research_op
                    op = research_op(act, source, target)
                else:
                    op = f"general_{act}"
                expr = node(op, target, expr)
            if valid and expr["type"] == task.output_type:
                yield expr
            if len(acts) == 2:
                def op_of(act):
                    if act in ("compare", "extract"):
                        from ..cognition.criterion_research import research_op
                        return research_op(act, task.input_type,
                                           task.output_type)
                    return f"general_{act}"
                stated = (op_of(acts[0]), op_of(acts[1]))
                if stated in pairs:
                    pairs.remove(stated)
                    pairs.insert(0, stated)
        for inner, outer in pairs:
            yield node(outer, task.output_type,
                       node(inner, task.output_type, arg))

    def typed_search():
        if task.key in POLICY_SLOTS:
            return
        from .typed_search import search_candidates
        yield from search_candidates(task, skills)

    families = [direct_skills(), iter(recipes[:8]), mechanism_ops(),
                mechanism_pairs()]
    if strategy == "reuse":
        if skills:
            families.append(composed_features(arg, task.output_type, skills))
    else:
        families.append(typed_search())
        if skills:
            families.append(composed_features(arg, task.output_type, skills))
        families.append(_legacy_features(task))
    active = list(families)
    while active:
        remaining = []
        for family in active:
            try:
                yield next(family)
            except StopIteration:
                continue
            remaining.append(family)
        active = remaining


def features(task, skills, strategy, recipes=()):
    from .feature_identity import features as compatible_features
    return compatible_features(task, skills, strategy, recipes)


def classifiers(feature, predicted, targets):
    if feature["type"] == "bool":
        yield feature
        yield node("not", "bool", feature)
        return
    values = sorted(set(predicted))
    bounds = [(left + right) / 2 for left, right in zip(values, values[1:])]
    ranked = sorted(bounds, key=lambda t: -max(
        sum((x < t) == y for x, y in zip(predicted, targets)),
        sum((x >= t) == y for x, y in zip(predicted, targets))))
    for pivot in ranked[:2]:
        lt = node("lt", "bool", feature, constant(pivot))
        yield lt
        yield node("not", "bool", lt)


def _ast_skill_ids(ast):
    found = set()
    if isinstance(ast, dict):
        if ast.get("op") == "call" and isinstance(ast.get("skill"), str):
            found.add(ast["skill"])
        for child in ast.get("args", []) or []:
            found |= _ast_skill_ids(child)
    return found


def _is_composed(ast):
    """An existing skill combined with something else, not a bare call."""
    return bool(_ast_skill_ids(ast)) and ast.get("op") != "call"


def reuse_comparison(candidates):
    """Training-frontier comparison: with an existing skill vs without.

    Recorded so cumulative growth is measured, not assumed: the best
    candidate that calls an inherited skill (and the best composed
    one) is set against the best candidate that does not, on the same
    training rows.  This never decides adoption by itself; the
    independent holdout criteria are unchanged.
    """
    def best(rows):
        return max((row["train_score"] for row in rows), default=None)

    with_skill = [row for row in candidates
                  if _ast_skill_ids(row["program"]["ast"])]
    composed = [row for row in candidates
                if _is_composed(row["program"]["ast"])]
    without = [row for row in candidates
               if not _ast_skill_ids(row["program"]["ast"])]
    with_score, without_score = best(with_skill), best(without)
    if with_score is None or without_score is None:
        verdict = "unmeasured"
    elif with_score > without_score:
        verdict = "reuse_better"
    elif with_score < without_score:
        verdict = "reuse_worse"
    else:
        verdict = "tie"
    return {
        "scope": "training_frontier",
        "with_skill_best_train_score": with_score,
        "composed_best_train_score": best(composed),
        "without_skill_best_train_score": without_score,
        "skill_ids": sorted({skill for row in with_skill
                             for skill in _ast_skill_ids(row["program"]["ast"])}),
        "verdict": verdict,
    }


def calls_all_named_parts(ast, part_skill_ids):
    """True when the recipe calls every named part (vacuously if none)."""
    named = {str(value) for value in part_skill_ids or []
             if isinstance(value, str) and value}
    return named <= _ast_skill_ids(ast or {})


def named_part_claim(part_skill_ids, ast):
    """Whether a recipe may claim the named-part composite.

    A proposal accepted as a composite of named certified parts
    (part_skill_ids) only earns the composite / cumulative-growth
    claim when the adopted recipe actually calls every named part.
    Calling other skills instead -- or none -- may still be adopted
    on the independent criteria, but the record must say plainly
    that the named composite was not what was acquired, instead of
    letting the proposal's claim ride on an unrelated decomposition
    (generation 14 named generation 7 and was adopted through
    generation 12 plus an uncertified part; generation 15 was
    adopted calling no part at all).
    """
    named = [str(value) for value in part_skill_ids or []
             if isinstance(value, str) and value]
    named = list(dict.fromkeys(named))
    called = _ast_skill_ids(ast or {})
    used = [skill_id for skill_id in named if skill_id in called]
    missing = [skill_id for skill_id in named if skill_id not in called]
    recognized = len(named) >= 2 and not missing
    return {
        "part_skill_ids": named,
        "called_part_skill_ids": used,
        "missing_part_skill_ids": missing,
        "composite_claim_recognized": recognized,
        "cumulative_growth_claim_recognized": recognized,
    }


def _named_part_features(task, skills, part_skill_ids):
    """Chains that call every named part, shortest first.

    Breadth-first over typed expressions from the input: edges call
    a named part not yet used, or apply a unary primitive adapter.
    Only expressions that have called all named parts and reach the
    output type (or num for a bool task, which the classifier head
    wraps) are yielded, but the search continues past them so a
    wrapper operation over the full chain is also offered.  This
    stream is what the dedicated part budget in synthesize spends
    on, so a named-part candidate exists by construction instead
    of depending on the general stream reaching that combination
    before an early perfect fit ends the search.
    """
    named = [skill_id for skill_id in part_skill_ids
             if skill_id in skills]
    if len(named) != len(part_skill_ids) or not named:
        return
    unary = [(op, params[0], kind)
             for op, (params, kind) in SIGNATURES.items()
             if len(params) == 1]
    # Adapter order: the operation the stated criterion names
    # first (the same form-level cue mechanism_pairs uses), then
    # the mechanism families, then the rest in signature order.
    # The new act a composite adds is usually one of those, and a
    # bounded dedicated budget should reach it before junk
    # wrappers; training fit still decides among them.
    preferred = []
    try:
        from ..cognition.criterion_general import chain_from_wording
        acts, _error = chain_from_wording(task.description)
    except Exception:
        acts = None
    for act in acts or []:
        if act in ("compare", "extract"):
            try:
                from ..cognition.criterion_research import research_op
                preferred.append(research_op(
                    act, task.input_type, task.output_type))
            except Exception:
                pass
        else:
            preferred.append(f"general_{act}")
    unary.sort(key=lambda edge: (
        preferred.index(edge[0]) if edge[0] in preferred
        else len(preferred)
        + (0 if edge[0].startswith(("research_", "general_")) else 1)))
    arg = node("input", task.input_type)
    agenda = [(arg, frozenset())]
    visited = {digest(arg)}
    # Each named part once, plus adapters before/between/after.
    for _depth in range(len(named) + 3):
        layer = []
        for expr, used in agenda:
            edges = [(node("call", skills[skill_id]["output_type"],
                           expr, skill=skill_id), used | {skill_id})
                     for skill_id in named
                     if skill_id not in used
                     and skills[skill_id]["input_type"] == expr["type"]]
            edges.extend((node(op, target, expr), used)
                         for op, source, target in unary
                         if source == expr["type"])
            for candidate, dependencies in edges:
                key = digest(candidate)
                if key in visited:
                    continue
                visited.add(key)
                if len(dependencies) == len(named) and (
                        candidate["type"] == task.output_type
                        or (task.output_type == "bool"
                            and candidate["type"] == "num")):
                    yield candidate
                layer.append((candidate, dependencies))
        agenda = layer[:240]
        if not agenda:
            break


def _finalists(ranking, part_skill_ids=()):
    """Fill the existing frontier with distinct evaluated executables.

    A different fitted feature is not a different experiment if its final
    typed program is identical. Keep the original first rank and recipe
    provenance, without semantic simplification or replacing a score.

    The best composed candidate (an inherited skill combined with
    something else), the best direct reuse (a bare call of an
    inherited skill), the best candidate without any inherited skill,
    and then the best candidate using each further inherited skill
    each keep a frontier slot when they were evaluated, so neither
    cumulative reuse nor its comparison arm can be crowded out of the
    independent evaluation by near-duplicates of the other kind.
    Reserving only the single best composed candidate dropped direct
    reuse scoring above it, and dropped every other skill's best
    candidate, before independent evaluation ever saw them.
    """
    distinct, seen = [], set()
    for quality,cost,candidate,*origin in ranking:
        # Compare the canonical executable itself. Python's set also checks
        # equality when internal hashes collide; no digest establishes identity.
        executable = canonical(candidate).encode("utf-8")
        if executable in seen:
            continue
        seen.add(executable)
        distinct.append({"train_score":quality,"steps":cost,"program":candidate,
                         "recipe":origin[0] if origin else None})
    accepted = distinct[:6]
    reserved = []

    def reserve(best):
        if best is None or best in reserved:
            return
        reserved.append(best)
        if best in accepted:
            return
        for index in range(len(accepted) - 1, 0, -1):
            if accepted[index] not in reserved:
                accepted[index] = best
                return

    # A candidate calling every named part keeps a frontier slot
    # however the rest ranked: the proposal was accepted as that
    # composite, so independent evaluation must see the named-part
    # candidate even when perfect candidates that ignore the parts
    # fill the frontier first.
    named = {str(value) for value in part_skill_ids or []}
    if named:
        reserve(next((row for row in distinct
                      if named <= _ast_skill_ids(
                          row["program"]["ast"])), None))
    for predicate in (_is_composed,
                      lambda ast: ast.get("op") == "call"
                      and bool(_ast_skill_ids(ast)),
                      lambda ast: not _ast_skill_ids(ast)):
        reserve(next((row for row in distinct
                      if predicate(row["program"]["ast"])), None))
    # One slot per further inherited skill, best-ranked first, while
    # unreserved frontier slots remain.
    covered = set()
    for row in reserved:
        covered |= _ast_skill_ids(row["program"]["ast"])
    for row in distinct:
        if len(reserved) >= len(accepted):
            break
        skills_used = _ast_skill_ids(row["program"]["ast"])
        if skills_used and not skills_used <= covered:
            reserve(row)
            covered |= skills_used
    accepted.sort(key=distinct.index)
    return accepted


def _ast_ops(ast):
    ops = {ast.get("op")}
    for child in ast.get("args", []):
        ops |= _ast_ops(child)
    return ops


def _ast_size(ast):
    return 1 + sum(_ast_size(child) for child in ast.get("args", []))


def _ast_depth(ast):
    children = ast.get("args", [])
    return 1 + max((_ast_depth(child) for child in children), default=0)


def _phase_key(phase, index, feature, ops):
    """One declared step's ordering criterion over a candidate.

    A step naming a way of working (verify, decompose, contrast,
    analogy, backward, prune, enumerate, iterate, hypothesise,
    observe, simplify) orders by that criterion; a step naming
    preferred operations puts those first; a step the interpreter
    cannot map still orders deterministically from its focus terms,
    so its content changes the search instead of vanishing.
    """
    size = _ast_size(feature)
    depth = _ast_depth(feature)
    phase_preferred = phase.get("preferred_ops") or []
    rank = min((phase_preferred.index(op) for op in ops
                if op in phase_preferred), default=len(phase_preferred))
    mode = phase.get("mode")
    if mode == "verify":
        # Less overfitted shapes first: no baked-in constants, then
        # the more structured candidates a counterexample can bite on.
        criterion = (1 if "const" in ops else 0, -depth, -size)
    elif mode == "decompose":
        criterion = (-depth, -size)
    elif mode in ("simplify", "prune"):
        criterion = (size, depth)
    elif mode == "analogy":
        criterion = (0 if "call" in ops else 1, size)
    elif mode == "backward":
        criterion = (-index,)
    elif mode == "iterate":
        criterion = (size, digest([phase.get("seed") or "", feature]))
    elif mode == "enumerate":
        criterion = (index,)
    else:
        # contrast / hypothesise / observe / unmapped focus: a
        # deterministic order derived from this step's own terms.
        criterion = (digest([phase.get("seed") or "", feature]),)
    return (rank, criterion)


def _method_ordered(stream, method_spec, budget):
    """Order candidates the way an EVA-written method declared.

    Preferred operations come first, excluded operations are skipped,
    and the declared ordering (simple/complex first, skill/primitive
    first, reverse, diverse) is applied. The declaration's phases
    then apply in sequence, each step's criterion breaking the
    previous step's ties, and the method's focus terms break what is
    left. A declaration with no recognised keyword therefore still
    runs its own steps and focus as a distinct deterministic
    ordering, never the default plan, so an unheard-of method is
    tried and measured as itself.
    """
    directives = (method_spec or {}).get("directives") or {}
    preferred = directives.get("preferred_ops") or []
    excluded = set(directives.get("excluded_ops") or [])
    ordering = directives.get("ordering")
    max_depth = directives.get("max_depth")
    seed = directives.get("seed") or ""
    phases = directives.get("phases") or []
    collected = []
    for feature in stream:
        if len(collected) >= max(budget * 20, 200):
            break
        ops = _ast_ops(feature)
        if excluded and ops & excluded:
            continue
        if max_depth and _ast_depth(feature) > max_depth:
            continue
        collected.append(feature)

    def key(index_feature):
        index, feature = index_feature
        ops = _ast_ops(feature)
        rank = min((preferred.index(op) for op in ops if op in preferred),
                   default=len(preferred))
        size = _ast_size(feature)
        if ordering == "simple_first":
            order = (size, index)
        elif ordering == "complex_first":
            order = (-size, index)
        elif ordering == "reverse":
            order = (-index,)
        elif ordering == "skill_first":
            order = (0 if "call" in ops else 1, index)
        elif ordering == "primitive_first":
            order = (1 if "call" in ops else 0, index)
        elif ordering == "diverse":
            order = (digest([seed, feature]),)
        elif phases or directives.get("focus_terms"):
            # No explicit ordering keyword: the declared steps and
            # focus are the ordering, not the stream's default.
            order = ()
        else:
            order = (index,)
        phase_keys = tuple(_phase_key(phase, index, feature, ops)
                           for phase in phases)
        focus_key = ((digest([seed, feature]),)
                     if phases or directives.get("focus_terms")
                     else (index,))
        return (rank, order, phase_keys, focus_key)

    return [feature for _, feature in sorted(enumerate(collected), key=key)]


def _composed_possible(task, skills):
    """Whether a skill-composed candidate can reach the output type.

    Mirrors composed_features' reachability (unary adapters and skill
    calls, depth at most 3, at least one skill, not a bare call) so the
    search only waits for a composed candidate when one can exist.
    """
    if not skills:
        return False
    unary = [(params[0], kind) for params, kind in SIGNATURES.values()
             if len(params) == 1]
    agenda = {(task.input_type, False, 0)}
    seen = set(agenda)
    while agenda:
        kind, used, depth = agenda.pop()
        if depth >= 3:
            continue
        edges = [(known["output_type"], True) for known in skills.values()
                 if known["input_type"] == kind]
        edges += [(target, used) for source, target in unary if source == kind]
        for target, now_used in edges:
            if now_used and depth + 1 >= 2 and target == task.output_type:
                return True
            state = (target, now_used, depth + 1)
            if state not in seen:
                seen.add(state)
                agenda.add(state)
    return False


def synthesize(task: Task, skills: dict, strategy="compose", budget=40, recipes=(),
               method_spec=None, part_skill_ids=(), diagnostics=None, deadline=None):
    """Candidate frontier + attempts; diagnostics names why it stopped.

    When ``diagnostics`` is a dict it is filled with the exploration
    outcome: perfect_fit_found, exploration_budget_exhausted (the
    attempt/examined cap stopped the search -- nothing is proven
    about whether a fitting candidate exists beyond it), or
    search_space_exhausted_no_fit (the whole candidate stream was
    examined and none fit).  Conflating the last two reads a budget
    shortage as a capability shortage.  ``deadline`` (perf_counter)
    is the whole-learning evaluation cap: passing it stops the
    search as budget exhaustion with ``time_exhausted`` recorded,
    never as proof that no fitting candidate exists.
    """
    inputs, targets = map(list, zip(*task.training))
    ranking = []
    concrete = set()
    attempts = 0
    if task.key in POLICY_SLOTS and task.key not in BOOLEAN_POLICIES and strategy != "reuse":
        fitted = LinearRegression().fit(inputs, targets)
        coeff = [round(float(value), 8) for value in fitted.coef_]
        offset = round(float(fitted.intercept_), 8)
        projection = node("dot", "num", node("input", "nums"), constant(coeff, "nums"))
        candidate = program(task, node("clip01", "num", node("add", "num", projection, constant(offset))))
        values = [execute(candidate, x, skills) for x in inputs]
        ranking.append((score([value for value, _ in values], targets), fmean(cost for _, cost in values), candidate))
        attempts += 1
    examined = 0
    composed_evaluated = 0
    composed_best = 0.
    without_evaluated = 0
    without_best = 0.
    perfect_since = None
    composed_possible = _composed_possible(task, skills)
    # Named certified parts this task was accepted as a composite
    # of.  The general stream searches the whole inherited
    # catalogue (uncertified skills included) plus primitives by
    # training fit, so the named parts could lose every slot to an
    # early perfect fit that ignores them.  Reserve a dedicated
    # slice of the same attempt budget for chains calling every
    # named part: the main stream is capped below the budget by
    # that slice, and the part-bound stream below always spends
    # it, however the main stream ended.  Total attempts stay
    # within budget, so recorded traces keep their shape.
    named_parts = list(dict.fromkeys(
        str(value) for value in part_skill_ids or []
        if isinstance(value, str) and value))
    part_features = []
    if named_parts and task.key not in POLICY_SLOTS:
        for feature in _named_part_features(task, skills, named_parts):
            part_features.append(feature)
            # Enough for the dedicated slice plus duplicates the
            # main stream already evaluated; generating the whole
            # chain space would tax every bound search.
            if len(part_features) >= min(256, max(32, budget * 2)):
                break
    part_bound = bool(part_features)
    part_reserve = (min(24, max(1, budget // 2))
                    if part_bound and budget >= 2 else 0)
    main_cap = budget - part_reserve
    named_best = None

    def evaluate_feature(feature):
        """Score one feature on the training rows; None if unusable."""
        nonlocal attempts, composed_evaluated, composed_best
        nonlocal without_evaluated, without_best, named_best
        if feature["type"] != task.output_type and not (task.output_type == "bool" and feature["type"] == "num"):
            return None
        fingerprint = digest(feature)
        if fingerprint in concrete:
            return None
        concrete.add(fingerprint)
        attempts += 1
        try:
            initial = {**program(task, feature), "output_type": feature["type"]}
            predicted = [execute(initial, x, skills)[0] for x in inputs]
            if task.output_type == "bool":
                choices = list(classifiers(feature, predicted, targets))
            elif task.output_type == "num":
                choices = [affine(feature, predicted, targets)]
            else:
                choices = [feature]
            qualities = []
            for ast in choices:
                candidate = program(task, ast)
                evaluated = [execute(candidate, x, skills) for x in inputs]
                quality = score([value for value, _ in evaluated], targets)
                ranking.append((quality, fmean(cost for _, cost in evaluated), candidate, feature))
                qualities.append(quality)
                if _is_composed(ast):
                    composed_evaluated += 1
                    composed_best = max(composed_best, quality)
                if not _ast_skill_ids(ast):
                    without_evaluated += 1
                    without_best = max(without_best, quality)
                if named_parts and set(named_parts) <= _ast_skill_ids(ast):
                    named_best = quality if named_best is None \
                        else max(named_best, quality)
            return qualities
        except (ValueError, ArithmeticError, LookupError, TypeError):
            # A domain-invalid candidate (sqrt of negative, mean of
            # empty, division by zero) is not a usable trial; it must
            # not starve later candidate families of the budget.
            attempts -= 1
            return None

    stream = features(task, skills, strategy, recipes)
    if method_spec is not None:
        stream = _method_ordered(stream, method_spec, budget)
    stop_reason = "search_space_exhausted_no_fit"
    time_exhausted = False
    for feature in stream:
        if deadline is not None and perf_counter() >= deadline:
            stop_reason = "exploration_budget_exhausted"
            time_exhausted = True
            break
        if attempts >= main_cap or examined >= budget * 4:
            stop_reason = "exploration_budget_exhausted"
            break
        examined += 1
        if evaluate_feature(feature) is None:
            continue
        if ranking and max(row[0] for row in ranking) >= .999999 and strategy != "novelty":
            # A training-perfect mechanism/typed candidate used to end
            # the search before the composed family's first slot, so
            # research/general tasks never even generated a candidate
            # reusing an inherited skill and cumulative growth could
            # not be recorded.  Keep searching a bounded number of
            # extra attempts until a composed candidate and a
            # without-skill candidate have both been evaluated (when
            # a composed candidate can exist at all), so the frontier
            # and the reuse comparison contain both arms.  Adoption
            # criteria are unchanged.
            if not skills:
                break
            if perfect_since is None:
                perfect_since = attempts
            # Enough composed candidates to cover the outer-operation
            # shapes, not just the first few: the composed family's
            # early yields are often junk wrappers in signature order,
            # and stopping at four recorded reuse as worse even when
            # the sixth composed candidate (the matching outer op over
            # the inherited skill) fit perfectly.  Only wait while the
            # perfect candidate does not itself reuse a skill; if
            # reuse already produced the fit, extra comparison
            # attempts would only inflate the recorded acquisition
            # cost that matched attribution grades.  The overall
            # attempt budget still caps the wait.
            waiting = (composed_possible and composed_evaluated < 12
                       and composed_best < .999999
                       and without_best >= .999999)
            if not waiting or attempts - perfect_since >= 48:
                break
    if part_bound and (named_best is None or named_best < .999999):
        # Dedicated part-bound budget: spent even when the main
        # stream ended on an early perfect fit that calls no named
        # part, so a candidate calling every named part is always
        # evaluated and (via _finalists) reaches the frontier.
        # This slice is not reordered or filtered by a declared
        # method's preferences: the binding was fixed when the
        # composite proposal was accepted, before method choice.
        part_examined = 0
        for feature in part_features:
            if deadline is not None and perf_counter() >= deadline:
                time_exhausted = True
                break
            if attempts >= budget or part_examined >= budget * 4:
                break
            part_examined += 1
            evaluate_feature(feature)
            if named_best is not None and named_best >= .999999:
                break
    # Equal training quality: a candidate that reuses an existing
    # capability is evaluated before one that does not, so cumulative
    # reuse gets its chance at the frontier instead of losing every
    # tie to a cheaper primitive. Quality still decides first.
    ranking.sort(key=lambda row: (
        -row[0], 0 if "call" in _ast_ops(row[2]["ast"]) else 1, row[1]))
    if diagnostics is not None:
        best = max((row[0] for row in ranking), default=None)
        kind = ("perfect_fit_found"
                if best is not None and best >= .999999
                else stop_reason)
        # A part-bound slice that ran out of budget without a fit is
        # also budget exhaustion, not proof the parts cannot compose.
        if (kind == "search_space_exhausted_no_fit" and part_bound
                and (attempts >= budget or time_exhausted)
                and (named_best is None or named_best < .999999)):
            kind = "exploration_budget_exhausted"
        diagnostics.update({
            "kind": kind, "attempts": attempts, "budget": budget,
            "examined": examined, "examined_cap": budget * 4,
            "best_train_score": best,
            "named_best_train_score": named_best,
            "budget_exhausted": kind == "exploration_budget_exhausted",
            "time_exhausted": time_exhausted,
            "capability_proven_absent":
                kind == "search_space_exhausted_no_fit"})
    return _finalists(ranking, named_parts), attempts


def strategy_inputs(task, has_skills, stagnant):
    # No expected labels, independent holdout, document content, or PII.
    return [float(has_skills),float(stagnant),len(task.training)/60,
            float(task.input_type in {"nums","texts","graph"}),
            float(task.output_type in {"num","bool"}),float(task.input_type==task.output_type)]


def select_method(store, task: Task, has_skills, stagnant=False):
    """Choose among built-in and EVA-proposed methods on recorded evidence.

    Returns (method_id, spec, receipt). EVA-proposed methods are first-class
    candidates: they are compared on the same evidence as the built-ins and
    can win, be tried, and earn adoption across shapes.
    """
    from .method_evidence import select_method as _select
    return _select(store, task, has_skills, stagnant)


def select_strategy(store, task: Task, has_skills, stagnant=False):
    # Evidence selection covers built-in and EVA-written methods alike;
    # a separate policy sample must not silently bypass a written method.
    method_id, spec, _receipt = select_method(store, task, has_skills, stagnant)
    return spec["stages"][0]


def _recipe_list(task, metrics, history):
    if not metrics.get("recipe"):
        return history
    recipe = {"task": task.key, "ast": metrics["recipe"], "steps": metrics.get("candidate_steps"),
              "reused": metrics.get("used_skills", []), "score": metrics.get("holdout_score")}
    others=[item for item in history if digest(item["ast"]) != digest(recipe["ast"])]
    return [recipe, *others][:12]


def commit_method_recipe(store, key, task, metrics):
    if metrics.get("recipe"):
        method=store.get("improvement_methods",key)
        store.put("improvement_methods",key,{**method,"recipes":_recipe_list(task,metrics,method.get("recipes",[]))})


def record_method(store, task, strategy, succeeded, attempts, metrics, *, admit_recipe=True):
    key = digest([task.features, strategy])
    historic = store.get("improvement_methods", key, {"evaluation_results": []})
    previous = historic["evaluation_results"][-29:]
    previous.append({"task": task.key, "success": bool(succeeded), "attempts": attempts, **metrics})
    recipes = historic.get("recipes", [])
    if succeeded and admit_recipe:
        recipes=_recipe_list(task,metrics,recipes)
    store.put("improvement_methods", key, {
        "features": task.features, "applicable_problem_features": [task.features],
        "strategy": strategy, "required_capabilities": metrics.get("used_skills", []),
        # already_covered is a reuse achievement, not a method trial:
        # it stays in the record with its skill ids but does not move
        # the method's success rate or cost.
        "historical_success_rate": fmean(
            [row["success"] for row in previous
             if row.get("outcome_kind") != "already_covered"] or [0]),
        "historical_cost": fmean(
            [row["attempts"] for row in previous
             if row.get("outcome_kind") != "already_covered"] or [0]),
        "evaluation_results": previous,
        "recipes": recipes,
    })
    from .method_evidence import refresh_method_status
    refresh_method_status(store, strategy)
    return key


def reusable_recipes(store, task, skills):
    from ..dsl import validate
    from .recipe_origin import inspect

    matches = [recipe for _, method in store.rows("improvement_methods", 30, features=task.features)
               for recipe in method.get("recipes", []) if recipe["task"] != task.key]
    valid = []
    for recipe in sorted(matches, key=lambda row: (not bool(row.get("reused")), -row.get("score", 0), row.get("steps") or 0)):
        ast = recipe["ast"]
        try:
            validate({**program(task, ast), "output_type": ast["type"]}, skills)
        except ValueError:
            continue
        # A proven overlap is blocked even for ordinary reuse. Unknown
        # legacy origins remain operational, not transfer evidence.
        if inspect(store,task,ast)[0] not in {"overlap","invalid"} and ast not in valid:
            valid.append(ast)
    return valid[:8]


def policy_sample(store, task_key, values, fallback):
    """Return the bounded value and what actually happened, not just a default number."""
    from math import isfinite
    policy, field, _ = POLICY_SLOTS[task_key]
    genome = store.genome()
    key = genome.get(policy, {}).get(field)
    receipt = {"slot": task_key, "skill_id": key, "genome": genome["genome_id"]}
    if not key:
        return fallback, {**receipt, "status": "unconfigured"}
    try:
        if key not in genome["inherited_skill_ids"]:
            raise ValueError("policy skill is not inherited")
        inherited = {skill_id: store.get("skills", skill_id)["executable_representation"]
                     for skill_id in genome["inherited_skill_ids"]}
        value, steps = execute(inherited[key], values, inherited)
        if task_key in BOOLEAN_POLICIES:
            if type(value) is not bool:
                raise ValueError("policy emitted invalid gate")
            value=float(value)
        if type(value) not in (int, float) or not isfinite(value):
            raise ValueError("policy emitted invalid score")
        score = max(0., min(1., value))
        return score, {**receipt, "status": "evaluated", "score": score, "steps": steps}
    except (ValueError, LookupError, ArithmeticError, TypeError, AttributeError) as exc:
        return fallback, {**receipt, "status": "fallback", "reason": type(exc).__name__}


def policy_value(store, task_key, values, fallback):
    return policy_sample(store, task_key, values, fallback)[0]
