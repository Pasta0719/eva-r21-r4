"""Prepare unsigned Daily material from separately pinned evaluator records."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

from eva.cognition.daily_wire_exposure import CHECK, FORMAT, MAX_TOKENS, literal
from eva.kernel import canonical, digest
from eva.learning import Task, input_signature
from eva.perception.example_manifest import parse_table
from eva.research.public_lane import publish
from daily_evaluation_supply import bounded_json

FIELDS = ("dataset", "criterion", "input_type", "output_type")
SPLITS = ("training", "holdout", "replay")
HEX = re.compile(r"[0-9a-f]{64}")
RECORD = re.compile(r" *[A-Za-z0-9-]{1,60} *")
IDENTIFIER = re.compile(r"[A-Za-z0-9-]{1,60}")
# Only unary semantics with an independently computable answer on a covered field.
# No AST, constant or output from the candidate is accepted as an oracle.
TYPED = {
    "dsl-strip/1": ("前後の空白を除去", "text", "text", ("strip",)),
    "dsl-lower/1": ("空白を保持して小文字化", "text", "text", ("lower",)),
    "dsl-strip-length/1": ("前後の空白を除いた文字数", "text", "num", ("strip","text_len")),
    "dsl-raw-length/1": ("空白を含む文字数", "text", "num", ("text_len",)),
    "dsl-split/1": ("空白区切りの文字列リスト", "text", "texts", ("split",)),
    "dsl-lower-split/1": ("小文字化後の空白区切りリスト", "text", "texts", ("lower","split")),
}
REFERENCES = {
    **{k:v[:3] for k,v in TYPED.items()},
    "ascii-trim-lower/1": ("空白除去と小文字化", "text", "text"),
    "ascii-identifier-length/1": ("識別子の文字数", "text", "num"),
}


# The independent side authorizes semantics, not a dataset name or candidate.
# Tuple fields: canonical criterion, source type, result type, DSL operation.
METHODS={
    "absolute/1":("絶対値","num","num","abs"),
    "negative/1":("負数の判定","num","bool","lt"),
    "positive-part/1":("負数をゼロに置換","num","num","if"),
    "sum/1":("数列の合計","nums","num","sum"),
    "mean/1":("算術平均","nums","num","mean"),
    "median/1":("中央値","nums","num","median"),
    "minimum/1":("最小値","nums","num","min"),
    "maximum/1":("最大値","nums","num","max"),
    "ascending/1":("数列の昇順整列","nums","nums","sort"),
    "reverse/1":("数列の逆順","nums","nums","reverse"),
    "squares/1":("ベクトルの自己内積","nums","num","dot"),
    "absolute-list/1":("各要素の絶対値","nums","nums","map"),
    "lengths/1":("各文字列の文字数","texts","nums","map"),
    "count/1":("文字列リストの要素数","texts","num","list_len"),
    "neighbors/1":("rootの隣接ノードを格納順に列挙","graph","texts","neighbors"),
    # Composite semantics: still one exact triple per meaning kind, with a
    # DSL expression and a second, independent oracle implementation below.
    # They widen the task families (sign, scale, dispersion, order,
    # aggregation, text/graph structure) without relaxing any acceptance
    # rule: exact triple, dual oracle, exposure and single-use all stay.
    "square/1":("二乗","num","num","square"),
    "negation/1":("符号反転","num","num","negate"),
    "positive/1":("正数判定","num","bool","positive"),
    "nonnegative/1":("非負判定","num","bool","nonnegative"),
    "clip01/1":("0-1制限","num","num","clip01"),
    "sqrt-absolute/1":("絶対値平方根","num","num","sqrt_abs"),
    "range/1":("値域","nums","num","range"),
    "stdev/1":("標準偏差","nums","num","stdev"),
    "norm/1":("ノルム","nums","num","norm"),
    "mean-absolute/1":("絶対値平均","nums","num","mean_abs"),
    "max-absolute/1":("絶対値最大","nums","num","max_abs"),
    "count-negative/1":("負数個数","nums","num","count_negative"),
    "sum-positive/1":("正数合計","nums","num","sum_positive"),
    "descending/1":("降順整列","nums","nums","descending"),
    "negate-list/1":("要素符号反転","nums","nums","negate_list"),
    "square-list/1":("要素二乗","nums","nums","square_list"),
    "absolute-sorted/1":("絶対値昇順","nums","nums","abs_sorted"),
    "any-negative/1":("負数含有判定","nums","bool","any_negative"),
    "all-nonnegative/1":("全非負判定","nums","bool","all_nonnegative"),
    "length-over-10/1":("11文字以上判定","text","bool","length_over_10"),
    "total-length/1":("文字数合計","texts","num","total_length"),
    "max-length/1":("最大文字数","texts","num","max_length"),
    "min-length/1":("最小文字数","texts","num","min_length"),
    "mean-length/1":("平均文字数","texts","num","mean_length"),
    "lower-list/1":("要素小文字化","texts","texts","lower_list"),
    "sorted-lengths/1":("文字数昇順","texts","nums","sorted_lengths"),
    "neighbor-count/1":("隣接ノード数","graph","num","neighbor_count"),
    "neighbor-lengths/1":("隣接文字数","graph","nums","neighbor_lengths"),
    # Position, doubling, concatenation and count-threshold families.
    "double/1":("二倍","num","num","double"),
    "first/1":("先頭の要素","nums","num","first"),
    "last/1":("末尾の要素","nums","num","last"),
    "double-list/1":("各要素を二倍","nums","nums","double_list"),
    "concat-self/1":("同じ文字列の連結","text","text","concat_self"),
    "count-over-3/1":("要素数が3より大きい判定","texts","bool","count_over_3"),
    # Type-graph gaps: sign/count aggregation, texts->text joining (so text
    # steps can follow a list), and a reciprocal. 64 kinds in total, which
    # is the standing-policy reference cap; further breadth comes from the
    # composition grammar below, not from more enumeration.
    "count-positive/1":("正数個数","nums","num","count_positive"),
    "sum-negative/1":("負数合計","nums","num","sum_negative"),
    "min-absolute/1":("絶対値最小","nums","num","min_abs"),
    "max-plus-min/1":("最大値と最小値の和","nums","num","max_plus_min"),
    "sign-list/1":("各要素の符号","nums","nums","sign_list"),
    "join-texts/1":("文字列リストの連結","texts","text","join_texts"),
    "reciprocal/1":("逆数","num","num","reciprocal"),
}
REFERENCES.update({k:v[:3] for k,v in METHODS.items()})

# --- Composition grammar -------------------------------------------------
# Breadth beyond the 64 enumerated kinds comes from composition, not from
# relaxing acceptance: a criterion may chain base kinds whose types line
# up, written canonically as "A\u2192B" / "A\u2192B\u2192C" (at most
# MAX_COMPOSE_STEPS steps), plus three parameterized numeric steps
# ("K\u500d", "K\u3092\u52a0\u3048\u308b", "K\u3088\u308a\u5927\u304d\u3044\u5224\u5b9a").
# Every step keeps its dual-implementation oracle; the composition is a
# plain function composition of independently checked steps.  A chain is
# accepted only if it is type-correct, has no identical adjacent step, is
# not statically degenerate, and produces varying, in-range outputs on
# probe inputs drawn from the generated-input distribution -- a constant
# or overflowing chain would make holdout evaluation meaningless, so it
# stays outside acceptance (held with a reason, like any outside triple).
COMPOSE_PREFIX = "compose/1:"
MAX_COMPOSE_STEPS = 4
_PARAM_PATTERNS = (
    ("scale", re.compile(r"([2-9]|1[0-2])\u500d")),
    ("add", re.compile(r"(-?[1-9][0-9]{0,4})\u3092\u52a0\u3048\u308b")),
    ("threshold", re.compile(r"(-?[0-9]{1,6})\u3088\u308a\u5927\u304d\u3044\u5224\u5b9a")),
)
_CRITERION_TO_REF = {criterion: ref for ref, (criterion, _s, _t)
                     in REFERENCES.items()}
_SPLIT_STEPS = {"dsl-split/1", "dsl-lower-split/1"}
_LENGTH1_SENSITIVE = {"count/1", "count-over-3/1"}


def _param_step(part):
    for kind, pattern in _PARAM_PATTERNS:
        match = pattern.fullmatch(part)
        if match:
            return f"{kind}:{int(match.group(1))}"
    return None


def step_triple(step):
    """(criterion, source, target) for one base or parameterized step."""
    if step in REFERENCES:
        return REFERENCES[step]
    kind, _, raw = step.partition(":")
    try:
        value = int(raw)
    except ValueError:
        return None
    if kind == "scale" and 2 <= value <= 12:
        return (f"{value}\u500d", "num", "num")
    if kind == "add" and value and abs(value) <= 99999:
        return (f"{value}\u3092\u52a0\u3048\u308b", "num", "num")
    if kind == "threshold" and abs(value) <= 999999:
        return (f"{value}\u3088\u308a\u5927\u304d\u3044\u5224\u5b9a", "num", "bool")
    return None


def _chain_ok(steps):
    if not 1 <= len(steps) <= MAX_COMPOSE_STEPS:
        return False
    triples = [step_triple(step) for step in steps]
    if any(triple is None for triple in triples):
        return False
    if any(a == b for a, b in zip(steps, steps[1:])):
        return False
    if any(triples[i][2] != triples[i + 1][1]
           for i in range(len(triples) - 1)):
        return False
    for i, step in enumerate(steps):
        if step in _LENGTH1_SENSITIVE and any(
                earlier in _SPLIT_STEPS for earlier in steps[:i]):
            return False
        if step == "length-over-10/1" and i and steps[i - 1] in (
                "concat-self/1", "join-texts/1"):
            return False
        if step == "clip01/1" and i and steps[i - 1] in (
                "absolute/1", "square/1", "sqrt-absolute/1"):
            return False
    return True


def parse_criterion_steps(criterion):
    """Canonical criterion string -> step ids, or None if not in grammar."""
    if not isinstance(criterion, str) or not criterion or len(criterion) > 200:
        return None
    steps = []
    for part in criterion.split("\u2192"):
        step = _CRITERION_TO_REF.get(part) or _param_step(part)
        if step is None:
            return None
        steps.append(step)
    return steps if _chain_ok(steps) else None


def composition_steps_raw(criterion):
    """Step ids when every ``→`` part names a calculation step, else None.

    Unlike parse_criterion_steps this does not apply _chain_ok: a
    statically degenerate composition (adjacent identical step, type
    mismatch, split-count, clip after absolute, ...) still parses
    here, so the supply derivation can hold it with the same gate the
    learner-side acceptance applies instead of letting it fall
    through to a neighbouring kind.  Mirrors _composition_steps() in
    session_prompt.py.
    """
    if not isinstance(criterion, str) or not criterion \
            or len(criterion) > 200:
        return None
    parts = criterion.split("\u2192")
    if not 1 <= len(parts) <= MAX_COMPOSE_STEPS:
        return None
    steps = []
    for part in parts:
        step = _CRITERION_TO_REF.get(part) or _param_step(part)
        if step is None:
            return None
        steps.append(step)
    return steps


def composition_reference_id(steps):
    if len(steps) == 1 and steps[0] in REFERENCES:
        return steps[0]
    return COMPOSE_PREFIX + "+".join(steps)


def reference_triple(reference_id):
    """(criterion, source, target) for a base, composite or authored spec."""
    if not isinstance(reference_id, str):
        return None
    if reference_id in REFERENCES:
        return REFERENCES[reference_id]
    from eva.cognition.criterion_spec import is_spec, spec_triple
    if is_spec(reference_id):
        return spec_triple(reference_id)
    from eva.cognition.criterion_research import is_research, research_triple
    if is_research(reference_id):
        return research_triple(reference_id)
    from eva.cognition.criterion_general import general_triple, is_general
    if is_general(reference_id):
        return general_triple(reference_id)
    if not reference_id.startswith(COMPOSE_PREFIX):
        return None
    steps = reference_id[len(COMPOSE_PREFIX):].split("+")
    if not _chain_ok(steps):
        return None
    triples = [step_triple(step) for step in steps]
    return ("\u2192".join(triple[0] for triple in triples),
            triples[0][1], triples[-1][2])


_PROBES = {
    "num": [12345, -23456, 34567, -45678, 56789, -67890, 78901, -89012],
    "nums": [[-12345, 23456], [54321, -43210, 32109],
             [-11111, -22222, 33333, -44444],
             [98765, -87654, 76543, -65432, 54321],
             [-13579, 24680, -35791, 46802, -57913, 68024],
             [10203, -30405, 50607, -70809, 80910, -91011, 11112]],
    "text": ["  AbC-12345  ", "z9x8y7w6v5u4", " QwErTy-99 ", "a1b2c3d4e5f6g7h8",
             "  Zx9Yw8  ", "MnBvCx-1234567"],
    "texts": [["AbC-123", "z9x8y7"], ["QwErTy", "aSdF-99", "ZxCvBn123"],
              ["a1b2", "C3d4E5", "f6G7h8I9", "J0k1"],
              ["LongerToken99", "x9", "Mid-Token7", "q", "AnotherOne88"]],
    "graph": [{"root": ["NodeA-1", "b2"]},
              {"root": ["x9Y8", "YyZz-9999", "LongerNode333"]},
              {"root": ["a1", "B2c3", "d4E5f6", "G7h8I9j0"]}],
}
_PROBE_CACHE = {}


def _nondegenerate(steps):
    """Varying, computable outputs on generated-distribution probes."""
    key = tuple(steps)
    if key not in _PROBE_CACHE:
        source = step_triple(steps[0])[1]
        outputs = set()
        ok = True
        probes = _PROBES[source]
        if steps[0] == "ascii-identifier-length/1":
            # Generated inputs for this kind carry no surrounding
            # spaces; probes must match that distribution.
            probes = [value.strip() for value in probes]
        for value in probes:
            try:
                outputs.add(canonical(_apply_steps(value, steps)))
            except (ValueError, TypeError, KeyError, ArithmeticError):
                ok = False
                break
        _PROBE_CACHE[key] = ok and len(outputs) >= 2
    return _PROBE_CACHE[key]


def parse_triple(criterion, source, target):
    """Reference id if this exact triple is supply-acceptable, else None.

    A single base kind resolves to its enumerated id; a parameterized step
    or a composition resolves to a composite id.  Degenerate or
    overflowing chains resolve to None (outside acceptance).
    """
    steps = parse_criterion_steps(criterion)
    if steps is None:
        return None
    triples = [step_triple(step) for step in steps]
    if triples[0][1] != source or triples[-1][2] != target:
        return None
    if len(steps) == 1 and steps[0] in REFERENCES:
        return steps[0]
    if not _nondegenerate(steps):
        return None
    return composition_reference_id(steps)


# --- Answer diversity ---------------------------------------------------
# One predicate for the supply generation repair loop and the
# auto-review acceptance check, so a kind accepted on one side is not
# refused on the other for a diversity standard it cannot meet.  The
# standard is three distinct answers with no answer taking more than
# six of eight rows, except where the answer space is intrinsically
# smaller: a boolean (both outcomes) and a sign selection (the sign
# of one element, -1 or 1 inside the exposure atom scope, where zero
# is not an unseen atom).  There both values must appear; requiring a
# third distinct answer would make such a task unsupplyable however
# it was accepted, which is a form refusal, not a diversity check.
#
# Document chains can be intrinsically two-valued the same way --
# infer+compare can only answer [根拠=分岐, 帰結=分岐] or 判定なし
# under the current act output forms -- but that is measured, not
# listed: chain_two_valued() exhausts a rich shape probe (every
# structural dimension the first act reads, plus token identity,
# token order and label rotation passes) and recognises a chain
# only when the whole probe reaches exactly two answers.  A chain
# whose third answer merely needs a shape the supply generator
# draws poorly is found by the probe and keeps the three-answer
# standard.  For a measured two-valued chain the diversity purpose
# -- a constant guess cannot pass the unseen split -- is met by
# both values appearing with the minority in at least two of eight
# rows (at least a quarter of the split), the same majority bound
# the three-answer standard imposes; a 7/1 split still fails.
_SIGN_PRESERVING = {"reverse/1", "ascending/1", "descending/1",
                    "first/1", "last/1"}


def answer_space_size(reference_id):
    """Intrinsic answer-space size when it is below three, else None."""
    triple = reference_triple(reference_id)
    if triple is None:
        return None
    if triple[2] == "bool":
        return 2
    if isinstance(reference_id, str) \
            and reference_id.startswith(COMPOSE_PREFIX):
        steps = reference_id[len(COMPOSE_PREFIX):].split("+")
        if "sign-list/1" in steps:
            tail = steps[steps.index("sign-list/1") + 1:]
            if tail and all(step in _SIGN_PRESERVING for step in tail) \
                    and triple[2] == "num":
                return 2
    return None


def answers_diverse(reference_id, answers):
    """True when a split's answers meet the diversity standard.

    ``answers`` are comparable answer keys (canonical or repr
    strings); the same predicate judges generation and auto-review.
    """
    from collections import Counter
    counts = Counter(answers)
    if not counts:
        return False
    space = answer_space_size(reference_id)
    if space is not None and space < 3:
        return len(counts) >= space
    if len(counts) >= 3:
        return max(counts.values()) <= 6
    if len(counts) == 2:
        minority = min(counts.values())
        if minority >= 2 and minority * 4 >= sum(counts.values()):
            from eva.cognition.criterion_general import (
                chain_acts, chain_two_valued)
            acts = chain_acts(reference_id)
            return bool(acts) and chain_two_valued(acts)
    return False


def _param_answer(step, value):
    from eva.dsl import execute, node, typecheck
    kind, _, raw = step.partition(":")
    amount = int(raw)
    x = node("input", "num")
    const = node("const", "num", value=amount)
    if kind == "scale":
        ast, target, expected = node("mul", "num", const, x), "num", amount * value
    elif kind == "add":
        ast, target, expected = node("add", "num", const, x), "num", amount + value
    else:
        ast, target, expected = node("lt", "bool", const, x), "bool", value > amount
    answer, _ = execute({"input_type": "num", "output_type": target,
                         "ast": ast}, value)
    if not typecheck(answer, target) or answer != expected:
        raise ValueError("inconsistent_reference_calculation")
    return expected


def _apply_steps(value, steps):
    for index, step in enumerate(steps):
        if step in REFERENCES:
            value = reference(value, step, _internal=index > 0)
        else:
            value = _param_answer(step, value)
    return value


def _method_ast(op,source,target):
    """DSL expression for a meaning kind.  This is the learner-side form;
    the oracle answer is computed separately in _method_expected()."""
    from eva.dsl import node
    x=node("input",source)
    zero=node("const","num",value=0)
    item_num=node("item","num")
    item_text=node("item","text")
    def mapped(expr,kind):
        return node("map",kind,x,expr)
    def lengths():
        return mapped(node("text_len","num",item_text),"nums")
    def neighbors():
        return node("neighbors","texts",x,node("const","text",value="root"))
    expressions={
        "abs":node("abs","num",x),
        "lt":node("lt","bool",x,zero),
        "if":node("if","num",node("lt","bool",x,zero),zero,x),
        "sum":node("sum","num",x),"mean":node("mean","num",x),
        "median":node("median","num",x),"min":node("min","num",x),
        "max":node("max","num",x),"sort":node("sort","nums",x),
        "reverse":node("reverse","nums",x),"dot":node("dot","num",x,x),
        "neighbors":neighbors(),
        "square":node("mul","num",x,x),
        "negate":node("sub","num",zero,x),
        "positive":node("lt","bool",zero,x),
        "nonnegative":node("not","bool",node("lt","bool",x,zero)),
        "clip01":node("clip01","num",x),
        "sqrt_abs":node("sqrt","num",node("abs","num",x)),
        "range":node("sub","num",node("max","num",x),node("min","num",x)),
        "stdev":node("stdev","num",x),"norm":node("norm","num",x),
        "mean_abs":node("mean","num",mapped(node("abs","num",item_num),"nums")),
        "max_abs":node("max","num",mapped(node("abs","num",item_num),"nums")),
        "count_negative":node("fold","num",x,zero,
            node("if","num",node("lt","bool",item_num,zero),
                 node("add","num",node("acc","num"),node("const","num",value=1)),
                 node("acc","num"))),
        "sum_positive":node("fold","num",x,zero,
            node("if","num",node("lt","bool",zero,item_num),
                 node("add","num",node("acc","num"),item_num),node("acc","num"))),
        "descending":node("reverse","nums",node("sort","nums",x)),
        "negate_list":mapped(node("sub","num",zero,item_num),"nums"),
        "square_list":mapped(node("mul","num",item_num,item_num),"nums"),
        "abs_sorted":node("sort","nums",mapped(node("abs","num",item_num),"nums")),
        "any_negative":node("fold","bool",x,node("const","bool",value=False),
            node("or","bool",node("acc","bool"),node("lt","bool",item_num,zero))),
        "all_nonnegative":node("fold","bool",x,node("const","bool",value=True),
            node("and","bool",node("acc","bool"),
                 node("not","bool",node("lt","bool",item_num,zero)))),
        "length_over_10":node("lt","bool",node("const","num",value=10),
                              node("text_len","num",x)),
        "total_length":node("sum","num",lengths()),
        "max_length":node("max","num",lengths()),
        "min_length":node("min","num",lengths()),
        "mean_length":node("mean","num",lengths()),
        "lower_list":mapped(node("lower","text",item_text),"texts"),
        "sorted_lengths":node("sort","nums",lengths()),
        "neighbor_count":node("list_len","num",neighbors()),
        "neighbor_lengths":node("map","nums",neighbors(),
                                node("text_len","num",item_text)),
        "double":node("add","num",x,x),
        "first":node("first","num",x),"last":node("last","num",x),
        "double_list":mapped(node("add","num",item_num,item_num),"nums"),
        "concat_self":node("concat","text",x,x),
        "count_over_3":node("lt","bool",node("const","num",value=3),
                            node("list_len","num",x)),
        "count_positive":node("fold","num",x,zero,
            node("if","num",node("lt","bool",zero,item_num),
                 node("add","num",node("acc","num"),node("const","num",value=1)),
                 node("acc","num"))),
        "sum_negative":node("fold","num",x,zero,
            node("if","num",node("lt","bool",item_num,zero),
                 node("add","num",node("acc","num"),item_num),node("acc","num"))),
        "min_abs":node("min","num",mapped(node("abs","num",item_num),"nums")),
        "max_plus_min":node("add","num",node("max","num",x),node("min","num",x)),
        "sign_list":mapped(node("if","num",node("lt","bool",item_num,zero),
            node("const","num",value=-1),
            node("if","num",node("lt","bool",zero,item_num),
                 node("const","num",value=1),zero)),"nums"),
        "join_texts":node("fold","text",x,node("const","text",value=""),
            node("concat","text",node("acc","text"),item_text)),
        "reciprocal":node("div","num",node("const","num",value=1),x),
    }
    if op=="map":
        return mapped(node("abs" if source=="nums" else "text_len","num",
                           node("item",source[:-1])),target)
    if op=="list_len":
        return node("list_len","num",x)
    return expressions[op]

def _method_expected(op,source,value):
    """Second implementation, independent of the DSL interpreter/learner."""
    import math,statistics
    v=value
    if source=="num":
        # Lazy dispatch: an eager dict evaluated 1/v for every op, so a
        # composition whose intermediate value is 0 (positive-part,
        # clip01) crashed the oracle for unrelated operations.
        return {"abs":lambda:max(v,-v),"lt":lambda:v<0,
            "if":lambda:max(v,0),"square":lambda:v*v,
            "negate":lambda:-v,"positive":lambda:v>0,
            "nonnegative":lambda:not v<0,
            "clip01":lambda:0.0 if v<0 else 1.0 if v>1 else float(v),
            "sqrt_abs":lambda:math.sqrt(max(v,-v)),"double":lambda:2*v,
            "reciprocal":lambda:1/v}[op]()
    if source=="nums":
        ordered=[]
        total=squared=0
        for a in v:
            ordered.insert(sum(b<=a for b in ordered),a)
            total+=a
            squared+=a*a
        absolute=[a if a>=0 else -a for a in v]
        return {"sum":lambda:total,"mean":lambda:statistics.fmean(v),
            "median":lambda:statistics.median(v),
            "min":lambda:ordered[0],"max":lambda:ordered[-1],
            "sort":lambda:ordered,
            "reverse":lambda:v[::-1],"dot":lambda:squared,
            "map":lambda:absolute,
            "range":lambda:ordered[-1]-ordered[0],
            "stdev":lambda:statistics.pstdev(v),
            "norm":lambda:math.hypot(*v),
            "mean_abs":lambda:statistics.fmean(absolute),
            "max_abs":lambda:max(absolute),
            "count_negative":lambda:sum(1 for a in v if a<0),
            "sum_positive":lambda:sum(a for a in v if a>0),
            "descending":lambda:ordered[::-1],
            "negate_list":lambda:[-a for a in v],
            "square_list":lambda:[a*a for a in v],
            "abs_sorted":lambda:sorted(absolute),
            "any_negative":lambda:any(a<0 for a in v),
            "all_nonnegative":lambda:all(not a<0 for a in v),
            "first":lambda:v[0],"last":lambda:v[-1],
            "double_list":lambda:[2*a for a in v],
            "count_positive":lambda:sum(1 for a in v if a>0),
            "sum_negative":lambda:sum(a for a in v if a<0),
            "min_abs":lambda:min(absolute),
            "max_plus_min":lambda:ordered[-1]+ordered[0],
            "sign_list":lambda:[(a>0)-(a<0) for a in v]}[op]()
    if source=="text":
        return {"length_over_10":len(v.encode("ascii"))>10,
                "concat_self":v+v}[op]
    if source=="texts":
        lengths=[len(a.encode("ascii")) for a in v]
        return {"map":lambda:lengths,"list_len":lambda:sum(1 for _ in v),
            "total_length":lambda:sum(lengths),
            "max_length":lambda:max(lengths),
            "min_length":lambda:min(lengths),
            "mean_length":lambda:statistics.fmean(lengths),
            "lower_list":lambda:[a.lower() for a in v],
            "sorted_lengths":lambda:sorted(lengths),
            "count_over_3":lambda:len(v)>3,
            "join_texts":lambda:"".join(v)}[op]()
    neighbors=list(v["root"])
    return {"neighbors":neighbors,"neighbor_count":len(neighbors),
        "neighbor_lengths":[len(a.encode("ascii")) for a in neighbors]}[op]

def method_answer(name,value,_internal=False):
    from eva.dsl import execute,typecheck
    from eva.cognition.daily_wire_exposure import typed_atoms
    _,source,target,op=METHODS[name]
    if not typecheck(value,source):raise ValueError("method_input_type")
    if not _internal:
        # Scope/atom checks bind generated *inputs* to the exposure scope.
        # A derived intermediate value in a composition is not an exposed
        # input, so only the first step carries them; every step still
        # dual-checks DSL execution against the independent oracle.
        if source=="text" and (len(value)>96 or not RECORD.fullmatch(value)):
            raise ValueError("out_of_reference_scope")
        if source in ("nums","texts") and not value:
            raise ValueError("out_of_reference_scope")
        typed_atoms(value)
    answer,_=execute(dict(input_type=source,output_type=target,
                          ast=_method_ast(op,source,target)),value)
    expected=_method_expected(op,source,value)
    if not typecheck(answer,target) or answer!=expected:raise ValueError("inconsistent_reference_calculation")
    return expected

def exact(root, spec):
    name = spec["file"]
    if not re.fullmatch(r"[a-zA-Z0-9_-]+[.]json", name):
        raise ValueError("invalid_evaluator_record_name")
    path = root / name
    if path.is_symlink() or path.resolve().parent != root:
        raise ValueError("evaluator_record_outside_root")
    data, actual = bounded_json(path, 650_000 if spec.get("kind") == FORMAT else 32_000)
    if actual != spec["sha256"]:
        raise ValueError("evaluator_record_digest_mismatch")
    return data, actual


def _research_expected(value, kind, target):
    """Second implementation of extraction/comparison, regex-based and
    independent of the DSL interpreter the learner's program runs on.

    Intermediate answer lines from a previous document act group back
    into documents (extracted fields by document number, missing /
    fact / contradiction / derived lines by entity), mirroring the
    learner-side grouping with separate code.
    """
    docs = value if isinstance(value, list) else str(value).split(" | ")
    grouped = {}
    order_of_keys = []
    parsed = []
    intermediate = False
    for doc in docs:
        text = str(doc).strip()
        entries = []
        match = re.fullmatch(r"(\d+):([^\s=|]+)=([^\s=|]+)", text)
        if match:
            entries = [(("doc", match.group(1)),
                        (match.group(2), match.group(3)))]
        elif (match := re.fullmatch(
                r"([^\s、。]+)に([^\s、。]+)が無い", text)):
            entries = [(("entity", match.group(1)),
                        (match.group(2), "無い"))]
        elif (match := re.fullmatch(
                r"([^\s、。：:]+)の([^\s、。：:]+): (.+)", text)):
            entries = [(("entity", match.group(1)),
                        (match.group(2), match.group(3)))]
        elif (match := re.fullmatch(
                r"([^\s、。：:]+)の([^\s、。：:]+)は([^\s、。：（]+)"
                r"(?:（資料\d+）)?", text)):
            entries = [(("entity", match.group(1)),
                        (match.group(2), match.group(3)))]
        elif (match := re.fullmatch(
                r"([^\s、。]+)（([^\s、。]+)から）", text)):
            entries = [(("entity", match.group(1)),
                        ("根拠", match.group(2))),
                       (("entity", match.group(2)),
                        ("帰結", match.group(1)))]
        if entries:
            intermediate = True
            for key, field in entries:
                if key not in grouped:
                    grouped[key] = []
                    order_of_keys.append(key)
                grouped[key].append(field)
            continue
        parsed.append([(label, val) for label, val in
                       re.findall(r"([^\s=|]{1,30})="
                                  r"([^\s=|]{1,60})", text)])
    if intermediate:
        parsed = [grouped[key] for key in order_of_keys]
    if kind == "extract":
        rows = [f"{index + 1}:{label}={value}"
                for index, fields in enumerate(parsed)
                for label, value in fields] or ["抽出なし"]
    else:
        labels = []
        for fields in parsed:
            for label, _value in fields:
                if label not in labels:
                    labels.append(label)
        rows = []
        for label in labels:
            values = [dict(fields).get(label) for fields in parsed]
            agree = len(parsed) >= 2 and all(v is not None for v in values) \
                and len(set(values)) == 1
            rows.append(f"{label}={'一致' if agree else '分岐'}")
        rows = rows or ["判定なし"]
    return " ".join(rows) if target == "text" else rows


def _general_facts(value):
    """Oracle-side fact extraction: table-driven, independent of the
    learner-side prose parser in eva/general_world.py.

    Intermediate answer lines from a previous document act are read
    back as a fact table with the same shapes the learner side reads
    (summarized fact, missing line, contradiction line, extracted
    field, comparison verdict, derived fact), computed here by
    separate code so the two implementations must agree.  The
    open-learning families (table/state_action/dialogue/
    procedure_record/record) emit fact lines, so their intermediate
    lines read back through the summarized-fact shape; their
    report-nothing sentinels carry no fact.
    """
    docs = value if isinstance(value, list) else [value]
    patterns = [
        (re.compile(r"([^\s、。]+)の([^\s、。]+)は([^\s、。]+)である。"),
         (0, 1, 2)),
        (re.compile(r"([^\s、。]+)について、([^\s、。]+)では"
                    r"([^\s、。]+)と報告されている。"), (1, 0, 2)),
        (re.compile(r"記録では([^\s、。]+)の([^\s、。]+)が"
                    r"([^\s、。]+)となっている。"), (0, 1, 2)),
    ]
    rows = []
    for index, doc in enumerate(docs):
        prose = []
        for pattern, order in patterns:
            for hit in pattern.finditer(str(doc)):
                groups = hit.groups()
                prose.append((index, groups[order[0]],
                              groups[order[1]], groups[order[2]]))
        if prose:
            rows.extend(prose)
            continue
        line = str(doc).strip()
        if not line or line in (
                "矛盾なし", "不足なし", "該当なし", "条件が無い",
                "導ける事実なし", "質問が無い", "原因が無い",
                "主張が無い", "支持される", "反する", "根拠が無い",
                "根拠なし", "現在か目標が無い", "既に目標",
                "到達できない", "手順が無い", "順序を決められない",
                "履歴が無い", "規則が無い", "制約が無い",
                "条件を満たす案が無い", "文が無い", "事実なし",
                "判定なし", "抽出なし",
                "集計なし", "行動なし", "意図なし", "記録なし"):
            continue
        # Answer lines of the text-input acts and of select, read
        # back as facts exactly as the learner side reads them
        # (separate code, same shapes): a choose verdict, an
        # explain causal chain, a predict value, and below a
        # bare-token step/selected entity.  Without these a chain
        # through such an act is degenerate on both sides and is
        # never supplied.
        match = re.fullmatch(
            r"費用(-?\d+(?:\.\d+)?)、効果(-?\d+(?:\.\d+)?)", line)
        if match:
            rows.append((index, "選定案", "費用", match.group(1)))
            rows.append((index, "選定案", "効果", match.group(2)))
            continue
        if "→" in line and not re.search(r"[\s、。]", line):
            parts = [part for part in line.split("→") if part]
            if len(parts) >= 2:
                rows.extend((index, effect, "原因", cause)
                            for cause, effect
                            in zip(parts, parts[1:]))
                rows.append((index, parts[-1], "根源", parts[0]))
                rows.append((index, parts[0], "根源", parts[0]))
                continue
        if re.fullmatch(r"-?\d+(?:\.\d+)?", line):
            rows.append((index, "予測", "値", line))
            continue
        match = re.fullmatch(r"([^\s、。：:]+)の([^\s、。：:]+): (.+)",
                             line)
        if match:
            rows.extend((index, match.group(1), match.group(2), value)
                        for value in match.group(3).split("≠") if value)
            continue
        match = re.fullmatch(r"(\d+):([^\s=|]+)=([^\s=|]+)", line)
        if match:
            rows.append((index, match.group(2), "値", match.group(3)))
            rows.append((index, match.group(2),
                         f"資料{match.group(1)}", match.group(3)))
            continue
        match = re.fullmatch(r"([^\s=|]+)=(一致|分岐)", line)
        if match:
            rows.append((index, match.group(1), "判定",
                         match.group(2)))
            continue
        match = re.fullmatch(
            r"([^\s、。：:]+)の([^\s、。：:]+)は([^\s、。：（]+)"
            r"(?:（資料\d+）)?", line)
        if match:
            rows.append((index, match.group(1), match.group(2),
                         match.group(3)))
            continue
        match = re.fullmatch(r"([^\s、。]+)に([^\s、。]+)が無い", line)
        if match:
            rows.append((index, match.group(1), "不足",
                         match.group(2)))
            continue
        match = re.fullmatch(r"([^\s、。]+)（([^\s、。]+)から）", line)
        if match:
            # Derived line read from both ends, as the learner
            # side reads it: conclusion's 根拠 and premise's 帰結.
            rows.append((index, match.group(1), "根拠",
                         match.group(2)))
            rows.append((index, match.group(2), "帰結",
                         match.group(1)))
            continue
        if re.fullmatch(r"[^\s、。：:=|]+", line):
            # Bare-token answer line (plan/procedure step, selected
            # entity, chosen案): position is the decided order and
            # being listed is the selection verdict.
            name = line[1:] if line.startswith("案") \
                and len(line) > 1 else line
            rows.append((index, name, "順序", str(index + 1)))
            rows.append((index, name, "該当", "有"))
    return rows


def _general_expected(value, family):
    """Second implementation of every general family, computed here from
    the rendered prose by different code than the learner mechanism."""
    text = value if isinstance(value, str) else " ".join(
        str(doc) for doc in value)
    facts = _general_facts(value)
    if family == "claims":
        return sorted({f"{e}の{a}は{v}（資料{i + 1}）"
                       for i, e, a, v in facts}) or ["事実なし"]
    if family == "summarize":
        return sorted({f"{e}の{a}は{v}"
                       for _i, e, a, v in facts}) or ["事実なし"]
    if family == "contradict":
        table = {}
        for _i, e, a, v in facts:
            table.setdefault((e, a), set()).add(v)
        rows = [f"{e}の{a}: {'≠'.join(sorted(vs))}"
                for (e, a), vs in sorted(table.items()) if len(vs) > 1]
        return rows or ["矛盾なし"]
    if family == "missing":
        match = re.search(r"必要な項目は([^。]+)である。", text)
        required = [x.strip() for x in match.group(1).split("、")] \
            if match else []
        present = {}
        for _i, e, a, _v in facts:
            present.setdefault(e, set()).add(a)
        if not required:
            # Question sentence dropped by a previous act: required
            # items are the attributes present in the table itself.
            required = sorted({a for attrs in present.values()
                               for a in attrs})
        rows = [f"{e}に{a}が無い" for e in sorted(present)
                for a in required if a not in present[e]]
        return rows or ["不足なし"]
    if family == "select":
        match = re.search(r"条件は([^\s、。]+)が([^\s、。]+)であること。"
                          r"並び順は([^\s、。]+)の小さい順。", text)
        fields = {}
        counts = {}
        for _i, e, a, v in facts:
            fields.setdefault(e, {})[a] = v
            counts[e] = counts.get(e, 0) + 1
        if not match:
            # Condition dropped by a previous act: select the
            # entities carrying the most entries in the table.
            if not fields:
                return ["条件が無い"]
            most = max(counts.values())
            return sorted(e for e, n in counts.items()
                          if n == most) or ["該当なし"]
        attr, wanted, order_attr = match.groups()
        rows = [e for e, f in fields.items() if f.get(attr) == wanted]
        rows.sort(key=lambda e: (
            float(fields[e][order_attr])
            if re.fullmatch(r"-?\d+(\.\d+)?",
                            fields[e].get(order_attr, ""))
            else float("inf"), e))
        return rows or ["該当なし"]
    if family == "infer":
        known = {m.group(1) for m in re.finditer(
            r"(?:(?<=。)|^)([^\s、。]+)である。", text)
            if "の" not in m.group(1) and "ならば" not in m.group(1)}
        rules = re.findall(r"([^\s、。]+)ならば([^\s、。]+)である。", text)
        known = {k for k in known
                 if not any(k == premise + "ならば" + concl
                            for premise, concl in rules)}
        derived = {}
        frontier = True
        while frontier:
            frontier = False
            for premise, concl in rules:
                if premise in known and concl not in known:
                    known.add(concl)
                    derived[concl] = premise
                    frontier = True
        rows = [f"{fact}（{derived[fact]}から）" for fact in sorted(derived)]
        return rows or ["導ける事実なし"]
    if family == "explain":
        causes = {}
        for cause, effect in re.findall(
                r"([^\s、。]+)が起きると([^\s、。]+)が起きる。", text):
            causes.setdefault(effect, []).append(cause)
        match = re.search(r"質問は([^\s、。]+)の原因である。", text)
        if not match:
            return ["質問が無い"]
        paths, seen = [[match.group(1)]], {match.group(1)}
        while paths:
            path = paths.pop(0)
            ups = sorted(causes.get(path[0], []))
            if not ups:
                return ["→".join(path)] if len(path) > 1 else ["原因が無い"]
            for up in ups:
                if up not in seen:
                    seen.add(up)
                    paths.append([up, *path])
        return ["原因が無い"]
    if family == "verify":
        match = re.search(
            r"主張は([^\s、。]+)の([^\s、。]+)が([^\s、。]+)であること。", text)
        if not match:
            return ["主張が無い"]
        entity, attr, val = match.groups()
        found = [v for _i, e, a, v in facts if e == entity and a == attr]
        if val in found:
            return ["支持される", f"{entity}の{attr}は{val}"]
        if found:
            return ["反する", f"{entity}の{attr}は{found[0]}"]
        return ["根拠が無い", "根拠なし"]
    if family == "plan":
        start = re.search(r"現在は([^\s、。]+)である。", text)
        goal = re.search(r"目標は([^\s、。]+)である。", text)
        if not start or not goal:
            return ["現在か目標が無い"]
        moves = {}
        for name, pre, eff in re.findall(
                r"行動([^\s、。]+)は([^\s、。]+)のときに([^\s、。]+)にする。",
                text):
            moves.setdefault(pre, []).append((name, eff))
        for pre in moves:
            moves[pre].sort()
        queue, seen = [(start.group(1), [])], {start.group(1)}
        while queue:
            state, path = queue.pop(0)
            if state == goal.group(1):
                return path or ["既に目標"]
            for name, eff in moves.get(state, []):
                if eff not in seen:
                    seen.add(eff)
                    queue.append((eff, [*path, name]))
        return ["到達できない"]
    if family == "procedure":
        match = re.search(r"手順は([^。]+)である。", text)
        if not match:
            return ["手順が無い"]
        steps = [x.strip() for x in match.group(1).split("、") if x.strip()]
        needs = {step: set() for step in steps}
        for first, second in re.findall(
                r"([^\s、。]+)は([^\s、。]+)より前に行う。", text):
            if first in needs and second in needs:
                needs[second].add(first)
        out, done = [], set()
        while len(out) < len(steps):
            ready = sorted(s for s in steps
                           if s not in done and needs[s] <= done)
            if not ready:
                return ["順序を決められない"]
            out.append(ready[0])
            done.add(ready[0])
        return out
    if family == "predict":
        history = re.search(r"履歴は([^。]+)である。", text)
        if not history:
            return ["履歴が無い"]
        values = [float(x) for x in
                  re.findall(r"-?\d+(?:\.\d+)?", history.group(1))]
        add = re.search(r"規則は前の値に(-?\d+(?:\.\d+)?)を加えることである。",
                        text)
        mul = re.search(r"規則は前の値を(-?\d+(?:\.\d+)?)倍することである。",
                        text)
        if add:
            nxt = values[-1] + float(add.group(1))
        elif mul:
            nxt = values[-1] * float(mul.group(1))
        else:
            return ["規則が無い"]
        return [str(int(nxt)) if nxt == int(nxt) else str(nxt)]
    if family == "choose":
        limit = re.search(r"制約は費用が(\d+(?:\.\d+)?)以下であること。", text)
        if not limit:
            return ["制約が無い"]
        options = [(name, float(cost), float(effect))
                   for name, cost, effect in re.findall(
                       r"案([^\s、。]+)の費用は(\d+(?:\.\d+)?)、"
                       r"効果は(\d+(?:\.\d+)?)である。", text)
                   if float(cost) <= float(limit.group(1))]
        if not options:
            return ["条件を満たす案が無い"]
        name, cost, effect = sorted(
            options, key=lambda o: (-o[2], o[1], o[0]))[0]
        fmt = lambda n: str(int(n)) if n == int(n) else str(n)
        return [f"案{name}", f"費用{fmt(cost)}、効果{fmt(effect)}"]
    if family == "translate":
        glossary = {}
        match = re.search(r"用語対応は([^。]+)である。", text)
        if match:
            for pair in match.group(1).split("、"):
                hit = re.fullmatch(r"([^\s、。]+)が([^\s、。]+)", pair.strip())
                if hit:
                    glossary[hit.group(1)] = hit.group(2)
        sentence = re.search(r"文は([^。]+)である。", text)
        if not sentence:
            return "文が無い"
        return " ".join(glossary.get(token, token)
                        for token in sentence.group(1).split())
    # Open-learning families: second implementations of the learner
    # mechanisms in eva/general_world.py, computed here from the same
    # rendered prose / intermediate fact table by separate code.
    def num(raw):
        return float(raw) if isinstance(raw, str) and re.fullmatch(
            r"-?\d+(?:\.\d+)?", raw) else None

    def fmt(number):
        return str(int(number)) if number == int(number) else str(number)

    if family == "table":
        per_entity = {}
        for _i, e, a, v in facts:
            per_entity.setdefault(e, {})[a] = v
        categories = {}
        for fields in per_entity.values():
            if "分類" in fields:
                bucket = categories.setdefault(
                    fields["分類"], [0, 0.0, False])
                bucket[0] += 1
                quantity = num(fields.get("数量", ""))
                bucket[1] += quantity or 0.0
                bucket[2] = bucket[2] or quantity is not None
        if categories:
            rows = []
            for category in sorted(categories):
                count, total, seen = categories[category]
                rows.append(f"{category}の件数は{count}")
                if seen:
                    rows.append(f"{category}の合計は{fmt(total)}")
            return rows
        if not facts:
            return ["集計なし"]
        per_attr = {}
        for _i, e, a, v in facts:
            per_attr.setdefault(a, set()).add((e, v))
        rows = []
        for attr in sorted(per_attr):
            entries = per_attr[attr]
            rows.append(f"{attr}の件数は{len(entries)}")
            values = [num(v) for _e, v in entries]
            if all(v is not None for v in values):
                rows.append(f"{attr}の合計は{fmt(sum(values))}")
        return rows
    if family == "state_action":
        current = re.search(r"現在は([^\s、。]+)である。", text)
        goal = re.search(r"目標は([^\s、。]+)である。", text)
        moves = {}
        for name, pre, eff in re.findall(
                r"行動([^\s、。]+)は([^\s、。]+)のときに"
                r"([^\s、。]+)にする。", text):
            moves.setdefault(name, (pre, eff))
        price = {e: num(v) for _i, e, a, v in facts
                 if a == "費用" and num(v) is not None}
        if current and moves:
            here = current.group(1)
            target = goal.group(1) if goal else None
            options = [(name, eff) for name, (pre, eff) in moves.items()
                       if pre == here]
            if not options:
                return ["行動なし"]
            options.sort(key=lambda item: (
                item[1] != target,
                price.get(item[0], float("inf")), item[0]))
            name, eff = options[0]
            rows = [f"{here}の行動は{name}", f"{here}の遷移先は{eff}",
                    f"{here}の費用は"
                    f"{fmt(price[name]) if name in price else '不明'}"]
            for other in sorted(moves):
                rows.append(f"{other}の判定は"
                            f"{'採用' if other == name else '不採用'}")
                rows.append(f"{other}の遷移先は{moves[other][1]}")
                rows.append(
                    f"{other}の費用は"
                    f"{fmt(price[other]) if other in price else '不明'}")
            return rows
        if not facts:
            return ["行動なし"]
        table_rows = {}
        for _i, e, a, v in facts:
            table_rows.setdefault(e, []).append((a, v))
        here = min(table_rows, key=lambda e: (-len(table_rows[e]), e))
        attr, val = min(table_rows[here])
        rows = [f"{here}の行動は{attr}", f"{here}の遷移先は{val}",
                f"{here}の費用は{len(table_rows[here])}"]
        for other in sorted(table_rows):
            _other_attr, other_val = min(table_rows[other])
            rows.append(
                f"{other}の判定は{'採用' if other == here else '不採用'}")
            rows.append(f"{other}の遷移先は{other_val}")
            rows.append(f"{other}の費用は{len(table_rows[other])}")
        return rows
    if family == "dialogue":
        heard = {}
        meaning = {}
        for _i, e, a, v in facts:
            if a == "手がかり":
                heard.setdefault(e, []).append(v)
            elif a == "意図":
                meaning[e] = v
        rows = []
        if heard:
            for utterance in sorted(heard):
                tally = {}
                for cue in heard[utterance]:
                    if cue in meaning:
                        tally.setdefault(meaning[cue], []).append(cue)
                if not tally:
                    rows.append(f"{utterance}の意図は不明")
                    rows.append(
                        f"{utterance}の手がかり数は"
                        f"{len(heard[utterance])}")
                    continue
                intent = min(tally, key=lambda i: (-len(tally[i]), i))
                rows.append(f"{utterance}の意図は{intent}")
                rows.append(f"{utterance}の根拠は{min(tally[intent])}")
                rows.append(
                    f"{utterance}の手がかり数は{len(heard[utterance])}")
            return rows
        if not facts:
            return ["意図なし"]
        per_entity = {}
        for _i, e, a, v in facts:
            per_entity.setdefault(e, []).append((a, v))
        for entity in sorted(per_entity):
            tally = {}
            for _a, v in per_entity[entity]:
                tally[v] = tally.get(v, 0) + 1
            intent = min(tally, key=lambda v: (-tally[v], v))
            root = min(a for a, v in per_entity[entity] if v == intent)
            rows.append(f"{entity}の意図は{intent}")
            rows.append(f"{entity}の根拠は{root}")
            rows.append(f"{entity}の手がかり数は{len(per_entity[entity])}")
        return rows
    if family == "procedure_record":
        status_of = {}
        stamp_of = {}
        for _i, e, a, v in facts:
            if a == "記録":
                status_of[e] = v
            elif a == "時刻" and num(v) is not None:
                stamp_of[e] = num(v)
        match = re.search(r"手順は([^。]+)である。", text)
        rows = []
        if match:
            steps = [x.strip() for x in match.group(1).split("、")
                     if x.strip()]
            for position, step in enumerate(steps):
                status = status_of.get(step, "未了")
                earlier = steps[:position]
                if status != "完了":
                    verdict = "未了"
                elif any(status_of.get(x) != "完了" for x in earlier) \
                        or (step in stamp_of and any(
                            stamp_of.get(x, float("-inf"))
                            > stamp_of[step] for x in earlier)):
                    verdict = "順序違反"
                else:
                    verdict = "順序通り"
                rows.append(f"{step}の順序は{position + 1}")
                rows.append(f"{step}の状態は{status}")
                if step in stamp_of:
                    rows.append(f"{step}の時刻は{fmt(stamp_of[step])}")
                rows.append(f"{step}の判定は{verdict}")
            return rows or ["記録なし"]
        if not facts:
            return ["記録なし"]
        per_entity = {}
        for _i, e, a, v in facts:
            per_entity.setdefault(e, {})[a] = v

        def rank(entity):
            declared = num(per_entity[entity].get("順序", ""))
            return (declared if declared is not None
                    else float("inf"), entity)

        for position, entity in enumerate(sorted(per_entity, key=rank)):
            status = per_entity[entity].get("状態", "完了")
            declared = num(per_entity[entity].get("順序", ""))
            if status != "完了":
                verdict = "未了"
            elif declared is not None and declared != position + 1:
                verdict = "順序違反"
            else:
                verdict = "順序通り"
            rows.append(f"{entity}の順序は{position + 1}")
            rows.append(f"{entity}の状態は{status}")
            stamp = num(per_entity[entity].get("時刻", ""))
            if stamp is not None:
                rows.append(f"{entity}の時刻は{fmt(stamp)}")
            rows.append(f"{entity}の判定は{verdict}")
        return rows
    if family == "record":
        docs = value if isinstance(value, list) else [value]
        order_of = []
        for doc in docs:
            hit = re.search(r"記録順は(\d+)である。", str(doc))
            order_of.append(int(hit.group(1)) if hit else None)
        latest = {}
        for index, e, a, v in facts:
            sequence = order_of[index] \
                if index < len(order_of) and order_of[index] is not None \
                else index
            stamp = (sequence, index)
            if (e, a) not in latest or stamp >= latest[(e, a)][0]:
                latest[(e, a)] = (stamp, v)
        rows = [f"{e}の{a}は{latest[(e, a)][1]}"
                for e, a in sorted(latest)]
        return rows or ["記録なし"]
    raise ValueError("unsupported_reference")


def _chain_stage_expected(value, act):
    """Oracle answer for one document act in a chain."""
    if act in ("compare", "extract"):
        return _research_expected(value, act, "texts")
    return _general_expected(value, act)


def reference(value, reference_id="ascii-trim-lower/1", _internal=False):
    from eva.cognition.criterion_general import (
        chain_acts, chain_nondegenerate, general_family, is_general)
    acts = chain_acts(reference_id)
    if acts:
        # Two-step document material: the first act's answer lines
        # are the second act's only input.  Answers are computed
        # stage by stage by the learner mechanism and by the oracle
        # implementations above; the two must agree, and a chain one
        # act alone reproduces is not supplied as a composite.
        from eva.dsl import OPERATIONS, typecheck
        if not chain_nondegenerate(acts):
            raise ValueError("unsupported_reference")
        triple = reference_triple(reference_id)
        _criterion, source, target = triple
        if not typecheck(value, source):
            raise ValueError("method_input_type")
        if not _internal:
            if acts[0] in ("compare", "extract"):
                from eva.cognition.daily_wire_exposure import \
                    research_atoms
                # The report-nothing world supply plants for every
                # first act (one prose document stating silence):
                # extract answers 抽出なし and compare 判定なし on
                # it, and its planted token is exposure-tracked by
                # the general atom reader.  Without recognising
                # that one shape here, a compare/extract-first
                # chain could never reach the sentinel answer the
                # rich shape probe counts as reachable, however
                # the labelled documents varied.  Any other prose
                # input stays out of scope.
                report_nothing = (
                    isinstance(value, list) and len(value) == 1
                    and isinstance(value[0], str)
                    and re.fullmatch(
                        r"[A-Za-z][A-Za-z0-9-]{5,59}は沈黙である。",
                        value[0]) is not None)
                if research_atoms(value) is None \
                        and not report_nothing:
                    raise ValueError("out_of_reference_scope")
            else:
                from eva.cognition.daily_wire_exposure import \
                    general_atoms
                if general_atoms(value) is None:
                    raise ValueError("out_of_reference_scope")
        learner = value
        for act in acts:
            if act in ("compare", "extract"):
                from eva.cognition.criterion_research import research_op
                op = research_op(act, "texts", "texts")
            else:
                op = f"general_{act}"
            learner = OPERATIONS[op](learner)
        expected = value
        for act in acts:
            expected = _chain_stage_expected(expected, act)
        if not typecheck(expected, target) \
                or canonical(learner) != canonical(expected):
            raise ValueError("inconsistent_reference_calculation")
        return expected
    if is_general(reference_id):
        # General non-taste task on an unseen prose world.  Answers are
        # computed by two independent implementations (the learner-side
        # mechanism op and the oracle above) and must agree.
        from eva.dsl import execute, node, typecheck
        family = general_family(reference_id)
        triple = reference_triple(reference_id)
        if family is None or triple is None:
            raise ValueError("unsupported_reference")
        _criterion, source, target = triple
        if not typecheck(value, source):
            raise ValueError("method_input_type")
        if not _internal:
            from eva.cognition.daily_wire_exposure import general_atoms
            if general_atoms(value) is None:
                raise ValueError("out_of_reference_scope")
        answer, _ = execute(
            {"input_type": source, "output_type": target,
             "ast": node(f"general_{family}", target,
                         node("input", source))}, value)
        expected = _general_expected(value, family)
        if not typecheck(answer, target) \
                or canonical(answer) != canonical(expected):
            raise ValueError("inconsistent_reference_calculation")
        return expected
    from eva.cognition.criterion_research import (
        is_research, research_op, research_triple)
    if is_research(reference_id):
        # Research extraction/comparison on unseen synthetic documents.
        # Answers are computed here by two independent implementations
        # (the DSL op and the regex oracle above) and must agree; no
        # learner-supplied answer, example, or original-paper content
        # participates.
        from eva.dsl import execute, node, typecheck
        triple = research_triple(reference_id)
        if triple is None:
            raise ValueError("unsupported_reference")
        _criterion, source, target = triple
        kind = reference_id.rsplit(":", 1)[1]
        if not typecheck(value, source):
            raise ValueError("method_input_type")
        if not _internal:
            from eva.cognition.daily_wire_exposure import research_atoms
            if research_atoms(value) is None:
                raise ValueError("out_of_reference_scope")
        # The op is chosen by the (act, source, target) form from the
        # one shared table.  Choosing by source alone picked the
        # text->texts op for a text>text task, the DSL type check
        # then failed on every cycle, and the request waited in
        # silence.  A form with no op is a stable, named failure.
        op = research_op(kind, source, target)
        if op is None:
            raise ValueError(
                f"unsupported_reference_form:{kind}:{source}>{target}")
        answer, _ = execute(
            {"input_type": source, "output_type": target,
             "ast": node(op, target, node("input", source))}, value)
        expected = _research_expected(value, kind, target)
        if not typecheck(answer, target) or canonical(answer) != canonical(expected):
            raise ValueError("inconsistent_reference_calculation")
        return expected
    from eva.cognition.criterion_spec import is_spec
    if is_spec(reference_id):
        # Authored kind: the expression defines the task; answers are
        # computed here by two independent implementations (the DSL
        # interpreter and the spec interpreter) and must agree.  No
        # learner-supplied answer or example participates.
        from eva.cognition.criterion_spec import (
            spec_answer, spec_dsl_program, spec_nondegenerate)
        from eva.dsl import execute, typecheck
        program = spec_dsl_program(reference_id)
        if program is None or not spec_nondegenerate(reference_id):
            raise ValueError("unsupported_reference")
        if not typecheck(value, program["input_type"]):
            raise ValueError("method_input_type")
        if not _internal:
            from eva.cognition.daily_wire_exposure import typed_atoms
            if program["input_type"] == "text" and (
                    len(value) > 96 or not RECORD.fullmatch(value)):
                raise ValueError("out_of_reference_scope")
            if program["input_type"] in ("nums", "texts") and not value:
                raise ValueError("out_of_reference_scope")
            typed_atoms(value)
        answer, _ = execute(program, value)
        expected = spec_answer(reference_id, value)
        if not typecheck(answer, program["output_type"]) \
                or canonical(answer) != canonical(expected):
            raise ValueError("inconsistent_reference_calculation")
        return expected
    if isinstance(reference_id, str) and reference_id.startswith(COMPOSE_PREFIX):
        steps = reference_id[len(COMPOSE_PREFIX):].split("+")
        if not _chain_ok(steps):
            raise ValueError("unsupported_reference")
        return _apply_steps(value, steps)
    if reference_id in METHODS:
        return method_answer(reference_id,value,_internal=_internal)
    if reference_id in TYPED:
        from eva.dsl import SIGNATURES, execute, typecheck
        if type(value) is not str or (not _internal and
                (len(value)>96 or not RECORD.fullmatch(value))):
            raise ValueError("out_of_reference_scope")
        _,source,target,steps=TYPED[reference_id]
        node={"op":"input","type":source}
        for name in steps:
            args,output=SIGNATURES[name]
            if args!=(node["type"],):
                raise ValueError("reference_type_changed")
            node={"op":name,"type":output,"args":[node]}
        result,_=execute({"input_type":source,"output_type":target,"ast":node},value)
        # General semantics; on the single-token input scope these agree
        # with the earlier space-removal spelling, and they stay correct
        # for derived intermediate text in a composition.
        expected={"dsl-strip/1":value.strip(),"dsl-lower/1":value.lower(),
            "dsl-strip-length/1":len(value.strip()),"dsl-raw-length/1":len(value),
            "dsl-split/1":value.split(),
            "dsl-lower-split/1":value.lower().split()}[reference_id]
        if not typecheck(result,target) or canonical(expected)!=canonical(result):
            raise ValueError("inconsistent_reference_calculation")
        return expected
    if reference_id == "ascii-identifier-length/1":
        # The journal covers a whole standalone ASCII field, not substrings,
        # arbitrary Unicode, or a concatenation of several fields.
        if not isinstance(value, str) or (not _internal
                and not IDENTIFIER.fullmatch(value)):
            raise ValueError("out_of_reference_scope")
        expected = len(value)
        if expected != sum(1 for _ in value.encode("ascii")):
            raise ValueError("inconsistent_reference_calculation")
        return expected
    if reference_id != "ascii-trim-lower/1":
        raise ValueError("unsupported_reference")
    if not isinstance(value, str) or (not _internal and
            (len(value) > 96 or not RECORD.fullmatch(value))):
        raise ValueError("out_of_reference_scope")
    # A second implementation spells out the finite ASCII reference.
    expected = value.strip().lower()
    chars = [chr(ord(c) + 32) if "A" <= c <= "Z" else c
             for c in value.strip()]
    if expected != "".join(chars):
        raise ValueError("inconsistent_reference_calculation")
    return expected


def exposed(raw,wire,exposure):
    if type(raw)==str:return literal(raw) in wire
    from eva.cognition.daily_wire_exposure import typed_atoms
    return exposure.get("typed_capture")!="bounded-atoms/1" or bool(typed_atoms(raw)&wire)

def _criterion_matches(policy, request):
    """Policy criterion equals the requested wording or its canonical form.

    The mapping is re-derived here from the original wording; a canonical
    string that the mapper does not reproduce from the original (or from
    the operation wording) does not match.
    """
    from eva.cognition.criterion_paraphrase import (
        canonicalize_criterion, criteria_equivalent)
    from eva.cognition.criterion_spec import is_spec, spec_from_wording
    triples = tuple(REFERENCES.values())
    task = request["task"]
    from eva.cognition.criterion_research import (
        is_research, research_from_wording)
    if is_research(policy.get("reference")):
        # Re-derive the research kind from the original wording; a kind
        # the extraction does not reproduce does not match.
        for criterion, operation in (
                (task.get("criterion_original"), task.get("operation")),
                (task.get("criterion"), task.get("operation"))):
            derived, _status = research_from_wording(
                criterion, operation,
                task["input_type"], task["output_type"])
            if derived == policy["reference"]:
                return True
        return False
    from eva.cognition.criterion_general import (
        general_from_wording, is_general)
    if is_general(policy.get("reference")):
        # Re-derive the general family from the original wording; a
        # family the wording does not reproduce does not match.
        for criterion, operation in (
                (task.get("criterion_original"), task.get("operation")),
                (task.get("criterion"), task.get("operation"))):
            derived, _status = general_from_wording(
                criterion, operation,
                task["input_type"], task["output_type"])
            if derived == policy["reference"]:
                return True
        return False
    if is_spec(policy["criterion"]):
        # Re-derive the authored spec from the original wording (or the
        # operation wording); a spec the extraction does not reproduce
        # does not match.
        for wording in (task.get("criterion_original"),
                        task.get("criterion"), task.get("operation")):
            canonical, _status = spec_from_wording(
                wording, task["input_type"], task["output_type"])
            if canonical == policy["criterion"]:
                return True
        return False
    if criteria_equivalent(policy["criterion"], task["criterion"],
                           task["input_type"], task["output_type"], triples):
        return True
    canonical, _status = canonicalize_criterion(
        task.get("operation"), task["input_type"], task["output_type"],
        triples)
    return canonical == policy["criterion"]

def prepare(root, policy_path, pin, request):
    policy, policy_digest = bounded_json(policy_path, 32_000)
    if not HEX.fullmatch(pin) or policy_digest != pin:
        raise ValueError("evaluator_policy_digest_mismatch")
    reference_id = policy.get("reference")
    if (policy.get("format") != "eva-daily-material-author-policy/1" or
            type(reference_id) is not str or
            tuple(policy.get(field) for field in FIELDS[1:]) !=
            reference_triple(reference_id)):
        raise ValueError("unsupported_reference")
    if (request.get("state") != "requires_independent_review" or
            not HEX.fullmatch(request["request"]) or
            any(policy[key] != request["task"][key]
                for key in ("dataset", "input_type", "output_type")) or
            not _criterion_matches(policy, request) or
            sorted(set(policy["research_sources"])) != request["research_sources"] or
            policy.get("signal_anchor") != request.get("signal_anchor") or
            bool(request["research_sources"]) == bool(request.get("signal_anchor")) or
            not all(HEX.fullmatch(item) for item in request["research_sources"])):
        raise ValueError("request_outside_approved_scope")

    exposure, exposure_sha = exact(root, policy["exposure_inventory"])
    if (exposure.get("format") != FORMAT or
            exposure.get("identity") != request["identity"] or
            request["request"] not in exposure["requests"] or
            type(exposure["calls"]) is not int or exposure["calls"] < 1 or
            not HEX.fullmatch(exposure["head"]) or
            not isinstance(exposure["seen"], list) or
            not all(HEX.fullmatch(item) for item in exposure["seen"]) or
            not isinstance(exposure["literal_fields"], list) or
            not 1 <= len(exposure["literal_fields"]) <= MAX_TOKENS or
            not all(HEX.fullmatch(item) for item in exposure["literal_fields"])):
        raise ValueError("unbound_exposure_inventory")
    seen, wire = set(exposure["seen"]), set(exposure["literal_fields"])
    material, origins, records, occupied = {}, {}, {}, set()
    spec = {key: policy[key] for key in (*FIELDS, "context")}
    # The comparison split, when the domain generated one, is a
    # fourth blind unseen split: same checks as holdout (distinct
    # origin, disjoint inputs, exposure screening, recomputed
    # answers), carried beside the material so the learner-side
    # attribution can replay acquisition with and without the
    # prior skill on identical unseen cases.  It is labelled
    # "holdout" in its table, as the receiver requires.
    splits = (*SPLITS, "comparison") if "comparison" in (
        policy.get("records") or {}) else SPLITS
    for split in splits:
        data, file_sha = exact(root, policy["records"][split])
        origin = data["origin"]
        if (data.get("format") != "eva-daily-evaluator-records/1" or data.get("split") != split or
                not isinstance(origin, str) or not 8 <= len(origin.strip()) <= 230 or
                origin.strip().casefold() in {x.strip().casefold() for x in origins.values()} or
                not isinstance(data["inputs"], list) or not 1 <= len(data["inputs"]) <= 24):
            raise ValueError("invalid_evaluator_source")
        rows = []
        for raw in data["inputs"]:
            expected = reference(raw, reference_id)
            fingerprint = digest(input_signature(raw))
            if fingerprint in occupied or (split != "training" and (fingerprint in seen or exposed(raw,wire,exposure))):
                raise ValueError("input_overlap_or_exposure")
            occupied.add(fingerprint)
            rows.append([raw] if split == "replay" else [raw, expected])
        table = {"format": "eva-observed-examples/1", "schema": spec,
                 "split": "holdout" if split == "comparison" else split,
                 "rows": rows}
        if not parse_table(canonical(table)):
            raise ValueError("material_schema_invalid")
        origins[split], records[split], material[split] = origin, file_sha, table
    Task(policy_digest, spec["criterion"], spec["input_type"], spec["output_type"],
         material["training"]["rows"], material["holdout"]["rows"]).validate()
    comparison = None
    if "comparison" in material:
        comparison = {"data": material.pop("comparison"),
                      "provenance": origins.pop("comparison")}
    item = {"research_anchors": request["research_sources"], "provenance": origins,
            **({"comparison": comparison} if comparison else {}),
            **({"signal_anchor": request["signal_anchor"]}
               if request.get("signal_anchor") else {}),
            "non_exposure_attested": False, "exposure_check": CHECK, "material": material}
    receipt = {"request": request["request"], "policy_sha256": policy_digest,
               "exposure_inventory_sha256": exposure_sha, "source_sha256": records, "state": "unsigned",
               "rows": {**{key: len(table["rows"])
                           for key, table in material.items()},
                        **({"comparison": len(comparison["data"]["rows"])}
                           if comparison else {})},
               "candidate_sha256": hashlib.sha256(canonical(item).encode()).hexdigest()}
    return item, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("policy", "queue", "records", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--policy-sha256", required=True)
    parser.add_argument("--request", required=True)
    args = parser.parse_args()
    try:
        records = args.records.resolve(strict=True)
        # An evaluator-only new output folder is required; never overwrite a pool.
        out = args.output.resolve()
        if out.exists() or out.is_relative_to(args.queue.resolve().parent):
            raise ValueError("output_must_be_new_and_separate_from_queue")
        queue, _ = bounded_json(args.queue, 650_000)
        if queue.get("format") != "eva-independent-daily-review-queue/1":
            raise ValueError("review_queue_format")
        matching = [row for row in queue["requests"] if row.get("request") == args.request]
        if len(matching) != 1:
            raise ValueError("review_request_not_unique")
        item, receipt = prepare(records, args.policy, args.policy_sha256, matching[0])
        out.mkdir(exist_ok=False)
        # Write exact canonical bytes for the existing catalogue hash check.
        (out / "candidate.dataset.json").write_bytes(canonical(item).encode())
        publish(out / "author-receipt.json", receipt)
        print(json.dumps(receipt, ensure_ascii=True), flush=True)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print("DAILY_MATERIAL_AUTHOR_REFUSED " + (str(exc) if type(exc) is ValueError else type(exc).__name__),
              file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
