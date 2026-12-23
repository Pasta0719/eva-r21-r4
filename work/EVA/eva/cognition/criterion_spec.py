"""Authored task specifications for kinds outside the enumerated catalogue.

A learning task whose meaning is not one of the pre-approved kinds (or a
composition / paraphrase of them) can still be supplied when its meaning
is stated as a bounded, typed expression in this small notation, e.g.
``spec/1:num>bool:eq(mod(x,2),0)`` ("is the number even").  The notation
is a mechanism, not a conclusion: which task to state, and whether to
state one at all, stays with EVA.  The independent side re-parses the
expression, type-checks it, probes it for degeneracy, computes answers
with two independent implementations (the DSL interpreter and the
interpreter below), generates unseen inputs, and still requires the
separate reviewer signature before anything is issued.  No answer,
example, or program supplied by the learner is trusted: the expression
only *defines* the task, exactly as a criterion string does, and every
answer is computed operator-side.

Bounds that keep this from becoming a criteria relaxation:

- At most ``MAX_NODES`` nodes, depth ``MAX_DEPTH``, a handful of bounded
  constants, no skill calls, no lookup tables, no free text beyond a
  short identifier constant (for graph neighbour lookup).
- The expression must use the input, must not be the identity or a
  constant, and must produce varying, computable outputs on probe
  inputs drawn from the generated-input distribution (both outcomes
  for a boolean task).
- A handful of common new meanings stated in plain words (even/odd,
  divisible by K, remainder, counts/sums/filters over a list, upper
  case, reversed text/list, longest/shortest string) are extracted
  deterministically into the same notation.  Anything else must be
  stated in the notation itself or it stays held with its reason.
"""
from __future__ import annotations

import math
import re
import statistics
import unicodedata

SPEC_PREFIX = "spec/1:"
GRAMMAR_ID = "spec/1"
MAX_NODES = 31
MAX_DEPTH = 9
MAX_CONSTANTS = 8
MAX_CONSTANT = 99999
TYPES = ("num", "bool", "text", "nums", "texts", "graph")

SIGNATURES = {
    "add": (("num", "num"), "num"), "sub": (("num", "num"), "num"),
    "mul": (("num", "num"), "num"), "div": (("num", "num"), "num"),
    "mod": (("num", "num"), "num"),
    "abs": (("num",), "num"), "sqrt": (("num",), "num"),
    "clip01": (("num",), "num"),
    "lt": (("num", "num"), "bool"), "eq": (("num", "num"), "bool"),
    "text_lt": (("text", "text"), "bool"),
    "and": (("bool", "bool"), "bool"), "or": (("bool", "bool"), "bool"),
    "not": (("bool",), "bool"),
    "lower": (("text",), "text"), "upper": (("text",), "text"),
    "strip": (("text",), "text"), "reverse_text": (("text",), "text"),
    "first_char": (("text",), "text"), "last_char": (("text",), "text"),
    "concat": (("text", "text"), "text"), "split": (("text",), "texts"),
    "text_len": (("text",), "num"), "list_len": (("texts",), "num"),
    "sum": (("nums",), "num"), "mean": (("nums",), "num"),
    "median": (("nums",), "num"), "stdev": (("nums",), "num"),
    "min": (("nums",), "num"), "max": (("nums",), "num"),
    "first": (("nums",), "num"), "last": (("nums",), "num"),
    "reverse": (("nums",), "nums"), "sort": (("nums",), "nums"),
    "reverse_texts": (("texts",), "texts"),
    "sort_texts": (("texts",), "texts"),
    "first_text": (("texts",), "text"), "last_text": (("texts",), "text"),
    "append_num": (("nums", "num"), "nums"),
    "append_text": (("texts", "text"), "texts"),
    "norm": (("nums",), "num"), "dot": (("nums", "nums"), "num"),
    "pearson": (("nums", "nums"), "num"),
    "neighbors": (("graph", "text"), "texts"),
}

_TOKEN = re.compile(
    r"\s*(?:(?P<name>[a-z_][a-z0-9_]*)|(?P<int>-?[0-9]+)"
    r"|(?P<str>'[A-Za-z0-9-]{1,20}')|(?P<punct>[(),])|(?P<empty>\[\]))")


class _ParseError(ValueError):
    pass


def _tokenize(text):
    tokens, pos = [], 0
    while pos < len(text):
        match = _TOKEN.match(text, pos)
        if not match or match.end() == pos:
            raise _ParseError("spec_token")
        pos = match.end()
        kind = match.lastgroup
        tokens.append((kind, match.group(kind)))
    tokens.append(("end", ""))
    return tokens


def _parse_expr(tokens, index, depth):
    if depth > MAX_DEPTH:
        raise _ParseError("spec_depth")
    kind, value = tokens[index]
    if kind == "int":
        number = int(value)
        if abs(number) > MAX_CONSTANT:
            raise _ParseError("spec_constant")
        return ("const", number), index + 1
    if kind == "str":
        return ("const", value[1:-1]), index + 1
    if kind == "empty":
        return ("empty",), index + 1
    if kind != "name":
        raise _ParseError("spec_atom")
    if value in ("x", "item", "acc"):
        return (value,), index + 1
    if value in ("true", "false"):
        return ("const", value == "true"), index + 1
    if tokens[index + 1] != ("punct", "("):
        raise _ParseError("spec_call")
    args, index = [], index + 2
    if tokens[index] != ("punct", ")"):
        while True:
            arg, index = _parse_expr(tokens, index, depth + 1)
            args.append(arg)
            if tokens[index] == ("punct", ","):
                index += 1
                continue
            break
    if tokens[index] != ("punct", ")"):
        raise _ParseError("spec_close")
    return ("call", value, tuple(args)), index + 1


def _render(node):
    if node[0] in ("x", "item", "acc"):
        return node[0]
    if node[0] == "empty":
        return "[]"
    if node[0] == "const":
        value = node[1]
        if type(value) is bool:
            return "true" if value else "false"
        if isinstance(value, str):
            return "'" + value + "'"
        return str(value)
    return node[1] + "(" + ",".join(_render(arg) for arg in node[2]) + ")"


def _count(node):
    if node[0] == "call":
        return 1 + sum(_count(arg) for arg in node[2])
    return 1


def _uses(node, name):
    if node[0] == name:
        return True
    return node[0] == "call" and any(_uses(arg, name) for arg in node[2])


def _constants(node):
    if node[0] == "const":
        return 1
    if node[0] == "call":
        return sum(_constants(arg) for arg in node[2])
    return 0


def _infer(node, source, locals_):
    """Result type of a spec node, or None when ill-typed."""
    kind = node[0]
    if kind == "x":
        return source
    if kind in ("item", "acc"):
        return locals_.get(kind)
    if kind == "empty":
        return "empty"
    if kind == "const":
        value = node[1]
        return "bool" if type(value) is bool else \
            "text" if isinstance(value, str) else "num"
    op, args = node[1], node[2]
    if op == "if" and len(args) == 3:
        cond = _infer(args[0], source, locals_)
        left = _infer(args[1], source, locals_)
        right = _infer(args[2], source, locals_)
        if cond != "bool":
            return None
        if left == "empty" and right in ("nums", "texts"):
            return right
        if right == "empty" and left in ("nums", "texts"):
            return left
        return left if left == right and left != "empty" else None
    if op == "map" and len(args) == 2:
        listed = _infer(args[0], source, locals_)
        if listed not in ("nums", "texts"):
            return None
        inner = {"item": listed[:-1]}
        element = _infer(args[1], source, inner)
        if element not in ("num", "text"):
            return None
        return element + "s"
    if op == "fold" and len(args) == 3:
        listed = _infer(args[0], source, locals_)
        if listed not in ("nums", "texts"):
            return None
        init = _infer(args[1], source, locals_)
        if init == "empty":
            for candidate in ("nums", "texts"):
                inner = {"item": listed[:-1], "acc": candidate}
                if _infer(args[2], source, inner) == candidate:
                    return candidate
            return None
        if init is None:
            return None
        inner = {"item": listed[:-1], "acc": init}
        return init if _infer(args[2], source, inner) == init else None
    signature = SIGNATURES.get(op)
    if signature is None or len(args) != len(signature[0]):
        return None
    for arg, expected in zip(args, signature[0]):
        if _infer(arg, source, locals_) != expected:
            return None
    return signature[1]


def _parse_canonical(text):
    """(source, target, node) for a canonical spec string, or None."""
    if not isinstance(text, str) or not text.startswith(SPEC_PREFIX) \
            or len(text) > 160:
        return None
    body = text[len(SPEC_PREFIX):]
    match = re.fullmatch(
        r"(num|bool|text|nums|texts|graph)>(num|bool|text|nums|texts|graph):(.+)",
        body)
    if not match:
        return None
    source, target, expr = match.groups()
    if source == "bool":
        return None
    try:
        tokens = _tokenize(expr)
        node, index = _parse_expr(tokens, 0, 0)
    except _ParseError:
        return None
    if index != len(tokens) - 1:
        return None
    if _count(node) > MAX_NODES or _constants(node) > MAX_CONSTANTS:
        return None
    if not _uses(node, "x") or node[0] == "x":
        return None
    if _infer(node, source, {}) != target:
        return None
    if _render(node) != expr:
        return None
    return source, target, node


def canonical_spec(expr, source, target):
    """Canonical spec string for an expression, or None when invalid."""
    if not isinstance(expr, str) or source not in TYPES or target not in TYPES:
        return None
    text = f"{SPEC_PREFIX}{source}>{target}:{expr.strip()}"
    if _parse_canonical(text) is None or not spec_nondegenerate(text):
        return None
    return text


def spec_triple(text):
    """(criterion, source, target) for a canonical spec, or None."""
    parsed = _parse_canonical(text)
    if parsed is None:
        return None
    return text, parsed[0], parsed[1]


def is_spec(text):
    return isinstance(text, str) and text.startswith(SPEC_PREFIX)


_PROBES = {
    "num": [10000, 10001, -10002, 12347, -23456, 30001, -30003, 99999,
            -99998, 54321, -54320, 70007],
    "nums": [[10000, 10001], [12345, -23456, 30000],
             [-11111, 22222, -33333, 44444],
             [98765, -87654, 76543, -65432, 54321],
             [-13579, 24680, -35791, 46802, -57913, 68024],
             [10002, 20004, 30006], [10001, 20003, 30005, 40007]],
    "text": ["  AbC-12345  ", "z9x8y7w6v5u4", " QwErTy-99 ",
             "a1b2c3d4e5f6g7h8", "  Zx9Yw8  ", "MnBvCx-1234567"],
    "texts": [["AbC-123", "z9x8y7"], ["QwErTy", "aSdF-99", "ZxCvBn123"],
              ["a1b2", "C3d4E5", "f6G7h8I9", "J0k1"],
              ["LongerToken99", "x9", "Mid-Token7", "q", "AnotherOne88"]],
    "graph": [{"root": ["NodeA-1", "b2"]},
              {"root": ["x9Y8", "YyZz-9999", "LongerNode333"]},
              {"root": ["a1", "B2c3", "d4E5f6", "G7h8I9j0"]}],
}


def spec_nondegenerate(text):
    """Varying, computable outputs on generated-distribution probes."""
    parsed = _parse_canonical(text)
    if parsed is None:
        return False
    source, target, _node = parsed
    # Equality against one large constant is a lookup, not a task the
    # generated distribution can evaluate (the true case essentially
    # never occurs); identity-on-the-distribution is not a new kind.
    node = parsed[2]
    if node[0] == "call" and node[1] == "eq":
        for arg in node[2]:
            if arg[0] == "const" and type(arg[1]) is int \
                    and abs(arg[1]) >= 1000:
                return False
    outputs = set()
    identity = True
    for value in _PROBES[source]:
        try:
            answer = spec_answer(text, value)
        except (ValueError, TypeError, KeyError, ArithmeticError):
            return False
        outputs.add(repr(answer))
        if answer != value:
            identity = False
    if identity:
        return False
    if target == "bool":
        return outputs == {"True", "False"}
    return len(outputs) >= 3


def _eval(node, value, env):
    """Independent interpreter: the second implementation of a spec."""
    kind = node[0]
    if kind == "x":
        return value
    if kind in ("item", "acc"):
        return env[kind]
    if kind == "empty":
        return []
    if kind == "const":
        return node[1]
    op, args = node[1], node[2]
    if op == "if":
        return _eval(args[1] if _eval(args[0], value, env) else args[2],
                     value, env)
    if op == "map":
        return [_eval(args[1], value, {"item": item})
                for item in _eval(args[0], value, env)]
    if op == "fold":
        result = _eval(args[1], value, env)
        for item in _eval(args[0], value, env):
            result = _eval(args[2], value, {"item": item, "acc": result})
        return result
    values = [_eval(arg, value, env) for arg in args]
    a = values[0]
    b = values[1] if len(values) > 1 else None
    if op == "add":
        return a + b
    if op == "sub":
        return a - b
    if op == "mul":
        return a * b
    if op == "div":
        return a / b
    if op == "mod":
        return a % b
    if op == "abs":
        return max(a, -a)
    if op == "sqrt":
        return math.sqrt(a)
    if op == "clip01":
        return 0.0 if a < 0 else 1.0 if a > 1 else float(a)
    if op == "lt":
        return a < b
    if op == "eq":
        return a == b
    if op == "text_lt":
        return a < b
    if op == "and":
        return bool(a and b)
    if op == "or":
        return bool(a or b)
    if op == "not":
        return not a
    if op == "lower":
        return a.lower()
    if op == "upper":
        return a.upper()
    if op == "strip":
        return a.strip()
    if op == "reverse_text":
        return a[::-1]
    if op == "first_char":
        return a[:1]
    if op == "last_char":
        return a[-1:]
    if op == "concat":
        return a + b
    if op == "split":
        return a.split()
    if op == "text_len":
        return len(a)
    if op == "list_len":
        return sum(1 for _ in a)
    if op == "sum":
        total = 0
        for item in a:
            total += item
        return total
    if op == "mean":
        return statistics.fmean(a)
    if op == "median":
        return statistics.median(a)
    if op == "stdev":
        return statistics.pstdev(a)
    if op == "min":
        return sorted(a)[0]
    if op == "max":
        return sorted(a)[-1]
    if op == "first":
        return a[0]
    if op == "last":
        return a[-1]
    if op == "reverse":
        return a[::-1]
    if op == "sort":
        return sorted(a)
    if op == "reverse_texts":
        return a[::-1]
    if op == "sort_texts":
        return sorted(a)
    if op == "first_text":
        return a[0]
    if op == "last_text":
        return a[-1]
    if op == "append_num":
        return [*a, b]
    if op == "append_text":
        return [*a, b]
    if op == "norm":
        return math.hypot(*a)
    if op == "dot":
        return sum(p * q for p, q in zip(a, b))
    if op == "pearson":
        return statistics.correlation(a, b)
    if op == "neighbors":
        return list(a.get(b, []))
    raise ValueError("spec_op")


def spec_answer(text, value):
    """Answer by the independent interpreter (not the DSL)."""
    parsed = _parse_canonical(text)
    if parsed is None:
        raise ValueError("unsupported_spec")
    return _eval(parsed[2], value, {})


def _to_dsl(node, source, locals_):
    """Translate a spec node to a DSL AST (the learner-side form)."""
    kind = node[0]
    if kind == "x":
        return {"op": "input", "type": source}
    if kind in ("item", "acc"):
        return {"op": kind, "type": locals_[kind]}
    if kind == "empty":
        return {"op": "const", "type": locals_["empty"], "value": []}
    if kind == "const":
        value = node[1]
        result = "bool" if type(value) is bool else \
            "text" if isinstance(value, str) else "num"
        return {"op": "const", "type": result, "value": value}
    op, args = node[1], node[2]
    if op == "if":
        result = _infer(node, source, locals_)
        branch_locals = dict(locals_, empty=result)
        return {"op": "if", "type": result,
                "args": [_to_dsl(args[0], source, locals_),
                         _to_dsl(args[1], source, branch_locals),
                         _to_dsl(args[2], source, branch_locals)]}
    if op == "map":
        listed = _infer(args[0], source, locals_)
        result = _infer(node, source, locals_)
        inner = {"item": listed[:-1]}
        return {"op": "map", "type": result,
                "args": [_to_dsl(args[0], source, locals_),
                         _to_dsl(args[1], source, inner)]}
    if op == "fold":
        listed = _infer(args[0], source, locals_)
        result = _infer(node, source, locals_)
        inner = {"item": listed[:-1], "acc": result}
        return {"op": "fold", "type": result,
                "args": [_to_dsl(args[0], source, locals_),
                         _to_dsl(args[1], source, dict(locals_, empty=result)),
                         _to_dsl(args[2], source, inner)]}
    return {"op": op, "type": SIGNATURES[op][1],
            "args": [_to_dsl(arg, source, locals_) for arg in args]}


def spec_dsl_program(text):
    """DSL program equivalent to a canonical spec, or None."""
    parsed = _parse_canonical(text)
    if parsed is None:
        return None
    source, target, node = parsed
    return {"input_type": source, "output_type": target,
            "ast": _to_dsl(node, source, {})}


# --- Plain-word extraction for common new meanings -----------------------
_NEGATION = ("ではない", "じゃない", "以外", "しない", "してはいけない",
             "not ", "never")
_FILLER_PREFIX = ("入力された", "入力の", "与えられた数列の", "与えられた",
                  "数列の", "リストの", "文字列の", "数の", "値の", "対象の",
                  "次の", "その", "この")
_FILLER_SUFFIX = ("を求める", "を求めよ", "を計算する", "を計算", "を出す",
                  "を答える", "してください", "して下さい", "すること",
                  "にする", "する", "の値", "こと", "かどうか判定",
                  "か判定", "判定", "かどうか", "か否か", "です", "である",
                  "を数える", "の個数", "はいくつか")
_PUNCT = re.compile(r"[\s　、。・:：;；!！?？「」『』()（）\[\]【】\"'’‘“”]+")
_KANJI_NUM = {"零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6,
              "七": 7, "八": 8, "九": 9, "十": 10}
_NUM = r"(-?[0-9]{1,5}|[零一二三四五六七八九十]{1,2})"


def _normalize(text):
    text = unicodedata.normalize("NFKC", text).strip().casefold()
    return _PUNCT.sub("", text)


def _strip_filler(segment):
    changed = True
    while changed:
        changed = False
        for prefix in _FILLER_PREFIX:
            if segment.startswith(prefix) and len(segment) > len(prefix):
                segment = segment[len(prefix):]
                changed = True
        for suffix in _FILLER_SUFFIX:
            if segment.endswith(suffix) and len(segment) > len(suffix):
                segment = segment[:-len(suffix)]
                changed = True
    return segment


def _number(raw):
    if re.fullmatch(r"-?[0-9]+", raw):
        return int(raw)
    if raw in _KANJI_NUM:
        return _KANJI_NUM[raw]
    if len(raw) == 2 and raw[0] == "十" and raw[1] in _KANJI_NUM:
        return 10 + _KANJI_NUM[raw[1]]
    if len(raw) == 2 and raw[1] == "十" and raw[0] in _KANJI_NUM:
        return _KANJI_NUM[raw[0]] * 10
    return None


_FIXED_WORDING = {
    ("num", "bool"): {
        "偶数": "eq(mod(x,2),0)", "even": "eq(mod(x,2),0)",
        "奇数": "eq(mod(x,2),1)", "odd": "eq(mod(x,2),1)",
    },
    ("num", "num"): {
        "立方": "mul(x,mul(x,x))", "3乗": "mul(x,mul(x,x))",
        "三乗": "mul(x,mul(x,x))", "cube": "mul(x,mul(x,x))",
    },
    ("nums", "num"): {
        "偶数個数": "fold(x,0,if(eq(mod(item,2),0),add(acc,1),acc))",
        "偶数の個数": "fold(x,0,if(eq(mod(item,2),0),add(acc,1),acc))",
        "奇数個数": "fold(x,0,if(eq(mod(item,2),1),add(acc,1),acc))",
        "奇数の個数": "fold(x,0,if(eq(mod(item,2),1),add(acc,1),acc))",
        "偶数合計": "fold(x,0,if(eq(mod(item,2),0),add(acc,item),acc))",
        "偶数の合計": "fold(x,0,if(eq(mod(item,2),0),add(acc,item),acc))",
        "奇数合計": "fold(x,0,if(eq(mod(item,2),1),add(acc,item),acc))",
        "奇数の合計": "fold(x,0,if(eq(mod(item,2),1),add(acc,item),acc))",
    },
    ("nums", "nums"): {
        "偶数のみ": "fold(x,[],if(eq(mod(item,2),0),append_num(acc,item),acc))",
        "偶数だけ": "fold(x,[],if(eq(mod(item,2),0),append_num(acc,item),acc))",
        "奇数のみ": "fold(x,[],if(eq(mod(item,2),1),append_num(acc,item),acc))",
        "奇数だけ": "fold(x,[],if(eq(mod(item,2),1),append_num(acc,item),acc))",
        "正の要素のみ": "fold(x,[],if(lt(0,item),append_num(acc,item),acc))",
        "負の要素のみ": "fold(x,[],if(lt(item,0),append_num(acc,item),acc))",
    },
    ("nums", "bool"): {
        "偶数を含む": "fold(x,false,or(acc,eq(mod(item,2),0)))",
        "奇数を含む": "fold(x,false,or(acc,eq(mod(item,2),1)))",
        "全て偶数": "fold(x,true,and(acc,eq(mod(item,2),0)))",
        "全部偶数": "fold(x,true,and(acc,eq(mod(item,2),0)))",
        "全て奇数": "fold(x,true,and(acc,eq(mod(item,2),1)))",
    },
    ("text", "text"): {
        "大文字化": "upper(x)", "大文字にする": "upper(x)",
        "uppercase": "upper(x)", "upper": "upper(x)",
        "逆順の文字列": "reverse_text(x)", "文字列の逆順": "reverse_text(x)",
        "反転した文字列": "reverse_text(x)",
        "先頭の文字": "first_char(x)", "最初の文字": "first_char(x)",
        "末尾の文字": "last_char(x)", "最後の文字": "last_char(x)",
    },
    ("texts", "texts"): {
        "逆順のリスト": "reverse_texts(x)",
        "文字列リストの逆順": "reverse_texts(x)",
        "辞書順": "sort_texts(x)", "辞書順に並べる": "sort_texts(x)",
        "各要素の大文字化": "map(x,upper(item))",
        "要素ごとの大文字化": "map(x,upper(item))",
    },
    ("texts", "text"): {
        "最も長い文字列":
            "fold(x,first_text(x),if(lt(text_len(acc),text_len(item)),item,acc))",
        "一番長い文字列":
            "fold(x,first_text(x),if(lt(text_len(acc),text_len(item)),item,acc))",
        "最も短い文字列":
            "fold(x,first_text(x),if(lt(text_len(item),text_len(acc)),item,acc))",
        "一番短い文字列":
            "fold(x,first_text(x),if(lt(text_len(item),text_len(acc)),item,acc))",
        "辞書順で最小": "fold(x,first_text(x),if(text_lt(item,acc),item,acc))",
        "辞書順で最大": "fold(x,first_text(x),if(text_lt(acc,item),item,acc))",
        "先頭の文字列": "first_text(x)", "末尾の文字列": "last_text(x)",
    },
}


def _wording_expr(segment, source, target):
    """Spec expression for a plain-word new meaning, or None."""
    expr = _FIXED_WORDING.get((source, target), {}).get(segment)
    if expr:
        return expr
    patterns = []
    if (source, target) == ("num", "bool"):
        patterns = [
            (rf"{_NUM}の倍数", lambda k: f"eq(mod(x,{k}),0)" if k else None),
            (rf"{_NUM}で割り切れる",
             lambda k: f"eq(mod(x,{k}),0)" if k else None),
        ]
    elif (source, target) == ("num", "num"):
        patterns = [
            (rf"{_NUM}で割った余り", lambda k: f"mod(x,{k})" if k else None),
            (rf"{_NUM}乗", lambda k: "mul(x,x)" if k == 2 else
             "mul(x,mul(x,x))" if k == 3 else None),
        ]
    elif (source, target) == ("nums", "num"):
        patterns = [
            (rf"{_NUM}の倍数の個数",
             lambda k: f"fold(x,0,if(eq(mod(item,{k}),0),add(acc,1),acc))"
             if k else None),
            (rf"{_NUM}より大きい要素数",
             lambda k: f"fold(x,0,if(lt({k},item),add(acc,1),acc))"),
            (rf"{_NUM}より大きい要素の合計",
             lambda k: f"fold(x,0,if(lt({k},item),add(acc,item),acc))"),
            (rf"{_NUM}より小さい要素数",
             lambda k: f"fold(x,0,if(lt(item,{k}),add(acc,1),acc))"),
        ]
    for pattern, build in patterns:
        match = re.fullmatch(pattern, segment)
        if match:
            value = _number(match.group(1))
            if value is not None and abs(value) <= MAX_CONSTANT:
                return build(value)
    if (source, target) == ("num", "bool"):
        match = re.fullmatch(rf"{_NUM}で割った余りが{_NUM}", segment)
        if match:
            divisor, rest = _number(match.group(1)), _number(match.group(2))
            if divisor and rest is not None and 0 <= rest < abs(divisor):
                return f"eq(mod(x,{divisor}),{rest})"
    return None


_EXPLICIT = re.compile(
    r"^(?:spec/1:|spec:|仕様[:：])\s*"
    r"(?:(num|bool|text|nums|texts|graph)>(num|bool|text|nums|texts|graph):)?"
    r"(.+)$", re.DOTALL)


def spec_from_wording(text, source, target):
    """Canonical spec for explicit notation or plain-word new meaning.

    Returns ``(canonical_or_None, status)`` where status is ``spec``
    (explicit notation), ``extracted`` (plain words), or ``unmapped``.
    The caller still applies policy authorization; this only resolves
    wording to a defined task.
    """
    if not isinstance(text, str) or not text.strip() or len(text) > 500:
        return None, "unmapped"
    stripped = unicodedata.normalize("NFKC", text).strip()
    match = _EXPLICIT.match(stripped)
    if match:
        declared_source, declared_target, expr = match.groups()
        if declared_source and (declared_source, declared_target) != (source, target):
            return None, "unmapped"
        expr = re.sub(r"\s+", "", expr)
        canonical = canonical_spec(expr, source, target)
        return (canonical, "spec") if canonical else (None, "unmapped")
    if is_spec(stripped):
        parsed = _parse_canonical(stripped)
        if parsed and parsed[:2] == (source, target) \
                and spec_nondegenerate(stripped):
            return stripped, "spec"
        return None, "unmapped"
    lowered = stripped.casefold()
    if any(marker in lowered for marker in _NEGATION):
        return None, "unmapped"
    segment = _strip_filler(_normalize(stripped))
    expr = _wording_expr(segment, source, target)
    if expr is None:
        return None, "unmapped"
    canonical = canonical_spec(expr, source, target)
    return (canonical, "extracted") if canonical else (None, "unmapped")
