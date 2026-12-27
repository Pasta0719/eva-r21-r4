"""Typed, bounded enumerative search over the DSL mechanism.

This is a mechanism, not a set of answers: expressions are built bottom-up
from the typed primitives (unary/binary operations, ``map``/``fold``/``if``
templates, constants, and calls to already-inherited skills), pruned by
observational equivalence on the *training* inputs only, and ranked by
training fit.  No holdout input, label, criterion wording, or task kind
participates, so the same search serves a catalogue kind, a composition
of kinds, and an authored specification alike.  The search is bounded by
expression size, per-type bank caps, and a generated-node budget; when it
cannot reach an exact training fit it returns its best partial candidates
instead of nothing.
"""
from __future__ import annotations

from copy import deepcopy

from ..dsl import OPERATIONS, SIGNATURES, node, typecheck

MAX_SIZE = 16
NODE_BUDGET = 240000
_BANK_CAPS = {"num": 4200, "bool": 1800, "text": 2400, "nums": 2800,
              "texts": 2800, "graph": 120}
# Per-size caps keep one size layer's junk from filling the bank before
# the layer that contains an exact expression is generated.
_SIZE_CAPS = {"num": 260, "bool": 110, "text": 150, "nums": 170,
              "texts": 170, "graph": 30}
_BASE_CONSTS = (-1, 0, 1, 2, 3, 4, 5, 7, 10)
_COMMUTATIVE = {"add", "mul", "eq", "and", "or", "dot", "pearson"}
_MECHANISM_PREFIXES = ("research_", "general_")
# Precomputed operation tables: (op, param kinds, result kind, function).
_UNARY_OPS = tuple(
    (op, params[0], kind, OPERATIONS[op],
     op.startswith(_MECHANISM_PREFIXES))
    for op, (params, kind) in SIGNATURES.items() if len(params) == 1)
# Comparisons and structural ops first: their exact forms are small, and
# arithmetic pair enumeration must not consume the layer before them.
_BINARY_OPS = tuple(
    (op, SIGNATURES[op][0][0], SIGNATURES[op][0][1], SIGNATURES[op][1],
     OPERATIONS[op])
    for op in ("eq", "lt", "text_lt", "neighbors", "append_num",
               "append_text", "concat", "dot", "mod", "add", "sub",
               "mul", "div", "and", "or", "pearson"))


def _sig_value(value):
    if isinstance(value, list):
        return tuple(_sig_value(item) for item in value)
    if isinstance(value, dict):
        return tuple(sorted((key, _sig_value(item))
                              for key, item in value.items()))
    if type(value) is float:
        return value + 0.0  # normalize -0.0
    return value


def _valid(value, kind):
    # Bounds checks also exclude inf/nan, matching isfinite+abs<=1e12.
    if kind == "num":
        return (type(value) is int or type(value) is float) \
            and -1e12 <= value <= 1e12
    if kind == "bool":
        return type(value) is bool
    if kind == "text":
        return type(value) is str and len(value) <= 4096
    if kind == "nums":
        return type(value) is list and len(value) <= 128 and all(
            (type(item) is int or type(item) is float)
            and -1e12 <= item <= 1e12 for item in value)
    if kind == "texts":
        return type(value) is list and len(value) <= 128 and all(
            type(item) is str and len(item) <= 4096 for item in value)
    return type(value) is dict


def _all_valid(values, kind):
    """_valid over a whole column, without a call per row."""
    if kind == "num":
        for value in values:
            if (type(value) is not int and type(value) is not float) \
                    or not -1e12 <= value <= 1e12:
                return False
        return True
    if kind == "bool":
        return all(type(value) is bool for value in values)
    if kind == "text":
        for value in values:
            if type(value) is not str or len(value) > 4096:
                return False
        return True
    if kind == "nums":
        for row in values:
            if type(row) is not list or len(row) > 128:
                return False
            for item in row:
                if (type(item) is not int and type(item) is not float) \
                        or not -1e12 <= item <= 1e12:
                    return False
        return True
    if kind == "texts":
        for row in values:
            if type(row) is not list or len(row) > 128:
                return False
            for item in row:
                if type(item) is not str or len(item) > 4096:
                    return False
        return True
    return all(type(value) is dict for value in values)


# --- compiled template evaluation ---------------------------------------
# Map bodies and fold steps are internal templates over ``item``/``acc``.
# Compiling them once to nested closures evaluates exactly the same
# OPERATIONS calls as the DSL interpreter, without per-call dict
# lookups, validation, or step counting.  Candidate generation order
# and values are unchanged.

def _compile(ast):
    """Template AST -> callable(acc, item) with identical semantics."""
    op = ast["op"]
    if op == "const":
        value = ast["value"]
        if type(value) is list:
            return lambda acc, item, value=value: list(value)
        return lambda acc, item, value=value: value
    if op == "item":
        return lambda acc, item: item
    if op == "acc":
        return lambda acc, item: acc
    args = ast.get("args", [])
    if op == "if":
        cond, then, otherwise = (_compile(arg) for arg in args)
        return lambda acc, item, cond=cond, then=then, otherwise=otherwise: \
            then(acc, item) if cond(acc, item) else otherwise(acc, item)
    fn = OPERATIONS[op]
    if len(args) == 1:
        arg = _compile(args[0])
        return lambda acc, item, fn=fn, arg=arg: fn(arg(acc, item))
    if len(args) == 2:
        left, right = _compile(args[0]), _compile(args[1])
        return lambda acc, item, fn=fn, left=left, right=right: \
            fn(left(acc, item), right(acc, item))
    compiled = tuple(_compile(arg) for arg in args)
    return lambda acc, item, fn=fn, compiled=compiled: \
        fn(*(arg(acc, item) for arg in compiled))


def _compile_program(ast, skills, stack=()):
    """Inherited-skill AST -> callable(input), execute() semantics.

    Every intermediate result is range/type checked exactly as the DSL
    interpreter checks it, so a skill that execute() would reject on a
    value is rejected here on the same value; only the interpreter's
    per-node dict dispatch and step counting are skipped.  Skill ASTs
    are size/depth bounded when adopted, and call cycles are refused
    at compile time instead of recursing.
    """
    op = ast["op"]
    kind = ast["type"]
    args = ast.get("args", [])
    if op == "input":
        fn = lambda original, item, acc: original
    elif op == "const":
        value = ast["value"]
        fn = lambda original, item, acc, value=value: value
    elif op == "item":
        fn = lambda original, item, acc: item
    elif op == "acc":
        fn = lambda original, item, acc: acc
    elif op == "if":
        cond, then, otherwise = (
            _compile_program(arg, skills, stack) for arg in args)
        fn = lambda original, item, acc, cond=cond, then=then, \
            otherwise=otherwise: then(original, item, acc) \
            if cond(original, item, acc) else otherwise(original, item, acc)
    elif op == "map":
        source = _compile_program(args[0], skills, stack)
        body = _compile_program(args[1], skills, stack)
        fn = lambda original, item, acc, source=source, body=body: [
            body(original, element, None)
            for element in source(original, item, acc)]
    elif op == "fold":
        source = _compile_program(args[0], skills, stack)
        init = _compile_program(args[1], skills, stack)
        step = _compile_program(args[2], skills, stack)

        def fn(original, item, acc, source=source, init=init, step=step):
            result = init(original, item, acc)
            for element in source(original, item, acc):
                result = step(original, element, result)
            return result
    elif op == "call":
        key = ast["skill"]
        if key in stack:
            raise ValueError("skill call cycle")
        operand = _compile_program(args[0], skills, stack)
        callee = _compile_program(skills[key]["ast"], skills,
                                   stack + (key,))
        fn = lambda original, item, acc, operand=operand, callee=callee: \
            callee(operand(original, item, acc), None, None)
    else:
        operation = OPERATIONS[op]
        compiled = tuple(_compile_program(arg, skills, stack)
                         for arg in args)
        fn = lambda original, item, acc, operation=operation, \
            compiled=compiled: operation(
                *(arg(original, item, acc) for arg in compiled))

    def checked(original, item, acc, fn=fn, kind=kind):
        result = fn(original, item, acc)
        if not (_valid(result, kind) if kind != "graph"
                else typecheck(result, kind)):
            raise ValueError("DSL実行結果の型またはサイズが無効です")
        return result

    return checked


def _size(ast):
    return 1 + sum(_size(child) for child in ast.get("args", []))


def _calls(ast):
    found = {ast["skill"]} if ast.get("op") == "call" else set()
    for child in ast.get("args", []):
        found |= _calls(child)
    return frozenset(found)


def _const(value, kind="num"):
    return node("const", kind, value=value)


class _Entry:
    __slots__ = ("size", "ast", "values", "calls", "is_const", "const_value", "seq")

    def __init__(self, size, ast, values, calls=frozenset(), seq=0):
        self.size = size
        self.ast = ast
        self.values = values
        self.calls = calls
        self.is_const = ast.get("op") == "const"
        self.const_value = ast.get("value") if self.is_const else None
        # Bank insertion order: a stable identity for unordered-pair
        # enumeration, where id() depended on allocation/reuse timing.
        self.seq = seq


class _Found(Exception):
    pass


# --- map/fold body templates -------------------------------------------
# Generic typed templates over the bound item (and accumulator).  Bodies
# are deduplicated by their behaviour on a probe pool before use, so the
# template count stays bounded whatever the task.

def _conditions(item_type):
    item = node("item", item_type)
    conds = []
    if item_type == "num":
        for const in (0, 1, -1, 2, 3, 10):
            conds.append(node("lt", "bool", item, _const(const)))
            conds.append(node("lt", "bool", _const(const), item))
        conds.append(node("eq", "bool", item, _const(0)))
        for divisor in (2, 3, 4, 5, 7):
            conds.append(node("eq", "bool",
                              node("mod", "num", item, _const(divisor)),
                              _const(0)))
    else:
        length = node("text_len", "num", item)
        for const in (0, 1, 3, 10):
            conds.append(node("lt", "bool", _const(const), length))
            conds.append(node("lt", "bool", length, _const(const)))
        conds.append(node("eq", "bool", length, _const(0)))
    return conds


def _item_bodies(item_type):
    """(ast, output_type) template bodies over ``item``, smallest first."""
    item = node("item", item_type)
    bodies = [(item, item_type)]
    if item_type == "num":
        zero, one = _const(0), _const(1)
        simple = [
            node("abs", "num", item),
            node("sub", "num", zero, item),
            node("mul", "num", item, item),
            node("add", "num", item, item),
            node("div", "num", one, item),
            node("sqrt", "num", node("abs", "num", item)),
            node("clip01", "num", item),
        ]
        for const in (2, 3, 4, 5, 7, 10, 12):
            simple.append(node("mul", "num", _const(const), item))
            simple.append(node("add", "num", _const(const), item))
            simple.append(node("sub", "num", item, _const(const)))
        for divisor in (2, 3, 4, 5, 7):
            simple.append(node("mod", "num", item, _const(divisor)))
            simple.append(node("div", "num", item, _const(divisor)))
        bodies += [(ast, "num") for ast in simple]
        branches = [_const(value) for value in (-1, 0, 1, 2)] + [
            item, node("sub", "num", zero, item), node("abs", "num", item),
            node("add", "num", item, item)]
        conds = _conditions("num")
        # Inner conditional branches (sign-like shapes) are themselves
        # generated, not named: if(cond, const, const) for every cond.
        inner = [node("if", "num", cond, _const(a), _const(b))
                 for cond in conds[:8] for a, b in ((1, 0), (-1, 0), (0, 1))]
        for cond in conds:
            for left in branches:
                for right in branches:
                    if left is not right:
                        bodies.append((node("if", "num", cond, left, right),
                                       "num"))
            for left in branches[:4]:
                for right in inner:
                    bodies.append((node("if", "num", cond, left, right),
                                   "num"))
                    bodies.append((node("if", "num", cond, right, left),
                                   "num"))
    else:
        simple_text = [
            node("lower", "text", item), node("upper", "text", item),
            node("strip", "text", item),
            node("reverse_text", "text", item),
            node("first_char", "text", item),
            node("last_char", "text", item),
            node("concat", "text", item, item),
            node("lower", "text", node("strip", "text", item)),
            node("upper", "text", node("strip", "text", item)),
            node("reverse_text", "text", node("lower", "text", item)),
            node("concat", "text", node("lower", "text", item),
                 node("upper", "text", item)),
        ]
        bodies += [(ast, "text") for ast in simple_text]
        length = node("text_len", "num", item)
        bodies += [(length, "num"),
                   (node("text_len", "num", node("strip", "text", item)),
                    "num")]
        for const in (2, 3, 10):
            bodies.append((node("mul", "num", _const(const), length), "num"))
            bodies.append((node("add", "num", _const(const), length), "num"))
        for cond in _conditions("text"):
            for left, right in ((_const(1), _const(0)), (_const(0), _const(1)),
                                (length, _const(0)), (_const(0), length)):
                bodies.append((node("if", "num", cond, left, right), "num"))
            bodies.append((node("if", "text", cond,
                                node("lower", "text", item), item), "text"))
            bodies.append((node("if", "text", cond,
                                node("upper", "text", item), item), "text"))
    bodies.sort(key=lambda pair: _size(pair[0]))
    return bodies


_PROBES = {
    "num": [-12, -7, -3, -2, -1, 0, 1, 2, 3, 4, 5, 7, 10, 12, 100],
    "text": ["", "a", "Ab", " a b ", "Zz-99", "longertext12", "Q"],
}


_BODY_CACHE = {}
_STEP_CACHE = {}


def _dedup_bodies(item_type, extra_probes=()):
    """Kept bodies grouped by size: {size: [(body, output_type, compiled)]}.

    Group order inside a size is the deduplication order, so iterating
    sizes descending reproduces the previous sort-by-size-descending
    generation order exactly, without re-sorting (and re-measuring)
    every body in every size layer.
    """
    if item_type in _BODY_CACHE:
        return _BODY_CACHE[item_type]
    probes = _PROBES[item_type]
    seen, grouped = set(), {}
    for body, output_type in _item_bodies(item_type):
        compiled = _compile(body)
        try:
            signature = tuple(_sig_value(compiled(None, probe))
                              for probe in probes)
        except (ValueError, ArithmeticError, LookupError, TypeError):
            continue
        key = (output_type, signature)
        if key in seen:
            continue
        seen.add(key)
        grouped.setdefault(_size(body), []).append(
            (body, output_type, compiled))
    _BODY_CACHE[item_type] = grouped
    return grouped


def _steps_for(item_type, acc_type):
    """Deduped fold steps grouped by step size.

    {step_size: [(step, init, compiled, init_value)]}; group order is
    the deduplication order, as in _dedup_bodies.
    """
    key = (item_type, acc_type)
    if key in _STEP_CACHE:
        return _STEP_CACHE[key]
    seen, grouped = set(), {}
    for step, init in _fold_steps(item_type, acc_type):
        compiled = _compile(step)
        init_value = init["value"]
        sample = _PROBES[item_type][:6]
        try:
            signature = []
            for cut in range(len(sample) + 1):
                acc = list(init_value) if type(init_value) is list \
                    else init_value
                for item in sample[:cut]:
                    acc = compiled(acc, item)
                signature.append(_sig_value(acc))
        except (ValueError, ArithmeticError, LookupError, TypeError):
            continue
        signature = tuple(signature)
        if signature in seen:
            continue
        seen.add(signature)
        grouped.setdefault(_size(step), []).append(
            (step, init, compiled, init_value))
    _STEP_CACHE[key] = grouped
    return grouped


def _fold_steps(item_type, acc_type):
    """(step_ast, init_ast) templates; step binds ``acc`` and ``item``."""
    item = node("item", item_type)
    acc = node("acc", acc_type)
    zero, one = _const(0), _const(1)
    steps = []
    if acc_type == "num":
        inits = [zero, one]
        if item_type == "num":
            steps += [
                node("add", "num", acc, item),
                node("sub", "num", acc, item),
                node("mul", "num", acc, item),
                node("add", "num", acc, one),
                node("add", "num", acc, node("abs", "num", item)),
                node("add", "num", acc, node("mul", "num", item, item)),
                node("if", "num", node("lt", "bool", acc, item), item, acc),
                node("if", "num", node("lt", "bool", item, acc), item, acc),
            ]
            for cond in _conditions("num"):
                steps += [
                    node("if", "num", cond, node("add", "num", acc, one), acc),
                    node("if", "num", cond, node("add", "num", acc, item), acc),
                    node("if", "num", cond, acc, node("add", "num", acc, item)),
                    node("if", "num", cond, item, acc),
                ]
                for a, b in ((1, -1), (-1, 1), (1, 0), (-1, 0)):
                    steps.append(node(
                        "add", "num", acc,
                        node("if", "num", cond, _const(a), _const(b))))
                for transformed in (node("abs", "num", item),
                                    node("add", "num", item, item),
                                    node("mul", "num", item, item),
                                    node("sub", "num", zero, item)):
                    steps.append(node(
                        "if", "num", cond,
                        node("add", "num", acc, transformed), acc))
        else:
            length = node("text_len", "num", item)
            steps += [
                node("add", "num", acc, length),
                node("add", "num", acc, one),
                node("if", "num", node("lt", "bool", acc, length), length, acc),
                node("if", "num", node("lt", "bool", length, acc), length, acc),
            ]
            for cond in _conditions("text"):
                steps += [
                    node("if", "num", cond, node("add", "num", acc, one), acc),
                    node("if", "num", cond, node("add", "num", acc, length), acc),
                ]
            conds = _conditions("num")
            for cond in conds[:6]:
                for other in conds[:6]:
                    if cond is other:
                        continue
                    body = node("if", "num", cond, _const(1),
                                node("if", "num", other, _const(-1), zero))
                    steps.append(node("add", "num", acc, body))
                    steps.append(node("if", "num", cond,
                                      node("add", "num", acc, one),
                                      node("if", "num", other,
                                           node("sub", "num", acc, one),
                                           acc)))
        return [(step, init) for step in steps for init in inits]
    if acc_type == "bool":
        steps = []
        for cond in _conditions(item_type):
            steps += [
                node("or", "bool", acc, cond),
                node("and", "bool", acc, cond),
                node("or", "bool", acc, node("not", "bool", cond)),
                node("and", "bool", acc, node("not", "bool", cond)),
            ]
        return [(step, _const(init, "bool")) for step in steps
                for init in (False, True)]
    if acc_type == "text" and item_type == "text":
        steps = [
            node("concat", "text", acc, item),
            node("concat", "text", item, acc),
            node("concat", "text", acc, node("lower", "text", item)),
            node("concat", "text", acc, node("upper", "text", item)),
            node("concat", "text", acc, node("strip", "text", item)),
        ]
        for cond in _conditions("text"):
            steps.append(node("if", "text", cond,
                              node("concat", "text", acc, item), acc))
        return [(step, _const("", "text")) for step in steps]
    if acc_type in ("nums", "texts") and acc_type[:-1] == item_type:
        append = "append_num" if acc_type == "nums" else "append_text"
        transformed = ([node("abs", "num", item),
                        node("sub", "num", zero, item),
                        node("add", "num", item, item),
                        node("mul", "num", item, item)]
                       if item_type == "num" else
                       [node("lower", "text", item),
                        node("upper", "text", item),
                        node("strip", "text", item)])
        steps = [node(append, acc_type, acc, item)]
        steps += [node(append, acc_type, acc, body) for body in transformed]
        for cond in _conditions(item_type):
            steps.append(node("if", acc_type, cond,
                              node(append, acc_type, acc, item), acc))
            steps.append(node("if", acc_type, cond, acc,
                              node(append, acc_type, acc, item)))
            # Filter-then-transform: append a transformed item only
            # when the condition holds (or only when it does not).
            for body in transformed:
                steps.append(node("if", acc_type, cond,
                                  node(append, acc_type, acc, body), acc))
                steps.append(node("if", acc_type, cond, acc,
                                  node(append, acc_type, acc, body)))
        return [(step, _const([], acc_type)) for step in steps]
    return []


class _Search:
    def __init__(self, task, skills, node_budget):
        self.task = task
        self.skills = skills or {}
        self.inputs = [pair[0] for pair in task.training]
        self.targets = [pair[1] for pair in task.training]
        self._targets_tuple = tuple(self.targets)
        self._inputs_valid = all(
            typecheck(value, task.input_type) for value in self.inputs)
        self._skill_fns = {}
        self.budget = node_budget
        self.nodes = 0
        self.bank = {kind: [] for kind in _BANK_CAPS}
        self.by_size = {kind: {} for kind in _BANK_CAPS}
        self.seen = set()
        self.exact = None
        self._body_cache = {}
        self._skill_cache = {}
        self._bodies = {}
        self._quota = 0
        self._seq = 0
        self.stopped_reason = None
        self.max_size_reached = 1

    # -- bank ---------------------------------------------------------
    def _matches(self, values, kind):
        """Exact training fit, directly or through the affine/threshold
        head ``synthesize`` applies to a feature."""
        if kind == self.task.output_type:
            if values == self._targets_tuple:
                return True
            return all(_close(value, target)
                       for value, target in zip(values, self.targets))
        if self.task.output_type == "num" and kind == "num":
            return _affine_exact(values, self.targets)
        if self.task.output_type == "bool" and kind == "num":
            return _separable(values, self.targets)
        return False

    def add(self, ast, kind, values, size=1, calls=frozenset()):
        if self.exact is not None:
            raise _Found
        values = tuple(values)
        # An exact fit is accepted however full the bank is: caps bound
        # retained partial expressions, never the solution itself.
        if self._matches(values, kind):
            self._seq += 1
            entry = _Entry(size, ast, values, calls, self._seq)
            self.exact = entry
            self.bank[kind].append(entry)
            raise _Found
        if len(self.bank[kind]) >= _BANK_CAPS[kind]:
            return None
        layer = self.by_size[kind].setdefault(size, [])
        if len(layer) >= _SIZE_CAPS[kind]:
            return None
        if kind in ("nums", "texts"):
            # -0.0 and 0.0 hash and compare equal, so plain tuples keep
            # the previous _sig_value deduplication for list columns.
            signature = (kind, tuple(tuple(row) for row in values))
        elif kind == "graph":
            signature = (kind, tuple(_sig_value(value) for value in values))
        elif kind == "num":
            signature = (kind, _affine_signature(values))
        elif kind == "bool":
            # Keep one of each complementary pair; the other is one
            # ``not`` away and exact fits are checked before dedup.
            signature = (kind, min(values,
                                   tuple(not value for value in values)))
        else:
            signature = (kind, values)
        if signature in self.seen:
            return None
        self.seen.add(signature)
        self._seq += 1
        entry = _Entry(size, ast, values, calls, self._seq)
        self.bank[kind].append(entry)
        layer.append(entry)
        return entry

    def _count(self, amount=1):
        # Per-family, per-layer quota: one family's pair enumeration
        # cannot consume the whole node budget before deeper layers --
        # where map/fold/if exact forms live -- are generated.
        self.nodes += amount
        self._quota -= amount
        return self.nodes <= self.budget and self._quota >= 0

    # -- seeds ----------------------------------------------------------
    def seed(self):
        task = self.task
        arg = node("input", task.input_type)
        try:
            self.add(arg, task.input_type, list(self.inputs))
        except _Found:
            return
        consts = list(_BASE_CONSTS)
        # Small integers and pivot values actually present in the
        # training data are legitimate constants to try.
        extra = []
        for value in self.inputs + self.targets:
            if type(value) is int and abs(value) <= 12 and value not in consts:
                extra.append(value)
        if task.input_type == "num" and self.inputs:
            ordered = sorted(self.inputs)
            extra += [ordered[len(ordered) // 4], ordered[len(ordered) // 2],
                      ordered[3 * len(ordered) // 4]]
        for value in dict.fromkeys(consts + extra[:10]):
            self._seed_const(_const(value), "num", value)
        for value in (False, True):
            self._seed_const(_const(value, "bool"), "bool", value)
        texts = [""]
        if task.input_type == "graph":
            common = set(self.inputs[0]) if self.inputs else set()
            for graph in self.inputs[1:]:
                common &= set(graph)
            union = []
            for graph in self.inputs:
                for key in graph:
                    if key not in union:
                        union.append(key)
            texts += sorted(common) + [key for key in union
                                       if key not in common][:6]
        for value in texts:
            self._seed_const(_const(value, "text"), "text", value)
        for kind in ("nums", "texts"):
            self._seed_const(_const([], kind), kind, [])

    def _seed_const(self, ast, kind, value):
        if self.exact is not None:
            return
        try:
            self.add(ast, kind, [list(value) if isinstance(value, list) else value
                                 for _ in self.inputs])
        except _Found:
            pass

    # -- evaluation helpers ---------------------------------------------
    def _apply1(self, fn, kind, entry):
        try:
            values = [fn(value) for value in entry.values]
        except (ValueError, ArithmeticError, LookupError, TypeError,
                OverflowError):
            return None
        return values if _all_valid(values, kind) else None

    def _apply2(self, fn, kind, left, right):
        try:
            values = [fn(a, b) for a, b in zip(left.values, right.values)]
        except (ValueError, ArithmeticError, LookupError, TypeError,
                OverflowError):
            return None
        return values if _all_valid(values, kind) else None

    def _bodies_for(self, item_type):
        if item_type not in self._bodies:
            extra = []
            if self.task.input_type == item_type + "s":
                for value in self.inputs:
                    extra += value[:4]
            self._bodies[item_type] = _dedup_bodies(item_type, extra)
        return self._bodies[item_type]

    # -- generation layers ------------------------------------------------
    # Entries of a smaller size layer are never mutated while a layer is
    # generated (additions land in the current size), so layers iterate
    # the bank lists directly instead of copying them.
    def _entries(self, kind, size=None, max_size=None):
        if size is not None:
            return self.by_size[kind].get(size, ())
        return [entry for entry in self.bank[kind]
                if max_size is None or entry.size <= max_size]

    def _unary_layer(self, size):
        by_size = self.by_size
        count, add = self._count, self.add
        for op, param, kind, fn, mechanism in _UNARY_OPS:
            entries = by_size[param].get(size - 1, ())
            if mechanism:
                entries = [entry for entry in entries
                           if entry.ast.get("op") == "input"]
            for entry in entries:
                if not count():
                    return
                values = self._apply1(fn, kind, entry)
                if values is not None:
                    add(node(op, kind, entry.ast), kind, values, size,
                        entry.calls)

    def _call_layer(self, size):
        generated = 0
        for skill_id, known in self.skills.items():
            kind = known["output_type"]
            cache = self._skill_cache.setdefault(skill_id, {})
            for entry in self.by_size[known["input_type"]].get(size - 1, ()):
                if skill_id in entry.calls or generated >= 3000:
                    continue
                generated += 1
                if not self._count():
                    return
                if skill_id not in self._skill_fns:
                    try:
                        self._skill_fns[skill_id] = _compile_program(
                            known["ast"], self.skills)
                    except (ValueError, ArithmeticError, LookupError,
                            TypeError, RecursionError):
                        self._skill_fns[skill_id] = None
                skill_fn = self._skill_fns[skill_id]
                values = []
                for value in entry.values:
                    key = _sig_value(value)
                    if key not in cache:
                        try:
                            if skill_fn is None or (
                                    entry.ast.get("op") == "input"
                                    and not self._inputs_valid):
                                raise ValueError("skill unavailable")
                            cache[key] = skill_fn(value, None, None)
                        except (ValueError, ArithmeticError, LookupError,
                                TypeError, RecursionError):
                            cache[key] = None
                    values.append(cache[key])
                if any(value is None for value in values) \
                        or not _all_valid(values, kind):
                    continue
                self.add(node("call", kind, entry.ast, skill=skill_id),
                         kind, values, size, entry.calls | {skill_id})

    def _binary_layer(self, size):
        count, add = self._count, self.add
        for op, left_kind, right_kind, kind, fn in _BINARY_OPS:
            if left_kind == right_kind and size % 2 == 1 and size > 11:
                # Same-expression pairs beyond the medium-pair bound.
                for entry in self.by_size[left_kind].get((size - 1) // 2, ()):
                    if entry.is_const or not count():
                        continue
                    values = self._apply2(fn, kind, entry, entry)
                    if values is not None:
                        add(node(op, kind, entry.ast, entry.ast),
                            kind, values, size, entry.calls)
            commutative = op in _COMMUTATIVE
            diagonal_only_ops = op in ("concat", "dot", "pearson")
            for left_size in range(1, size - 1):
                right_size = size - 1 - left_size
                if right_size < 1:
                    continue
                smaller = min(left_size, right_size)
                larger = max(left_size, right_size)
                if smaller > 3 and larger > 5:
                    continue
                # concat/dot/pearson pairs with both sides above the
                # small bound are only the same-expression diagonal;
                # other pairs were skipped before counting, so skipping
                # the whole size combination (or iterating just the
                # diagonal) preserves the counted sequence exactly.
                diagonal = diagonal_only_ops and smaller > 2
                if diagonal and left_size != right_size:
                    continue
                lefts = self.by_size[left_kind].get(left_size, ())
                rights = self.by_size[right_kind].get(right_size, ())
                if left_size > 3:
                    lefts = lefts[:80]
                if right_size > 3:
                    rights = rights[:80]
                if not lefts or not rights:
                    continue
                # Hoisted pair filters: each excluded pair was skipped
                # before counting, so filtering a side first preserves
                # order and counts.
                if op in ("div", "mod"):
                    rights = [entry for entry in rights
                              if not (entry.is_const
                                      and entry.const_value == 0)]
                if op in ("add", "sub", "mul", "div"):
                    if right_size > 6:
                        lefts = [entry for entry in lefts
                                 if not entry.is_const
                                 or entry.const_value in (-1, 0, 1)]
                    if left_size > 6:
                        rights = [entry for entry in rights
                                  if not entry.is_const
                                  or entry.const_value in (-1, 0, 1)]
                right_seqs = {entry.seq for entry in rights} \
                    if diagonal else None
                for left in lefts:
                    if diagonal and left.seq not in right_seqs:
                        continue
                    for right in ((left,) if diagonal else rights):
                        if left.is_const and right.is_const:
                            continue
                        if smaller > 3 and larger > 5 and left is not right:
                            continue
                        if commutative and left.seq > right.seq:
                            continue
                        if not count():
                            return
                        values = self._apply2(fn, kind, left, right)
                        if values is not None:
                            add(node(op, kind, left.ast, right.ast),
                                kind, values, size,
                                left.calls | right.calls)

    def _map_layer(self, size):
        count, add = self._count, self.add
        for source_kind in ("nums", "texts"):
            item_type = source_kind[:-1]
            # Smallest source first: a map over the input itself is the
            # compositional step; maps over large derived lists must not
            # consume the layer quota before it is generated.  Bodies
            # are grouped by size; descending body size is ascending
            # source size, the previous generation order.
            grouped = self._bodies_for(item_type)
            for body_size in range(size - 2, size - 8, -1):
                source_size = size - 1 - body_size
                if not 1 <= source_size <= 6:
                    continue
                sources = self.by_size[source_kind].get(source_size, ())
                if not sources:
                    continue
                for body, body_kind, compiled in grouped.get(body_size, ()):
                    kind = body_kind + "s"
                    cache = self._body_cache.get(id(body))
                    if cache is None:
                        cache = self._body_cache[id(body)] = {}
                    for source in sources:
                        if not count():
                            return
                        values = []
                        for row in source.values:
                            mapped = []
                            for item in row:
                                try:
                                    value = cache[item]
                                except KeyError:
                                    try:
                                        value = compiled(None, item)
                                    except (ValueError, ArithmeticError,
                                            LookupError, TypeError):
                                        value = None
                                    # An out-of-range body result rejects
                                    # every candidate using it, exactly
                                    # like the previous whole-column
                                    # validity check; cache it as unusable.
                                    if value is not None and not _valid(
                                            value, body_kind):
                                        value = None
                                    cache[item] = value
                                if value is None:
                                    mapped = None
                                    break
                                mapped.append(value)
                            if mapped is None:
                                values = None
                                break
                            values.append(mapped)
                        if values is not None:
                            add(node("map", kind, source.ast, body),
                                kind, values, size, source.calls)

    def _fold_layer(self, size):
        count, add = self._count, self.add
        for source_kind in ("nums", "texts"):
            item_type = source_kind[:-1]
            for acc_type in ("num", "bool", "text", "nums", "texts"):
                grouped = _steps_for(item_type, acc_type)
                if not grouped:
                    continue
                # Descending step size = ascending source size, the
                # previous generation order.  Init is a constant (size
                # 1), so source_size = size - 2 - step_size.
                for step_size in range(size - 3, size - 9, -1):
                    source_size = size - 2 - step_size
                    if not 1 <= source_size <= 6:
                        continue
                    sources = self.by_size[source_kind].get(source_size, ())
                    if not sources:
                        continue
                    for step, init, compiled, init_value in grouped.get(
                            step_size, ()):
                        for source in sources:
                            if not count():
                                return
                            values = self._fold_values(
                                source, init_value, compiled, acc_type)
                            if values is not None:
                                add(node("fold", acc_type, source.ast,
                                         init, step),
                                    acc_type, values, size, source.calls)

    def _fold_values(self, source, init_value, compiled, acc_type):
        """Evaluate a fold from the source entry's values directly."""
        values = []
        try:
            for row in source.values:
                acc = list(init_value) if type(init_value) is list \
                    else init_value
                for item in row:
                    acc = compiled(acc, item)
                values.append(acc)
        except (ValueError, ArithmeticError, LookupError, TypeError,
                OverflowError):
            return None
        if not _all_valid(values, acc_type):
            return None
        return values

    def _if_layer(self, size):
        conds = [entry for entry in self.bank["bool"] if entry.size <= 4][:40]
        if not conds:
            return
        for kind in ("num", "text", "nums", "texts", "bool"):
            small = [entry for entry in self.bank[kind] if entry.size <= 3][:24]
            rights_by_size = {}
            for cond in conds:
                rest = size - 1 - cond.size
                for left in small:
                    right_size = rest - left.size
                    if right_size < 1:
                        continue
                    rights = rights_by_size.get(right_size)
                    if rights is None:
                        rights = rights_by_size[right_size] = \
                            self.by_size[kind].get(right_size, ())[:80]
                    for right in rights:
                        if left is right:
                            continue
                        for first, second in ((left, right), (right, left)):
                            if not self._count():
                                return
                            values = [a if flag else b for flag, a, b in
                                      zip(cond.values, first.values,
                                          second.values)]
                            self.add(node("if", kind, cond.ast, first.ast,
                                          second.ast), kind, values, size,
                                     cond.calls | first.calls | second.calls)

    def run(self):
        try:
            self.seed()
            if self.exact is not None:
                self.stopped_reason = "exact_fit_found"
                return
            for size in range(2, MAX_SIZE + 1):
                self.max_size_reached = size
                if self.nodes > self.budget:
                    break
                # Family order inside a size layer: direct mechanism and
                # skill edges first, then compositional templates, so a
                # growing catalogue cannot starve primitive shapes and
                # vice versa (each family is generated every layer).
                for quota, layer in ((3000, self._unary_layer),
                                     (3000, self._call_layer),
                                     (5000, self._map_layer),
                                     (5000, self._fold_layer),
                                     (3000, self._if_layer),
                                     (6000, self._binary_layer)):
                    self._quota = quota
                    layer(size)
                    if self.nodes > self.budget:
                        break
        except _Found:
            pass
        if self.stopped_reason is None:
            # The distinction the caller needs: running out of node
            # budget proves nothing about whether an exact expression
            # exists in the space; exhausting every size layer does
            # (within this mechanism's size/bank bounds).
            self.stopped_reason = (
                "exact_fit_found" if self.exact is not None
                else "exploration_budget_exhausted"
                if self.nodes > self.budget
                else "search_space_exhausted_no_exact_fit")

    def ranked(self, limit=24):
        from ..laboratory import score
        rows = []
        kinds = [self.task.output_type]
        if self.task.output_type == "bool":
            kinds.append("num")
        for kind in kinds:
            for entry in self.bank[kind]:
                if entry.is_const and kind == self.task.output_type \
                        and not all(_close(entry.values[0], target)
                                    for target in self.targets):
                    continue
                if kind == self.task.output_type:
                    quality = score(list(entry.values), self.targets)
                elif self.task.output_type == "bool":
                    quality = _threshold_accuracy(entry.values, self.targets)
                else:
                    quality = score(list(entry.values), self.targets)
                if self.task.output_type == "num" and kind == "num":
                    quality = max(quality, _affine_quality(
                        entry.values, self.targets))
                rows.append((quality, entry.size, entry))
        rows.sort(key=lambda row: (-row[0], row[1]))
        out, seen = [], set()
        if self.exact is not None:
            out.append(self.exact.ast)
            seen.add(id(self.exact))
        for _quality, _size_, entry in rows:
            if id(entry) in seen:
                continue
            seen.add(id(entry))
            out.append(entry.ast)
            if len(out) >= limit:
                break
        return out


def _affine_signature(values):
    """Canonical form under affine maps, for bank retention only.

    Shifted/scaled variants of an expression already in the bank do not
    earn a second slot: they can be rebuilt with one binary constant
    operation when a composition actually needs that variant, and an
    affine-exact fit is detected before dedup.  Constants keep their
    value, since 0 and 1 are not interchangeable as branches/inits.
    """
    first = values[0]
    pivot = next((value for value in values if value != first), None)
    if pivot is None:
        return ("const", first)
    scale = pivot - first
    return tuple(round((value - first) / scale, 9) for value in values)


def _close(value, target):
    if type(value) in (int, float) and type(target) in (int, float) \
            and type(value) is not bool and type(target) is not bool:
        return abs(value - target) <= 1e-9 * max(1.0, abs(target))
    if isinstance(value, list) and isinstance(target, list):
        return len(value) == len(target) and all(
            _close(a, b) for a, b in zip(value, target))
    return value == target


def _affine_exact(values, targets):
    first = None
    for value, target in zip(values, targets):
        if first is None:
            first = (value, target)
        elif value != first[0]:
            slope = (target - first[1]) / (value - first[0])
            offset = first[1] - slope * first[0]
            return all(abs(slope * item + offset - want)
                       <= 1e-9 * max(1.0, abs(want))
                       for item, want in zip(values, targets))
    return all(target == first[1] for target in targets)


def _affine_quality(values, targets):
    count = len(values)
    mean_x = sum(values) / count
    mean_y = sum(targets) / count
    denom = sum((value - mean_x) ** 2 for value in values)
    if denom == 0:
        return 0.0
    slope = sum((value - mean_x) * (target - mean_y)
                for value, target in zip(values, targets)) / denom
    offset = mean_y - slope * mean_x
    from ..laboratory import score
    return score([slope * value + offset for value in values], targets)


def _separable(values, targets):
    true_values = [value for value, target in zip(values, targets) if target]
    false_values = [value for value, target in zip(values, targets)
                    if not target]
    if not true_values or not false_values:
        # A constant target is not a threshold fit: the classifier head
        # cannot emit a constant, so only a boolean expression that
        # actually computes it counts as exact.
        return False
    return max(true_values) < min(false_values) \
        or max(false_values) < min(true_values)


def _threshold_accuracy(values, targets):
    best = max(sum(targets), len(targets) - sum(targets)) / len(targets)
    ordered = sorted(set(values))
    for left, right in zip(ordered, ordered[1:]):
        pivot = (left + right) / 2
        for invert in (False, True):
            hits = sum(((value < pivot) != invert) == target
                       for value, target in zip(values, targets))
            best = max(best, hits / len(targets))
    return best


def search_candidates(task, skills, *, node_budget=NODE_BUDGET):
    """Ranked candidate ASTs for ``task`` from the typed search."""
    return search_candidates_with_outcome(
        task, skills, node_budget=node_budget)[0]


def search_candidates_with_outcome(task, skills, *,
                                   node_budget=NODE_BUDGET):
    """(candidates, outcome): why the search stopped, in numbers.

    ``outcome["kind"]`` is exact_fit_found /
    exploration_budget_exhausted / search_space_exhausted_no_exact_fit
    / no_training_rows, with nodes spent against the scaled budget.
    Budget exhaustion must never be read as "the capability is not
    there": the exact expression may simply not have been reached.
    """
    if not task.training:
        return [], {"kind": "no_training_rows", "nodes": 0,
                    "node_budget": node_budget, "exact_found": False}
    # Wider training sets make every signature costlier; scale the node
    # budget so total work stays bounded however many rows are supplied.
    return _cached_search(task, skills, node_budget)


_CACHE = {}


def _cached_search(task, skills, node_budget):
    """Memoize by exact training set + skill inventory.

    The same task is searched several times in one improvement cycle
    (cold baseline, chosen stage, paired method trial); the search is a
    pure function of training rows and available skills, so reuse is
    exact and holdout-free.
    """
    from ..kernel import digest
    key = digest([task.input_type, task.output_type, task.training,
                  skills, node_budget])
    if key not in _CACHE:
        if len(_CACHE) >= 8:
            _CACHE.clear()
        scaled = max(15000, node_budget * 12 // max(12, len(task.training)))
        search = _Search(task, skills, scaled)
        search.run()
        outcome = {"kind": search.stopped_reason,
                   "nodes": search.nodes, "node_budget": scaled,
                   "exact_found": search.exact is not None,
                   "max_size_reached": search.max_size_reached,
                   "bank_sizes": {kind: len(rows) for kind, rows
                                  in search.bank.items() if rows}}
        _CACHE[key] = (search.ranked(), outcome)
    candidates, outcome = _CACHE[key]
    return deepcopy(candidates), deepcopy(outcome)
