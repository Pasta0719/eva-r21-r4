"""Bounded, data-only interpreter, also invoked directly by the laboratory subprocess."""
from __future__ import annotations

import json
import math
import operator
import statistics
import sys

TYPES = {"num", "bool", "text", "nums", "texts", "graph"}
SIGNATURES = {
    "add": (("num", "num"), "num"), "sub": (("num", "num"), "num"),
    "mul": (("num", "num"), "num"), "div": (("num", "num"), "num"),
    "abs": (("num",), "num"), "sqrt": (("num",), "num"), "clip01": (("num",), "num"),
    "lt": (("num", "num"), "bool"), "and": (("bool", "bool"), "bool"),
    "or": (("bool", "bool"), "bool"), "not": (("bool",), "bool"),
    "lower": (("text",), "text"), "strip": (("text",), "text"),
    "concat": (("text", "text"), "text"), "split": (("text",), "texts"),
    "text_len": (("text",), "num"), "list_len": (("texts",), "num"),
    "sum": (("nums",), "num"), "mean": (("nums",), "num"),
    "median": (("nums",), "num"), "stdev": (("nums",), "num"),
    "min": (("nums",), "num"), "max": (("nums",), "num"),
    "first": (("nums",), "num"), "last": (("nums",), "num"),
    "reverse": (("nums",), "nums"), "sort": (("nums",), "nums"),
    "norm": (("nums",), "num"), "dot": (("nums", "nums"), "num"),
    "pearson": (("nums", "nums"), "num"),
    "neighbors": (("graph", "text"), "texts"),
    # Mechanism ops for authored task kinds (criterion_spec): parity /
    # divisibility, equality, text transforms and list filtering need
    # these primitives on both the learner side and the oracle side.
    "mod": (("num", "num"), "num"), "eq": (("num", "num"), "bool"),
    "text_lt": (("text", "text"), "bool"),
    "upper": (("text",), "text"), "reverse_text": (("text",), "text"),
    "first_char": (("text",), "text"), "last_char": (("text",), "text"),
    "reverse_texts": (("texts",), "texts"),
    "sort_texts": (("texts",), "texts"),
    "first_text": (("texts",), "text"), "last_text": (("texts",), "text"),
    "append_num": (("nums", "num"), "nums"),
    "append_text": (("texts", "text"), "texts"),
    # Research extraction/comparison over labelled-field documents
    # (criterion_research): each document is "label=value label=value",
    # a text input joins documents with " | ".  These are mechanism ops;
    # which fields agree is computed from the input, never supplied.
    "research_compare": (("texts",), "texts"),
    "research_compare_text": (("text",), "texts"),
    "research_extract": (("texts",), "texts"),
    "research_extract_text": (("text",), "texts"),
    "research_compare_join": (("texts",), "text"),
    "research_extract_join": (("texts",), "text"),
    # text -> text: documents joined with " | " in, answer lines
    # joined with a single space out (the _text input form composed
    # with the _join output form).  Without these, a compare/extract
    # task declared text>text had no mechanism op at all and its
    # material could never be generated.
    "research_compare_text_join": (("text",), "text"),
    "research_extract_text_join": (("text",), "text"),
    # General evaluation mechanism ops (criterion_general): unseen prose
    # worlds; the checkable answer is computed from the input.
    "general_claims": (("texts",), "texts"),
    "general_summarize": (("texts",), "texts"),
    "general_infer": (("texts",), "texts"),
    "general_explain": (("text",), "texts"),
    "general_verify": (("text",), "texts"),
    "general_contradict": (("texts",), "texts"),
    "general_missing": (("texts",), "texts"),
    "general_plan": (("text",), "texts"),
    "general_procedure": (("text",), "texts"),
    "general_predict": (("text",), "texts"),
    "general_select": (("texts",), "texts"),
    "general_choose": (("text",), "texts"),
    "general_translate": (("text",), "text"),
    "general_table": (("texts",), "texts"),
    "general_state_action": (("texts",), "texts"),
    "general_dialogue": (("texts",), "texts"),
    "general_procedure_record": (("texts",), "texts"),
    "general_record": (("texts",), "texts"),
}
MAX_ITEMS = 128
MAX_TEXT = 4096
MAX_NODES = 256
MAX_DEPTH = 16
MAX_STEPS = 50000
MAX_BATCH_EXECUTIONS = 300
MAX_BATCH_SKILLS = 24


def typecheck(value, kind: str) -> bool:
    if kind == "num":
        return type(value) in (float, int) and abs(value) <= 1e12
    if kind == "bool":
        return type(value) is bool
    if kind == "text":
        return type(value) is str and len(value) <= MAX_TEXT
    if kind in {"nums", "texts"}:
        return type(value) is list and len(value) <= MAX_ITEMS and all(typecheck(v, kind[:-1]) for v in value)
    return (kind == "graph" and type(value) is dict and len(value) <= 64
            and all(typecheck(k, "text") and typecheck(v, "texts")
                    and len(k) <= 100 and all(len(s) <= 100 for s in v) for k, v in value.items()))


def node(op, result, *args, **params):
    return {"op": op, "type": result, **({"args": list(args)} if args else {}), **params}


def validate(program: dict, skills: dict | None = None, *, referenced: set[str] | None = None) -> None:
    skills = skills or {}
    nodes = 0

    def check(ast, input_type, locals_, stack=(), depth=0):
        nonlocal nodes
        nodes += 1
        if not isinstance(ast, dict) or nodes > MAX_NODES or depth > MAX_DEPTH or len(stack) > 5:
            raise ValueError("DSL構文のサイズまたは深さの上限")
        op, kind = ast.get("op"), ast.get("type")
        if not isinstance(op, str) or not isinstance(kind, str) or kind not in TYPES:
            raise ValueError("無効な命令または型")
        child = lambda expr, env=locals_: check(expr, input_type, env, stack, depth + 1)
        args = ast.get("args", [])
        if not isinstance(args, list) or len(args) > 3:
            raise ValueError("無効な引数")
        permitted = {"op", "type", "args"}
        if op == "input":
            valid = kind == input_type and not args
        elif op == "const":
            permitted.add("value")
            valid = not args and typecheck(ast.get("value"), kind)
        elif op in {"item", "acc"}:
            valid = kind == locals_.get(op) and not args
        elif op == "if":
            valid = [child(v) for v in args] == ["bool", kind, kind]
        elif op in {"map", "fold"}:
            valid = False
            if op == "map" and len(args) == 2 and kind in {"nums", "texts"}:
                source_kind = child(args[0])
                valid = source_kind in {"nums", "texts"} and child(args[1], {"item": source_kind[:-1]}) == kind[:-1]
            if op == "fold" and len(args) == 3:
                source_kind = child(args[0])
                valid = (source_kind in {"nums", "texts"} and child(args[1]) == kind
                         and child(args[2], {"item": source_kind[:-1], "acc": kind}) == kind)
        elif op == "call":
            permitted.add("skill")
            key = ast.get("skill")
            sub = skills.get(key) if isinstance(key, str) else None
            valid = bool(sub and key not in stack and len(args) == 1 and kind == sub["output_type"]
                         and child(args[0]) == sub["input_type"])
            if valid:
                if referenced is not None:
                    referenced.add(key)
                valid = check(sub["ast"], sub["input_type"], {}, (*stack, key), depth + 1) == kind
        elif op in SIGNATURES:
            params, expected = SIGNATURES[op]
            valid = kind == expected and tuple(child(v) for v in args) == params
        else:
            valid = False
        if not valid or ast.keys() - permitted:
            raise ValueError(f"許可されないDSL構文または型不一致: {op}")
        return kind

    input_type, output_type = program.get("input_type"), program.get("output_type")
    if (input_type not in TYPES or output_type not in TYPES
            or check(program.get("ast"), input_type, {}) != output_type):
        raise ValueError("DSL入出力の型不一致")


def skills_for_batch(programs, skills):
    """Project a large catalogue to the transitive dependencies of this batch."""
    if len(skills) <= MAX_BATCH_SKILLS:
        return skills
    referenced = set()
    for program in programs:
        try:
            validate(program, skills, referenced=referenced)
        except (ValueError, KeyError, TypeError, RecursionError):
            # Keep the visited dependencies and let the worker report its
            # normal per-program validation error.
            continue
    return {key: skills[key] for key in sorted(referenced)}


def _research_docs(value):
    """Labelled documents, or intermediate lines grouped into documents.

    Native research material is "label=value" documents.  When a
    previous document act's answer lines are the input (a composite
    task), the lines group back into documents: extracted fields by
    their document number, missing/fact/contradiction/derived lines
    by their entity.  Native inputs parse exactly as before.
    """
    import re as _re
    docs = value if isinstance(value, list) else value.split(" | ")
    grouped = {}
    order = []
    parsed = []
    intermediate = False
    for doc in docs:
        text = str(doc).strip()
        entries = []
        match = _re.fullmatch(r"(\d+):([^\s=|]+)=([^\s=|]+)", text)
        if match:
            intermediate = True
            entries = [(("doc", match.group(1)),
                        (match.group(2), match.group(3)))]
        elif (match := _re.fullmatch(
                r"([^\s、。]+)に([^\s、。]+)が無い", text)):
            intermediate = True
            entries = [(("entity", match.group(1)),
                        (match.group(2), "無い"))]
        elif (match := _re.fullmatch(
                r"([^\s、。：:]+)の([^\s、。：:]+): (.+)", text)):
            intermediate = True
            entries = [(("entity", match.group(1)),
                        (match.group(2), match.group(3)))]
        elif (match := _re.fullmatch(
                r"([^\s、。：:]+)の([^\s、。：:]+)は([^\s、。：（]+)"
                r"(?:（資料\d+）)?", text)):
            intermediate = True
            entries = [(("entity", match.group(1)),
                        (match.group(2), match.group(3)))]
        elif (match := _re.fullmatch(
                r"([^\s、。]+)（([^\s、。]+)から）", text)):
            intermediate = True
            entries = [(("entity", match.group(1)),
                        ("根拠", match.group(2))),
                       (("entity", match.group(2)),
                        ("帰結", match.group(1)))]
        else:
            fields = []
            for token in text.split():
                label, sep, val = token.partition("=")
                if sep and label and val:
                    fields.append((label, val))
            parsed.append(fields)
            continue
        for key, field in entries:
            if key not in grouped:
                grouped[key] = []
                order.append(key)
            grouped[key].append(field)
    if intermediate:
        return [grouped[key] for key in order]
    return parsed


def _research_compare(value):
    docs = _research_docs(value)
    labels = []
    for fields in docs:
        for label, _val in fields:
            if label not in labels:
                labels.append(label)
    out = []
    for label in labels:
        values = [dict(fields).get(label) for fields in docs]
        agree = len(docs) >= 2 and all(v is not None for v in values) \
            and len(set(values)) == 1
        out.append(f"{label}={'一致' if agree else '分岐'}")
    # Like every other act, an empty table answers with a
    # sentinel line, not an empty list: a chain whose previous
    # act reported nothing (no derivation, no missing item)
    # still has a checkable final answer.
    return out or ["判定なし"]


def _research_extract(value):
    docs = _research_docs(value)
    return [f"{index + 1}:{label}={val}"
            for index, fields in enumerate(docs)
            for label, val in fields] or ["抽出なし"]


OPERATIONS = {
    "add": operator.add, "sub": operator.sub, "mul": operator.mul, "div": operator.truediv,
    "abs": abs, "sqrt": math.sqrt, "clip01": lambda n: max(0., min(1., n)),
    "lt": operator.lt, "and": operator.and_,
    "or": operator.or_, "not": operator.not_, "lower": str.lower, "strip": str.strip,
    "concat": operator.add, "split": str.split, "text_len": len, "list_len": len,
    "sum": sum, "mean": statistics.fmean, "median": statistics.median,
    "stdev": statistics.pstdev, "min": min, "max": max, "first": lambda v: v[0], "last": lambda v: v[-1],
    "reverse": lambda v: v[::-1],
    "sort": sorted, "norm": lambda v: math.hypot(*v), "dot": math.sumprod,
    "pearson": statistics.correlation,
    "neighbors": lambda graph, source: graph.get(source, []),
    "mod": operator.mod, "eq": operator.eq, "text_lt": operator.lt,
    "upper": str.upper, "reverse_text": lambda v: v[::-1],
    "first_char": lambda v: v[:1], "last_char": lambda v: v[-1:],
    "reverse_texts": lambda v: v[::-1], "sort_texts": sorted,
    "first_text": lambda v: v[0], "last_text": lambda v: v[-1],
    "append_num": lambda v, item: [*v, item],
    "append_text": lambda v, item: [*v, item],
    "research_compare": _research_compare,
    "research_compare_text": _research_compare,
    "research_extract": _research_extract,
    "research_extract_text": _research_extract,
    "research_compare_join": lambda v: " ".join(_research_compare(v)),
    "research_extract_join": lambda v: " ".join(_research_extract(v)),
    "research_compare_text_join": lambda v: " ".join(_research_compare(v)),
    "research_extract_text_join": lambda v: " ".join(_research_extract(v)),
}

try:
    from .general_world import OPERATIONS as _GENERAL_OPERATIONS
except ImportError:
    # The laboratory runs this file directly as a script (python -I -S
    # dsl.py) in an isolated worker, where relative imports have no
    # package.  Load the sibling module by path; it is stdlib-only.
    import importlib.util as _ilu
    import pathlib as _pl
    _spec = _ilu.spec_from_file_location(
        "eva_general_world", _pl.Path(__file__).with_name("general_world.py"))
    _module = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_module)
    _GENERAL_OPERATIONS = _module.OPERATIONS
OPERATIONS.update({f"general_{name}": fn
                   for name, fn in _GENERAL_OPERATIONS.items()})


def execute(program: dict, value, skills=None, *, checked=False, calls=None):
    skills = skills or {}
    if not checked:
        validate(program, skills)
    if not typecheck(value, program["input_type"]):
        raise ValueError("DSL入力の型またはサイズが無効です")
    steps = 0

    def run(ast, original, env):
        nonlocal steps
        steps += 1
        if steps > MAX_STEPS:
            raise ValueError("DSL実行ステップの上限")
        op, kind, args = ast["op"], ast["type"], ast.get("args", [])
        if op == "input":
            result = original
        elif op == "const":
            result = ast["value"]
        elif op in {"item", "acc"}:
            result = env[op]
        elif op == "if":
            result = run(args[1] if run(args[0], original, env) else args[2], original, env)
        elif op == "map":
            result = [run(args[1], original, {"item": item}) for item in run(args[0], original, env)]
        elif op == "fold":
            result = run(args[1], original, env)
            for item in run(args[0], original, env):
                result = run(args[2], original, {"item": item, "acc": result})
        elif op == "call":
            key = ast["skill"]
            operand = run(args[0], original, env)
            if calls is not None:
                calls.add(key)
            result = run(skills[key]["ast"], operand, {})
        else:
            result = OPERATIONS[op](*(run(arg, original, env) for arg in args))
        if not typecheck(result, kind):
            raise ValueError("DSL実行結果の型またはサイズが無効です")
        return result

    return run(program["ast"], value, {}), steps


def worker(payload):
    programs, examples, skills = payload["programs"], payload["inputs"], payload["skills"]
    record_calls = payload.get("record_calls") is True
    if len(programs) > 12 or len(examples) > 120 or len(skills) > MAX_BATCH_SKILLS:
        raise ValueError("実験バッチの上限")
    if len(programs) * len(examples) > MAX_BATCH_EXECUTIONS:
        raise ValueError("実験回数の上限")
    results = []
    for program in programs:
        outputs, steps, called_by_input = [], [], []
        try:
            validate(program, skills)
            for value in examples:
                calls = set() if record_calls else None
                result, cost = execute(program, value, skills, checked=True, calls=calls)
                outputs.append(result)
                steps.append(cost)
                if calls is not None:
                    called_by_input.append(sorted(calls))
            results.append({"outputs": outputs, "steps": steps,
                            **({"called_skills": called_by_input} if record_calls else {})})
        except (ValueError, TypeError, LookupError, ArithmeticError, RecursionError) as exc:
            results.append({"error": f"{type(exc).__name__}: {exc}"})
    return results


def _limit_worker_address_space():
    """Enforce Linux worker memory capacity before evaluating an input.

    Called only in the isolated CLI process. Preserve stricter inherited
    limits; an inability to enforce the cap must not run inputs on Linux.
    Native DSL size, step and depth bounds also apply on other platforms.
    """
    if sys.platform != "linux":
        return
    import resource
    cap = 512 * 1024**2
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    hard = cap if hard == resource.RLIM_INFINITY else min(cap, hard)
    soft = hard if soft == resource.RLIM_INFINITY else min(hard, soft)
    resource.setrlimit(resource.RLIMIT_AS, (soft, hard))


if __name__ == "__main__":
    _limit_worker_address_space()
    try:
        raw = sys.stdin.buffer.read(512001)
        if len(raw) > 512000:
            raise ValueError("実験要求の容量上限")
        print(json.dumps(worker(json.loads(raw)), ensure_ascii=True, allow_nan=False))
    except (ValueError, KeyError, TypeError, RecursionError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=True))
