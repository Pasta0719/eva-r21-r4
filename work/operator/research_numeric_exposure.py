"""Protected overlap check for the current pilot's signed-list input type.

This only compares observable literal input cases, not arbitrary paraphrases
or encoded references. The caller must independently prove the input boundary
and authenticate each A/B partition before construct(). Do not use an absence
of overlap here as the sole basis for signing an unused-material claim.
"""
import json
import math
import re
import unicodedata

from continuation_lamq import MAX_REQUEST, UTILITY_FRAMES
from eva.dsl import typecheck
from eva.learning import input_signature
from eva.perception.example_manifest import unique

_NUM = r"[+-]?(?:[0-9]{1,24}(?:\.[0-9]{0,24})?|\.[0-9]{1,24})(?:[eE][+-]?[0-9]{1,3})?"
_ARRAY = re.compile(r"\[\s*("+_NUM+r"(?:\s*,\s*"+_NUM+r"){1,63})\s*\]")
_ITEM = re.compile(_NUM)
_MAX_DEPTH = 32
_MAX_DECODE = 4 * MAX_REQUEST
_MAX_CASES = 512
_ENDPOINTS = {"/v1/chat/completions", *UTILITY_FRAMES.values()}


def _invalid_constant(_):
    raise ValueError("preview_protected_exposure_nonfinite_json")


def _finite(token):
    value=float(token)
    if not math.isfinite(value):
        raise ValueError("preview_protected_exposure_nonfinite_json")
    return value


def _decode(text):
    return json.loads(text,object_pairs_hook=unique,parse_constant=_invalid_constant,parse_float=_finite)


def case_identity(value):
    """Same unsigned projection identity for material checks and wire review."""
    if not typecheck(value,"nums") or not 2 <= len(value) <= 64:
        return None
    # Current pilot families are invariant under permutation. An equivalent
    # presentation of the same signed values is not treated as a fresh input.
    return input_signature(sorted(value))


def _strings_and_arrays(value):
    stack = [(value,0)]
    budget = _MAX_DECODE
    while stack:
        item, depth = stack.pop()
        if depth > _MAX_DEPTH:
            raise ValueError("preview_protected_exposure_depth")
        if type(item) is dict:
            for key, val in item.items():
                stack.extend(((key,depth+1),(val,depth+1)))
        elif type(item) is list:
            resolved = case_identity(item)
            if resolved is not None:
                yield resolved
            stack.extend((v,depth+1) for v in item)
        elif type(item) is str:
            text = unicodedata.normalize("NFKC",item).replace("−","-")
            candidate = item.lstrip()
            if candidate.startswith(("{","[",'"')):
                budget -= len(candidate)
                if budget < 0:
                    raise ValueError("preview_protected_exposure_decode_bound")
                try:
                    decoded = _decode(candidate)
                except json.JSONDecodeError:
                    # Ordinary prose may begin with a bracket or quotation.
                    pass
                else:
                    if type(decoded) in (dict,list,str):
                        stack.append((decoded,depth+1))
            for match in _ARRAY.finditer(text):
                try:
                    values = [json.loads(number) for number in _ITEM.findall(match[1])]
                except ValueError:
                    # Non-JSON decimal spellings are valid prose; normalize
                    # those without accepting invalid/nonfinite JSON payloads.
                    values = [float(number) for number in _ITEM.findall(match[1])]
                resolved = case_identity(values)
                if resolved is not None:
                    yield resolved


def construct(*, protected_inputs, public_sources):
    """Check exact public mounts and return a Boolean relay overlap predicate."""
    try:
        if (type(protected_inputs) is not tuple or not 1 <= len(protected_inputs) <= _MAX_CASES
                or type(public_sources) is not tuple or not 1 <= len(public_sources) <= 32):
            raise ValueError()
        private = frozenset(case_identity(row) for row in protected_inputs)
        if None in private or len(private) != len(protected_inputs):
            raise ValueError()
        for source in public_sources:
            if type(source) is not bytes or not 1 <= len(source) <= 65536:
                raise ValueError()
            if any(case in private for case in _strings_and_arrays(source.decode("utf-8","strict"))):
                raise ValueError()
    except (ValueError,TypeError,ArithmeticError,RecursionError):
        raise PermissionError("preview_protected_exposure_source_unproved") from None

    def review(method,path,body):
        if (method,path,body) == ("GET","/v1/models",None):
            return True
        if method != "POST" or path not in _ENDPOINTS or type(body) is not bytes or not 1 <= len(body) <= MAX_REQUEST:
            return False
        try:
            obj=_decode(body.decode("utf-8","strict"))
            if type(obj) is not dict:
                return False
            return not any(case in private for case in _strings_and_arrays(obj))
        except (ValueError,TypeError,ArithmeticError,RecursionError):
            return False
    return review
