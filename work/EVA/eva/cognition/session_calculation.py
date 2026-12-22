"""Typed-plan feedback and the distinction between closure and verification."""
import re

from ..dsl import SIGNATURES

# A typed, fixed adapter to the existing validated map/item AST. No new
# interpreter operations, arbitrary lambda bodies or user-supplied code.
MAP_OPERATIONS = {"map/"+op: ((args[0]+"s",), out+"s")
                  for op,(args,out) in SIGNATURES.items()
                  if len(args)==1 and args[0] in {"num","text"} and out in {"num","text"}}


def catalogue_map(types):
    return {k:",".join(args)+" → "+out for k,(args,out) in MAP_OPERATIONS.items() if args[0] in types}


# Only runtime aliases and step locators are persisted as diagnostics. A
# rejected value may be arbitrary model text; never echo it back or log it.
OPERAND = re.compile(r"(?:[ASHOM][0-9]{1,3}(?:_[0-9]{1,3})?(?:\.[A-Za-z0-9_]{1,24}){0,2}|@[0-9]{1,3})", re.ASCII)


def safe_ref(arg):
    return arg if isinstance(arg,str) and OPERAND.fullmatch(arg) else "unrecognized"


class ArgumentReferenceError(ValueError):
    def __init__(self, arg, step, position, values, nodes, count):
        super().__init__("unknown_or_forward_argument")
        ref=safe_ref(arg)
        if ref=="unrecognized":
            why="invalid_syntax"
        elif ref.startswith("@"):
            n=int(ref[1:])
            why="forward_step" if step<=n<=count and str(n)==ref[1:] else "unknown_step"
        else:
            why="operand_not_sent_or_unknown"
        allowed=[r for r in values if safe_ref(r)==r]
        batch=next((r for r in allowed if r.endswith("._batch_input")),None)
        self.detail={"step":step,"argument":position,"reference":ref,"reference_kind":why,
                     "allowed_prior_steps":["@"+n for n in nodes],"allowed_operands":allowed[:8],
                     **({"batch_operand":batch} if batch else {})}


def outline(value, allowed_operations):
    return [{"op":s["op"] if s["op"] in allowed_operations else "unrecognized",
             "args":[safe_ref(a) for a in s["args"]]} for s in value["steps"]]


def unresolved_calculation(journal):
    """Do not equate no execution, one measured scope and an independent pass."""
    for entry in reversed(journal):
        if entry.get("action")!="calculate" and entry.get("phase")!="calculate":
            continue
        if entry["kind"]=="measured_result" and entry.get("status")=="reproduced":
            return None
        if entry["kind"] in {"method_failure","technical_failure","format_failure","execution_failure"}:
            return entry
    return None


def feedback(journal):
    entry=unresolved_calculation(journal)
    if not entry:
        return None
    return {"action":"calculate","status":entry["status"],"measurement":"not_produced_by_failed_plan",
            **({"reference_issue":entry["plan_error"]} if entry.get("plan_error") else {})}
