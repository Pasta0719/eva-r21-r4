"""An untrusted, data-only handoff from measured research to an evaluator.

No decision, key, training sample or label leaves this envelope. Matching a
submission binds only a request; all evaluator policy and authority still
come from the protected side.
"""
import json
import re

from ..dsl import node
from ..kernel import canonical, digest
from . import proposal_methods

KIND = "ordinary_research_submission"
PREFIX = KIND + ":"
WIRE = "eva-research-submission/1"
MAX_BYTES = 4096
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_OWNER = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\Z")


def _typed_method(program):
    """Lift a unary/map solution skeleton from its single bound data operand.

    Exact membership in the existing proposal generator is mandatory. A
    fixed literal, loaded skill, or expression outside its language never
    gets silently translated into a candidate-generation method.
    """
    if type(program) is not dict or program.get("input_type") != "bool":
        raise ValueError("research_submission_bound_program")
    ins = None
    stages = []

    def visit(tree, element=False):
        nonlocal ins
        op, kind = tree["op"], tree["type"]
        args = tree.get("args", ())
        if not element and op == "const" and ins is None:
            ins = kind
            return node("input", kind)
        if element and op == "item":
            return tree
        if not element and op == "map" and len(args) == 2:
            source = visit(args[0])
            stages.append({"op":"element_scope","kind":source["type"][:-1]})
            body = visit(args[1], element=True)
            stages.append({"op":"element_lift","kind":kind})
            return node(op, kind, source, body)
        if len(args) != 1 or not any(op == name for name, _, _ in proposal_methods.UNARY):
            raise ValueError("research_submission_not_reusable")
        child = visit(args[0], element=element)
        stages.append({"op":"element_unary" if element else "whole_unary","kind":kind})
        return node(op, kind, child)

    ast = visit(program["ast"])
    plan = {"version":1,"role":proposal_methods.ROLE,"input_type":ins,
            "output_type":program["output_type"],"stages":stages}
    shape = {"input_type":ins,"output_type":program["output_type"],"ast":ast}
    if shape not in proposal_methods.generate(plan)["proposals"]:
        raise ValueError("research_submission_unmatched_program")
    return plan


def _hex(value):
    return type(value) is str and _SHA.fullmatch(value) is not None


def _encode(owner, parent, epoch, plan, session, observation, execution):
    return canonical({"format":WIRE,"owner":owner,"evaluated_parent":parent,"pointer_epoch":epoch,
        "plan":plan,"session":session,"local_observation":observation,"execution":execution})


def decode(raw):
    """Validate untrusted transport bytes before touching protected inputs."""
    if type(raw) is not str or not 1 <= len(raw) <= MAX_BYTES:
        raise ValueError("research_submission_wire_bounds")
    try:
        if len(raw.encode("utf-8")) > MAX_BYTES:
            raise ValueError("research_submission_wire_bounds")
        row = json.loads(raw)
        if (type(row) is not dict or set(row)!={"format","owner","evaluated_parent","pointer_epoch",
                "plan","session","local_observation","execution"} or raw!=canonical(row) or row["format"]!=WIRE
                or type(row["owner"]) is not str or not _OWNER.fullmatch(row["owner"])
                or not _hex(row["evaluated_parent"]) or not _hex(row["execution"])
                or type(row["pointer_epoch"]) is not int or not 0 <= row["pointer_epoch"] < 2**63
                or any(type(row[k]) is not str or not row[k].startswith(prefix)
                       or not _hex(row[k][len(prefix):]) for k,prefix in (
                       ("session","cognition-session:"),("local_observation","cognition-stall:")))):
            raise ValueError("research_submission_wire_shape")
        proposal_methods.generate(row["plan"])
    except (RecursionError, UnicodeError, TypeError, KeyError) as exc:
        raise ValueError("research_submission_wire_shape") from exc
    return row


def coordinates(raw, *, owner, parent, epoch, plan_sha256):
    """Match evaluator-owned coordinates; not consent, signature or verdict."""
    row = decode(raw)
    if ((row["owner"], row["evaluated_parent"], row["pointer_epoch"], digest(row["plan"]))
            != (owner, parent, epoch, plan_sha256) or type(epoch) is not int):
        raise PermissionError("research_submission_protected_scope_mismatch")
    return digest([WIRE,raw])


def from_cases(cases):
    """A narrow, data-free projection of the programs actually executed."""
    if not cases or any(len(case[2]) != 1 or case[3] for case in cases):
        return None
    try:
        plan=_typed_method(cases[0][1])
        return plan if all(_typed_method(case[1]) == plan for case in cases[1:]) else None
    except (ValueError, KeyError, TypeError):
        return None


def input_fingerprint(kind, value):
    """Internal equality key; never exported with the proposal or to inference."""
    from . import input_signature
    return digest(["ordinary-research-measured-input/1", kind, input_signature(value)])


def measured_input_fingerprints(cases, kind):
    values = set()
    for _, program, _, _ in cases:
        found = []
        todo = [program["ast"]]
        while todo:
            item = todo.pop()
            if item["op"] == "const":
                found.append(item)
            todo.extend(item.get("args", ()))
        if len(found) != 1 or found[0]["type"] != kind:
            return None
        values.add(input_fingerprint(kind, found[0]["value"]))
    return sorted(values) or None


def _checked_fingerprints(receipt, count):
    keys = receipt.get("research_inputs")
    if (type(keys) is not list or not 1 <= len(keys) <= count or
            any(not _hex(key) for key in keys) or sorted(set(keys)) != keys):
        return None
    return tuple(keys)


def excluded_inputs(store, key, pin):
    """Deny known overlaps. Local provenance alone cannot certify freshness."""
    raw = read_pending(store, key)
    if raw is None or digest([WIRE,raw]) != pin:
        raise PermissionError("research_submission_protected_scope_mismatch")
    wire = decode(raw)
    from ..cognition.research_trial import MAX_CASES
    receipt = store.get("operational", wire["local_observation"], {})
    keys = _checked_fingerprints(receipt, MAX_CASES)
    if not keys:
        raise PermissionError("research_submission_exploration_scope_missing")
    return {wire["plan"]["input_type"]: frozenset(keys)}


def publish(store, session, entry, plan):
    """Retain at most one pending request for a plan per current parent epoch.

    Invoked inside the ordinary measurement commit. A local row must always
    be treated as untrusted by a distinct evaluator, even if it passed here.
    """
    from ..cognition.research_trial import experience_projection

    if not store.db.in_transaction or plan is None:
        return None
    sid=session["id"]
    sources=entry.get("provenance",[])
    receipt=entry.get("isolated_outcome_receipt")
    if not experience_projection(store,{**entry,"session_id":sid},sources):
        return None
    try:
        proof = store.get("operational", receipt, {})
        if (proof["research_method_sha256"] != digest(plan) or
                not _checked_fingerprints(proof, entry["paired_research"]["cases"])):
            return None
        owner,parent=store.identity()["id"],store.genome()["genome_id"]
        epoch=store.genome_pointer_epoch(owner,parent)
        raw=_encode(owner,parent,epoch,plan,sid,receipt,entry["execution_key"])
        decode(raw)
    except (ValueError, KeyError, TypeError):
        return None
    key=PREFIX+digest([WIRE,owner,parent,epoch,plan])
    if store.get("operational",key) is not None:
        return None
    with store.local_experience():
        store.put("operational",key,{"kind":KIND,"state":"untrusted_pending","wire":raw,"_local_experience":True,
                                     "proposal_sha256":digest([WIRE,raw])})
    return key


def read_pending(store, key):
    """Export just the detached wire after rechecking the ordinary provenance.

    For intake from a pinned (potentially untrusted) EVA profile; callers
    must not use this DB as the source of authority, reference or baseline.
    """
    from ..cognition.research_trial import experience_projection
    from ..cognition.stall_evidence import locator

    if type(key) is not str or not key.startswith(PREFIX) or not _hex(key[len(PREFIX):]):
        return None
    row=store.get("operational",key,{})
    try:
        if (type(row) is not dict or row.get("kind")!=KIND or row.get("state")!="untrusted_pending"
                or row.get("_local_experience") is not True):
            return None
        raw=row["wire"]
        wire=decode(raw)
        owner,parent=store.identity()["id"],store.genome()["genome_id"]
        epoch=store.genome_pointer_epoch(owner,parent)
        if (key!=PREFIX+digest([WIRE,owner,parent,epoch,wire["plan"]])
                or coordinates(raw,owner=owner,parent=parent,epoch=epoch,plan_sha256=digest(wire["plan"]))
                !=row["proposal_sha256"]):
            return None
        session=store.get("operational",wire["session"],{})
        receipt=store.get("operational",wire["local_observation"],{})
        size=receipt.get("journal_size")
        journal=session["journal"]
        if type(size) is not int or not 1<=size<=len(journal):
            return None
        entry=journal[size-1]
        fields=("phase","output_hash","execution_hash","adopted_source_receipt","evidence_locations","paired_research_hash","research_method_sha256")
        if "research_inputs" in receipt:
            if not _checked_fingerprints(receipt,entry["paired_research"]["cases"]):
                return None
            fields += ("research_inputs",)
        if (entry.get("isolated_outcome_receipt")!=wire["local_observation"]
                or entry.get("execution_key")!=wire["execution"]
                or receipt["output_hash"]!=digest(entry["outputs"])
                or receipt["research_method_sha256"]!=digest(wire["plan"])
                or locator(wire["session"],"isolated_outcome","reproduced",size,{k:receipt[k] for k in fields})
                !=wire["local_observation"]
                or not experience_projection(store,{**entry,"session_id":wire["session"]},entry["provenance"])):
            return None
        return raw
    except (ValueError, KeyError, TypeError, AttributeError, PermissionError, IndexError):
        return None


def has_valid_local_submission(store):
    """Latest untrusted proposals only; protected disposition is unknown.

    The probe may miss an older proposal and cannot tell if a locally valid
    proposal was previously evaluated, claimed or rejected. Do not retry or
    derive authority from this display hint.
    """
    from sqlite3 import Error as SQLiteError
    from ..cognition.development_records import _read_snapshot

    try:
        with _read_snapshot(store):
            rows = store.rows("operational", 16, kind=KIND)
            return any(read_pending(store, key) is not None for key, _ in rows)
    except (SQLiteError, OSError, ValueError, TypeError, KeyError):
        return False
