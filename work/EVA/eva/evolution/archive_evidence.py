"""Behavior evidence only on the same independently evaluated typed oracle."""
from dataclasses import dataclass
from math import isclose
import re
from statistics import fmean

from ..dsl import TYPES, typecheck
from ..kernel import digest
from ..learning import input_signature

VERSION = 2
_SHA = re.compile(r"[0-9a-f]{64}\Z")


@dataclass(frozen=True)
class Probe:
    receipt: dict
    outcomes: dict


def shape(program):
    if not isinstance(program,dict):
        return None
    ins,outs=program.get("input_type"),program.get("output_type")
    if not isinstance(ins,str) or not isinstance(outs,str) or ins not in TYPES or outs not in TYPES:
        return None
    return ins,outs


def _indexed(input_type,output_type,inputs,outputs):
    if not (isinstance(inputs,(tuple,list)) and isinstance(outputs,(tuple,list)) and 4<=len(inputs)==len(outputs)<=60):
        return None
    result={}
    for value,output in zip(inputs,outputs):
        if not typecheck(value,input_type) or not typecheck(output,output_type):
            return None
        key=digest([input_type,input_signature(value)])
        if key in result:
            return None
        result[key]=output
    return result


def _oracle(task_key,types,expected):
    return digest([task_key,types,sorted((key,input_signature(out)) for key,out in expected.items())])


def _verified(store,task_key,program,experiment):
    types=shape(program)
    if (not types or not isinstance(task_key,str) or not 1<=len(task_key)<=120
            or not isinstance(experiment,str) or not 1<=len(experiment)<=64):
        return None
    record=store.get("experiments",experiment,{})
    checked=store.get("operational","isolated-learning-check:"+experiment,{})
    program_hash=digest(program)
    skills_hash=checked.get("skills_hash")
    if (record.get("independent_replay") is not True or record.get("repeatable") is not True
            or record.get("error") is not None or checked.get("experiment_hash")!=digest(record)
            or checked.get("program_hash")!=program_hash or checked.get("archive_task")!=task_key
            or not isinstance(skills_hash,str) or not _SHA.fullmatch(skills_hash)):
        return None
    expected=_indexed(*types,record.get("inputs"),record.get("expected"))
    outcomes=_indexed(*types,record.get("inputs"),record.get("outputs"))
    if expected is None or outcomes is None:
        return None
    return Probe({"version":VERSION,"experiment":experiment,"experiment_hash":checked["experiment_hash"],
                  "program_hash":program_hash,"skill_context_hash":skills_hash,
                  "oracle":_oracle(task_key,types,expected),"case_count":len(expected)},outcomes)


def measure(store,task,program,result,experiment,skills):
    """Bind the actual result and oracle the current normal evaluator received."""
    try:
        types=shape(program)
        if types!=(task.input_type,task.output_type):
            return None
        now=_verified(store,task.key,program,experiment)
        if (not now or now.receipt["experiment_hash"]!=digest(result)
                or now.receipt["skill_context_hash"]!=digest(skills)):
            return None
        xs,ys=map(list,zip(*task.holdout))
        exact=_indexed(*types,xs,ys)
        return now if exact and _oracle(task.key,types,exact)==now.receipt["oracle"] else None
    except (AttributeError,KeyError,ValueError,TypeError,ArithmeticError):
        return None


def archived(store,row):
    """Legacy/reconstructed archive vectors cannot manufacture behavior."""
    try:
        receipt=row.get("behavior_probe")
        if not isinstance(receipt,dict) or receipt.get("version")!=VERSION:
            return None
        known=_verified(store,row["task"],row["program"],receipt["experiment"])
        return known if known and known.receipt==receipt else None
    except (AttributeError,KeyError,ValueError,TypeError,ArithmeticError):
        return None


def discordance(first,second):
    """Per-case typed disagreement, not an estimate outside these probes."""
    if (not first or not second or first.receipt["oracle"]!=second.receipt["oracle"]
            or first.outcomes.keys()!=second.outcomes.keys()):
        return None
    def equal(a,b):
        if type(a) in (int,float) and type(b) in (int,float):
            return isclose(a,b,rel_tol=1e-10,abs_tol=1e-9)
        return input_signature(a)==input_signature(b)
    return fmean(not equal(value,second.outcomes[key]) for key,value in first.outcomes.items())
