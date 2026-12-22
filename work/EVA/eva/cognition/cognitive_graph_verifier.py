"""Independent held-out operator execution for local graph claims."""
from copy import deepcopy

from ..kernel import digest
from ..dsl import node
from ..laboratory import evaluate_worker
from .cognitive_graph import compile, projection, _decode

MAX_HOLDOUT=16
MIN_HOLDOUT=6
MAX_STEPS_PER_CASE=24


class ReviewInterrupted(RuntimeError):
    """An outstanding local experiment may not start/commit another arm."""


async def assess(proposal, holdout, scratch, *, admitted=None, precommitted=None, majority=None):
    def guard():
        if admitted is not None and not admitted():
            raise ReviewInterrupted("graph_review_no_longer_admitted")
    # No held-out label is sent to a candidate, and neither graph chooses cases.
    if not MIN_HOLDOUT<=len(holdout)<=MAX_HOLDOUT or any(type(c.found) is not bool for c in holdout):
        raise ValueError("inadequate_graph_holdout")
    inputs=[projection(c.projection) for c in holdout]
    ids=[digest(value) for value in inputs]
    goals=[c.found for c in holdout]
    if (len(set(ids))!=len(ids) or set(ids)&set(proposal.training_ids)
            or any(goals.count(truth)<2 for truth in (True,False))):
        raise ValueError("graph_holdout_overlap_or_one_class")
    candidate, baseline=deepcopy(proposal.candidate),deepcopy(proposal.baseline)
    if len(_decode(candidate)[1])<2 or len(_decode(baseline)[1])!=1:
        raise ValueError("graph_role_composition_contract")
    arms=[compile(baseline),compile(candidate)]
    forward=precommitted is not None
    if forward != (majority is not None) or (forward and (
            type(majority) is not bool or len(precommitted)!=len(inputs) or any(
                len(row)!=3 or any(type(value) is not bool for value in row) for row in precommitted))):
        raise ValueError("invalid_forward_predictions")
    if forward:
        arms.append({"input_type":"nums","output_type":"bool","ast":node("const","bool",value=majority)})
    guard()
    measured=await evaluate_worker(arms,inputs,{},scratch)
    guard()
    replay=await evaluate_worker(arms[::-1],inputs[::-1],{},scratch)
    guard()
    n=len(inputs)
    repeatable=(len(measured)==len(replay)==len(arms) and all(
        set(row)=={"outputs","steps"} and len(row["outputs"])==len(row["steps"])==n
        and all(type(output) is bool for output in row["outputs"])
        and all(type(steps) is int and 0<steps<=MAX_STEPS_PER_CASE for steps in row["steps"])
        for row in [*measured,*replay]) and all(
            a["outputs"]==b["outputs"][::-1] and a["steps"]==b["steps"][::-1]
            for a,b in zip(measured,replay[::-1])))
    exact_base=exact_new=harm=0
    costs=[]
    extras={}
    if repeatable:
        old,new=measured[:2]
        exact_base=sum(a is label for a,label in zip(old["outputs"],goals))
        exact_new=sum(a is label for a,label in zip(new["outputs"],goals))
        harm=sum(a is label and b is not label for a,b,label in zip(old["outputs"],new["outputs"],goals))
        costs=[sum(arm["steps"]) for arm in measured]
    passed=repeatable and exact_new==n and exact_new-exact_base>=2 and harm==0
    if forward:
        same=repeatable and precommitted==[list(row) for row in zip(*(arm["outputs"] for arm in measured))]
        exact_majority=sum(f is y for f,y in zip(measured[2]["outputs"],goals)) if repeatable else None
        passed=passed and same and exact_new-exact_majority>=2
        extras={"precommitted_predictions_replayed":same,"majority_exact":exact_majority,
                "comparators":["training_selected_atomic","composition","training_majority"]}
    return {**extras,"passed":passed,"repeatable":repeatable,"holdout_exact":exact_new,"baseline_exact":exact_base,
            "harm":harm,"cases":n,"dsl_steps":costs,"candidate_hash":digest(candidate),
            "baseline_hash":digest(baseline),"holdout_projections":sorted(ids),
            "reason":"exact_residual_improvement" if passed else "not_independently_validated"}
