"""Search and independently verify a candidate typed advisory routing graph.

Selection receives only training scenarios. The independent verifier takes
separately authored held-out deliveries and uses the existing DSL subprocess.
These helpers do not authorize any activation or modify the genome.
"""
from dataclasses import dataclass

from ..dsl import MAX_BATCH_EXECUTIONS, node
from ..kernel import canonical, digest
from ..laboratory import evaluate_worker
from .route_contract import OUTPUTS, available_additions, deliver, signal, validate

MAX_SCENARIOS = 32


@dataclass(frozen=True)
class Case:
    frame: dict
    expected: dict


@dataclass(frozen=True)
class Proposal:
    routes: tuple
    baseline: tuple
    training_ids: frozenset


def _case_fingerprint(case):
    # Ignore metadata, role fields outside the contract, and raw details that
    # project to the same typed values. This is not a proof of domain split.
    projected=[]
    for role in sorted(OUTPUTS):
        v=signal(role,case.frame)
        projected.append((role, (float(v) or 0.) if OUTPUTS[role][1]=="num" else v))
    return digest(projected)


def _cases(cases, minimum):
    if not minimum <= len(cases) <= MAX_SCENARIOS:
        raise ValueError("invalid_route_trial_size")
    ids = frozenset(_case_fingerprint(case) for case in cases)
    if len(ids) != len(cases):
        raise ValueError("duplicate_route_trial_frame")
    return ids


def propose(baseline, training):
    prior = validate(baseline)
    training_ids = _cases(training, 2)

    def grade(links):
        return sum(canonical(deliver(links, case.frame)) == canonical(case.expected) for case in training)

    # Deterministic bounded single-edge neighborhoods, including replacing an
    # obsolete edge; no evaluation examples enter this search.
    candidates = set(available_additions(prior))
    for idx in range(len(prior)):
        reduced = (*prior[:idx],*prior[idx+1:])
        candidates.add(reduced)
        candidates.update(available_additions(reduced))
    if not candidates:
        return None
    best = min(candidates,key=lambda links:(-grade(links),len(links),links))
    return Proposal(best,prior,training_ids) if grade(best) > grade(prior) else None


def _signature(projected):
    # Serialize typed values before hashing, so True and 1 are not the same.
    return ["E:" + digest([role, value]) for role,value in sorted(projected.items())]


async def compare(proposal, holdout, scratch):
    holdout_ids = _cases(holdout,3)
    if not holdout_ids.isdisjoint(proposal.training_ids):
        raise ValueError("route_trial_training_overlap")
    before, after = validate(proposal.baseline), validate(proposal.routes)

    def encoded(links):
        items=[]
        for case in holdout:
            routed = deliver(links, case.frame)
            items.append({dst:_signature(data) for dst,data in routed.items()})
        return items

    baseline, candidate = encoded(before), encoded(after)
    expected=[{dst:_signature(values) for dst,values in case.expected.items()} for case in holdout]
    destinations=sorted({dst for rows in (baseline,candidate,expected) for row in rows for dst in row})
    if not destinations:
        return {"passed":False,"reason":"no_scored_delivery"}
    # Both arms are evaluated on every holdout in one bounded worker request.
    # Oversized comparisons produce no utility or acceptance verdict.
    if 2 * len(holdout) * len(destinations) > MAX_BATCH_EXECUTIONS:
        return {"passed":False,"repeatable":False,"reason":"route_trial_batch_limit"}
    programs=[{"input_type":"graph","output_type":"texts","ast":
              node("neighbors","texts",node("input","graph"),node("const","text",value=dst))}
              for dst in destinations]
    measured=await evaluate_worker(programs,[*baseline,*candidate],{},scratch)
    replicate=await evaluate_worker(programs,[*baseline,*candidate],{},scratch)
    n=len(holdout)
    expected_per_port=[[row.get(dst,[]) for row in expected] for dst in destinations]
    valid=replicate==measured and all("error" not in result and len(result.get("outputs",[]))==2*n
                                    for result in measured)
    def exact(offset):
        return sum(all(got["outputs"][offset+i] == goal[i] for got,goal in zip(measured,expected_per_port))
                   for i in range(n)) if valid else 0
    base_count, candidate_count = exact(0),exact(n)
    passed=valid and candidate_count==n and base_count < candidate_count
    return {"passed":passed,"repeatable":valid,"baseline_exact":base_count,
            "candidate_exact":candidate_count,"cases":n,"candidate_id":digest(canonical(after)),
            "reason":"validated_improvement" if passed else
                ("independent_worker_failure" if not valid else "no_independent_improvement")}
