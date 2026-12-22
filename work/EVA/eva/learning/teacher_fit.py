"""Pre-foreign fit attestation for an automatically derived native teacher.

Correct recipe contrast labels remain a bounded experimental signal, not a
guarantee of downstream use. Only one fitting rule is offered to the protected
foreign gate. The caller must not choose another rule based on that gate.
"""
from copy import deepcopy

from ..dsl import MAX_STEPS
from ..kernel import canonical,digest

FEATURE_CAP=40
FIT_FINALISTS=4
FIT_PROTOCOL="native-teacher-exact-fit-then-one-foreign-v1"


def seal_key(origin):
    return "recipe_teacher_fit:"+origin["teacher_content"]


def _exact(result, gold):
    if not isinstance(result,dict):
        return False
    a=result.get("outputs")
    costs=result.get("steps")
    return (set(result)=={"outputs","steps"} and isinstance(a,list) and isinstance(costs,list)
            and len(a)==len(costs)==len(gold) and all(type(s) is int and 0<s<=MAX_STEPS for s in costs)
            and all(type(v) is bool and v is truth for v,truth in zip(a,gold)))


async def select(training_only, available, stages, fit, check, ready):
    """Inputs are visible only; never probe the validation split here."""
    if (training_only.holdout or training_only.input_type!="nums" or training_only.output_type!="bool"
            or not 4<=len(training_only.training)<=60 or len(stages) not in (1,2)):
        raise ValueError("invalid_native_teacher_fit_view")
    xs,ys=map(list,zip(*training_only.training))
    if any(type(y) is not bool for y in ys):
        raise ValueError("invalid_native_teacher_fit_labels")
    trials=[]
    total=0
    spent_finalists=0
    seen=set()
    proof={"protocol":FIT_PROTOCOL,"visible_dataset_hash":digest(training_only.training),
           "fit_count":len(xs),"feature_cap":FEATURE_CAP,"finalist_cap":FIT_FINALISTS,"stages":trials}

    def result(reason=None, selected=None, strategy=None):
        return selected,strategy,{**proof,"feature_attempts":total,"fit_finalists":spent_finalists,
                                  "candidate_hash":digest(selected["program"]) if selected else None,
                                  "fit_status":reason or "exact"}

    for strategy in stages:
        if not ready():
            return result("authority_unavailable")
        candidates,n=await fit(training_only,available,strategy,FEATURE_CAP-total)
        if type(n) is not int or not 0<=n<=FEATURE_CAP-total:
            raise ValueError("native_teacher_fit_budget_inconsistent")
        total+=n
        # Set limits across the optional, training-only next strategy too.
        plans=[]
        for candidate in candidates:
            if spent_finalists+len(plans)>=FIT_FINALISTS:
                break
            key=canonical(candidate["program"])
            if key in seen:
                continue
            seen.add(key)
            plans.append(deepcopy(candidate))
        record={"method":strategy,"feature_attempts":n,"measured":[]}
        trials.append(record)
        if not ready():
            return result("authority_unavailable")
        if plans:
            spent_finalists+=len(plans)
            programs=[candidate["program"] for candidate in plans]
            try:
                forward=await check(programs,xs,available)
                if not ready():
                    return result("authority_unavailable")
                replay=await check(programs,xs,available)
            except (ValueError,RuntimeError,TimeoutError,ArithmeticError,TypeError):
                return result("fit_replay_unavailable")
            if not ready():
                return result("authority_unavailable")
            if (not isinstance(forward,list) or not isinstance(replay,list)
                    or len(forward)!=len(plans) or len(replay)!=len(plans)):
                return result("fit_replay_unavailable")
            chosen=None
            for proposal,a,b in zip(plans,forward,replay):
                verified=a==b and _exact(a,ys) and _exact(b,ys)
                record["measured"].append({"program_hash":digest(proposal["program"]),
                                            "independent_repeat":a==b,"fit_exact":verified})
                if verified and chosen is None:
                    chosen=proposal
            if chosen is not None:
                return result(selected=chosen,strategy=strategy)
        if total>=FEATURE_CAP or spent_finalists>=FIT_FINALISTS:
            break
    return result("no_candidate_reproduces_fit_labels")
