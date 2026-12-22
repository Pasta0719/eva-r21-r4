"""Propose a correctness-only recipe-use teacher from measured local pairs.

Legacy attempt-based projections stay diagnostic. They cannot train the current
teacher or change the meaning of a previously adopted operator-controlled policy.
"""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from math import isclose
from sqlite3 import Error as SQLError
from . import Task, input_signature
from ..dsl import TYPES, typecheck
from ..kernel import digest
from ..laboratory import PAIRED_TRIAL_BUDGET as TRIAL_BUDGET, PAIRED_TRIAL_ROLES as TRIAL_ROLES
from ..laboratory import PAIRED_TRIAL_VERSION as TRIAL_VERSION
from .recipe_origin import skill_disjoint, verified_split

TRIAL_PREFIX="paired-acquisition:"
HISTORICAL_TRIAL_VERSION=3
TEACHER_VERSION=1
TEACHER_SCHEMA="recipe-use-heldout-correctness"
COHORT_SCOPE="recent-wrapper-window-v1"
HISTORY_ROWS=1024
HISTORY_PAIRS=192
TEACHER_SPLIT_CAP=60
MIN_PER_CLASS=2


def _set_key(kind, values):
    # Numeric encodings and reordering cannot manufacture a fresh experiment.
    return digest([kind,sorted({digest(input_signature(x)) for x in values})])


def partition_key(task):
    return _set_key(task.input_type,[x for x,_ in task.holdout])


def pair_protocol(trial):
    """Common proof created from both search outcomes, before either holdout worker."""
    keys=("kind","version","pair_run","task","input_type","output_type","training_hash","training_count",
          "holdout_hash","partition","skills_hash","recipe_hashes","recipe_origins","per_arm_budget","strategy")
    conditions=("attempts","program_hash","input_type","output_type","skill_origins")
    if (not isinstance(trial.get("pair_run"),str) or not 1<=len(trial["pair_run"])<=64
            or set(trial["arms"])!=set(TRIAL_ROLES)):
        raise ValueError("malformed_pair_protocol")
    return digest({**{k:trial[k] for k in keys},
                   "arms":{name:{k:trial["arms"][name][k] for k in conditions} for name in TRIAL_ROLES}})


def arm_protocol(proto, role, attempts):
    return {"version":TRIAL_VERSION,"pair_protocol":proto,"role":role,"attempts":attempts}


def _task_features(inp, out, training_count):
    """Describe the paired task without looking at either arm's results."""
    return [1., 0., training_count/60, float(inp in {"nums", "texts", "graph"}),
            float(out in {"num", "bool"}), float(inp == out)]


def _verify_pair(store, trial_id, task, *, current_only=False):
    trial=store.get("operational",TRIAL_PREFIX+trial_id,{})
    version=trial.get("version")
    if (type(version) is not int or version not in (HISTORICAL_TRIAL_VERSION,TRIAL_VERSION)
            or (current_only and version!=TRIAL_VERSION) or task.startswith(("policy:","telemetry:"))
            or trial.get("kind")!="local_paired_acquisition"
            or digest(trial)!=trial_id or trial.get("task")!=task
            or trial.get("strategy")!="compose" or trial.get("per_arm_budget")!=TRIAL_BUDGET
            or not trial.get("recipe_hashes")):
        return None
    inp,out=trial["input_type"],trial["output_type"]
    count=trial["training_count"]
    if inp not in TYPES or out not in TYPES or type(count) is not int or not 4<=count<=60:
        return None
    try:
        proto=pair_protocol(trial) if version==TRIAL_VERSION else None
    except (ValueError, KeyError, AttributeError, TypeError):
        return None
    results=[]
    keys=[]
    attempts=[]
    for arm in TRIAL_ROLES:
        conditions=trial["arms"][arm]
        key,n=conditions["experiment"],conditions["attempts"]
        if (not isinstance(key,str) or key in keys or type(n) is not int or not 1<=n<=trial["per_arm_budget"]
                or (conditions["input_type"],conditions["output_type"])!=(inp,out)):
            return None
        result=store.get("experiments",key,{})
        check=store.get("operational","isolated-learning-check:"+key,{})
        expected_check={"experiment_hash":conditions["experiment_hash"],
                        "program_hash":conditions["program_hash"],"skills_hash":trial["skills_hash"],
                        **({"acquisition_trial":arm_protocol(proto,arm,n)} if proto is not None else {})}
        if (check!=expected_check or digest(result)!=conditions["experiment_hash"]
                or result.get("repeatable") is not True or result.get("independent_replay") is not True
                or result.get("local_examples") is not True or result.get("error") is not None):
            return None
        xs,ys,outputs=(result[k] for k in ("inputs","expected","outputs"))
        if (not 4<=len(xs)==len(ys)==len(outputs)<=60
                or not all(typecheck(x,inp) for x in xs) or not all(typecheck(y,out) for y in [*ys,*outputs])
                or digest(list(zip(xs,ys)))!=trial["holdout_hash"] or _set_key(inp,xs)!=trial["partition"]):
            return None
        keys.append(key)
        attempts.append(n)
        results.append(result)
    # Features must not be selected from either arm's holdout transcript.
    features=_task_features(inp, out, count)
    heldout_cases={digest([inp,input_signature(x)]) for x in results[0]["inputs"]}
    if not all(skill_disjoint(store,skill,proof,heldout_cases)
               for arm in trial["arms"].values() for skill,proof in arm["skill_origins"]):
        return None
    hashes,origins=trial["recipe_hashes"],trial["recipe_origins"]
    if (not 1<=len(hashes)==len(origins)<=8 or not all(
            verified_split(store,inp,recipe,origin,heldout_cases) for recipe,origin in zip(hashes,origins))):
        return None
    return f"{inp}>{out}",features,results,keys,heldout_cases,attempts


def _measure(store, trial_id, task, *, current_only=False):
    """Historical inspection ABI. The old attempt-based Boolean is not a label."""
    pair=_verify_pair(store,trial_id,task,current_only=current_only)
    if pair is None:
        return None
    family,features,results,keys,cases,attempts=pair
    old_gain=(results[1].get("all_examples_matched") is True and
              (results[0].get("all_examples_matched") is not True or attempts[1]<attempts[0]))
    return family,features,old_gain,keys,cases


def _exact(answer, expected):
    if type(expected) in (int,float):
        return type(answer) in (int,float) and isclose(answer,expected,rel_tol=1e-10,abs_tol=1e-9)
    return type(answer) is type(expected) and answer==expected


@dataclass(frozen=True)
class Contrast:
    correctness: str
    attempts: str
    label: bool | None


def _contrast(results, attempts):
    """Separate casewise correctness from search attempts and withheld labels."""
    exact=[[_exact(x,y) for x,y in zip(record["outputs"],record["expected"])] for record in results]
    if any(record.get("all_examples_matched") is not all(flags) for record,flags in zip(results,exact)):
        return Contrast("incomplete","unavailable",None)
    earlier,later=exact
    better=sum(new and not old for old,new in zip(earlier,later))
    worse=sum(old and not new for old,new in zip(earlier,later))
    direction=("fewer_attempts" if attempts[1]<attempts[0] else
               "more_attempts" if attempts[1]>attempts[0] else "same_attempts")
    if better and worse:
        return Contrast("mixed",direction,None)
    if better:
        return Contrast("exact_correctness_gain" if all(later) else "partial_correctness_gain",
                        direction,True if all(later) else None)
    if worse:
        return Contrast("exact_correctness_harm" if all(earlier) else "partial_correctness_harm",
                        direction,False if all(earlier) else None)
    if all(earlier):
        # Identical exact correctness is not evidence of improved correctness;
        # unequal attempt counts are not equal measured CPU or end-to-end cost.
        kind="exact_tie_attempt_delta" if direction!="same_attempts" else "no_measured_benefit"
    else:
        kind="no_measured_benefit"
    return Contrast(kind,direction,None)


@dataclass(frozen=True)
class Witness:
    family: str
    features: list
    cases: frozenset
    experiments: tuple
    trial_id: str
    result: Contrast
    historical_gain: bool


def _inventory(store):
    """Enumerate one read-consistent bounded cohort, with no scheduler or writes."""
    db=getattr(store,"db",None)
    own_read=db is not None and not db.in_transaction
    if own_read:
        db.execute("BEGIN")
    try:
        return _inventory_view(store)
    finally:
        if own_read:
            db.rollback()


def _inventory_view(store):
    """Cap scans/proofs; completeness of this scope never means all history."""
    report={"schema":TEACHER_SCHEMA,"version":TEACHER_VERSION,"cohort_scope":COHORT_SCOPE,
            "history_row_limit":HISTORY_ROWS,"history_pair_limit":HISTORY_PAIRS,
            "history_complete":True,"cohort_complete":True,"bounded_reasons":[],
            "scanned_rows":0,"duplicate_wrappers":0,"reported_incomplete":0,"unverified_pairs":0,
            "queried_pairs":0,"verified_pairs":0}
    try:
        rows=store.rows("learning_results",HISTORY_ROWS+1)
    except (SQLError,ValueError,TypeError,AttributeError,RecursionError,UnicodeError):
        report.update(history_complete=False,cohort_complete=False,bounded_reasons=["history_unreadable"])
        return [],report
    report["scanned_rows"]=min(len(rows),HISTORY_ROWS)
    if len(rows)>HISTORY_ROWS:
        report["history_complete"]=False
        report["bounded_reasons"].append("history_row_limit")
    keys={}
    for _,row in rows[:HISTORY_ROWS]:
        if not isinstance(row,dict):
            report["reported_incomplete"]+=1
            continue
        wrapper=row.get("acquisition_method_trial")
        task=row.get("task")
        if wrapper is None:
            continue
        trial_id=wrapper.get("local_receipt_id") if isinstance(wrapper,dict) else None
        if (type(trial_id) is not str or len(trial_id)!=64 or not all(c in "0123456789abcdef" for c in trial_id)
                or type(task) is not str or not 1<=len(task)<=120):
            report["reported_incomplete"]+=1
            continue
        key=(trial_id,task)
        if key in keys:
            report["duplicate_wrappers"]+=1
        keys[key]=None
    if len(keys)>HISTORY_PAIRS:
        report["history_complete"]=False
        report["bounded_reasons"].append("history_pair_limit")
    # When the inspection cap is full, newer referenced pairs replace
    # older ones. Within that declared cohort all that can conflict is
    # verified before any label; evidence outside it is explicitly unknown.
    selected=sorted(list(keys)[:HISTORY_PAIRS])
    report["scope_hash"]=digest([COHORT_SCOPE,HISTORY_ROWS,HISTORY_PAIRS,selected])
    found=[]
    for trial_id,task in selected:
        report["queried_pairs"]+=1
        try:
            proof=_verify_pair(store,trial_id,task,current_only=True)
            if proof is None:
                report["unverified_pairs"]+=1
                continue
            family,features,results,experiments,cases,attempts=proof
            if len(cases)!=len(results[0]["inputs"]):
                # Repeated numeric aliases or raw values are not additional
                # independently held-out environmental observations.
                classification=Contrast("incomplete","unavailable",None)
            else:
                classification=_contrast(results,attempts)
            historic=(results[1].get("all_examples_matched") is True and
                      (results[0].get("all_examples_matched") is not True or attempts[1]<attempts[0]))
            found.append(Witness(family,features,frozenset(cases),tuple(experiments),trial_id,classification,historic))
        except SQLError:
            report.update(history_complete=False,cohort_complete=False)
            report["bounded_reasons"].append("receipt_storage_unreadable")
            break
        except (AttributeError,KeyError,TypeError,ValueError,OverflowError,IndexError,RecursionError):
            report["unverified_pairs"]+=1
    report["verified_pairs"]=len(found)
    return found,report


def harvest(store):
    """Compatibility inspection view, not consumed by the current teacher.

    Keep the historical tuple fields, including their old attempt-inclusive
    interpretation. Within a bounded scan, duplicate rendering is suppressed
    deterministically, as before this API never exposed selection authority.
    """
    found,_=_inventory(store)
    groups={}
    seen_experiments=set()
    seen_cases=set()
    for row in found:
        if set(row.experiments)&seen_experiments or row.cases&seen_cases:
            continue
        seen_experiments.update(row.experiments)
        seen_cases.update(row.cases)
        sig=input_signature(row.features)
        groups.setdefault(row.family,{}).setdefault(sig,[]).append(
            (row.features,row.historical_gain,list(row.experiments)))
    return groups


def _qualified(found,report):
    # Do not elect a winner by update timestamp, or let two copies of one
    # holdout compete for a teacher label. Quarantine each colliding witness.
    refs=Counter(ref for row in found for ref in row.experiments)
    cases=Counter(value for row in found for value in row.cases)
    collision=lambda row: (any(refs[r]>1 for r in row.experiments)
                           or any(cases[c]>1 for c in row.cases))
    withheld=[row for row in found if collision(row)]
    clean=[row for row in found if not collision(row)]
    report.update(overlap_quarantined=len(withheld),
                  correctness=dict(Counter(row.result.correctness for row in found)),
                  attempts=dict(Counter(row.result.attempts for row in found)))
    groups=defaultdict(list)
    for row in clean:
        groups[input_signature(row.features)].append(row)
    # A definite claim cannot silently ignore a same-signature neutral,
    # partial, harm, or mixed witness. Also block any quarantined signature.
    excluded={input_signature(row.features) for row in withheld}
    excluded.update(s for s,rows in groups.items() if len({row.result.label for row in rows})!=1
                    or rows[0].result.label is None)
    eligible={key:rows for key,rows in groups.items() if key not in excluded}
    report["signature_withheld"]=len(excluded)
    report["qualified_signatures"]=len(eligible)
    report["qualified_positive_signatures"]=sum(rows[0].result.label is True for rows in eligible.values())
    report["qualified_negative_signatures"]=sum(rows[0].result.label is False for rows in eligible.values())
    return clean,eligible


def _balanced_split(bucket):
    classes={False:[],True:[]}
    for key,rows in sorted(bucket.items()):
        classes[rows[0].result.label].append((key,rows))
    per=min(TEACHER_SPLIT_CAP//2,len(classes[True]),len(classes[False]))
    if per<MIN_PER_CLASS:
        return []
    chosen=[]
    families=set()
    remaining={label:list(items) for label,items in classes.items()}
    for _ in range(per):
        for label in (False,True):
            pool=remaining[label]
            i=next((i for i,(_,rows) in enumerate(pool) if any(row.family not in families for row in rows)),0)
            sig,rows=pool.pop(i)
            families.update(r.family for r in rows)
            chosen.append((sig,rows))
    return chosen


def _teacher(found,eligible):
    families=sorted({row.family for rows in eligible.values() for row in rows})
    if len(families)<3:
        return None,"insufficient_disjoint_families"
    observed=defaultdict(set)
    for row in found:
        observed[input_signature(row.features)].add(row.family)
    for foreign in families:
        training={}
        holdout={}
        for sig,rows in eligible.items():
            outside=[row for row in rows if row.family!=foreign]
            inside=[row for row in rows if row.family==foreign]
            if outside and foreign not in observed[sig]:
                training[sig]=outside
            if inside and observed[sig]=={foreign}:
                holdout[sig]=inside
        teach=_balanced_split(training)
        test=_balanced_split(holdout)
        # Check both roles AFTER choosing and capping, not just the larger
        # population. Holdout is foreign in both family and feature signature.
        training_families=sorted({row.family for _,rows in teach for row in rows})
        if len(training_families)<2 or not teach or not test or (
                {key for key,_ in teach}&{key for key,_ in test}):
            continue
        def examples(rows):
            return [(bucket[0].features,bucket[0].result.label) for _,bucket in rows]
        task=Task("policy:recipe_use","学習レシピが独立評価の正答を改善するか","nums","bool",examples(teach),examples(test))
        task.validate()
        support={row.trial_id for _,group in (*teach,*test) for row in group}
        receipt={"schema":TEACHER_SCHEMA,"version":TEACHER_VERSION,"holdout_family":foreign,
                 "training_families":training_families,"trial_arms":2*len(support),
                 "training_counts":_class_counts(teach),"holdout_counts":_class_counts(test),
                 "dataset_hash":digest(asdict(task)),
                 "signature":digest([TEACHER_SCHEMA,TEACHER_VERSION,foreign,task.training,task.holdout])}
        return (task,receipt),"eligible"
    return None,"insufficient_balanced_foreign_split"


def _class_counts(rows):
    return {"positive":sum(bucket[0].result.label is True for _,bucket in rows),
            "negative":sum(bucket[0].result.label is False for _,bucket in rows)}


def proposal(store, *, diagnostics=None):
    """Existing call shape. Optional diagnostics contain counters, not source values."""
    found,report=_inventory(store)
    _,eligible=_qualified(found,report)
    if not report["cohort_complete"]:
        draft,reason=None,"incomplete_cohort"
    elif eligible and (not report["qualified_positive_signatures"] or not report["qualified_negative_signatures"]):
        draft,reason=None,"single_class"
    else:
        draft,reason=_teacher(found,eligible)
    if draft is not None:
        draft[1].update(cohort_scope=COHORT_SCOPE,scope_hash=report["scope_hash"],
                        exterior_coverage="complete" if report["history_complete"] else "unknown")
    report["status"]=reason
    if diagnostics is not None:
        diagnostics.update(report)
    return draft


def training_evidence(store):
    """Read-only coverage/admission view; never queues an experiment."""
    report={}
    proposal(store,diagnostics=report)
    return report
