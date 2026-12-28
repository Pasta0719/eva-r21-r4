"""Rank runnable sessions with the existing contextual Thompson learner."""
import numpy as np

from ..emotion import fractions
from ..kernel import PRINCIPLE, elapsed, unit
from ..interest_record import fraction
from ..learning import policy_sample
from .inquiry_threads import related
from . import specialists

FEATURES = ("bias","learning_potential","information_potential","interest_match","novelty",
            "principle_intact","expected_cost","recorded_outcome","duplicate_rate","stagnation",
            "curiosity","perceived_control")

STALLS = {"duplicate_information", "records_retrieved_unassessed", "no_new_information",
          "criterion_not_witnessed_in_quote", "unscoped_interpretation",
          "no_source_bound_assessment", "not_tied_to_retrieved_source", "not_tied_to_new_information",
          "repeated_intent", "equivalent_execution", "no_local_match"}


def advisory_pressure(row):
    """Ordinary scheduling inputs, never a diagnosis of semantic stagnation."""
    outcomes = [e for e in row["journal"] if e["kind"] in {
        "retrieval_assessment","no_progress","execution_failure","method_failure",
        "technical_failure","measured_result","skill_result","public_assessment"}][-4:]
    counts={"technical_or_execution_failure":0,"method_failure":0,
            "repeat_or_unchanged":0,"not_yet_assessed":0,"other_non_result":0}
    for entry in outcomes:
        kind,status=entry["kind"],entry.get("status")
        if kind in {"execution_failure","technical_failure"}:
            counts["technical_or_execution_failure"]+=1
        elif kind=="method_failure":
            counts["method_failure"]+=1
        elif status in {"repeated_intent","equivalent_execution","duplicate_information"}:
            counts["repeat_or_unchanged"]+=1
        elif status=="records_retrieved_unassessed":
            counts["not_yet_assessed"]+=1
        elif status in STALLS:
            counts["other_non_result"]+=1
    latest_retrieval=next((e for e in reversed(row["journal"])
                           if e["kind"] in {"retrieval","retrieval_assessment"}),{})
    # Count outstanding, successful retrieval separately. It is an inspection
    # fact, not a new penalty in the previously validated scheduler.
    counts["pending_retrieval_assessment"]=int(latest_retrieval.get("status")=="records_retrieved_unassessed"
                                                 and latest_retrieval.get("kind")=="retrieval")
    return counts


def stalls(row):
    return sum(n for key,n in advisory_pressure(row).items() if key!="pending_retrieval_assessment")


def _features(app,row, interests, emotion, *, rank_probe=None):
    history=[e for e in row["journal"] if e["kind"] in {
        "retrieval_assessment","measured_result","skill_result","public_assessment"}]
    pending=row.get("pending") or {}
    kind="session:"+row["seed"]["table"]+":"+row["stage"]
    focus=(row.get("reasoning") or {}).get("question") or row["seed"]["label"]
    interest=max((fraction(it.get("strength"),0.)*related(focus,str(it.get("label") or it.get("subject") or it.get("name") or ""))
                  for _,it in interests),default=0.)
    real=sum(e["kind"] in {"measured_result","skill_result"} for e in history)
    witnessed=sum(e["status"]=="criterion_witnessed_provisional" for e in history)
    past=min(1.,(real+.25*witnessed)/max(1,len(history)))
    stuck=min(1.,stalls(row)/3)
    duplicate=min(1.,sum(e["kind"]=="no_progress" for e in row["journal"])/3)
    novelty=1. if not row["journal"] else .25
    information=.85 if pending.get("search_conditions") else .65 if not row["journal"] else .45
    cost={"recall":.12,"reason":.48,"calculate":.63,"learn":.9,"public":.8}.get(row["stage"],.65)
    learn=1. if row["stage"]=="learn" else .4 if row["stage"]=="calculate" else .15
    alignment=float(app.store.identity()["principle"]==PRINCIPLE) # no invented ethical score
    # Both normal dispatch and controlled rank trials share this read-only
    # decoder; neither rewrites the inherited emotional state.
    mood=fractions(emotion,("curiosity","perceived_control"))
    values=[1.,learn,information,interest,novelty,alignment,cost,past,duplicate,stuck,
            mood["curiosity"],mood["perceived_control"]]
    features=np.asarray([unit(float(v or 0)) for v in values])
    # Aging allowance against starvation: age is measured from the
    # session's first journal entry (row["at"] moves on every save),
    # worth up to +1.5 over three days, plus a dispatch-skip bonus for
    # sessions repeatedly passed over.  Either alone eventually lifts
    # a runnable session past fresher higher-scored ones.
    first_at=next((e.get("at") for e in row["journal"] if e.get("at")),row["at"])
    age_hours=max(0.,elapsed(first_at))/3600.
    age=min(1.5,age_hours/48.)
    skips=row.get("dispatch_skips") or 0
    age+=min(1.0,skips*.1) if isinstance(skips,int) else 0.
    priority=(.25*learn+.45*information+.22*interest+.24*novelty+.1*alignment-.25*cost+
              .23*past-.45*duplicate-.65*stuck+age+.18*bool(pending))
    # Supplied learning material is the generation path's last
    # step: the session already proposed, supply already arrived,
    # and one learn action remains.  It used to rank exactly like
    # ordinary research, so supplied sessions sat in a full ready
    # queue behind fresh admissions while inference failures
    # consumed the dispatches (real DB 2026-12-28: supplied 9,
    # executed 4).  Priority only; the feature contract is
    # unchanged and no action is authorized by ranking.
    supplied_learning=False
    if row.get("independent_request") and \
            row.get("learning_preparation") and not any(
                e.get("kind")=="skill_result"
                for e in row["journal"]):
        try:
            _request=app.store.get(
                "operational",
                "daily-evaluation-request:"
                + row["independent_request"],{})
        except Exception:
            _request={}
        supplied_learning=isinstance(_request,dict) and (
            _request.get("supply_state")=="supplied"
            or _request.get("status")
            =="independent_material_registered")
    if supplied_learning:
        priority+=.9
    exchange=row.get("human_exchange")
    if exchange is not None and exchange["state"]=="answered" and row["reason_calls"]==0:
        priority+=.55
    specialist_scores={}
    topology=None
    if row.get("specialist_context"):
        frame=specialists.summarize(app,row,rank_probe=rank_probe)
        topology=frame["topology"]
        specialist_scores=specialists.steering(frame,row)
        priority+=sum(specialist_scores.values())
    item={"id":row["id"],"proposed_activity":kind,"priority":priority,
          "supplied_learning":supplied_learning,
          "specialist_deltas":specialist_scores,"topology":topology}
    return item,features


STARVATION_SKIPS = 20


def choose(app, candidates):
    if not candidates:
        return None
    # Starvation guarantee: a ready session passed over this many
    # times runs next, whatever the sampled scores say.  Aging
    # bonuses are capped, and a learned negative weight on its
    # stuck/duplicate features can outweigh them forever (observed:
    # ready 10 hours, 329 skips).  The override is recorded in the
    # dispatch trace like any other selection.
    starved=[row for row in candidates
             if isinstance(row.get("dispatch_skips"),int)
             and row["dispatch_skips"]>=STARVATION_SKIPS]
    if starved:
        row=max(starved,key=lambda r:r["dispatch_skips"])
        return row, {"policy":"starvation_override",
                     "kind":"session:"+row["seed"]["table"]+":"+row["stage"],
                     "features":[],"feature_names":list(FEATURES),
                     "candidate_count":len(candidates),
                     "dispatch_skips":row["dispatch_skips"],
                     "skill_selection":None,"topology":None,
                     "advisory_pressure":advisory_pressure(row),
                     "specialist_comparison":None,
                     "specialist_deltas":{},
                     "candidates":[]}
    interests=app.store.rows("interests",24)
    emotion=app.store.get("emotion_states","current",{})
    from ..observation_feed import watching
    probes={} if watching(app.store) else None
    pairs=[_features(app,row,interests,emotion,
                     rank_probe=None if probes is None else probes.setdefault(row["id"],{}))
           for row in candidates]
    # This only ranks already runnable sessions; it cannot authorize an action.
    # Same 12 feature contract and bounded gain as the legacy workspace.
    for item, features in pairs:
        expected, sample=policy_sample(app.store,"policy:activity_rank",features.tolist(),.5)
        item["_policy_sample"]=sample
        item["_priority_without_policy"]=item["priority"]
        item["base_priority"]=item["priority"]
        item["_policy_delta"]=.15*(expected-.5)
        item["priority"]+=item["_policy_delta"]
    picked,features=app.workspace.bandit.choose(pairs,shared_draw=True, route_probes=probes)
    row=next(r for r in candidates if r["id"]==picked["id"])
    return row, {"policy":"contextual_thompson","kind":picked["proposed_activity"],
                 "features":features.tolist(),"feature_names":list(FEATURES),"candidate_count":len(candidates),
                 "skill_selection":picked.get("selection_evidence"),
                 "topology":picked.get("topology"),
                 "advisory_pressure":advisory_pressure(row),
                 "specialist_comparison":picked.get("specialist_comparison"),
                 "specialist_deltas":picked.get("specialist_deltas",{}),
                 "candidates":[{"id":item["id"],"base_priority":round(item["base_priority"],4),
                                "effective_priority":round(item["priority"],4),
                                "specialist_deltas":item["specialist_deltas"]}
                               for item,_ in pairs[:16]]}


def feedback(app,row,reward):
    """Only observed mechanics or independent evaluations train this policy."""
    selected=row.get("dispatch_selection") or {}
    if selected.get("policy")=="contextual_thompson":
        app.workspace.bandit.update(selected["kind"],np.asarray(selected["features"]),reward)
