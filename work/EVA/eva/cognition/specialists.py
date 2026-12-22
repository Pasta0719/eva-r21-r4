"""The nine specialist roles are projections and decisions of one normal session.

The session owns waiting and execution. The existing knowledge, interest and goal
tables remain authoritative. This module does not run the legacy thought queue.
"""
from __future__ import annotations
from ..interest_record import fraction
from ..kernel import PRINCIPLE, digest, now
from .advancement import equivalent, register_progress
from .continuity import overlap
from .proposal_checks import source_terms
from . import topology, graph_runtime

ROLES=("Association","Curiosity","Criticism","Reflection","Imagination","Planning","Learning","Metacognition","Prediction")


def _match(text, name):
    if len(name)<3:
        return False
    return name.casefold() in text.casefold() or (len(source_terms(name)&source_terms(text))>=2 and overlap(name,text)>=.24)


def context_basis(row,refs):
    """The ordered source basis normal refresh uses, without updating any state."""
    anchors=[r for r in refs if r.get("document_id") and isinstance(r.get("text"),str)]
    ids=list(dict.fromkeys(r["document_id"] for r in anchors))
    revision=digest([row["seed"]["content"],[(r["document_id"],r.get("sha256")) for r in anchors]])
    return anchors,ids,revision


def refresh(app,row,refs):
    """Refresh attention on evidence transitions, not polling or inference retries."""
    store=app.store
    anchors,ids,revision=context_basis(row,refs)
    old=row.get("specialist_context") or {}
    if old.get("revision")==revision or not anchors:
        return old
    sample="\n".join([row["seed"]["label"],*(r["text"][:320] for r in anchors[:8])])
    direct=[k for k,r in store.rows("concepts",320) if any(_match(sample,n) for n in
            [str(r.get("name") or ""),*(str(a) for a in (r.get("aliases") or [])[:6])])][:4]
    title=anchors[0].get("file") or row["seed"]["label"]
    # Source-named anchor is not a generated semantic assertion.
    base=app.workspace.knowledge.concept(title)
    direct=list(dict.fromkeys([base,*direct]))[:5]
    for related_id in direct[1:]:
        if related_id != base:
            app.workspace.knowledge.connect(base,related_id,"observed_coattention",.25,.6,
                 {"session_id":row["id"],"source_id":ids[0],"scope":"indexed_text_overlap","private":True})
    attention=app.workspace.knowledge.activate(direct,local_nodes_only=True)
    profiles=store.get("emotion_states","current",{})
    if not old:
        evt={"id":row["id"],"content":{"gain":0},"novelty":0.,"confidence":0.}
        app.workspace._interest(evt,direct,{"curiosity":fraction(profiles.get("curiosity"),.5)})
    return {"revision":revision,"direct":direct,"attention":attention[:8],"source_ids":ids[:8]}


def summarize(app,row,*,rank_probe=None):
    """Only locally known state: no synthetic evidence or generated motives."""
    store=app.store
    ctx=row.get("specialist_context") or {}
    direct=ctx.get("direct",[])
    assoc=ctx.get("attention",[])
    linked=[store.get("concepts",k,{}).get("name") for k in assoc if k not in direct]
    interests=[store.get("interests",k,{}) for k in direct]
    # Older persisted fragments can be incomplete. They are not evidence
    # for either successful work or failed experiments, and are left intact.
    journal=[e for e in row["journal"] if isinstance(e,dict)
             and isinstance(e.get("kind"),str) and e["kind"]
             and isinstance(e.get("status"),str) and e["status"]]
    reasoning=row.get("reasoning") or {}
    ids=ctx.get("source_ids",[])
    evidence=[e for e in journal if e["kind"] in {"measured_result","skill_result","retrieval_assessment","public_result"}]
    gaps=bool(reasoning.get("missing")) and row["state"]!="finished"
    stalls=min(1.,sum(e["kind"] in {"no_progress","method_failure","technical_failure"} or
                        e["status"] in {"no_local_match","duplicate_information","no_new_information"} for e in journal[-5:])/3.)
    verified=sum(e["kind"] in {"measured_result","skill_result"} for e in evidence[-4:])
    goal_id=app.workspace._canonical_goal(row["goal_id"]) if row.get("goal_id") else None
    goal=store.get("goals",goal_id,{}) if goal_id else {}
    prior=list(reversed(journal))
    assessed=next((e for e in prior if e["kind"]=="retrieval_assessment"),{})
    last_success=next((x["kind"] for x in prior if x["kind"] in {"measured_result","skill_result"}),None)
    measure=next((e for e in prior if e["kind"] in {"measured_result","execution_failure"}),{})
    root=store.self_state()
    protected=root["status"]=="ok" and root["identity"]["principle"]==PRINCIPLE
    emotion=store.get("emotion_states","current",{})
    frame={
      "Association":{"attention":assoc,"related":[x for x in linked if x][:2]},
      "Curiosity":{"open_gap":gaps,"curiosity":round(fraction(emotion.get("curiosity"),0.),2),
                   "interest":round(max((fraction(r.get("strength"),0.) for r in interests),default=0.),2)},
      "Criticism":{"source_count":len(ids),"last_assessment":assessed.get("status"),"unverified_interpretation":True},
      "Reflection":{"recent_verified":verified,"last_success":last_success,"prior_attempts":len(row["completed_intents"])},
      "Imagination":{"analogy_available":bool(linked),"related": [x for x in linked if x][:2],
                     "status":"propose_test_not_fact" if linked else "no_graph_analogy"},
      "Planning":{"goal_id":goal_id,"goal_status":goal.get("status"),"criterion":goal.get("criterion"),
                  "unresolved_dependencies":sum(store.get("goals",k,{}).get("status") not in {"achieved","abandoned"}
                                                for k in goal.get("dependencies",[])[:8]),"protected_purpose_intact":protected},
      "Learning":{"progress":round(max((fraction(r.get("learning_progress"),0.) for r in interests
                                       if r.get("learning_status")=="measured"),default=0.),2) if any(
                                       r.get("learning_status")=="measured" for r in interests) else None,
                  "preparing":bool(row.get("learning_preparation"))},
      "Metacognition":{"stagnation":round(stalls,2),"technical_failures":row.get("failures",0),
                       "remaining_actions":max(0,5-row["action_calls"])},
      "Prediction":{"latest_measured_status":measure.get("status"),"recent_reproducible":sum(
                      e["kind"]=="measured_result" and e["status"]=="reproduced" for e in journal[-8:]),
                    "expected_usefulness":"heuristic_not_measured"},
    }

    frame["topology"]=topology.evaluate(store,frame,rank_probe=rank_probe)
    if probe:=graph_runtime.observe(store,frame):
        # Record the shadow next to the existing route diagnostics, not in
        # advisory inputs or model context. It cannot alter the selected route.
        frame["topology"]["composed_shadow"]=probe
    if row.get("seed",{}).get("table")=="verified_calculation_prediction_error":
        frame["Prediction"]["verified_calculation_mismatch"]=any(e.get("kind")=="verified_prediction_error"
                               and e.get("status")=="verified_reproducible_calculation_mismatch" for e in journal)
    return frame

def steering(frame,row):
    """Bounded and separable inputs to runnable-session ranking."""
    s=frame
    method=(row.get("pending") or {}).get("action")
    values={
      "Association": .04*bool(s["Association"]["related"]),
      "Curiosity": .07*bool(s["Curiosity"]["open_gap"])*max(.25,s["Curiosity"]["curiosity"]),
      "Criticism": .05*bool(s["Criticism"]["source_count"]>=2 and method=="recall"),
      "Reflection": .04*bool(s["Reflection"]["recent_verified"] and row["stage"]=="reason"),
      "Imagination": .035*bool(s["Imagination"]["analogy_available"] and row["stage"]=="reason"),
      "Planning": .045*bool(s["Planning"]["protected_purpose_intact"] and s["Planning"]["goal_status"]=="active")
                  -.05*bool(s["Planning"]["unresolved_dependencies"]),
      "Learning": .06*(s["Learning"]["progress"] or 0.)+.032*bool(s["Learning"]["preparing"] and method=="learn"),
      "Metacognition": -.15*s["Metacognition"]["stagnation"],
      "Prediction": .03*min(2,s["Prediction"]["recent_reproducible"]) if method=="calculate" else 0.,
    }

    for name,delta in topology.deltas(frame["topology"]).items():
        values[name]+=delta
    return values


def wire(frame):
    a=frame["Association"];c=frame["Criticism"]; r=frame["Reflection"]; p=frame["Planning"]
    m=frame["Metacognition"]; l=frame["Learning"]; i=frame["Imagination"]; q=frame["Curiosity"]
    v=frame["Prediction"]
    # Real inputs only. Optional as a whole when protected primary evidence needs space.
    return {"association":a["related"],"curiosity":[q["open_gap"],q["interest"]],
        "criticism":[c["source_count"],c["last_assessment"]],"reflection":r["last_success"],
        "analogy_candidate":i["related"][:1],"planning":[p["goal_status"],p["unresolved_dependencies"]],
        "learning_progress":l["progress"],"stagnation":m["stagnation"],"prediction_prior_runs":v["recent_reproducible"],
        **({"routed_role_inputs":frame["topology"]["inputs"]} if frame["topology"]["inputs"] else {})}


def bind_goal(app,row,support,plan,*,parent=None):
    if not support or not plan.get("goal","").strip() or not plan.get("question","").strip() or not (row.get("specialist_context") or {}).get("direct"):
        return row.get("goal_id")
    old_id=row.get("goal_id")
    old=app.store.get("goals",old_id,{}) if old_id else {}
    old_desc=old.get("description","")
    description=plan["goal"].strip()
    criterion=plan["question"].strip()
    if old_desc and equivalent(old,{"description":description,"criterion":criterion,"private":True}):
        canonical=app.workspace._canonical_goal(old_id)
        if canonical and app.store.get("goals",canonical,{}).get("status") in {"hold","review","candidate"}:
            app.workspace.change_goal(canonical,"active")
        return canonical
    # A revised interpretation gets a separate goal when its success criterion
    # changes. No previously observed progress is silently copied.
    prior=([parent] if parent else [old_id] if old_id else [])
    doc=support["ref"].get("document_id") or support["ref"].get("record_id")
    event={"id":row["id"],"uncertainty":.55,"relevance":.65,"provenance":{"private":True}}
    goal=app.workspace._goal(event,description,row["specialist_context"]["direct"],
        proposal={"description":description,"criterion":plan["question"].strip()},
        evidence=[doc] if doc else [],parent_ids=prior,private=True)
    if old_id and old_id!=goal and old.get("status") not in {"abandoned","achieved","review"}:
        app.workspace.change_goal(old_id,"review")
    if parent and parent!=goal:
        canonical_parent=app.workspace._canonical_goal(parent)
        inherited=app.store.get("goals",canonical_parent,{}) if canonical_parent else {}
        if inherited and canonical_parent!=goal and canonical_parent not in app.store.get("goals",goal,{}).get("dependencies",[]):
            inherited["dependencies"]=list(dict.fromkeys([*inherited.get("dependencies",[]),goal]))
            app.store.put("goals",canonical_parent,inherited)
    return goal


def account(app,row,entry):
    ids=(row.get("specialist_context") or {}).get("direct",[])
    if not ids:
        return
    with app.store.transaction():
        gid=app.workspace._canonical_goal(row["goal_id"]) if row.get("goal_id") else None
        goal=app.store.get("goals",gid,{}) if gid else {}
        if goal and entry["kind"] in {"measured_result","skill_result","retrieval_assessment","public_result"}:
            key=digest([row["id"],entry])
            records=goal.get("session_outcomes",[])
            if not any(r["id"]==key for r in records):
                goal["session_outcomes"]=[*records,{"id":key,"session_id":row["id"],
                    "at":entry.get("at"),"kind":entry["kind"],"status":entry["status"]}][-48:]
                goal["activity_ids"]=list(dict.fromkeys([*goal.get("activity_ids",[]),row["id"]]))
                goal["updated_at"]=now()
                app.store.put("goals",gid,goal)
    details={}
    if entry["kind"]=="public_result":
        details={"sources":entry.get("source_ids",[]),"knowledge_ids":entry.get("knowledge_ids",[]),
                 "understanding_pairs":entry.get("understanding_pairs",[])}
    elif entry["kind"]=="skill_result":
        learned=app.store.get("experience_learning",entry.get("learning_id"),{})
        sid=learned.get("skill_id")
        skill=app.store.get("skills",sid,{}) if sid else {}
        details={"transfer_experiments":skill.get("evaluation_results",[]),"task":skill.get("task")}
    if details:
        register_progress(app.store,{"concept_ids":ids,"proposed_activity":entry["kind"]},details,observation_only=True)
