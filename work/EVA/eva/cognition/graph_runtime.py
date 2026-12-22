"""Local bounded topology experiments on already cached public recall traces.

No synthetic labels, network requests or source prose enter the trial. The
current evaluator supports one deliberately narrow advisory purpose: did this
read-only, bounded local recall return a new exact cached public witness?
"""
from ..kernel import PRINCIPLE, digest, now, uid
from ..dsl import execute
from . import cognitive_graph as grammar, cognitive_graph_verifier as verifier, graph_adoption, graph_forward, research_origin
import json
import re
from urllib.parse import urlsplit

CONTROL="cognitive-graph:control:1"
BACKGROUND_REVISION="cognitive-graph:background-revision:1"
BACKGROUND_KEYS=("background_enabled","background_reasoning")
HEAD="cognitive-graph:head:1"
SAMPLE="cognitive-graph:sample:1:"
CLAIM="cognitive-graph:holdout:1:"
EXPOSURE="cognitive-graph:exposure:1:"
RUN="cognitive-graph:run:1:"
WORKER="cognitive_graph_review"
MAX_CASES=160
PROJECTION_POLICY="public-recall-native-v2"
_UNRESERVED=frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")


def configure_local(store, enabled):
    """Trusted local controller only; not a model action or permission grant."""
    if type(enabled) is not bool:
        raise ValueError("invalid_graph_control")
    with store.transaction():
        store.put("operational",CONTROL,{"enabled":enabled,"epoch":uid()})
        if not enabled:
            retire(store)


def enabled(store):
    flag=store.get("operational",CONTROL,{})
    return flag.get("enabled") is True and isinstance(flag.get("epoch"),str)


def _background_revision(store):
    row=store.get("operational",BACKGROUND_REVISION,{"revision":0})
    if (type(row) is not dict or row.keys()!={"revision"}
            or type(row["revision"]) is not int or row["revision"]<0):
        return None  # Never reset a damaged counter into a matching permit.
    return row["revision"]


def track_background_change(store,previous,updated):
    """Called inside the trusted settings transaction, shared by all hosts."""
    if any((previous[k] is True) != (updated[k] is True) for k in BACKGROUND_KEYS):
        revision=_background_revision(store)
        if revision is not None:
            store.put("operational",BACKGROUND_REVISION,{"revision":revision+1})



def _state(store):
    if not enabled(store):
        return None
    row=store.identity()
    parent=store.genome()["genome_id"]
    epoch=store.genome_pointer_epoch(row["id"],parent)
    if row["principle"]!=PRINCIPLE or epoch is None:
        return None
    return {"identity":row["id"],"genome":parent,"epoch":epoch,"policy":PROJECTION_POLICY,
            "control":store.get("operational",CONTROL)["epoch"]}


def project(frame):
    a=frame["Criticism"]["source_count"]
    b=frame["Reflection"]["recent_verified"]
    c=frame["Metacognition"]["stagnation"]
    return grammar.projection((min(8,max(0,int(a)))/8, min(4,max(0,int(b)))/4,
                               round(max(0.,min(1.,float(c)))*8)/8))


def _native_values(values):
    a,b,c=grammar.projection(values)
    if a not in (0.125,0.25,0.375,0.5,0.625,0.75) or b not in (0.,.25,.5,.75,1.) or c not in (0.,.375,.625,1.):
        raise ValueError("projection_outside_narrow_public_recall_support")
    return [a,b,c]


def _origin_path(path):
    # Decode ASCII unreserved octets once. Preserve reserved delimiters and
    # percent itself verbatim apart from hex casing, never parse a second time.
    if re.search(r"%(?![0-9A-Fa-f]{2})",path):
        return None
    def octet(match):
        char=chr(int(match[1],16))
        return char if char in _UNRESERVED else "%"+match[1].upper()
    normalized=re.sub(r"%([0-9A-Fa-f]{2})",octet,path)
    if any(piece in {".",".."} for piece in normalized.split("/")):
        return None  # ambiguous dot-segment authority; no inferred independence
    return normalized.rstrip("/") or "/"


def _public(store,key):
    row=research_origin.source(store,key)
    if not row or row.get("_local_experience") or row.get("cognition_reply_request") or (row.get("provenance") or {}).get("private"):
        return None
    try:
        url=urlsplit(row["url"])
        if url.scheme not in {"http","https"} or not url.hostname or url.username or url.password:
            return None
        # Group versions and query/fragment variants of the same public
        # document, rather than treating a body hash change as independence.
        path=_origin_path(url.path)
        return digest([url.hostname.casefold(),path]) if path is not None else None
    except (TypeError,ValueError):
        return None


def before_recall(app,row,refs,conditions):
    """Freeze three numeric ports before the search sees any result."""
    state=_state(app.store)
    if (not state or not refs or row.get("stage")!="recall" or not conditions or conditions.get("scope")!="documents"
            or not conditions.get("files") or not row.get("specialist_context")
            or row.get("experience_ids") or any(e.get("kind") in {"human_reply","attachment_review"} for e in row["journal"])
            or any(r.get("origin")!="stored_public_research" for r in refs.values())):
        return None
    seed=row.get("seed",{})
    public_ids=seed.get("origin_source_ids",[])
    if (not public_ids or len(public_ids)>6
            or any(r["document_id"] not in public_ids for r in refs.values())):
        return None
    roots={_public(app.store,k) for k in public_ids}
    if None in roots:
        return None
    from .specialists import summarize
    try:
        values=_native_values(project(summarize(app,row)))
    except ValueError:
        return None
    before={"state":state,"projection":values,"family":digest(sorted(roots)),
            "roots":sorted(roots),
            "sources":tuple(public_ids),"episode":digest(row["id"]),
            "intent":row["pending"]["intent"],
            "prior_windows":tuple((r["document_id"],r["offset"],r["end_offset"]) for r in refs.values())}
    if (graph_adoption.authorization(app.store) and graph_forward.enabled(app.store)
            and (prediction:=graph_adoption.begin(app.store,before))):
        before["adopted_prediction"]=prediction
    if graph_forward.collection_started(app.store):
        before["forward"]=graph_forward.reserve(app.store,before)
    return before


def _measurable_recall(store,before,found,trace):
    if (before["state"]!=_state(store) or trace.get("status")!="searched" or
            not trace.get("research_windows_examined") or trace.get("documents_examined") or
            trace.get("memory_ids") or trace.get("truncated") or len(found)>4):
        return False
    current_roots={_public(store,key) for key in before["sources"]}
    return None not in current_roots and sorted(current_roots)==before["roots"] and not any(
           r.get("origin")!="stored_public_research" or r.get("document_id") not in before["sources"]
           or research_origin.exact(store,r)!=r or
           (r["document_id"],r["offset"],r["end_offset"]) in before["prior_windows"] for r in found)


def finish_recall(store,before,found,trace,episode):
    if not before:
        return False
    valid=_measurable_recall(store,before,found,trace)
    graph_adoption.finish(store,before.get("adopted_prediction"),before,valid,found)
    if "forward" in before:
        return graph_forward.complete(store,before["forward"],before,found,trace,episode,valid)
    if not valid or graph_forward.collection_started(store):
        return False
    with store.transaction():
        if before["state"]!=_state(store) or episode.get("id") is None or digest(episode["id"])!=before["episode"]:
            return False
        # One subject/one public lineage. No adaptive resampling or durable raw text.
        sample_id=digest([PROJECTION_POLICY,before["family"],before["episode"]])
        key=SAMPLE+sample_id
        if store.get("operational",key) or store.db.execute("SELECT count(*) FROM operational WHERE id GLOB ?",(SAMPLE+"*",)).fetchone()[0]>=MAX_CASES:
            return False
        family=before["family"]
        split="holdout" if int(family[:4],16)%3==0 else "training"
        entry={"kind":"cognitive_graph_case","state":before["state"],"split":split,"id":sample_id,
               "family":family,"projection":before["projection"],"found":bool(found),
               "scope_roots":before["roots"],
               "episode":before["episode"],"recall_receipt":digest([before["intent"],len(found),trace["research_windows_examined"]]),
               "at":now()}
        store.put("operational",key,{**entry,"fingerprint":digest(entry)})
        return True


def _samples(store,state,split,limit,exclude_projections=(),exclude_families=(),exclude_roots=()):
    # Proof-based group disjointness and dedup before touching rationale labels.
    result=[]; projections=set(exclude_projections); groups=set(exclude_families); seen=set(exclude_roots)
    for key,_id,family,values,raw_roots,proof in store.db.execute("""
       SELECT id,json_extract(body,'$.id'),json_extract(body,'$.family'),json_extract(body,'$.projection'),
              json_extract(body,'$.scope_roots'),json_extract(body,'$.fingerprint')
       FROM operational WHERE json_extract(body,'$.kind')='cognitive_graph_case'
       AND json_extract(body,'$.state.control')=? AND json_extract(body,'$.state.genome')=?
       AND json_extract(body,'$.state.epoch')=? AND json_extract(body,'$.state.identity')=?
       AND json_extract(body,'$.state.policy')=? AND json_extract(body,'$.split')=?
       ORDER BY updated,id LIMIT ?
    """,(state["control"],state["genome"],state["epoch"],state["identity"],state["policy"],split,MAX_CASES)):
        try:
            projection=digest(_native_values(json.loads(values)))
            roots=json.loads(raw_roots)
            if (not isinstance(roots,list) or not 1<=len(roots)<=6 or any(
                    not isinstance(r,str) or len(r)!=64 for r in roots) or roots!=sorted(set(roots))):
                continue
        except (TypeError,ValueError):
            continue
        blind_keys=[projection,*roots]
        if (not isinstance(proof,str) or len(proof)!=64 or family in groups or projection in projections
                or seen.intersection(roots) or any(
                    store.get("operational",EXPOSURE+k,{}).get("split") in
                    ({"holdout"} if split=="training" else {"holdout","training"}) for k in blind_keys)):
            continue
        result.append((key,_id,family,projection,tuple(roots),proof))
        projections.add(projection)
        groups.add(family)
        seen.update(roots)
        if len(result)==limit:
            break
    return result


def _load_examples(store,rows,state,split):
    cases=[]
    for key,ident,family,projection,roots,proof in rows:
        r=store.get("operational",key,{})
        if (r.get("state")!=state or r.get("split")!=split or r.get("id")!=ident or r.get("family")!=family
                or digest(_native_values(r["projection"]))!=projection or tuple(r.get("scope_roots",[]))!=roots
                or r.get("fingerprint")!=proof or digest({k:v for k,v in r.items() if k!="fingerprint"})!=proof
                or type(r.get("found")) is not bool):
            raise ValueError("invalid_graph_observation_receipt")
        cases.append(grammar.Example(tuple(r["projection"]),r["found"]))
    return cases


def ready(store):
    state=_state(store)
    if not state:
        return None
    head=store.get("operational",HEAD,{})
    if head.get("state")==state and head.get("status")!="no_candidate":
        return None  # at most one evaluated holdout per local enable epoch & genome
    training=_samples(store,state,"training",grammar.MAX_TRAIN)
    if len(training)<4:
        return None
    if head.get("state")==state and len(training)<=head.get("training_count",0):
        return None  # retry train-only only when independent same-scope evidence accumulates
    holdout=_samples(store,state,"holdout",verifier.MAX_HOLDOUT,[r[3] for r in training],[r[2] for r in training],
                     {parent for r in training for parent in r[4]})
    if len(holdout)<verifier.MIN_HOLDOUT:
        return None
    return state,training,holdout


async def review(store,plan,scratch,*,admitted=None):
    state,training,holdout=plan
    with store.transaction():
        if (admitted is not None and not admitted()) or ready(store)!=plan:
            return None
        run=uid()
        # Holdout labels are never loaded here. Only alloted training data
        # can shape a proposal, then the candidate and case IDs are sealed.
        try:
            examples=_load_examples(store,training,state,"training")
            for row in training:
                for witness in (row[3],*row[4]):
                    store.put("operational",EXPOSURE+witness,{"split":"training","run":run})
            candidate=grammar.propose(examples)
        except ValueError:
            candidate=None
        head={"state":state,"run":run,"status":"no_candidate","training_count":len(training)}
        if candidate is None:
            store.put("operational",HEAD,head)
            return head
        if any(store.get("operational",CLAIM+r[1]) for r in holdout):
            return None
        frozen={"id":run,"state":state,"candidate":candidate.candidate,"baseline":candidate.baseline,
                "training":sorted(candidate.training_ids),"holdout":sorted((r[1],r[5]) for r in holdout),
                "searched":candidate.searched,"training_exact":candidate.candidate_training_exact,
                "baseline_training_exact":candidate.baseline_training_exact,"status":"sealed"}
        frozen_hash=digest(frozen)
        for case in holdout:
            store.put("operational",CLAIM+case[1],{"run":run,"seal":frozen_hash})
            for witness in (case[3],*case[4]):
                store.put("operational",EXPOSURE+witness,{"split":"holdout","run":run})
        store.put("operational",RUN+run,frozen)
        head={**head,"status":"sealed","seal":frozen_hash}
        store.put("operational",HEAD,head)
    def current():
        # Called just before each bounded child, and again inside the commit
        # transaction. A separate writer cannot interleave comparisons of the
        # live authority, sealed head, and reservations in this snapshot.
        with store.transaction():
            if ((admitted is not None and not admitted()) or _state(store)!=state
                    or store.get("operational",HEAD)!=head
                    or digest(store.get("operational",RUN+run))!=frozen_hash or any(
                        store.get("operational",CLAIM+r[1])!={"run":run,"seal":frozen_hash} for r in holdout)):
                return False
            for case in (*training,*holdout):
                current_case=store.get("operational",case[0],{})
                if (current_case.get("fingerprint")!=case[5] or
                        digest({k:v for k,v in current_case.items() if k!="fingerprint"})!=case[5]):
                    return False
            return True

    try:
        if not current():
            return {"status":"stale_run"}
        result=await verifier.assess(candidate,_load_examples(store,holdout,state,"holdout"),scratch,
                                     admitted=current)
    except verifier.ReviewInterrupted:
        return {"status":"stale_run"}
    except ValueError:
        result={"passed":False,"reason":"inadequate_independent_holdout"}
    with store.transaction():
        if not current():
            return {"status":"stale_run"}  # reserved cases cannot be reused
        receipt={**frozen,"status":"evaluated","evaluation":result}
        store.put("operational",RUN+run,receipt)
        status="shadow" if result.get("passed") is True else "inconclusive"
        review={**head,"status":status,"receipt":digest(receipt)}
        store.put("operational",HEAD,review)
        return review


def observe(store,frame):
    """Read-only shadow, not a choice, permission grant, or accepted ability."""
    head=store.get("operational",HEAD,{})
    if graph_forward.enabled(store) or head.get("status")!="shadow":
        return None
    state=_state(store)
    if not state or head.get("state")!=state:
        return None
    row=store.get("operational",RUN+head["run"],{})
    result=row.get("evaluation",{})
    if (digest(row)!=head.get("receipt") or row.get("state")!=state or result.get("passed") is not True
            or result.get("candidate_hash")!=digest(row.get("candidate"))):
        return None
    try:
        predicted,steps=execute(grammar.compile(row["candidate"]),_native_values(project(frame)),{})
    except (ValueError,TypeError,KeyError):
        return None
    return {"id":row["id"],"status":"shadow","scope":"new_cached_public_span_not_fact",
            "would_predict":predicted,"steps":steps}


def retire(store):
    with store.transaction():
        current=store.get("operational",HEAD,{})
        if not current:
            return False
        store.put("operational",HEAD,{"state":current["state"],"run":current["run"],"status":"retired"})
        return True


def _runtime_token(app):
    revision=_background_revision(app.store)
    return (app.topology_runtime_epoch,revision) if revision is not None else None


def _runtime_admitted(app,token):
    if token is None or app.closed:
        return False
    with app.store.transaction():
        settings=app.settings
        return (not app.closed and _runtime_token(app)==token and not app.chat_pending
                and all(settings.get(key) is True for key in BACKGROUND_KEYS)
                and app.resources.pressure()<.98 and app.resources.storage_available()
                and app.resources.budget().experiment_workers>=1)


async def run_if_ready(app,token):
    async with app.worker_lock:
        def admitted():
            return _runtime_admitted(app,token)
        if not admitted():
            return None
        if graph_forward.enabled(app.store):
            result=await graph_forward.advance(app.store,app.evolution.lab.scratch,admitted)
            if result and result.get("result",{}).get("passed") is True:
                await graph_adoption.consider(app,result,admitted)
            return result
        if plan:=ready(app.store):
            return await review(app.store,plan,app.evolution.lab.scratch,admitted=admitted)
        return None


def start(app):
    if app.workers or app.closed:
        return False
    with app.store.transaction():
        if not enabled(app.store):
            return False
        token=_runtime_token(app)
        if not _runtime_admitted(app,token):
            return False
        if graph_forward.enabled(app.store):
            if graph_forward.next_action(app.store) is None:
                return False
        elif ready(app.store) is None:
            return False
    app._activity_task(WORKER,run_if_ready(app,token))
    return True
