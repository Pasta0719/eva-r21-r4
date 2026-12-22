"""Read-only offline decision replay for a frozen, normal-session ranking.

No candidate activation: ranked arms reuse production scoring on copies, and an
independent fixture's criterion is compared only to reproduced normal executions.
"""
from contextlib import closing
from copy import deepcopy
from dataclasses import asdict, dataclass
import hmac
from pathlib import Path
import secrets
import sqlite3
import tempfile

import httpx
import numpy as np

from ..dsl import MAX_STEPS, typecheck
from ..kernel import PRINCIPLE, canonical, digest
from ..learning import input_signature, policy_sample
from . import Thompson, route_lifecycle, route_trials, session, session_policy, specialists, stall_evidence, topology
from .route_contract import deliver, validate


@dataclass(frozen=True)
class FrozenRank:
    origin_genome: str
    origin_identity: str
    subjects: tuple
    posteriors: dict
    preconditions: str
    ranking_context: str


def _state(app):
    # Runtime program data and access settings, not clock/time/storage counters.
    def bodies(table):
        return list(map(tuple,app.store.db.execute(f"SELECT id,body FROM {table} ORDER BY id")))
    return digest([app.settings,bodies("permissions"),bodies("model_registry"),
                   bodies("intelligence_backends"),app.store.get("operational","inference",{}),
                   app.evolution.inherited(),app.evolution.skill_catalog(),app._legacy_regression])


def _ranking_context(app, subjects):
    """Stable pre-drain state not accounted for by session or provider hashes."""
    store = app.store
    ident = store.identity()
    epoch = store.genome_pointer_epoch(ident["id"],ident["current_genome"])
    if epoch is None or ident["principle"] != PRINCIPLE:
        raise ValueError("route_rank_protected_state_unavailable")
    active = store.get("operational",route_lifecycle.STATE) or {}
    roles = store.get("operational",route_lifecycle.REVIEW + active["id"]) if active.get("id") else None
    relevant = [ident,epoch,active,roles,store.get("operational",route_lifecycle.HEAD),
                store.rows("interests",24),store.get("emotion_states","current",{})]
    for subject in subjects:
        frame = subject["frame"]
        goal = frame["Planning"]["goal_id"]
        if goal:
            current = store.get("goals",goal,{})
            relevant.extend([current, [store.get("goals",k) for k in current.get("dependencies",[])[:8]]])
        for ref in subject["evidence"]:
            doc = store.get("observed_documents",ref.get("document_id",""),{})
            relevant.append([doc.get(k) for k in ("status","sha256","content_owner","cognition_reply_request")])
        key = "thompson:"+subject["item"]["proposed_activity"]
        relevant.append(store.get("learning_policies",key))
    return digest(relevant)


class _OfflinePosterior:
    def __init__(self, prior):
        self.prior=deepcopy(prior)

    def get(self, table, key, default=None):
        if table!="learning_policies":
            raise ValueError("offline_rank_is_read_only")
        return self.prior.get(key,default)


def freeze(app, rows):
    """Use the real features, specialist state and existing policy sample."""
    if not 2<=len(rows)<=8 or len({r["id"] for r in rows})!=len(rows):
        raise ValueError("invalid_route_outcome_pool")
    store=app.store
    interests=store.rows("interests",24)
    emotion=store.get("emotion_states","current",{})
    subjects=[]
    priors={}
    for row in rows:
        pending=row.get("pending") or {}
        if (row.get("state")!="ready" or row.get("stage")!="calculate" or session.recovery_delay(row)
                or not row.get("specialist_context") or pending.get("running") or pending.get("action")!="calculate"
                or not isinstance(pending.get("intent"),str) or row!=store.get("operational",row["id"])):
            raise ValueError("route_outcome_requires_normal_ready_calculation")
        item,features=session_policy._features(app,row,interests,emotion)
        frame=specialists.summarize(app,row)
        current=frame.pop("topology")
        if current!=item["topology"]:
            raise ValueError("route_rank_snapshot_changed")
        # Build a route-neutral base from the values actually used by normal
        # dispatch, then restore either route's contribution on a fresh copy.
        item["priority"]-=sum(topology.deltas(current).values())
        bounded, _=policy_sample(store,"policy:activity_rank",features.tolist(),.5)
        item["priority"]+=.15*(bounded-.5)
        key="thompson:"+item["proposed_activity"]
        priors[key]=store.get("learning_policies",key)
        resolved=session.cited_refs(app,row,session.refs_for(app,row))
        evidence=[stall_evidence.source(v) for v in resolved.values()]
        if not evidence:
            raise ValueError("route_outcome_requires_bound_source")
        subjects.append({"item":item,"frame":frame,"features":features.tolist(),
                         "evidence":evidence,"journal_size":len(row["journal"]),
                         "journal_hash":digest(row["journal"]),"intent":pending["intent"],
                         "pending_hash":digest(pending),"resolved_hash":digest(resolved),
                         "row_hash":digest(row),"completed_intents":tuple(row["completed_intents"])})
    return FrozenRank(store.genome()["genome_id"],store.identity()["id"],tuple(subjects),priors,_state(app),
                      _ranking_context(app, subjects))


def select(frozen,links,seed):
    """Same order, posterior, 12 features and RNG seed; swap only typed routes."""
    links=validate(links)
    pool=[]
    for subject in frozen.subjects:
        item=deepcopy(subject["item"])
        route=topology.deltas({"inputs":deliver(links,subject["frame"])})
        current=item.pop("topology")
        old=topology.deltas(current)
        item["specialist_deltas"]={name:delta-old.get(name,0.)+route.get(name,0.)
                                   for name,delta in item["specialist_deltas"].items()}
        item["priority"]+=sum(route.values())
        pool.append((item,np.asarray(subject["features"])))
    item,_=Thompson(_OfflinePosterior(frozen.posteriors),seed=seed).choose(pool,shared_draw=True)
    return item["id"]


def _outcome(store,frozen,subject):
    """Only actual suffix outcomes whose stored observations match the frozen row."""
    session_id=subject["item"]["id"]
    if store.identity()["id"]!=frozen.origin_identity or store.genome()["genome_id"]!=frozen.origin_genome:
        return None
    row=store.get("operational",session_id,{})
    journal=row.get("journal") or []
    head=subject["journal_size"]
    if (digest(journal[:head])!=subject["journal_hash"]
            or row.get("completed_intents")!=[*subject["completed_intents"],subject["intent"]]):
        return None
    suffix=journal[head:]
    results=[e for e in suffix if e.get("kind")=="measured_result" and e.get("status")=="reproduced"
             and e.get("scope")=="isolated_computation_on_saved_values"]
    if len(results)!=1:
        return None
    value=results[0].get("outputs")
    sources=[stall_evidence.source(ref) for ref in results[0].get("provenance",())]
    if (not isinstance(value,list) or len(value)!=1 or type(value[0]) not in (int,float,bool)
            or not sources or any(s not in subject["evidence"] for s in sources)):
        return None
    plans=[e.get("execution_key") for e in suffix if e.get("kind")=="validated_plan"]
    if len(plans)!=1 or not isinstance(plans[0],str):
        return None
    receipts=store.rows("operational",8,kind=stall_evidence.KIND,session_id=session_id,
                        category="isolated_outcome",status="reproduced")
    def sealed(key,row):
        details={k:row.get(k) for k in ("phase","output_hash","execution_hash",
                                        "adopted_source_receipt","evidence_locations")}
        return key=="cognition-stall:"+digest([session_id,"isolated_outcome","reproduced",row["journal_size"],details])
    trusted=[(k,r) for k,r in receipts if r.get("journal_size")==head+journal[head:].index(results[0])+1
             and r.get("output_hash")==digest(value) and r.get("execution_hash")==plans[0]
             and r.get("evidence_locations")==sources and sealed(k,r)]
    steps = results[0].get("steps")
    if (len(trusted) != 1 or type(steps) is not list or len(steps) != 1
            or type(steps[0]) is not int or not 1 <= steps[0] <= MAX_STEPS):
        return None
    return value[0],trusted[0][0],steps[0]


@dataclass(frozen=True)
class Study:
    frozen: FrozenRank
    baseline: tuple
    candidate: tuple
    seed: int
    baseline_choice: str
    candidate_choice: str
    expected: object
    expected_type: str
    freeze_hash: str
    protocol_id: str


def _protocol(snapshot,baseline,candidate,seed,old,new,expected,expected_type):
    return digest([snapshot,baseline,candidate,seed,old,new,expected,expected_type])


def preregister(frozen,baseline,candidate,seed,expected,expected_type):
    """Fix the local protocol before inviting any isolated replay."""
    if expected_type not in {"num","bool"} or not typecheck(expected,expected_type):
        raise ValueError("invalid_independent_calculation_criterion")
    baseline,candidate=validate(baseline),validate(candidate)
    # This controlled comparator accepts only a single shared baseline. A
    # caller's valid graph is not evidence that normal dispatch used that
    # graph; a row-varying normal policy cannot enter this bounded study.
    for subject in frozen.subjects:
        item = subject["item"]
        current = item["topology"]
        actual = tuple((edge["source"], edge["target"]) for edge in current["edges"]
                       if edge["enabled"])
        if (current["receipt"]["status"] not in {"unconfigured", "evaluated"}
                or actual != baseline
                or deliver(actual, subject["frame"]) != current["inputs"]):
            raise ValueError("route_outcome_baseline_not_active")
    old=select(frozen,baseline,seed)
    new=select(frozen,candidate,seed)
    snapshot=digest(asdict(frozen))
    protocol_id=_protocol(snapshot,baseline,candidate,seed,old,new,expected,expected_type)
    return Study(frozen,baseline,candidate,seed,old,new,expected,expected_type,snapshot,protocol_id)


def _check_study(study):
    snapshot=digest(asdict(study.frozen))
    if study.freeze_hash!=snapshot:
        raise ValueError("route_rank_snapshot_changed")
    try:
        comparison=preregister(study.frozen,study.baseline,study.candidate,study.seed,
                              study.expected,study.expected_type)
    except ValueError as exc:
        raise ValueError("route_outcome_protocol_changed") from exc
    if comparison!=study:
        raise ValueError("route_outcome_protocol_changed")


def _pre_run(study,app,subject):
    store=app.store
    session_id=subject["item"]["id"]
    row=store.get("operational",session_id,{})
    if (app.workers or store.identity()["id"]!=study.frozen.origin_identity
            or store.genome()["genome_id"]!=study.frozen.origin_genome or _state(app)!=study.frozen.preconditions
            or _ranking_context(app,study.frozen.subjects)!=study.frozen.ranking_context
            or digest(row)!=subject["row_hash"] or digest(row.get("pending"))!=subject["pending_hash"]
            or _not_idle_ready(row)):
        raise ValueError("route_replay_preconditions_changed")
    resolved=session.cited_refs(app,row,session.refs_for(app,row))
    if digest(resolved)!=subject["resolved_hash"]:
        raise ValueError("route_replay_sources_changed")
    return row


def _not_idle_ready(row):
    return row.get("state")!="ready" or row.get("stage")!="calculate" or bool((row.get("pending") or {}).get("running"))


# Process-local integrity guard. Not a trusted clock, a cross-process
# attestation, or defense against arbitrary code running in this interpreter.
_SECRET=secrets.token_bytes(32)


def _seal(value):
    return hmac.digest(_SECRET,canonical(value).encode(),"sha256").hex()


@dataclass(frozen=True)
class Replay:
    protocol_id: str
    session_id: str
    start: str
    measured_receipt: str | None
    measured_value: object
    dsl_steps: int | None
    seal: str


async def replay(study,origin,session_id,offline_fixture):
    """Own the copied state and exact calculate invocation, not a ready-made outcome.

    The explicitly supplied test fixture constructs an idle app and mock
    provider on the allocated clone, and returns (app, async cleanup).
    This offline routine is never registered as an EVA capability.
    """
    _check_study(study)
    try:
        subject=next(item for item in study.frozen.subjects if item["item"]["id"]==session_id)
    except StopIteration as err:
        raise ValueError("unknown_route_control") from err
    for contender in study.frozen.subjects:
        _pre_run(study,origin,contender)
    with tempfile.TemporaryDirectory(prefix="eva-route-outcome-") as tmp:
        directory=Path(tmp)
        with closing(sqlite3.connect(directory/"eva.db")) as snapshot:
            origin.store.db.backup(snapshot)
        branch,close=await offline_fixture(directory)
        try:
            if branch is origin or Path(branch.store.path)!=directory/"eva.db":
                raise ValueError("route_replay_requires_owned_clone")
            copied={contender["item"]["id"]:_pre_run(study,branch,contender)
                    for contender in study.frozen.subjects}
            row=copied[session_id]
            start=_seal([study.protocol_id,session_id,subject["row_hash"],subject["pending_hash"],
                         subject["resolved_hash"],study.frozen.preconditions])
            await session.step(branch,row)
            observed=_outcome(branch.store,study.frozen,subject)
            value,measured,steps=observed if observed else (None,None,None)
            fields=[study.protocol_id,session_id,start,measured,value,steps]
            return Replay(*fields,_seal(fields))
        finally:
            await close()


def compare(study,observed):
    """A changed decision or external finished database is not an outcome."""
    _check_study(study)
    frozen=study.frozen
    subjects={subject["item"]["id"]:subject for subject in frozen.subjects}
    if set(observed)!=set(subjects):
        raise ValueError("incomplete_route_outcome_controls")
    scope={"scope":"controlled_normal_calculation_selection","protocol_id":study.protocol_id}
    for key,replayed in observed.items():
        subject=subjects[key]
        expected_start=_seal([study.protocol_id,key,subject["row_hash"],subject["pending_hash"],
                              subject["resolved_hash"],frozen.preconditions])
        if not isinstance(replayed,Replay) or replayed.protocol_id!=study.protocol_id or replayed.session_id!=key:
            raise ValueError("unverified_route_control")
        fields=[replayed.protocol_id,replayed.session_id,replayed.start,replayed.measured_receipt,replayed.measured_value,replayed.dsl_steps]
        if replayed.start!=expected_start or not hmac.compare_digest(replayed.seal,_seal(fields)):
            raise ValueError("unverified_route_control")
    if any(x.measured_receipt is None for x in observed.values()):
        return {**scope,"status":"inconclusive_missing_reproduced_outcomes","activation_allowed":False}
    old,new=study.baseline_choice,study.candidate_choice
    def read(key):
        value,receipt=observed[key].measured_value,observed[key].measured_receipt
        return {"choice":key,"measured_receipt":receipt,"dsl_steps":observed[key].dsl_steps,"observed_matches":
                typecheck(value,study.expected_type) and value==study.expected}
    base,chosen=read(old),read(new)
    return {**scope,"status":"controlled_comparison","baseline":base,"candidate":chosen,
            "changed_choice":old!=new,"gain":int(chosen["observed_matches"])-int(base["observed_matches"]),
            "activation_allowed":False}


# Explicit offline study only, never an autonomous worker or adoption receipt.
# One active reviewed candidate versus its actually deployed baseline, across
# distinct held-out datasets. Controls include unchosen calculations, too.
MAX_POOLS = 4
MAX_CONTROLS = 16


def _revision(app):
    """Reject unrelated concurrent writes too; origins are idle offline copies."""
    db = app.store.db
    if db.in_transaction or app.workers:
        raise ValueError("route_cohort_requires_idle_copy")
    return db.total_changes, db.execute("PRAGMA data_version").fetchone()[0]


def _ready(app):
    rows = app.store.rows("operational", 9, kind=session.KIND, state="ready")
    # No filtering out a competing activity to improve a candidate's rank.
    if not 2 <= len(rows) <= 8 or any(
            k != r["id"] or r["seed"]["table"] != "observed_documents"
            or r.get("inference_inflight") or session_policy.stalls(r)
            or _not_idle_ready(r) or session.recovery_delay(r)
            for k, r in rows):
        raise ValueError("route_cohort_requires_ready_document_pool")
    for _,row in rows:
        refs=session.cited_refs(app,row,session.refs_for(app,row))
        anchors,ids,revision=specialists.context_basis(row,refs.values())
        context=row.get("specialist_context")
        if (not anchors or not isinstance(context,dict) or context.get("revision") != revision
                or context.get("source_ids") != ids[:8]):
            # next_session would refresh the attention basis before dispatch.
            # Never rank a stale frame or refresh the offline evidence origin.
            raise ValueError("route_cohort_stale_specialist_context")
    return [r for _,r in rows]


def _review_binding(app, frozen):
    """Bind real deployment, receipt, sealed holdout split and local epoch."""
    store = app.store
    if store.identity()["principle"] != PRINCIPLE or _state(app) != frozen.preconditions:
        raise ValueError("route_cohort_protected_state_changed")
    record = store.get("operational", route_lifecycle.STATE) or {}
    if record.get("status") != "shadow":
        raise ValueError("route_cohort_requires_current_shadow")
    baseline, candidate = validate(record["baseline"]), validate(record["routes"])
    receipt = store.get("operational", route_lifecycle.REVIEW+record["id"], {})
    holdouts = receipt.get("holdouts", [])
    if (receipt.get("version") != route_lifecycle.VERSION
            or len(holdouts) != receipt.get("verdict", {}).get("cases")
            or not 3 <= len(holdouts) <= route_trials.MAX_SCENARIOS
            or len(set(holdouts)) != len(holdouts)
            or any(store.get("operational",route_lifecycle.USED+k) != {"id":record["id"]} for k in holdouts)):
        raise ValueError("route_cohort_unverified_split")
    # Never treat a transport training/holdout projection as a fresh utility input.
    for subject in frozen.subjects:
        frame = subject["frame"]
        probe = {}
        current = topology.evaluate(store,frame,rank_probe=probe)
        if (current != subject["item"]["topology"] or probe.get("id") != record["id"]
                or probe.get("genome") != frozen.origin_genome
                or probe.get("eva_id") != frozen.origin_identity
                or probe.get("epoch") != receipt.get("genome_epoch")):
            raise ValueError("route_cohort_stale_review")
        key = route_trials._case_fingerprint(route_trials.Case(frame,{}))
        if any(store.get("operational", prefix+key) is not None
               for prefix in (route_lifecycle.TRAINED,route_lifecycle.USED)):
            raise ValueError("route_cohort_projection_already_used")
    return record["id"], digest(record), baseline, candidate


def _disjoint_sources(app, rows, seen):
    """Conservative observed-content split, not evidence of domain independence."""
    for row in rows:
        refs = session.cited_refs(app,row,session.refs_for(app,row))
        if not refs or any(app.inquiry_threads.extract(r) != r
                           or app.store.get("observed_documents",r["document_id"],{}).get("cognition_reply_request")
                           for r in refs.values()):
            raise ValueError("route_cohort_requires_indexed_sources")
        keys = {("document",r["sha256"]) for r in refs.values()}
        # Aliases, file labels, JSON member order, 1 vs 1.0 and signed
        # zero do not create another numeric test case.
        values = session.tools._values(refs)
        numeric = {("value", digest(input_signature(x))) for kind,x in values.values()
                   if kind in {"num","nums","bool"}}
        if not numeric or (keys | numeric) & seen:
            raise ValueError("route_cohort_unavailable_or_repeated_inputs")
        seen.update(keys | numeric)


def _guard_copy(app, study, binding):
    """Refuse replacement/posterior drift before any model or worker call."""
    store = app.store
    backends = app.registry.backends
    # Defense against an accidentally live provider in a controlled study.
    # This does not turn executable caller-supplied fixtures into trusted code.
    if not backends or any(not isinstance(getattr(backend.http,"_transport",None),httpx.MockTransport)
                           for backend in backends.values()):
        raise ValueError("route_cohort_requires_offline_provider")
    if [r["id"] for r in _ready(app)] != [s["item"]["id"] for s in study.frozen.subjects]:
        raise ValueError("route_cohort_pool_changed")
    for key, prior in study.frozen.posteriors.items():
        if store.get("learning_policies",key) != prior:
            raise ValueError("route_cohort_posterior_changed")
    if _review_binding(app, study.frozen) != binding:
        raise ValueError("route_cohort_review_changed")
    interests = store.rows("interests",24)
    emotion = store.get("emotion_states","current",{})
    for subject in study.frozen.subjects:
        row = _pre_run(study,app,subject)
        frame = specialists.summarize(app,row)
        frame.pop("topology")
        _, vec = session_policy._features(app,row,interests,emotion)
        if frame != subject["frame"] or vec.tolist() != subject["features"]:
            raise ValueError("route_cohort_features_changed")


async def reviewed_cohort(pools, offline_fixture, *, seed=73):
    """Evaluate only the *current reviewed* graph on all frozen offline pools.

    Each input is (idle offline EVA copy, independent target, target type).
    Copies share a transport review but carry different fresh documents. Caller
    provides an isolated, trusted mock factory as for replay(). No frozen target
    is injected into the calculation. This is not a cross-process attestation,
    a generalized transfer test, or an activation decision.
    """
    if (type(pools) not in (list,tuple) or not 2 <= len(pools) <= MAX_POOLS
            or type(seed) is not int or not 0 <= seed < 2**32):
        raise ValueError("invalid_route_cohort")
    seen, prepared = set(), []
    common = None
    controls = 0
    for origin,expected,kind in pools:
        revision = _revision(origin)
        rows = _ready(origin)
        controls += len(rows)
        if controls > MAX_CONTROLS:
            raise ValueError("route_cohort_control_budget")
        _disjoint_sources(origin, rows, seen)
        frozen = freeze(origin,rows)
        binding = _review_binding(origin,frozen)
        if common is not None and common != binding:
            raise ValueError("route_cohort_mixed_review")
        common = binding
        study = preregister(frozen, binding[2], binding[3], seed, expected, kind)
        _guard_copy(origin,study,common)
        prepared.append((origin,revision,study))

    # Finish every protocol before starting the first control. Do not accept
    # a caller-provided cohort of previously completed (or selected) outcomes.
    protocol_id = digest([common,[study.protocol_id for _,_,study in prepared]])
    def unchanged():
        if any(_revision(origin) != revision for origin,revision,_ in prepared):
            raise ValueError("route_cohort_origin_changed")
    reports = []
    for origin,_,study in prepared:
        async def fixture(directory):
            branch, close = await offline_fixture(directory)
            try:
                _guard_copy(branch,study,common)
                unchanged()
                return branch, close
            except BaseException:
                await close()
                raise
        unchanged()
        _guard_copy(origin,study,common)
        measured = {}
        for subject in study.frozen.subjects:
            key = subject["item"]["id"]
            unchanged()
            measured[key] = await replay(study,origin,key,fixture)
        reports.append(compare(study,measured))
    for origin,_,study in prepared:
        _guard_copy(origin,study,common)
    unchanged()
    scope = {"scope":"reviewed_offline_calculation_cohort", "protocol_id":protocol_id,
             "baseline_hash":digest(common[2]), "candidate_hash":digest(common[3]),
             "review_id":common[0], "reports":reports, "control_count":controls,
             "authority":"local_fixture_only", "activation_allowed":False}
    if any(r["status"] != "controlled_comparison" for r in reports):
        return {**scope,"status":"inconclusive_missing_controls"}
    gains = [r["gain"] for r in reports]
    # Preserve individual harms even when the total difference is positive.
    return {**scope, "status":"controlled_comparison", "improved":gains.count(1),
            "unchanged":gains.count(0), "worsened":gains.count(-1),
            "baseline_matches":sum(r["baseline"]["observed_matches"] for r in reports),
            "candidate_matches":sum(r["candidate"]["observed_matches"] for r in reports)}
