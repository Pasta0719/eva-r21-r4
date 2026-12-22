"""Default-off local DNA adoption for a typed public-cache prediction only.

A trained circuit forecasts a bounded retrieval observation, not the truth of
a claim or the value of an action. It never supplies a prompt, ranks, filters,
reschedules or alters the ordinary recall. No external action is introduced.
"""
import asyncio
import sqlite3

from ..dsl import execute
from ..kernel import PRINCIPLE, digest, now, uid
from ..laboratory import evaluate_worker
from ..memory.genome_scope import LOCAL_GRAPH_SLOT as SLOT, peer_present
from . import cognitive_graph as grammar, cognitive_graph_verifier as verifier, graph_forward as forward

CONTROL = "cognitive-graph:local-prediction-control:1"
ACTIVE = "cognitive-graph:local-prediction-active:1:"
OBSERVATION = "cognitive-graph:local-prediction-observation:1:"
TARGET = "graph:public_cache_prediction"
MAX_OLD_SKILLS = 8
MAX_REGRESSION_ROWS = 32
MAX_ANCESTORS = 48


class _PointerChanged(RuntimeError):
    pass


def configure_local(store, enabled):
    """Trusted local host; not part of a model tool or general settings."""
    if type(enabled) is not bool:
        raise ValueError("invalid_prediction_graph_control")
    with store.transaction():
        store.put("operational", CONTROL, {"enabled": enabled, "epoch": uid()})


def authorization(store):
    row = store.get("operational", CONTROL)
    return (row["epoch"] if isinstance(row, dict) and row.get("enabled") is True
            and isinstance(row.get("epoch"), str) else None)


def _valid_genome(store, ident, owner):
    row = store.get("genomes", ident)
    if (not isinstance(row, dict) or row.get("genome_id") != ident or row.get("eva_id") != owner
            or digest({k:v for k,v in row.items() if k != "genome_id"}) != ident):
        return None
    return row


def _review_basis(store, receipt, admitted):
    """Only the actual completed, single-use prospective review can qualify."""
    try:
        return _checked_review_basis(store,receipt,admitted)
    except (AttributeError,KeyError,TypeError,ValueError,OverflowError):
        return None


def _checked_review_basis(store, receipt, admitted):
    if not admitted():
        return None
    owner = authorization(store)
    if owner is None:
        return None
    state = forward._state(store)
    loaded = forward._manifest(store, state, status="verified_shadow_only")
    if state is None or not loaded:
        return None
    head, manifest = loaded
    ident = manifest["id"]
    if (manifest.get("adoption_epoch") != owner or receipt.get("id") != ident
            or store.get("operational", forward.RESULT+ident) != receipt or head.get("receipt") != digest(receipt)):
        return None
    attempt = store.get("operational", forward.ATTEMPT+ident, {})
    rows = forward._rows(store, manifest)
    if (attempt.get("status") != "completed" or attempt.get("receipt") != digest(receipt)
            or attempt.get("claim") != receipt.get("claim") or attempt.get("seal") != head["seal"]
            or receipt.get("seal") != head["seal"] or receipt.get("cases") != digest(rows)
            or attempt.get("cases") != receipt.get("cases") or receipt.get("completed_before_cutoff") != 8):
        return None
    try:
        _, _, proofs = forward._load(store, head, manifest, rows)
    except (KeyError,TypeError,ValueError):
        return None
    if proofs != receipt.get("outcome_proofs"):
        return None
    tested = receipt.get("result", {})
    plan = manifest["proposal"]
    cost = tested.get("dsl_steps")
    if (tested.get("passed") is not True or tested.get("repeatable") is not True
            or tested.get("precommitted_predictions_replayed") is not True or tested.get("cases") != 8
            or tested.get("holdout_exact") != 8 or tested.get("harm") != 0
            or not all(type(tested.get(k)) is int and 0 <= tested[k] <= 6
                       for k in ("baseline_exact", "majority_exact"))
            or not isinstance(cost, list) or len(cost) != 3
            or any(type(step) is not int or not 0 < step <= 8*verifier.MAX_STEPS_PER_CASE for step in cost)
            or digest(plan["candidate"]) != tested.get("candidate_hash")
            or digest(plan["baseline"]) != tested.get("baseline_hash")):
        return None
    program = grammar.compile(plan["candidate"])
    if len(grammar._decode(plan["candidate"])[1]) < 2:
        return None
    raw = store.self_state()
    if raw["status"] != "ok":
        return None
    genome = raw["genome"]
    native = state["native"]
    if (raw["identity"]["principle"] != PRINCIPLE or genome["genome_id"] != native["genome"]
            or genome["eva_id"] != native["identity"] or SLOT in genome):
        return None    # A replacement would need an already-running incumbent arm.
    return {"parent": genome, "state": state, "graph": plan["candidate"], "program": program,
            "evaluation": digest(receipt), "claim": receipt["claim"], "owner_epoch": owner}


def _skill_rows(store, genome):
    ids = genome["inherited_skill_ids"]
    if (not isinstance(ids, list) or len(ids) > MAX_OLD_SKILLS
            or any(not isinstance(key, str) for key in ids) or len(set(ids)) != len(ids)):
        return None
    rows = {key:store.get("skills",key) for key in ids}
    if any(not isinstance(row, dict) or row.get("id") != key
           or not isinstance(row.get("executable_representation"), dict)
           or not isinstance(row.get("regression_inputs"), list)
           or not 0 < len(row["regression_inputs"]) <= MAX_REGRESSION_ROWS
           or not isinstance(row.get("regression_outputs"), list)
           or len(row["regression_inputs"]) != len(row["regression_outputs"]) for key,row in rows.items()):
        return None
    return rows


async def consider(app, receipt, admitted):
    """Evaluate existing abilities, then atomically adopt or retain the old DNA."""
    store = app.store
    with store.local_experience(), store.transaction():
        basis = _review_basis(store, receipt, admitted)
        if basis is None:
            return None
        run = receipt["id"]
        candidate_id = digest([TARGET,run,basis["evaluation"]])
        if store.get("evolution_candidates",candidate_id) is not None:
            return None
        previous = basis["parent"]
        skills = _skill_rows(store,previous)
        candidate = {"id":candidate_id, "parent_genome_id":previous["genome_id"],
                     "target_capability":TARGET, "identified_problem":"estimate bounded public-cache retrieval",
                     "proposed_structure":basis["graph"], "expected_improvement":None,
                     "experiment_ids":[forward.RESULT+run], "measured_results":receipt["result"],
                     "compatibility":False, "status":"testing_preservation","created_at":now()}
        if peer_present(store):
            store.put("evolution_candidates",candidate_id,{**candidate,"status":"rejected",
                      "reason":"paired_peer_requires_shared_graph"})
            return None
        store.put("evolution_candidates",candidate_id,candidate)

    def current():
        return (not peer_present(store) and _review_basis(store,receipt,admitted) == basis
                and _skill_rows(store,previous) == skills)

    def rejected(reason, status="rejected"):
        with store.local_experience(), store.transaction():
            if store.get("evolution_candidates",candidate_id) == candidate:
                store.put("evolution_candidates",candidate_id,{**candidate,"status":status,"reason":reason})
        return None

    checks = {}
    if skills is None:
        return rejected("inherited_regression_unavailable")
    programs = {key:row["executable_representation"] for key,row in skills.items()}
    for key,row in skills.items():
        with store.transaction():
            if not current():
                return rejected("review_authority_or_basis_changed")
        try:
            measured, = await evaluate_worker([programs[key]], row["regression_inputs"], programs, app.evolution.lab.scratch)
            if digest(measured["outputs"]) != digest(row["regression_outputs"]):
                return rejected("inherited_skill_regressed")
            checks[key] = digest(measured)
        except asyncio.CancelledError:
            rejected("inherited_regression_cancelled")
            raise
        except (KeyError,TypeError,ValueError,RuntimeError,OSError):
            return rejected("inherited_regression_failed")

    try:
        with store.local_experience(), store.transaction():
            if not current():
                return rejected("review_authority_or_basis_changed")
            if store.get("evolution_candidates",candidate_id) != candidate:
                return None
            feature = {"run":run,"candidate":candidate_id,"evaluation":basis["evaluation"],
                       "graph":basis["graph"],"scope":TARGET,"proof_scope":"standalone-local-lab-v2"}
            # Only this narrow typed circuit changes; routes, skills, all
            # identity/authority/learning settings and old memory are preserved.
            child = {**previous, SLOT:feature, "_local_experience":True,
                     "created_at":now(),"parent_genome_ids":[previous["genome_id"]],
                     "generation":previous["generation"]+1,
                     "validation_results":[*previous["validation_results"],forward.RESULT+run]}
            child.pop("genome_id")
            target = digest(child)
            store.put("genomes",target,{"genome_id":target,**child})
            if not store.move_genome(previous["genome_id"],target):
                raise _PointerChanged("graph_genome_commit_cas_failed")
            adopted = {**candidate,"status":"adopted","compatibility":True,
                       "generation":child["generation"],"regression":checks,
                       "generation_id":target}
            store.put("generation_history",target,{"previous":previous["genome_id"],"generation":child["generation"],
                      "created_at":child["created_at"],"status":"adopted","candidate":candidate_id,
                      "skills":[],"_local_experience":True})
            store.put("evolution_candidates",candidate_id,adopted)
            store.put("operational",ACTIVE+run,{"feature":feature,"origin":target,"owner":child["eva_id"],
                      "proof":digest(adopted)})
            return adopted
    except _PointerChanged:
        return rejected("graph_genome_commit_cas_failed",status="rolled_back")
    except sqlite3.Error:
        return rejected("graph_genome_commit_storage_failed",status="rolled_back")


def _live(store):
    try:
        return _bound_live(store)
    except (AttributeError,KeyError,TypeError,ValueError,OverflowError):
        return None


def _bound_live(store):
    epoch = authorization(store)
    if epoch is None or peer_present(store):
        return None
    state = store.self_state()
    if state["status"] != "ok" or state["identity"]["principle"] != PRINCIPLE:
        return None
    genome = state["genome"]
    feature = genome.get(SLOT)
    if not isinstance(feature, dict) or feature.get("scope") != TARGET or not isinstance(feature.get("run"), str):
        return None
    installed = store.get("operational",ACTIVE+feature["run"],{})
    candidate_id = feature.get("candidate")
    if (installed.get("feature") != feature or installed.get("owner") != genome["eva_id"]
            or not isinstance(candidate_id,str) or not isinstance(installed.get("origin"),str)):
        return None
    candidate = store.get("evolution_candidates",candidate_id,{})
    result = store.get("operational",forward.RESULT+feature["run"],{})
    if (candidate.get("status") != "adopted" or installed.get("proof") != digest(candidate)
            or digest(result) != feature.get("evaluation") or result.get("result",{}).get("passed") is not True):
        return None
    origin = installed["origin"]
    current = genome
    for _ in range(MAX_ANCESTORS):
        if current["genome_id"] == origin:
            if (current.get(SLOT) != feature or candidate.get("generation_id") != origin
                    or candidate.get("proposed_structure") != feature.get("graph")):
                return None
            return epoch, genome["genome_id"], feature
        parents = current.get("parent_genome_ids",[])
        if not isinstance(parents,list) or len(parents)!=1 or not isinstance(parents[0],str):
            return None
        current = _valid_genome(store, parents[0], genome["eva_id"])
        if current is None or current.get(SLOT) != feature:
            return None
    return None


def begin(store,before):
    """Produce the adopted graph's actual pre-observation value. No control role."""
    from . import graph_runtime as runtime
    with store.transaction():
        bound = _live(store)
        state = forward._state(store)
        background = runtime._background_revision(store)
        if not bound or not state or before["state"] != state["native"] or background is None:
            return None
        epoch, parent, feature = bound
        projected = before["projection"]
        try:
            value, steps = execute(grammar.compile(feature["graph"]),projected,{})
        except (KeyError,TypeError,ValueError):
            return None
        if type(value) is not bool or not 0 < steps <= verifier.MAX_STEPS_PER_CASE:
            return None
        row = {"scope":TARGET, "candidate":feature["candidate"], "genome":parent, "owner_epoch":epoch,
               "graph_state":state, "background_revision":background, "episode":before["episode"],
               "intent":digest(before["intent"]),
               "projection":digest(projected), "value":value, "steps":steps,
               "status":"predicted_before_recall","at":now()}
        # Bound duplicates by design: at most one measurement per episode + plan.
        key = OBSERVATION+digest([row["episode"],row["intent"],row["candidate"]])
        if store.get("operational",key) is not None:
            return None
        store.put("operational",key,row)
        return key,row


def finish(store,ticket,before,valid,found):
    if not ticket:
        return
    from . import graph_runtime as runtime
    key,row = ticket
    with store.transaction():
        if store.get("operational",key) != row:
            return
        state = forward._state(store)
        active = _live(store)
        if (not active or active[:2] != (row["owner_epoch"],row["genome"]) or not state
                or state["native"] != before["state"] or row["graph_state"] != state
                or runtime._background_revision(store) != row["background_revision"] or not valid):
            store.put("operational",key,{**row,"status":"unmeasurable","completed":now()})
            return
        store.put("operational",key,{**row,"status":"compared","found":bool(found),
                                     "correct":row["value"] is bool(found),"completed":now()})
