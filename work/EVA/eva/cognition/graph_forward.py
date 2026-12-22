"""Opt-in prospective verification only; never feeds ranking, answers or DNA."""
import asyncio
from dataclasses import asdict
from datetime import datetime, timedelta

from ..dsl import execute
from ..kernel import digest, now, uid
from . import cognitive_graph as grammar, cognitive_graph_verifier as verifier, research_origin

CONTROL = "cognitive-graph:forward-control:1"
HEAD = "cognitive-graph:forward-head:1"
RUN = "cognitive-graph:forward-run:1:"
CASE = "cognitive-graph:forward-case:1:"
RESULT = "cognitive-graph:forward-result:1:"
ATTEMPT = "cognitive-graph:forward-attempt:1:"
LEGACY_DESIGN = {"version": 1, "scope": "new_exact_cached_public_span_not_fact",
          "cohort": "first_eight_distinct_eligible_post_seal", "subjects": 8,
          "comparison": ["training_selected_atomic", "composition", "training_majority"],
          "stop": "missing_invalid_or_expired_not_success", "expiry_seconds": 3600}
DESIGN = {**LEGACY_DESIGN, "review_policy": "one_shot_local_claim"}
MAX_INVENTORY = 512
MAX_INVENTORY_CHARS = 8_000_000


def configure_local(store, enabled):
    if type(enabled) is not bool:
        raise ValueError("invalid_forward_control")
    with store.transaction():
        store.put("operational", CONTROL, {"enabled": enabled, "epoch": uid()})


def enabled(store):
    flag = store.get("operational", CONTROL, {})
    return isinstance(flag, dict) and flag.get("enabled") is True and isinstance(flag.get("epoch"), str)


def _state(store):
    from . import graph_runtime as runtime
    if not enabled(store) or not (native := runtime._state(store)):
        return None
    return {"native": native, "forward": store.get("operational", CONTROL)["epoch"]}


def _inventory(store):
    """Snapshot only the bounded public cache; uncertain completeness stops registration."""
    from . import graph_runtime as runtime
    roots, bodies = set(), set()
    total = 0
    sql = "SELECT id, length(json_extract(body, '$.body')) FROM research_sources ORDER BY id LIMIT ?"
    for index, (key, chars) in enumerate(store.db.execute(sql, (MAX_INVENTORY + 1,))):
        if index >= MAX_INVENTORY or type(chars) is not int or chars < 0:
            return None
        total += chars
        if total > MAX_INVENTORY_CHARS:
            return None
        if root := runtime._public(store, key):
            body = research_origin.source(store, key)["body"]
            roots.add(root)
            bodies.add(digest(body))
    return sorted(roots), sorted(bodies)


def _manifest(store, state=None, *, status="collecting", design=DESIGN):
    state = state or _state(store)
    if state is None:
        return None
    head = store.get("operational", HEAD, {})
    if (not isinstance(head, dict) or head.get("state") != state or head.get("status") != status
            or not isinstance(head.get("run"), str)):
        return None
    manifest = store.get("operational", RUN + head["run"], {})
    if (not isinstance(manifest, dict) or digest(manifest) != head.get("seal") or manifest.get("state") != state
            or manifest.get("design") != design or manifest.get("id") != head["run"]):
        return None
    return head, manifest


def _expired(manifest, stamp=None):
    try:
        return not (datetime.fromisoformat(manifest["at"]) <= datetime.fromisoformat(stamp or now())
                    < datetime.fromisoformat(manifest["at"]) + timedelta(seconds=DESIGN["expiry_seconds"]))
    except (TypeError, ValueError, KeyError):
        return True


def _rows(store, manifest):
    return [store.get("operational", CASE + manifest["id"] + ":" + str(i))
            for i in range(DESIGN["subjects"])]


def collection_started(store):
    """No alternative retrospective evaluation during or after this forward run."""
    state = _state(store)
    head = store.get("operational", HEAD, {})
    return bool(state and head.get("state") == state and head.get("status") != "need_training")


def next_action(store):
    from . import graph_runtime as runtime
    if not (state := _state(store)):
        return None
    head = store.get("operational", HEAD, {})
    if head.get("state") == state:
        if head.get("status") == "collecting":
            if current := _manifest(store, state):
                _, manifest = current
                if store.get("operational", ATTEMPT + manifest["id"]) is not None:
                    return None
                rows = _rows(store, manifest)
                if _expired(manifest) or all(isinstance(row, dict) and row.get("outcome") for row in rows):
                    return "evaluate"
            elif _manifest(store, state, design=LEGACY_DESIGN):
                return "quarantine_legacy"
            return None
        if head.get("status") != "need_training":
            return None
    seen = head.get("train_count", 0) if head.get("state") == state else 0
    if len(runtime._samples(store, state["native"], "training", grammar.MAX_TRAIN)) >= max(4, seen + 1):
        return "seal"
    return None


def prepare(store, admitted):
    from . import graph_runtime as runtime
    with store.local_experience(), store.transaction():
        if not admitted() or next_action(store) != "seal" or not (state := _state(store)):
            return None
        training = runtime._samples(store, state["native"], "training", grammar.MAX_TRAIN)
        head = {"state": state, "train_count": len(training), "status": "need_training"}
        try:
            cases = runtime._load_examples(store, training, state["native"], "training")
            proposal = grammar.propose(cases)
        except (KeyError, TypeError, ValueError):
            proposal = None
        if proposal is None:
            store.put("operational", HEAD, head)
            return head
        inventory = _inventory(store)
        if inventory is None:
            head["status"] = "inventory_limit"
            store.put("operational", HEAD, head)
            return head
        run = uid()
        all_roots = set(inventory[0]) | {root for row in training for root in row[4]}
        manifest = {"id": run, "state": state, "design": dict(DESIGN), "at": now(),
                    "proposal": asdict(proposal), "majority": sum(ex.found for ex in cases) * 2 > len(cases),
                    "training_receipts": sorted(row[5] for row in training),
                    "prior_roots": sorted(all_roots), "prior_bodies": inventory[1]}
        from .graph_adoption import authorization
        if adoption_epoch := authorization(store):
            manifest["adoption_epoch"] = adoption_epoch
        seal = digest(manifest)
        for row in training:
            for fact in (row[3], *row[4]):
                store.put("operational", runtime.EXPOSURE + fact, {"split": "training", "run": run})
        store.put("operational", RUN + run, manifest)
        head |= {"run": run, "seal": seal, "status": "collecting"}
        store.put("operational", HEAD, head)
        return head


def reserve(store, before):
    """Called before the actual normal recall; predictions and case order cannot use its outcome."""
    from . import graph_runtime as runtime
    with store.local_experience(), store.transaction():
        if not (current := _manifest(store)):
            return None
        head, manifest = current
        if before["state"] != manifest["state"]["native"] or _expired(manifest):
            return None
        live = [research_origin.source(store, key) for key in before["sources"]]
        if any(not row for row in live):
            return None
        roots = set(before["roots"])
        bodies = {digest(row["body"]) for row in live}
        ports = runtime._native_values(before["projection"])
        fpx = digest(ports)
        if (roots.intersection(manifest["prior_roots"]) or bodies.intersection(manifest["prior_bodies"])
                or fpx in manifest["proposal"]["training_ids"] or any(
                    store.get("operational", runtime.EXPOSURE + key) for key in (fpx, *roots, *bodies))):
            return None
        rows = _rows(store, manifest)
        if any(r and r.get("reservation", {}).get("event") == before["episode"] for r in rows):
            return None
        i = next((n for n, row in enumerate(rows) if row is None), None)
        if i is None or any(row is not None for row in rows[i + 1:]):
            return None
        # Same narrow numeric local shadow; isolation independently replays
        # these frozen outputs. No result is supplied to normal cognition.
        proposal = manifest["proposal"]
        prediction = [execute(grammar.compile(proposal[key]), ports, {})[0] for key in ("baseline", "candidate")]
        prediction.append(manifest["majority"])
        registration = {"run": manifest["id"], "seal": head["seal"], "slot": i, "at": now(),
                        "projection": ports, "roots": sorted(roots), "bodies": sorted(bodies),
                        "event": before["episode"], "intent": digest(before["intent"]),
                        "prediction": prediction}
        proof = digest(registration)
        for fact in (fpx, *roots, *bodies):
            store.put("operational", runtime.EXPOSURE + fact, {"split": "holdout", "run": manifest["id"]})
        store.put("operational", CASE + manifest["id"] + ":" + str(i),
                  {"reservation": registration, "proof": proof})
        return {"run": manifest["id"], "slot": i, "proof": proof}


def complete(store, ticket, before, found, trace, episode, valid):
    """Commit measured retrieval evidence independently of the precommitted predictions."""
    if not ticket:
        return False
    with store.local_experience(), store.transaction():
        if not (current := _manifest(store)):
            return False
        _, manifest = current
        if ticket["run"] != manifest["id"]:
            return False
        key = CASE + ticket["run"] + ":" + str(ticket["slot"])
        record = store.get("operational", key, {})
        reg = record.get("reservation", {})
        if (record.get("outcome") or record.get("proof") != ticket["proof"] or digest(reg) != ticket["proof"]
                or _expired(manifest) or reg.get("event") != digest(episode["id"])
                or reg.get("intent") != digest(before["intent"])):
            return False
        latest = (episode.get("journal") or [{}])[-1]
        output_keys = ("document_id", "sha256", "offset", "end_offset")
        witnessed = [{k:r.get(k) for k in output_keys} for r in trace.get("retrieved", [])]
        actual = [{k:r.get(k) for k in output_keys} for r in found]
        if (not valid or latest.get("kind") != "retrieval" or latest.get("attempt") != before["intent"]
                or latest.get("search") != trace or witnessed != actual):
            outcome = {"status": "unmeasurable", "at": now()}
        else:
            outcome = {"status": "measured", "at": now(), "found": bool(found),
                       "search_receipt": digest([trace["research_windows_examined"], actual, ticket["proof"]])}
        store.put("operational", key, {**record, "outcome": outcome, "outcome_proof": digest([ticket["proof"], outcome])})
        return outcome["status"] == "measured"


def _load(store, head, manifest, rows):
    from . import graph_runtime as runtime
    if not all(isinstance(row, dict) and row.get("outcome") for row in rows):
        raise ValueError("incomplete_forward_cohort")
    inputs, predictions, proofs = [], [], []
    event_ids, roots, bodies, projection_ids = set(), set(manifest["prior_roots"]), set(manifest["prior_bodies"]), set(manifest["proposal"]["training_ids"])
    for i, row in enumerate(rows):
        reg, outcome = row["reservation"], row["outcome"]
        fpx = digest(runtime._native_values(reg["projection"]))
        scoped, content = set(reg["roots"]), set(reg["bodies"])
        if (row["proof"] != digest(reg) or row["outcome_proof"] != digest([row["proof"], outcome])
                or reg["slot"] != i or reg["seal"] != head["seal"] or reg["run"] != manifest["id"]
                or _expired(manifest, reg["at"]) or _expired(manifest, outcome["at"]) or outcome["at"] < reg["at"]
                or not scoped or not content or scoped & roots or content & bodies
                or fpx in projection_ids or reg["event"] in event_ids
                or any(store.get("operational",runtime.EXPOSURE + f) != {"split": "holdout", "run": manifest["id"]}
                       for f in (fpx, *scoped, *content))):
            raise ValueError("invalid_forward_cohort")
        if outcome.get("status") != "measured" or type(outcome.get("found")) is not bool:
            raise ValueError("unmeasurable_forward_subject")
        if len(reg["prediction"]) != 3 or any(type(value) is not bool for value in reg["prediction"]):
            raise ValueError("invalid_precommit")
        roots.update(scoped)
        bodies.update(content)
        projection_ids.add(fpx)
        event_ids.add(reg["event"])
        inputs.append(grammar.Example(tuple(reg["projection"]), outcome["found"]))
        predictions.append(reg["prediction"])
        proofs.append(row["outcome_proof"])
    return inputs, predictions, proofs


def _quarantine_legacy(store, admitted):
    with store.local_experience(), store.transaction():
        if not admitted() or not (current := _manifest(store, design=LEGACY_DESIGN)):
            return None
        head, _ = current
        quarantined = {**head, "status": "quarantined", "reason": "legacy_exposure_unknown", "at": now()}
        store.put("operational", HEAD, quarantined)
        return quarantined


async def evaluate(store, scratch, admitted):
    # A committed local claim costs a holdout even if loading the labels,
    # dispatch, or the process itself later fails. No lock crosses an await.
    with store.local_experience(), store.transaction():
        if not admitted() or next_action(store) != "evaluate" or not (current := _manifest(store)):
            return None
        head, manifest = current
        rows = _rows(store, manifest)
        attempt_key = ATTEMPT + manifest["id"]
        result_key = RESULT + manifest["id"]
        if store.get("operational", attempt_key) is not None or store.get("operational", result_key) is not None:
            return None
        claim = {"id": manifest["id"], "seal": head["seal"], "claim": uid(), "cases": digest(rows),
                 "status": "claimed", "at": now()}
        # "claimed" records durable exposure accounting, not proof of a live process.
        claimed_head = {**head, "status": "evaluation_claimed", "claim": claim["claim"]}
        store.put("operational", attempt_key, claim)
        store.put("operational", HEAD, claimed_head)

    def still_current():
        with store.transaction():
            return (admitted() and _manifest(store, status="evaluation_claimed") == (claimed_head, manifest)
                    and store.get("operational", attempt_key) == claim
                    and store.get("operational", result_key) is None and _rows(store, manifest) == rows)

    def interrupted(reason):
        with store.local_experience(), store.transaction():
            if store.get("operational", attempt_key) != claim:
                return
            at = now()
            store.put("operational", attempt_key, {**claim, "status": "interrupted", "reason": reason, "ended": at})
            # A newer run may already own HEAD. Never write over it.
            if store.get("operational", HEAD) == claimed_head:
                store.put("operational", HEAD, {**claimed_head, "status": "quarantined", "reason": reason, "at": at})

    try:
        inputs, predictions, proofs = _load(store, head, manifest, rows)
        values = dict(manifest["proposal"])
        values["training_ids"] = tuple(values["training_ids"])
        proposal = grammar.Proposal(**values)
        result = await verifier.assess(proposal, inputs, scratch, admitted=still_current,
                                       precommitted=predictions, majority=manifest["majority"])
    except verifier.ReviewInterrupted:
        interrupted("review_authority_or_basis_changed")
        return None
    except asyncio.CancelledError:
        interrupted("review_cancelled")
        raise
    except (ValueError, KeyError, TypeError):
        result = {"passed": False, "reason": "incomplete_or_invalid_forward_evidence"}
        proofs = [r.get("outcome_proof") for r in rows if isinstance(r, dict)]
    except Exception:
        interrupted("review_execution_failed")
        raise

    with store.local_experience(), store.transaction():
        if not still_current():
            interrupted("review_authority_or_basis_changed")
            return None
        receipt = {"id": manifest["id"], "seal": head["seal"], "scope": DESIGN["scope"],
                   "claim": claim["claim"], "cases": claim["cases"],
                   "completed_before_cutoff": sum(bool(isinstance(r, dict) and r.get("outcome")) for r in rows),
                   "planned": DESIGN["subjects"], "outcome_proofs": proofs, "result": result, "at": now()}
        receipt_hash = digest(receipt)
        store.put("operational", result_key, receipt)
        store.put("operational", attempt_key, {**claim, "status": "completed", "receipt": receipt_hash,
                                                "ended": receipt["at"]})
        status = "verified_shadow_only" if result.get("passed") is True else "inconclusive"
        store.put("operational", HEAD, {**claimed_head, "status": status, "receipt": receipt_hash})
        return receipt


async def advance(store, scratch, admitted):
    action = next_action(store)
    if action == "seal":
        return prepare(store, admitted)
    if action == "quarantine_legacy":
        return _quarantine_legacy(store, admitted)
    if action == "evaluate":
        return await evaluate(store, scratch, admitted)
    return None
