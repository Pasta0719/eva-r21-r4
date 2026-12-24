"""A signed evaluator inbox for evidence-bound Daily research requests."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import time

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from ..kernel import canonical, digest, now
from ..learning import Task, input_signature
from ..perception import file_access
from ..perception.documents import chunks, evaluation_only
from ..perception.example_manifest import parse_selected_table, parse_table, unique
from .research_origin import source
from .session_prompt import criterion_acceptance

REQUEST = "daily-evaluation-request"
TICKET = "daily-evaluation-ticket"
SPLITS = ("training", "holdout", "replay")
# A request the independent supply cannot accept (triple outside the
# pre-approved references), or that has waited past the limit, is held:
# the session stops waiting, the reason is recorded, and the request itself
# stays pending so material arriving late can still revive it.  Holding is
# not rejection and never relaxes what counts as independent material.
PENDING_REASON = "pending_independent_material"
HELD_REASON = "independent_material_held"
WAIT_LIMIT_SECONDS = 3 * 24 * 3600
SUPPLY_NOTICE_FORMAT = "eva-independent-supply-notice/1"
NOTICE_REASONS = {"criterion_triple_outside_approved_references",
    "supply_authorization_missing_spec", "supply_authorization_missing_research",
    "supply_authorization_missing_general",
    "supply_authorization_missing_paraphrase",
    "supply_authorization_missing_references"}


def experience_request(app,diagnosis,origin,brief,missing):
    """Re-use a grounded public seed and the same waiting state as prepare_learning."""
    from . import session, research_origin, session_search
    from ..dsl import TYPES
    store=app.store
    if (getattr(getattr(app,"daily",None),"protected_training",None) is None
            or not store.get("operational","daily-protected-training-profile")
            or not isinstance(brief,dict) or not isinstance(missing,str) or not missing.strip()):
        return None
    limits=dict(dataset=64,criterion=160,operation=160,collection=220,input_type=8,output_type=8)
    if (brief.keys()!=limits.keys() or not all(type(brief[k]) is str and brief[k].strip()
            and len(brief[k])<=limit for k,limit in limits.items())
            or brief["input_type"] not in TYPES or brief["output_type"] not in TYPES):return None
    task={**brief,"dataset":session_search.normalized(brief["dataset"])}
    if not task["dataset"]:return None
    with store.transaction(),store.local_experience():
        # References must still exist in the original activity. Model-supplied IDs are never used.
        actual=next((item for table,key,item in app.experience_learning._contexts()
                     if table==diagnosis["origin_table"] and key==diagnosis["origin_id"] and item==origin),None)
        if not actual:return None
        ids=[x for x in actual["refs"] if isinstance(x,str) and source(store,x)]
        seed=research_origin.event_seed(store,diagnosis["id"],{"content":{
            "question":actual["aim"],"source_ids":ids}})
        if not seed or not seed["refs"]:return None
        seed["origin_source_ids"]=sorted({x["document_id"] for x in seed["refs"]})
        ident="cognition-session:"+digest([seed["table"],seed["record"],seed["content"]])
        if store.get("operational",ident):return None
        row=session.new(app,seed)
        row=session.save(store,row,reasoning={"question":actual["aim"]},learning_preparation=task)
        key=request(store,row,task,missing,protected=True)
        if not key:raise ValueError("experience_source_changed")
        row=session.save(store,row,independent_request=key)
        session.stop(app,row,"waiting",session_reason(store,key))
        return key


def request(store, row, task, missing, *, protected=False, signal_anchor=None):
    seed = row["seed"]
    cited = sorted(set(seed.get("origin_source_ids", [])))
    anchor = None
    if signal_anchor and not protected and not cited:
        # Experience-derived request: provenance is a hash of the signal
        # candidate only. The candidate must really exist in the store
        # and match the seed; no label or experience text is published.
        candidate = store.get("operational", signal_anchor.get("candidate_id") or "")
        if (not isinstance(candidate, dict)
                or candidate.get("kind") != "signal_candidate"
                or candidate.get("cluster_key") != signal_anchor.get("cluster_key")
                or seed.get("signal_candidate_id") != signal_anchor.get("candidate_id")):
            return None
        anchor = digest([signal_anchor["candidate_id"],
                         signal_anchor["cluster_key"],
                         signal_anchor.get("evidence_bucket", 0)])
    # Paraphrase canonicalization: a free-wording criterion that maps
    # unambiguously onto a canonical kind is requested under its canonical
    # form, with the original wording preserved for the independent side
    # to re-derive the mapping.  Unmapped wording is requested as-is and
    # held with its reason, exactly as before.
    # Protected training is exempt: it serves the task as nominated
    # (typed operation, training-only offer matched field-for-field),
    # so rewriting the criterion to a general/research family and
    # changing the declared types would make every genuine training
    # offer mismatch the request it answers.
    _result = {} if protected else criterion_acceptance(task)
    if _result.get("canonical_criterion"):
        task = {**task, "criterion": _result["canonical_criterion"],
                "criterion_original": task["criterion"],
                "paraphrase_mapped_from": _result.get("mapped_from"),
                "paraphrase_mapper": _result.get("mapper")}
        # A general family's evaluated form fixes its input/output
        # types; the proposal's declared types do not gate acceptance,
        # so the request carries the family's types from here on.
        from .criterion_general import general_triple, is_general
        if is_general(task["criterion"]):
            _criterion, _source, _target = general_triple(task["criterion"])
            task = {**task, "input_type": _source, "output_type": _target}
        from .criterion_research import is_research, research_triple
        if is_research(task["criterion"]):
            _criterion, _source, _target = research_triple(task["criterion"])
            task = {**task, "input_type": _source, "output_type": _target}
    if not cited and not anchor:
        return None
    if any(not source(store, item) for item in cited):
        return None
    identifier = digest([row["id"], task, cited, "protected_training/1"] if protected
                        else [row["id"], task, cited, anchor])
    key = REQUEST + ":" + identifier
    existing = store.get("operational", key)
    if existing and existing.get("supply_state") == "held" and not protected:
        # Acceptance may have widened since the request was held; the
        # request identity stays, the held state is re-judged.
        if criterion_acceptance(task)["status"] == "criterion_triple_authorized":
            store.put("operational", key, {k: v for k, v in existing.items()
                        if k not in {"supply_state", "held_reason", "held_at"}})
    if not existing:
        # A re-proposal for the same session under changed wording is a
        # new request identity; the old pending request must not stay
        # pending forever as an orphan the supply side keeps serving.
        # Only a still-pending request for this session and the same
        # resume path is superseded; registered material is untouched.
        resume = "protected_assessment" if protected else \
            "matched_signed_material_fully_indexed"
        db = getattr(store, "db", None)
        for old_key, old_body in (db.execute(
                "SELECT id,body FROM operational WHERE "
                "json_extract(body,'$.kind')=? "
                "AND json_extract(body,'$.session')=? "
                "AND json_extract(body,'$.status')="
                "'pending_independent_material'", (REQUEST, row["id"])) if db else []):
            old = json.loads(old_body)
            if old.get("id") != identifier \
                    and old.get("resume_when") == resume:
                store.put("operational", old_key, {
                    **old, "status": "superseded_by_new_wording",
                    "superseded_by": identifier, "superseded_at": now()})
        acceptance = criterion_acceptance(task)
        held = {}
        # Protected training supply is not triple-gated: it serves the
        # task as nominated, so holding it would falsely record that
        # supply cannot accept it and break the protected verdict path.
        if not protected and acceptance["status"] != "criterion_triple_authorized":
            # Generated supply can never accept this triple; hold it with the
            # reason recorded instead of entering an unbounded wait.  The
            # request stays pending, so independently supplied material that
            # does match can still arrive late and revive the session.
            held = {"supply_state": "held", "held_reason": acceptance["status"],
                    "held_at": now()}
        store.put("operational", key, {"kind": REQUEST, "id": identifier, "session": row["id"],
            "identity": store.identity()["id"], "task": task, "sources": cited,
            **({"signal_anchor": anchor} if anchor else {}),
            "question": row["reasoning"].get("question") or seed.get("label"), "missing": missing,
            "required": ["training"] if protected else list(SPLITS), "status": "pending_independent_material",
            "resume_when": "protected_assessment" if protected else "matched_signed_material_fully_indexed",
            "at": now(), **held})
    return identifier


def session_reason(store, identifier):
    """Waiting reason for a request: held when supply cannot accept it."""
    wants = store.get("operational", REQUEST + ":" + identifier, {})
    return HELD_REASON if wants.get("supply_state") == "held" else PENDING_REASON


def hold_request(store, wants, reason, *, at=None, rejection=None):
    """Move one pending request and its session from waiting to held."""
    from . import session
    if wants.get("status") != PENDING_REASON:
        return False
    stamp = datetime.fromtimestamp(time.time() if at is None else at, timezone.utc).isoformat()
    updated = {**wants, "supply_state": "held", "held_reason": reason, "held_at": stamp}
    if rejection is not None:
        updated["supply_rejection"] = rejection
    if updated == wants:
        return False
    with store.transaction():
        if store.get("operational", REQUEST + ":" + wants["id"]) != wants:
            return False
        store.put("operational", REQUEST + ":" + wants["id"], updated)
        current = store.get("operational", wants["session"], {})
        if (current.get("independent_request") == wants["id"]
                and current.get("state") == "waiting"
                and current.get("reason") == PENDING_REASON):
            current = session.record(store, current, "independent_material_held",
                                     status=reason, request=wants["id"])
            session.save(store, current, state="waiting", reason=HELD_REASON)
    return True


def hold_expired(app, *, at=None):
    """Hold requests that have waited past the limit without supply.

    The request remains pending for the supply side; only the session stops
    waiting.  Late material revives it through refresh() or the training
    inbox, whose state checks accept the held reason as well.
    """
    store = app.store
    moment = time.time() if at is None else at
    # Rotate by id so a block of unparseable or not-yet-expired rows at
    # the head cannot starve every later request out of the scan.
    cursor = getattr(app, "_hold_cursor", "")
    rows = store.db.execute("""SELECT id,body FROM operational
        WHERE id>? AND json_extract(body,'$.kind')=?
        AND json_extract(body,'$.status')='pending_independent_material'
        AND coalesce(json_extract(body,'$.supply_state'),'waiting')!='held'
        ORDER BY id LIMIT 49""", (cursor, REQUEST)).fetchall()
    app._hold_cursor = rows[47][0] if len(rows) > 48 else ""
    rows = rows[:48]
    held = 0
    for _key, body in rows:
        wants = json.loads(body)
        try:
            started = datetime.fromisoformat(wants["at"]).timestamp()
        except (KeyError, TypeError, ValueError):
            continue
        if started + WAIT_LIMIT_SECONDS <= moment:
            held += hold_request(store, wants, "independent_material_wait_limit_exceeded",
                                 at=moment)
    return held


def rejudge_held(store):
    """Re-judge held requests against current acceptance, every cycle.

    Acceptance widens over time (new evaluation families); a request
    held as outside the approved references must not stay held until
    the learner happens to re-propose the identical task.  Only the
    outside-references hold is cleared here: an authorization-missing
    hold is the deployed policy's state and clears when supply can
    actually draft/issue (its stale notice is withdrawn then).
    """
    from . import session
    cursor = getattr(store, "_rejudge_cursor", "")
    rows = store.db.execute("""SELECT id,body FROM operational
        WHERE id>? AND json_extract(body,'$.kind')=?
        AND json_extract(body,'$.status')='pending_independent_material'
        AND json_extract(body,'$.supply_state')='held'
        AND json_extract(body,'$.held_reason') IN
            ('criterion_triple_outside_approved_references',
             'supply_authorization_missing_spec',
             'supply_authorization_missing_research',
             'supply_authorization_missing_general',
             'supply_authorization_missing_paraphrase',
             'supply_authorization_missing_references')
        ORDER BY id LIMIT 49""", (cursor, REQUEST)).fetchall()
    store._rejudge_cursor = rows[47][0] if len(rows) > 48 else ""
    rows = rows[:48]
    cleared = 0
    for key, body in rows:
        wants = json.loads(body)
        task = wants.get("task") or {}
        acceptance = criterion_acceptance(task)
        if acceptance["status"] != "criterion_triple_authorized":
            continue
        updated_task = task
        if (acceptance.get("canonical_criterion")
                and wants.get("resume_when") != "protected_assessment"):
            updated_task = {**task,
                "criterion": acceptance["canonical_criterion"],
                "criterion_original": task.get("criterion_original",
                                               task.get("criterion")),
                "paraphrase_mapped_from": acceptance.get("mapped_from"),
                "paraphrase_mapper": acceptance.get("mapper")}
            from .criterion_general import general_triple, is_general
            from .criterion_research import is_research, research_triple
            for is_family, triple_of in ((is_general, general_triple),
                                         (is_research, research_triple)):
                if is_family(updated_task["criterion"]):
                    _c, _src, _dst = triple_of(updated_task["criterion"])
                    updated_task = {**updated_task, "input_type": _src,
                                    "output_type": _dst}
        with store.transaction():
            if store.get("operational", key) != wants:
                continue
            store.put("operational", key, {
                k: v for k, v in {**wants, "task": updated_task}.items()
                if k not in {"supply_state", "held_reason", "held_at"}})
            current = store.get("operational", wants.get("session") or "", {})
            if current.get("independent_request") == wants["id"]:
                current = session.record(
                    store, current, "learning_task_acceptance",
                    status=acceptance["status"], acceptance=acceptance)
                if (current.get("state") == "waiting"
                        and current.get("reason") == HELD_REASON):
                    current = session.save(store, current, state="waiting",
                                           reason=PENDING_REASON,
                                           learning_task_acceptance=acceptance)
                else:
                    current = session.save(
                        store, current, learning_task_acceptance=acceptance)
            cleared += 1
    return cleared


def request_page(store, kind, cursor):
    # A bounded exposure snapshot must cover exactly the published page.
    # Pending requests come first so held/registered history can never push
    # a waiting request out of the page; rotation happens within pending.
    def page(after):
        return store.db.execute("""SELECT id,body FROM operational WHERE id>?
            AND json_extract(body,'$.kind')=?
            AND json_extract(body,'$.status')='pending_independent_material'
            ORDER BY id LIMIT 49""",(after,kind)).fetchall()
    rows=page(cursor)
    if not rows and cursor:
        rows=page("")
    if len(rows)<48:
        seen={row[0] for row in rows}
        rest=store.db.execute("""SELECT id,body FROM operational
            WHERE json_extract(body,'$.kind')=?
            AND coalesce(json_extract(body,'$.status'),'')!=
                'pending_independent_material'
            ORDER BY id LIMIT 96""",
            (kind,)).fetchall()
        rows=rows+[row for row in rest if row[0] not in seen][:48-len(rows)]
    return [json.loads(body) for _,body in rows[:48]], rows[47][0] if len(rows)>48 else ""


def reserved(store, identifier):
    return store.get("operational", TICKET + ":" + identifier, {})


def usable(store, identifier, *, at=None):
    row = reserved(store, identifier)
    authority = store.get("operational", "daily-evaluation-authority", {})
    return (row.get("state") == "ready" and row["expiry"] > (time.time() if at is None else at)
            and authority.get("signer") == row.get("signer")
            and row["identity"] == store.identity()["id"]
            and bool(row.get("research_sources")) != bool(row.get("signal_anchor"))
            and all(source(store, ref) for ref in row.get("research_sources") or []))


def visible_examples(store):
    """Training inputs the learner has actually seen, over all documents.

    Paginated by id with no inventory cap: a large document library must
    not stop registration, and the non-exposure check is never weakened
    by silently skipping documents -- an oversized document that cannot
    be scanned raises instead of being treated as unseen.
    """
    seen = set()
    for ext in (".json", ".csv"):
        cursor = ""
        while True:
            rows = store.db.execute(
                "SELECT id,body FROM observed_documents WHERE id>? "
                "AND json_extract(body,'$.ext')=? ORDER BY id LIMIT 512",
                (cursor, ext)).fetchall()
            if not rows:
                break
            cursor = rows[-1][0]
            for key, body in rows:
                answer = json.loads(body)
                if (answer.get("status") not in {"read", "processing", "complete"}
                        or evaluation_only(store, answer)):
                    continue
                # Scan the actual chunks, not the characters metadata:
                # a missing/stale metadata field on an otherwise
                # complete document must not stop every registration,
                # and the metadata must not be trusted over the bytes
                # either.  Fail closed only when the content itself
                # cannot be scanned completely, naming the document.
                def incomplete(defect):
                    document = str(key)
                    if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", document):
                        document = hashlib.sha256(
                            document.encode()).hexdigest()
                    return ValueError(
                        "evaluation_exposure_inventory_incomplete"
                        f":document={document}:{defect}")
                count = answer.get("chunk_count")
                if type(count) is not int or not 0 <= count <= 100_000:
                    raise incomplete("chunk_count_invalid")
                texts = []
                total = 0
                try:
                    for part in chunks(store, answer):
                        if not isinstance(part, dict) \
                                or not isinstance(part.get("text"), str):
                            raise incomplete("chunks_incomplete")
                        total += len(part["text"])
                        if total > 2_000_000:
                            raise incomplete("characters_too_large")
                        texts.append(part["text"])
                except ValueError:
                    raise
                except (file_access.ReadDenied, UnicodeError, TypeError,
                        KeyError, RecursionError) as exc:
                    raise incomplete("chunks_unreadable") from exc
                if len(texts) != count:
                    raise incomplete("chunks_incomplete")
                try:
                    parsed = parse_selected_table("".join(texts), ext)
                except (ValueError, UnicodeError, TypeError,
                        RecursionError):
                    parsed = None
                if parsed and parsed[1] == "training":
                    seen.update(digest(input_signature(pair[0]))
                                for pair in parsed[2])
    return seen


def register_bundle(store, raw, signer, *, at=None, wire=None):
    """Verify permission and reserve one exact set before any import."""
    if not 0 < len(raw) <= 120_000:
        raise ValueError("evaluation_bundle_size")
    signed = json.loads(raw, object_pairs_hook=unique)
    value = signed["manifest"]
    key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(signer))
    try:
        key.verify(bytes.fromhex(signed["signature"]), canonical(value).encode())
    except InvalidSignature:
        raise ValueError("evaluation_signature_invalid") from None
    if value.get("format") != "eva-independent-daily/1":
        raise ValueError("evaluation_bundle_format")
    identifier = value["request"]
    wants = store.get("operational", REQUEST + ":" + identifier, {})
    if not wants or wants.get("resume_when") == "protected_assessment" or value["identity"] != wants["identity"] or value["identity"] != store.identity()["id"]:
        raise ValueError("evaluation_request_unbound")
    if store.get("operational", "daily-evaluation-authority", {}).get("signer") != signer:
        raise ValueError("evaluation_signer_unconfigured")
    if (sorted(value.get("research_sources") or []) != sorted(wants["sources"])
            or value.get("signal_anchor") != wants.get("signal_anchor")
            or bool(wants["sources"]) == bool(wants.get("signal_anchor"))
            or not all(source(store, ref) for ref in wants["sources"])):
        raise ValueError("evaluation_research_provenance")
    expiry = datetime.fromisoformat(value["expires"])
    if expiry.tzinfo is None or expiry <= datetime.fromtimestamp(time.time() if at is None else at, timezone.utc):
        raise ValueError("evaluation_expired")
    if value.get("non_exposure_attested") is not True:
        raise ValueError("evaluation_exposure_unattested")
    provenance = value["provenance"]
    if (set(provenance) != set(SPLITS) or any(not isinstance(v, str) or not 8 <= len(v.strip()) <= 300
                                            for v in provenance.values())
            or len(set(v.strip().casefold() for v in provenance.values())) != 3):
        raise ValueError("evaluation_split_provenance")
    material = {}
    inputs = set()
    for split in SPLITS:
        body = (canonical(value["material"][split]) + "\n").encode()
        check = parse_table(body.decode())
        if not check or check[1] != split:
            raise ValueError("evaluation_split_invalid")
        spec, _, rows = check
        from .criterion_paraphrase import criteria_equivalent
        from .criterion_spec import spec_from_wording
        from .session_prompt import AUTHORIZED_CRITERION_TRIPLES
        authored = any(
            spec_from_wording(wants["task"].get(field),
                              spec["input_type"], spec["output_type"])[0]
            == spec["criterion"]
            for field in ("criterion", "operation"))
        # General/research kinds are requested under their reference id
        # while material carries the canonical criterion wording; bind
        # by the family's exact triple instead of wording equivalence.
        from .criterion_general import general_triple, is_general
        from .criterion_research import is_research, research_triple
        _ref = wants["task"].get("criterion")
        _triple = (general_triple(_ref) if is_general(_ref) else
                   research_triple(_ref) if is_research(_ref) else None)
        family_bound = _triple is not None and _triple == (
            spec["criterion"], spec["input_type"], spec["output_type"])
        if (spec["dataset"] != wants["task"]["dataset"]
                or (not family_bound and any(
                    spec[k] != wants["task"][k]
                    for k in ("input_type", "output_type")))
                or not (authored or family_bound or criteria_equivalent(
                    spec["criterion"], wants["task"]["criterion"],
                    spec["input_type"], spec["output_type"],
                    AUTHORIZED_CRITERION_TRIPLES))
                or (material and digest(spec) != material["training"]["spec"])):
            raise ValueError("evaluation_task_unbound")
        row_keys = [digest(input_signature(row[0])) for row in rows]
        if len(set(row_keys)) != len(row_keys) or any(item in inputs for item in row_keys):
            raise ValueError("evaluation_split_overlap")
        inputs.update(row_keys)
        material[split] = {"body": body, "sha": hashlib.sha256(body).hexdigest(),
                           "spec": digest(spec), "inputs": row_keys, "rows": rows}
    spec = value["material"]["training"]["schema"]
    Task(identifier, spec["criterion"], spec["input_type"], spec["output_type"],
         material["training"]["rows"], material["holdout"]["rows"]).validate()
    comparison = value.get("comparison")
    if comparison is not None:
        origin = comparison["provenance"]
        if (not isinstance(origin, str) or not 8 <= len(origin.strip()) <= 300
                or origin.strip().casefold() in {s.strip().casefold() for s in provenance.values()}):
            raise ValueError("comparison_source_unbound")
        body = (canonical(comparison["data"]) + "\n").encode()
        parsed = parse_table(body.decode())
        if not parsed or parsed[0] != spec or parsed[1] != "holdout" or len(parsed[2]) < 4:
            raise ValueError("comparison_material_invalid")
        row_keys = [digest(input_signature(row[0])) for row in parsed[2]]
        if len(set(row_keys)) != len(row_keys) or inputs.intersection(row_keys):
            raise ValueError("comparison_material_overlaps")
        material["comparison"] = {"body": body, "sha": hashlib.sha256(body).hexdigest(),
                                  "inputs": row_keys, "provenance": origin, "rows": parsed[2]}
    binding = digest(value)
    receipt_id = TICKET + ":" + identifier
    with store.local_experience(), store.transaction():
        prior = store.get("operational", receipt_id, {})
        if prior and prior.get("state") != "expired" \
                and prior.get("expiry", 0) > time.time():
            if prior["binding"] != binding:
                raise ValueError("evaluation_request_already_reserved")
            return prior, material
        # An expired ticket is replaced by the fresh bundle: the old
        # inputs stay reserved below (single use is not relaxed, and a
        # new bundle reusing any of them is still refused), but the
        # request itself can be supplied again instead of being sealed
        # by a dead reservation.
        if "exposure_check" in value:
            from .daily_wire_exposure import CHECK
            if value["exposure_check"] != CHECK or wire is None or wire.identity != wants["identity"]:
                raise ValueError("evaluation_wire_inventory_unbound")
            if wire.rejects(row[0] for key, group in material.items() if key != "training" for row in group["rows"]):
                raise ValueError("evaluation_wire_previously_observed")
        for fingerprint in material["training"]["inputs"]:
            prior_input = store.get("operational", "daily-evaluation-input:" + fingerprint, {})
            if prior_input.get("split") in {"holdout", "replay", "comparison"}:
                raise ValueError("protected_material_cannot_be_training")
        exposed = visible_examples(store)
        for split in [*("holdout", "replay"), *(["comparison"] if comparison is not None else [])]:
            item = material[split]
            if exposed.intersection(item["inputs"]) or store.rows("observed_documents", 1, sha256=item["sha"]):
                raise ValueError("evaluation_material_previously_observed")
            # IDs prevent reuse across different requests and manifests, even
            # when rows are reordered or wrapped under another dataset name.
            for fingerprint in item["inputs"]:
                if store.get("operational", "daily-evaluation-input:" + fingerprint):
                    raise ValueError("evaluation_material_already_reserved")
        for split in material:
            for fingerprint in material[split]["inputs"]:
                store.put("operational", "daily-evaluation-input:" + fingerprint, {"request": identifier, "split": split})
        receipt = {"kind": TICKET, "id": identifier, "state": "staging", "binding": binding,
                   "signer": signer, "session": wants["session"], "identity": wants["identity"],
                   "research_sources": wants["sources"],
                   **({"signal_anchor": wants["signal_anchor"]} if wants.get("signal_anchor") else {}),
                   "expiry": expiry.timestamp(), "provenance": provenance,
                   "documents": {split: {"id": digest([identifier, split]), "sha": material[split]["sha"]}
                                 for split in SPLITS}, "at": now()}
        if comparison is not None:
            receipt["comparison"] = {"id": digest([identifier, "comparison"]),
                **{k: material["comparison"][k] for k in ("sha", "provenance")}}
        store.put("operational", receipt_id, receipt)
    return receipt, material


async def accept(app, raw, signer, staging):
    store = app.store
    receipt, material = register_bundle(store, raw, signer, wire=getattr(getattr(app, "daily", None), "wire", None))
    if receipt["state"] == "ready":
        return
    identifier = receipt["id"]
    staging.mkdir(exist_ok=True)
    artifacts = {**receipt["documents"], **({"comparison": receipt["comparison"]} if "comparison" in receipt else {})}
    for split, entry in artifacts.items():
        recorded = store.get("observed_documents", entry["id"], {})
        if (recorded.get("status") in {"read", "complete"} and recorded.get("sha256") == entry["sha"]
                and recorded.get("independent_ticket") == identifier):
            continue
        target = staging / (entry["id"] + ".json")
        temp = target.with_suffix(".pending")
        with temp.open("wb") as handle:
            handle.write(material[split]["body"])
            handle.flush()
            os.fsync(handle.fileno())
        temp.replace(target)
        if split == "comparison":
            # This witness never enters the episode/chunk/index store.
            continue
        await app.perception.import_file(target, job_id=entry["id"], expected_sha256=entry["sha"],
                                         independent_ticket=identifier)
    app.activity_sleep.set()


def refresh(app):
    from . import session
    hold_expired(app)
    store = app.store
    # A ready ticket that expires before study starts must not leave the
    # session ready forever, failing source checks with no way back.
    # Return it to held (request pending again) so supply can re-issue
    # fresh material; the expired inputs stay reserved on the supply side.
    ready_rows = store.db.execute(
            "SELECT id,body FROM operational WHERE id>? "
            "AND json_extract(body,'$.kind')=? "
            "AND json_extract(body,'$.state')='ready' ORDER BY id LIMIT 41",
            (getattr(app, "_ready_cursor", ""), TICKET)).fetchall()
    app._ready_cursor = ready_rows[39][0] if len(ready_rows) > 40 else ""
    for key, body in ready_rows[:40]:
        row = json.loads(body)
        if row.get("expiry", 0) > time.time():
            continue
        with store.transaction():
            store.put("operational", key,
                      {**row, "state": "expired",
                       "expired_reason": "independent_material_expired"})
            request_key = REQUEST + ":" + row["id"]
            wants = store.get("operational", request_key, {})
            if wants:
                store.put("operational", request_key,
                          {**wants, "status": "pending_independent_material",
                           "supply_state": "held",
                           "held_reason": "independent_material_expired"})
            current = store.get("operational", row.get("session"), {})
            if current.get("independent_request") == row["id"]:
                current = session.record(
                    store, current, "independent_material_held",
                    status="independent_material_expired")
                session.save(store, current, state="waiting",
                             reason=HELD_REASON)
        app.activity_sleep.set()
    rows=store.db.execute("""SELECT id,body FROM operational WHERE id>?
        AND json_extract(body,'$.kind')=? AND json_extract(body,'$.state')='staging'
        ORDER BY id LIMIT 41""",(getattr(app,"_ticket_cursor",""),TICKET)).fetchall()
    app._ticket_cursor=rows[39][0] if len(rows)>40 else ""
    for key, body in rows[:40]:
        row=json.loads(body)
        if row["expiry"] <= time.time():
            store.put("operational", key, {**row, "state": "expired"})
            continue
        records = [store.get("observed_documents", entry["id"], {}) for entry in row["documents"].values()]
        if any(record.get("status") != "complete" for record in records):
            if row.get("staging_reason") != "documents_incomplete":
                store.put("operational", key, {**row, "staging_reason": "documents_incomplete"})
            continue
        if any(record.get("sha256") != entry["sha"] or record.get("independent_ticket") != row["id"]
               for record, entry in zip(records, row["documents"].values())):
            if row.get("staging_reason") != "document_mismatch":
                store.put("operational", key, {**row, "staging_reason": "document_mismatch"})
            continue
        with store.transaction():
            store.put("operational", key, {**row, "state": "ready", "at": now()})
            request_key = REQUEST + ":" + row["id"]
            wants = store.get("operational", request_key)
            store.put("operational", request_key, {**wants, "status": "independent_material_registered",
                                                   "supply_state": "supplied"})
            current = store.get("operational", row["session"], {})
            # Late arrival revives a held session exactly like a waiting
            # one; any waiting session bound to this request resumes,
            # whatever reason it was waiting under.  A paused session is
            # the learner's own choice and is not overridden.
            if current.get("independent_request") == row["id"] and \
                    current.get("state") != "paused" and (
                    current.get("state") == "waiting"
                    or current.get("reason") in (PENDING_REASON, HELD_REASON)):
                current = session.record(store, current, "resumed", status="independent_material_registered")
                session.save(store, current, state="ready", reason=None)
        app.activity_sleep.set()


class Inbox:
    def __init__(self, directory, signer):
        self.directory = Path(directory).absolute()
        if not re.fullmatch("[a-fA-F0-9]{64}", signer or ""):
            raise ValueError("独立評価の署名公開鍵には32バイトの16進表記を指定してください。")
        self.signer = signer.casefold()
        self.seen = {}

    def _accept_notice(self, app, raw, stem):
        """Record a signed supply-side non-acceptance and hold the request."""
        envelope = json.loads(raw, object_pairs_hook=unique)
        if set(envelope) != {"notice", "signature"}:
            raise ValueError("supply_notice_format")
        notice = envelope["notice"]
        if (notice.get("format") != SUPPLY_NOTICE_FORMAT
                or notice.get("request") != stem
                or notice.get("state") != "held"
                or notice.get("reason") not in NOTICE_REASONS
                or notice.get("identity") != app.store.identity()["id"]
                or not re.fullmatch(r"[0-9a-f]{128}", envelope["signature"])):
            raise ValueError("supply_notice_unbound")
        key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(self.signer))
        try:
            key.verify(bytes.fromhex(envelope["signature"]), canonical(notice).encode())
        except InvalidSignature:
            raise ValueError("supply_notice_signature_invalid") from None
        wants = app.store.get("operational", REQUEST + ":" + stem, {})
        if not wants or wants.get("identity") != notice["identity"]:
            raise ValueError("supply_notice_unbound")
        if criterion_acceptance(wants.get("task") or {})["status"] \
                == "criterion_triple_authorized" and (
                notice["reason"] == "criterion_triple_outside_approved_references"
                or (wants.get("supply_rejection") or {}).get("reason")
                == notice["reason"]):
            # A notice for a now-authorized task must not (re-)hold it:
            # acceptance/policy widening postdates the notice, and the
            # supply side withdraws it once it can draft.  Re-holding on
            # every restart sealed supplyable requests forever.  The
            # request stays pending either way, so supply still sees it.
            return
        hold_request(app.store, wants, notice["reason"],
                     rejection={"reason": notice["reason"], "at": notice.get("at")})

    async def poll(self, app, staging):
        policy = file_access.policy(app.store)
        root = policy.local(self.directory, scope="manual")
        file_access.directory(root)
        failures = getattr(self, "failures", None)
        if failures is None:
            failures = self.failures = {}

        def due(path, version):
            if self.seen.get(path) == version:
                return False
            failed = failures.get(path)
            return not failed or failed[0] != version or failed[1] <= time.time()

        def failed(path, version, exc):
            reason = (type(exc).__name__ if isinstance(exc, OSError)
                      else str(exc)[:120])
            app.store.put("operational", "daily-evaluation-ingress", {"at": now(),
                "status": "rejected_or_unavailable", "reason": reason,
                "file": path.name})
            app.store.put("operational",
                "daily-evaluation-ingress:" + path.name.split(".")[0],
                {"at": now(), "status": "rejected_or_unavailable",
                 "reason": reason, "file": path.name, "retry": True})
            # A transient failure must not seal the file for this process:
            # retry after a minute instead of marking it seen.
            failures[path] = (version, time.time() + 60)

        notices = sorted(root.glob("*.supply.json"))
        start = getattr(self, "notice_cursor", 0) % max(1, len(notices))
        self.notice_cursor = start + 32 if start + 32 < len(notices) else 0
        for path in notices[start:start + 32]:
            version = None
            try:
                stamp = path.stat()
                version = (stamp.st_mtime_ns, stamp.st_size)
                if not due(path, version):
                    continue
                raw, witness = file_access.read(path, policy, mode="manual", root=None, limit=32_000)
                await app.perception._recheck_file(witness)
                self._accept_notice(app, raw, path.name.removesuffix(".supply.json"))
            except (ValueError, TypeError, KeyError, AttributeError, OSError, OverflowError) as exc:
                failed(path, version, exc)
                continue
            self.seen[path] = version
            failures.pop(path, None)
        paths = sorted(root.glob("*.evidence.json"))
        start = getattr(self, "cursor", 0) % max(1, len(paths))
        self.cursor = start + 32 if start + 32 < len(paths) else 0
        for path in paths[start:start + 32]:
            version = None
            try:
                stamp = path.stat()
                version = (stamp.st_mtime_ns, stamp.st_size)
                if not due(path, version):
                    continue
                raw, witness = file_access.read(path, policy, mode="manual", root=None, limit=120_000)
                await app.perception._recheck_file(witness)
                await accept(app, raw, self.signer, staging)
            except (ValueError, TypeError, KeyError, AttributeError, OSError, OverflowError) as exc:
                failed(path, version, exc)
                continue
            # A bundle stuck in staging (document incomplete or
            # mismatched) is re-accepted on a retry cycle, which
            # re-imports the affected splits, instead of being marked
            # seen and never revisited.
            try:
                ticket = reserved(app.store, path.name.removesuffix(
                    ".evidence.json"))
            except (AttributeError, TypeError, KeyError, ValueError):
                ticket = {}
            if ticket.get("state") == "staging" and ticket.get(
                    "staging_reason"):
                failures[path] = (version, time.time() + 60)
                app.store.put("operational", "daily-evaluation-ingress",
                              {"at": now(),
                               "status": "rejected_or_unavailable",
                               "reason": ticket["staging_reason"],
                               "file": path.name})
                continue
            self.seen[path] = version
            failures.pop(path, None)
        # A failure record must not outlive the failure: once no file
        # is failing (accepted, fixed, or removed), the global ingress
        # state returns to available instead of showing the old
        # rejection on screen forever.  Per-file records stay for
        # diagnostics.
        present = set(notices) | set(paths)
        for path in list(failures):
            if path not in present:
                failures.pop(path, None)
        if not failures:
            ingress = app.store.get("operational",
                                    "daily-evaluation-ingress", {})
            if ingress.get("status") == "rejected_or_unavailable":
                app.store.put("operational", "daily-evaluation-ingress",
                              {"at": now(), "status": "available",
                               "reason": None})
