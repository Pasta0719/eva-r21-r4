"""Daily's training-only bridge. No private evaluator tables or adoption inputs."""
import asyncio
from hashlib import sha256
import json
from pathlib import Path
import re
import time

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from ..dsl import validate
from ..kernel import canonical, digest, now
from ..learning import Task, input_signature, named_part_claim, record_method, reusable_recipes, reuse_comparison, select_method, synthesize
from ..perception.example_manifest import parse_table, unique
from ..research.public_lane import publish
from .independent_material import HELD_REASON, PENDING_REASON, REQUEST, hold_expired
from .research_origin import source

DOMAIN = b"eva-daily:training-offer/1\0"
NOMINATION_DOMAIN = "eva-daily-protected-nomination/1"
KIND = "daily-protected-nomination"
LIMIT = 52500
_COORD = re.compile("[0-9a-f]{64}")
_FIELDS = {"format", "request", "owner", "sources", "issued", "expires", "training"}
_TRAINING = {"format", "split", "schema", "rows"}
_SCHEMA = {"dataset", "context", "criterion", "input_type", "output_type"}


def decode(raw, pin, request, now_seconds):
    """Require a strictly shaped and domain-separated grant for public training."""
    if not 0 < len(raw) <= LIMIT:
        raise ValueError("training_offer_size")
    envelope = json.loads(raw, object_pairs_hook=unique)
    if type(envelope) is not dict or envelope.keys() != {"offer", "signature"}:
        raise ValueError("training_offer_format")
    body, signature = envelope["offer"], envelope["signature"]
    if (type(body) is not dict or body.keys() != _FIELDS
            or body["format"] != "eva-daily-training-offer/1"
            or type(signature) is not str or not re.fullmatch("[0-9a-f]{128}", signature)
            or type(body["issued"]) is not int or type(body["expires"]) is not int
            or not 0 < body["issued"] <= now_seconds < body["expires"] <= body["issued"] + 86400
            or body["request"] != request["id"] or body["owner"] != request["identity"]
            or body["sources"] != request["sources"]):
        raise ValueError("training_offer_unbound")
    material = body["training"]
    if (type(material) is not dict or material.keys() != _TRAINING
            or type(material.get("schema")) is not dict or material["schema"].keys() != _SCHEMA
            or material.get("split") != "training"):
        raise ValueError("training_offer_not_training_only")
    pin.verify(bytes.fromhex(signature), DOMAIN + canonical(body).encode())
    checked = parse_table(canonical(material))
    if checked is None:
        raise ValueError("training_offer_invalid")
    spec, _, rows = checked
    if any(spec[k] != request["task"][k] for k in _SCHEMA - {"context"}):
        raise ValueError("training_offer_wrong_task")
    keys = [input_signature(x) for x, _ in rows]
    if len(keys) < 4 or len(set(keys)) != len(keys):
        raise ValueError("training_offer_row_count")
    return Task("experience:" + digest([request["id"], spec, rows]), spec["criterion"],
                spec["input_type"], spec["output_type"], rows, [])


def session_outcome(store, session):
    request_id = session.get("independent_request")
    if not request_id:
        return None
    request = store.get("operational", REQUEST + ":" + request_id, {})
    row = store.get("operational", KIND + ":" + request_id, {})
    result = row.get("result") or {}
    status = result.get("status")
    if (request.get("session") != session["id"] or status not in {"adopted", "rejected"}
            or row.get("status") != "protected_assessment_" + status
            or row["status"] != request.get("status")):
        return None
    if status == "adopted":
        skill = result.get("skill_id")
        if (skill not in store.genome()["inherited_skill_ids"]
                or store.get("skills", skill, {}).get("protected_regression_ref") != result.get("receipt_sha256")):
            return None
    return {key: result[key] for key in ("status", "generation", "skill_id", "attempts", "strategy",
            "holdout_passed", "prior_capabilities_preserved") if key in result}


def _candidate_ops(program):
    ops = set()
    def walk(node):
        if isinstance(node, dict):
            if node.get("op"):
                ops.add(node["op"])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)
    walk((program or {}).get("ast") or {})
    return ops


def select_candidate(candidates, require_composed=False, part_skill_ids=()):
    """Best training candidate, preferring skill reuse on ties.

    A bound composite task (its chain includes an inherited
    skill's act) may only nominate a candidate that actually
    calls an inherited skill as part of a composition -- not a
    bare call, and not a primitive-only program that reproduces
    the stages with mechanism operations.  Otherwise the
    adoption record would claim a composite while used_skills
    stayed empty, which is how generation 6 was adopted.
    Single tasks keep the ordinary route; on a train-score tie a
    composed candidate wins over a primitive one.

    When the proposal named certified parts, only a candidate
    calling every named part may be nominated at all (owner
    instruction 2026-12-27: a proposal that said it would use the
    parts must not be carried out without them).  A fitting
    candidate that ignores the parts, calls only some of them, or
    substitutes built-in operations / uncertified skills is not
    nominated; if no named-part candidate reaches the training-fit
    bar, the nomination is training_no_fit with the reason
    recorded, and the criteria are not relaxed to let a
    substitute through.
    """
    pool = list(candidates or [])
    if require_composed:
        pool = [item for item in pool
                if "call" in _candidate_ops(item.get("program"))
                and (item.get("program") or {}).get("ast", {}).get(
                    "op") != "call"]
    named = {str(value) for value in part_skill_ids or []
             if isinstance(value, str) and value}
    if named:
        from ..learning import calls_all_named_parts
        pool = [item for item in pool
                if calls_all_named_parts(
                    (item.get("program") or {}).get("ast"), named)]
    if not pool:
        return None
    return max(pool, key=lambda item: (
        item["train_score"],
        "call" in _candidate_ops(item.get("program"))))


class TrainingInbox:
    """Process authenticated training-only files; evaluation runs elsewhere."""
    def __init__(self, inbox, pin):
        self.directory = Path(inbox)
        if type(pin) is not str or not _COORD.fullmatch(pin):
            raise ValueError("training_signer_invalid")
        self.pin = Ed25519PublicKey.from_public_bytes(bytes.fromhex(pin))
        self.signer = pin

    def _snapshot(self, app, request):
        s = app.store
        session = s.get("operational", request["session"], {})
        if (s.get("operational", REQUEST + ":" + request["id"]) != request
                or s.identity()["id"] != request["identity"]
                or s.get("operational", "daily-protected-training-authority", {}).get("signer") != self.signer
                or session.get("state") != "waiting"
                or session.get("reason") not in (PENDING_REASON, HELD_REASON)
                or session.get("independent_request") != request["id"]
                or not request["sources"] or not all(source(s, k) for k in request["sources"])):
            raise ValueError("training_request_changed")
        parent = s.genome()["genome_id"]
        epoch = s.genome_pointer_epoch(request["identity"], parent)
        if epoch is None:
            raise ValueError("training_parent_unbound")
        return parent, epoch, app.evolution.inherited()

    @staticmethod
    def _resume(store, request, result):
        from .session import record, save
        status = result["status"]
        session = store.get("operational", request["session"], {})
        # A held session resumes on late arrival exactly like a waiting one.
        if (session.get("state") == "waiting"
                and session.get("reason") in (PENDING_REASON, HELD_REASON)
                and session.get("independent_request") == request["id"]):
            store.put("operational", REQUEST + ":" + request["id"], {**request, "status": status})
            session = record(store, session, "protected_training", status=status, request=request["id"])
            save(store, session, state="ready", stage="reason", reason=None, pending=None)

    def _pending(self, store):
        import json
        rows = store.db.execute("""SELECT id,body FROM operational WHERE id>?
            AND json_extract(body,'$.kind')=? AND json_extract(body,'$.resume_when')='protected_assessment'
            AND json_extract(body,'$.status')='pending_independent_material'
            ORDER BY id LIMIT 48""",(getattr(self,"cursor",""),REQUEST)).fetchall()
        for key,body in rows:
            self.cursor=key
            yield json.loads(body)
        if len(rows)<48:
            self.cursor=""

    async def poll(self, app, output):
        """At most one new fit per poll; no later labels can enter through this inlet."""
        try:
            hold_expired(app)
        except Exception:
            pass  # Holding must never block a late training offer.
        s = app.store
        for row in self._pending(s):
            ident = row.get("id")
            if (type(ident) is not str or not _COORD.fullmatch(ident)
                    or row.get("resume_when") != "protected_assessment"
                    or row.get("status") != "pending_independent_material"):
                continue
            record_id = KIND + ":" + ident
            prior = s.get("operational", record_id)
            if prior:
                if prior["status"] == "pending_evaluation":
                    if not self._publish(app, output, row, prior):
                        with s.transaction(), s.local_experience():
                            current = s.get("operational", record_id)
                            if current == prior and s.get("operational", REQUEST + ":" + ident) == row:
                                s.put("operational", record_id, {**prior, "status": "training_parent_stale"})
                                self._resume(s, row, {"status": "training_parent_stale"})
                elif prior["status"] == "training_no_fit":
                    with s.transaction(), s.local_experience():
                        self._resume(s, row, prior)
                continue
            file = self.directory / (ident + ".training.json")
            try:
                if file.is_symlink() or not file.is_file():
                    continue
                with file.open("rb") as stream:
                    raw = stream.read(LIMIT + 1)
                visible = decode(raw, self.pin, row, int(time.time()))
                with s.transaction():
                    parent, epoch, skills = self._snapshot(app, row)
                    if any(s.get("operational", "daily-evaluation-input:" + digest(input_signature(x)), {}).get("split")
                           in {"holdout", "replay", "comparison"} for x, _ in visible.training):
                        raise ValueError("training_previously_assigned_to_private_split")
            except (OSError, ValueError, KeyError, TypeError, RecursionError, InvalidSignature) as exc:
                # An expired or unreadable offer must be visible, not silent:
                # record why, so re-issue can be requested instead of the
                # request waiting forever with no trace.
                s.put("operational", "daily-training-offer:" + ident,
                      {"kind": "daily_training_offer", "request": ident,
                       "status": "offer_unreadable",
                       "reason": type(exc).__name__ if isinstance(exc, OSError)
                       else str(exc)[:120]})
                continue
            from ..evolution import stagnation
            from .learning_flow import (intended_part_skill_ids,
                                        proposal_parts)
            # The certified parts named when this proposal was
            # accepted, read back from the session journal / the
            # request task.  Without this the search below knew
            # only that some inherited act appears in the chain,
            # and any decomposition -- other skills, uncertified
            # skills, or no skill at all -- could be nominated
            # under the composite claim.
            session_row = s.get("operational", row.get("session") or "", {})
            part_skill_ids = intended_part_skill_ids(
                s, session_row, row.get("task"))
            require_composed = bool(part_skill_ids) or proposal_parts(
                s, {"criterion": visible.description,
                    "operation": ""})["bound"]
            stagnant = stagnation([item for _, item in s.rows("history", 12)])
            compatible = any(skill["input_type"] == visible.input_type for skill in skills.values())
            # The selected method is executed as declared: every stage,
            # its attempt budget, its recipe choice, and (for an
            # EVA-proposed method) its search directives.  Selecting a
            # method and then running only a default first stage would
            # measure a method nobody chose.
            method_id, method_spec, _receipt = select_method(
                s, visible, compatible, stagnant)
            from .transfer_hint import prioritize
            search_skills, transfer = prioritize(s,ident,skills,visible)
            recipes = (reusable_recipes(s, visible, search_skills)
                       if method_spec.get("recipes", True) else ())
            budget = int(method_spec.get("budget", 40))
            began = time.monotonic()
            stages = []
            candidate = None
            part_binding = {"part_skill_ids": list(part_skill_ids),
                            "best_named_train_score": None,
                            "best_ignoring_train_score": None}
            comparison = None
            strategy = method_spec["stages"][0]
            # select_method already drops an empty reuse stage when no
            # compatible capability exists; keep the guard here too so
            # an empty stage never spends or records attempts.
            skipped_stages = [stage for stage in method_spec["stages"]
                              if stage == "reuse" and not compatible]
            for strategy in [stage for stage in method_spec["stages"]
                             if stage not in skipped_stages] or ["compose"]:
                candidates, attempts = await asyncio.to_thread(
                    synthesize, visible, search_skills, strategy, budget,
                    recipes,
                    method_spec if method_id.startswith("method:") else None,
                    part_skill_ids)
                best = select_candidate(
                    candidates, require_composed=require_composed,
                    part_skill_ids=part_skill_ids)
                if part_skill_ids:
                    from ..learning import calls_all_named_parts
                    for item in candidates:
                        key = ("best_named_train_score"
                               if calls_all_named_parts(
                                   (item.get("program") or {}).get("ast"),
                                   part_skill_ids)
                               else "best_ignoring_train_score")
                        score = item.get("train_score")
                        if isinstance(score, (int, float)) and (
                                part_binding[key] is None
                                or score > part_binding[key]):
                            part_binding[key] = score
                # With-skill vs without-skill on this frontier; kept
                # at the top level so the recorded stage shape the
                # matched replay reproduces stays unchanged.
                comparison = reuse_comparison(candidates)
                stages.append({"strategy": strategy, "attempts": attempts,
                               "budget": budget,
                               "best_train_score": best["train_score"]
                               if best else None,
                               "frontier": [digest(item["program"])
                                            for item in candidates]})
                if best is not None and best["train_score"] >= .999:
                    candidate = best["program"]
                    break
            if app.closed:
                return
            try:
                with s.transaction():
                    if (self._snapshot(app, row) != (parent, epoch, skills) or s.get("operational", record_id)):
                        return
                    # Expiry and authorization must still hold after synthesis.
                    decode(raw, self.pin, row, int(time.time()))
                    record = {"kind": KIND, "request": ident, "attempts": sum(stage["attempts"] for stage in stages),
                              "ordinary_training": {"stages": stages, "strategy": strategy,
                                                    "method": method_id,
                                                    # Full search conditions, so a later
                                                    # matched replay runs both arms under
                                                    # exactly what acquisition ran: the
                                                    # whole schedule (recorded stages are
                                                    # only the prefix that was needed),
                                                    # recipe seeds, and method directives.
                                                    "schedule": list(method_spec["stages"]),
                                                    "recipes": list(recipes),
                                                    "directives": (method_spec.get("directives")
                                                                   if method_id.startswith("method:") else None),
                                                    "stagnant": stagnant,
                                                    "reuse_comparison": comparison,
                                                    "require_composed": require_composed,
                                                    "part_skill_ids": part_skill_ids,
                                                    "part_claim": named_part_claim(
                                                        part_skill_ids,
                                                        (candidate or {}).get("ast")),
                                                    "part_binding": {
                                                        **part_binding,
                                                        "bound": bool(part_skill_ids),
                                                        "reason": (
                                                            None if candidate is not None
                                                            or not part_skill_ids else
                                                            "named_part_candidate_below_training_bar"
                                                            if part_binding["best_named_train_score"] is not None
                                                            else "no_candidate_calling_all_named_parts")},
                                                    "primitive_only_fit": any(
                                                        item["train_score"] >= .999
                                                        and "call" not in _candidate_ops(
                                                            item.get("program"))
                                                        for item in candidates),
                                                    "skipped_stages": skipped_stages,
                                                    "training": digest(visible.training), "available_in_order": list(search_skills),
                                                    "milliseconds": round((time.monotonic() - began) * 1000)},
                              "status": "training_no_fit", "at": now(), "_local_experience": True,
                              **({"reason": record_reason} if (record_reason := (
                                  None if candidate is not None or not part_skill_ids else
                                  "named_part_candidate_below_training_bar"
                                  if part_binding["best_named_train_score"] is not None
                                  else "no_candidate_calling_all_named_parts")) else {})}
                    if transfer:
                        s.put("operational","daily-transfer-use:"+ident,{"hint":transfer,
                            "attempts":record["attempts"],"candidate":digest(candidate) if candidate else None})
                    if candidate is not None:
                        program = candidate
                        validate(program, skills)
                        nominee = {"task": visible.key, "description": visible.description,
                                   "input_type": visible.input_type, "output_type": visible.output_type,
                                   "training": visible.training, "program": program}
                        record.update(status="pending_evaluation", owner=row["identity"], parent=parent,
                            epoch=epoch, inventory=digest(skills), candidate=digest(program),
                            scope=digest([NOMINATION_DOMAIN, nominee]), nomination=nominee,
                            training_offer_sha256=sha256(raw).hexdigest())
                    s.put("operational", record_id, record)
                    if candidate is None:
                        # training_no_fit is a real trial of the chosen
                        # method: one trial, no success. Quality was
                        # never measured (no candidate reached
                        # evaluation), so it is marked unmeasured and
                        # does not dilute the quality average. This
                        # runs once, inside the same transaction that
                        # creates the record; replays of an existing
                        # training_no_fit record do not re-record.
                        with s.local_experience():
                            record_method(
                                s, visible, method_id, False,
                                record["attempts"],
                                {"outcome_kind": "training_no_fit",
                                 "evaluation_scope": "training_only_no_fit",
                                 "holdout_score": None,
                                 "quality_measured": False,
                                 "used_skills": []},
                                admit_recipe=False)
                        self._resume(s, row, record)
            except (ValueError, TypeError, KeyError, InvalidSignature):
                return
            if record["status"] == "pending_evaluation":
                self._publish(app, output, row, record)
            return

    def _publish(self, app, output, row, record):
        """Learner-origin claim only; host must revalidate stopped profile."""
        try:
            parent, epoch, skills = self._snapshot(app, row)
        except ValueError:
            return False
        if (parent, epoch, digest(skills)) != (record["parent"], record["epoch"], record["inventory"]):
            return False
        publish(output / (row["id"] + ".json"), {"format": "eva-daily-training-nomination/1", **record})
        return True
