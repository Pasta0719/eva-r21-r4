"""Closed Daily projection; a nomination is a claim, never evaluator authority."""
from contextlib import closing
import json
import os
import re
import sqlite3
import stat
from uuid import UUID

from eva.cognition.daily_training_nomination import KIND
from eva.cognition.independent_material import HELD_REASON, PENDING_REASON, REQUEST
from eva.cognition.research_origin import source
from eva.dsl import validate
from eva.kernel import canonical, digest
from eva.learning import Task, input_signature, typecheck
from eva.learning.daily_protected_adoption import Nomination
from eva.memory import Store
from eva.perception.example_manifest import unique

FORMAT = "eva-daily-closed-nomination/1"
LIMIT = 128 * 1024
COORDS = ("owner", "parent", "epoch", "scope", "candidate", "inventory")
FIELDS = {"format", "request", "nomination", *COORDS}


def _hex(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def decode(wire):
    try:
        if type(wire) is not bytes or not 0 < len(wire) <= LIMIT:
            raise ValueError("size")
        body = json.loads(wire, object_pairs_hook=unique)
        if (type(body) is not dict or body.keys() != FIELDS or body["format"] != FORMAT
                or not all(_hex(body[k]) for k in ("request", "parent", "scope", "candidate", "inventory"))
                or type(body["owner"]) is not str or str(UUID(body["owner"])) != body["owner"]
                or type(body["epoch"]) is not int or not 0 <= body["epoch"] < 2**63
                or canonical(body).encode("utf-8") != wire):
            raise ValueError("envelope")
        n = Nomination(**body["nomination"])
        if (type(n.task) is not str or not re.fullmatch("experience:[0-9a-f]{64}", n.task)
                or type(n.description) is not str or len(n.description) > 2048
                or type(n.training) is not list or not 4 <= len(n.training) <= 60
                or not all(type(row) is list and len(row) == 2 and typecheck(row[0], n.input_type)
                           and typecheck(row[1], n.output_type) for row in n.training)
                or len({input_signature(row[0]) for row in n.training}) != len(n.training)
                or type(n.program) is not dict
                or (n.program.get("input_type"), n.program.get("output_type")) != (n.input_type, n.output_type)
                or digest(n.program) != body["candidate"] or n.commitment != body["scope"]):
            raise ValueError("nomination")
        return body
    except (ValueError, TypeError, KeyError, RecursionError) as exc:
        raise PermissionError("daily_nomination_transfer_refused") from exc


def match_approved(wire, binding, task, skills):
    """Rebind to independently supplied state and material before any scoring."""
    claim = decode(wire)
    if (type(task) is not Task or type(skills) is not dict
            or any(claim[k] != getattr(binding, k) for k in COORDS)
            or digest(skills) != binding.inventory):
        raise PermissionError("daily_nomination_approval_mismatch")
    n = Nomination(**claim["nomination"])
    expected = Nomination(task.key, task.description, task.input_type, task.output_type, task.training, n.program)
    if vars(n) != vars(expected):
        raise PermissionError("daily_nomination_approval_mismatch")
    validate(n.program, skills)
    return n.program


def export(database, request_id, *, exclusive):
    """Read an allowlisted projection under the same Qt lock as Daily.

    Do not open a normal Store (it can migrate or recover a profile), copy
    database pages, or export the inference log. This is not a signed proof of
    role separation, nonexposure or evaluator approval.
    """
    def stopped():
        if (exclusive() is not True or not stat.S_ISREG(database.lstat().st_mode)
                or any(os.path.lexists(str(database) + x) for x in
                       ("-wal", "-shm", "-journal", ".recovery-required"))):
            raise PermissionError("daily_nomination_profile_not_stopped")
        s = database.stat()
        return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns

    if not _hex(request_id):
        raise PermissionError("daily_nomination_request")
    stamp = stopped()
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro&immutable=1", uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only=ON")
        connection.execute("PRAGMA trusted_schema=OFF")
        Store._verify(connection)
        store = Store.__new__(Store)
        store.db = connection
        marker = store.get("operational", "daily-protected-training-profile", {})
        row = store.get("operational", KIND + ":" + request_id, {})
        request = store.get("operational", REQUEST + ":" + request_id, {})
        session = store.get("operational", request.get("session") or "", {})
        ident = store.identity()
        owner, parent = ident["id"], ident["current_genome"]
        epoch = store.genome_pointer_epoch(owner, parent)
        skills = {k: store.get("skills", k)["executable_representation"]
                  for k in store.genome()["inherited_skill_ids"]}
        if (marker.get("format") != "eva-daily-protected-training-profile/1"
                or row.get("request") != request_id or row.get("status") != "pending_evaluation"
                or request.get("id") != request_id or request.get("identity") != owner
                or request.get("status") != "pending_independent_material"
                or request.get("resume_when") != "protected_assessment"
                or session.get("state") != "waiting"
                or session.get("reason") not in (PENDING_REASON, HELD_REASON)
                or session.get("independent_request") != request_id
                or not request.get("sources") or not all(source(store, k) for k in request["sources"])
                or (row.get("owner"), row.get("parent"), row.get("epoch"), row.get("inventory"))
                    != (owner, parent, epoch, digest(skills))):
            raise PermissionError("daily_nomination_not_pending")
        wire = canonical({"format": FORMAT, "request": request_id, "nomination": row["nomination"],
                          **{key: row[key] for key in COORDS}}).encode("utf-8")
        nominee = decode(wire)["nomination"]
        validate(nominee["program"], skills)
    if stopped() != stamp:
        raise PermissionError("daily_nomination_profile_changed")
    return wire
