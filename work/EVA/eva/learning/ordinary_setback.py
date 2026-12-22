"""Proof-only, private recollection of a reproduced ordinary learning setback."""

from contextlib import contextmanager
import os
import stat
import sqlite3

from ..kernel import digest
from .method_lifecycle import _hex, visible_training_fingerprint

PREFIX = "private-ordinary-bounded-learning-setback:"
COMPLETED = "private-ordinary-bounded-learning-completed:"


@contextmanager
def optional_proof(store):
    """Do not roll back or contaminate ordinary acquisition for optional evidence."""
    name = "ordinary_setback_evidence"
    if not store.db.in_transaction:
        yield False
        return
    try:
        store.db.execute("SAVEPOINT " + name)
    except sqlite3.Error:
        yield False
        return
    try:
        yield True
    except (sqlite3.Error, ValueError, TypeError, ArithmeticError, AttributeError, KeyError):
        store.db.execute("ROLLBACK TO " + name)
    finally:
        store.db.execute("RELEASE " + name)


def complete(store, *, task, parent, attempt, measured):
    """Seal only an entirely measured candidate set at normal terminal rejection."""
    from ..cognition.parent_result import running_attempt
    if (not store.db.in_transaction or not running_attempt(store, task.key, attempt) or
            store.get("operational", "learned:"+task.key, {}).get("status") != "rejected" or
            not measured or len(set(measured)) != len(measured) or
            store.genome()["genome_id"] != parent):
        return None
    rows = [store.get("operational", key, {}) for key in measured]
    attempt_ref = digest(attempt)
    for key,row in zip(measured, rows):
        if (key != PREFIX + digest(row) or row.get("attempt_sha256") != attempt_ref or
                row.get("parent") != parent or row.get("task") != task.key or
                row.get("status") != "reproduced_inexact_candidate"):
            return None
    body = {"kind":"private_completed_measured_candidate_set", "_local_experience":True,
            "task":task.key, "parent":parent, "attempt_sha256":attempt_ref, "attempt_owner":attempt["owner"],
            "candidate_proofs":list(measured), "status":"bounded_search_completed_no_exact_candidate",
            "adoption_allowed":False, "teacher_evidence":False}
    key = COMPLETED + digest(body)
    with store.local_experience():
        store.put("operational", key, body)
    return key



def record(store, *, task, parent, experiment, result, program, skills, attempt):
    """Called after the native holdout evaluation, under its guarded transaction."""
    if (not store.db.in_transaction or type(attempt) is not dict or
            not task.key.startswith("experience:") or
            result.get("error") is not None or
            any(result.get(key) is not True for key in
                ("repeatable", "independent_replay", "local_examples", "_local_experience")) or
            result.get("all_examples_matched") is not False):
        return None
    inputs, targets, outputs = (result.get(key) for key in ("inputs", "expected", "outputs"))
    if (not all(type(rows) is list for rows in (inputs, targets, outputs)) or
            not 1 <= len(inputs) == len(targets) == len(outputs) or
            digest(list(zip(inputs, targets))) != digest(task.holdout) or
            digest(outputs) == digest(targets)):
        return None
    native = store.get("operational", "isolated-learning-check:" + experiment, {})
    if (store.get("experiments", experiment) != result or native.get("parent_attempt") != attempt or
            native.get("archive_task") != task.key or native.get("experiment_hash") != digest(result) or
            native.get("program_hash") != digest(program) or native.get("skills_hash") != digest(skills)):
        return None
    from ..cognition.parent_result import running_attempt
    if not running_attempt(store, task.key, attempt):
        return None
    trace = store.get("experience_learning", attempt.get("owner", ""), {})
    if (trace.get("task") != task.key or trace.get("evaluation_attempt") != attempt or
            trace.get("evaluation_origin") != "own_attempt"):
        return None
    sources = trace.get("sources")
    if type(sources) is not dict or set(sources) != {"training", "holdout", "replay"}:
        return None
    for items in sources.values():
        if (type(items) is not list or not 1 <= len(items) <= 4 or any(
                type(item) is not dict or set(item) != {"document_id", "sha256"} or
                type(item["document_id"]) is not str or not _hex(item["sha256"]) for item in items)):
            return None
    owner = store.identity()["id"]
    if store.genome()["genome_id"] != parent:
        return None
    epoch = store.genome_pointer_epoch(owner, parent)
    if epoch is None:
        return None
    try:
        training = visible_training_fingerprint(task.input_type, task.output_type, task.training)
    except ValueError:
        return None
    row = {"kind": "ordinary_bounded_learning_setback", "version": 1,
           "_local_experience": True, "owner": owner, "parent": parent, "epoch": epoch,
           "task": task.key, "type_shape": f"{task.input_type}>{task.output_type}",
           "visible_training_sha256": training, "source_sha256": digest(sources),
           "attempt_sha256": digest(attempt), "experiment": experiment,
           "experiment_sha256": native["experiment_hash"], "program_sha256": native["program_hash"],
           "status": "reproduced_inexact_candidate", "adoption_allowed": False,
           "teacher_evidence": False}
    key = PREFIX + digest(row)
    with store.local_experience():
        store.put("operational", key, row)
    return key


def enable_founder_capture(app, pin, allowed_documents):
    """Private host hook; only the verified preview founder entry installs it."""
    from .preview_start import _PreviewProfilePin
    from ..cognition.graph_runtime import _runtime_admitted, _runtime_token

    def pinned():
        try:
            if type(pin) is not _PreviewProfilePin or app.store.path != pin.root/"eva.sqlite":
                return False
            root, db = pin.root.lstat(), app.store.path.lstat()
            return (pin.root.resolve(strict=True) == pin.root and
                    (root.st_dev, root.st_ino) == pin.root_id and (db.st_dev, db.st_ino) == pin.db_id
                    and all(s.st_uid == os.geteuid() and not s.st_mode & 0o077 for s in (root,db))
                    and stat.S_ISDIR(root.st_mode) and stat.S_ISREG(db.st_mode) and db.st_nlink == 1)
        except OSError:
            return False

    if (not pinned() or type(allowed_documents) is not dict or not allowed_documents or
            not all(_hex(key) and _hex(value) for key, value in allowed_documents.items()) or
            getattr(app.evolution, "_preview_founder_setback", None) is not None):
        raise PermissionError("preview_founder_setback_scope")
    allowed = dict(allowed_documents)

    def capture(task, attempt, source_check):
        from ..cognition.parent_result import running_attempt
        token = _runtime_token(app)
        if not callable(source_check) or not running_attempt(app.store, task.key, attempt):
            return None

        def admitted():
            if not pinned() or app.closed or app.store.identity()["id"] != pin.owner or not _runtime_admitted(app, token):
                return False
            if not running_attempt(app.store, task.key, attempt):
                return False
            trace = app.store.get("experience_learning", attempt["owner"], {})
            sources = trace.get("sources")
            if type(sources) is not dict or set(sources) != {"training","holdout","replay"}:
                return False
            return all(type(items) is list and items and all(
                type(item) is dict and set(item) == {"document_id","sha256"}
                and _hex(item["document_id"]) and _hex(item["sha256"])
                and allowed.get(item["document_id"]) == item["sha256"]
                for item in items) for items in sources.values())

        return admitted if admitted() else None

    app.evolution._preview_founder_setback = capture
