"""Read-only post-cold preparation helpers for the protected evaluator role.

No registration, signing, process launch, writable profile or authority.
The separate supervisor must attest the role and provide the actual stop lease.
"""
from contextlib import closing, contextmanager
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import sqlite3

from cold_operator import _DB, _DIR, _READ, _private_dir, _sealed_metadata, _stamp
from eva.cognition import learning_origin
from eva.kernel import digest
from eva.learning.method_lifecycle import _hex
from eva.learning.preview_commit_corroboration import _ClosedReadStore
from post_cold_attribution import Precommit, _PREFIX, _readonly, _verify_use


@dataclass(frozen=True)
class ReadOnlySnapshot:
    root: Path
    root_id: tuple
    database_id: tuple
    database_sha256: str


def _checked_stamp(snapshot, root, handle):
    if (_private_dir(root, os.geteuid()) != snapshot.root_id
            or _sealed_metadata(root, os.geteuid(), snapshot.database_id) != _stamp(os.fstat(handle))
            or not os.fstatvfs(root).f_flag & os.ST_RDONLY):
        raise PermissionError("post_cold_snapshot_scope_changed")
    return _stamp(os.fstat(handle))


@contextmanager
def open_stopped_snapshot(snapshot, *, stop_lease):
    """Open an exact evaluator-owned DB via a read-only protected mount.

    stop_lease is the credentialled supervisor's live pin+stop check for this
    phase. This does not accept a mutable or externally supplied SQLite path.
    """
    if (type(snapshot) is not ReadOnlySnapshot or os.geteuid() <= 0
            or not isinstance(snapshot.root, Path) or not snapshot.root.is_absolute()
            or not all(type(pair) is tuple and len(pair) == 2
                       and all(type(n) is int and n >= 0 for n in pair)
                       for pair in (snapshot.root_id, snapshot.database_id))
            or not _hex(snapshot.database_sha256)
            or not callable(stop_lease) or stop_lease() is not True
            or snapshot.root.resolve(strict=True) != snapshot.root):
        raise PermissionError("post_cold_snapshot_preflight_required")
    root = os.open(snapshot.root, _DIR)
    try:
        if not os.fstatvfs(root).f_flag & os.ST_RDONLY:
            raise PermissionError("post_cold_snapshot_mount_not_readonly")
        handle = os.open(_DB, _READ, dir_fd=root)
        try:
            prior = _checked_stamp(snapshot, root, handle)
            hashed = sha256()
            left = prior[2]
            while left:
                part = os.read(handle, min(left, 65536))
                if not part:
                    raise PermissionError("post_cold_snapshot_truncated")
                left -= len(part)
                hashed.update(part)
            if (stop_lease() is not True or _checked_stamp(snapshot,root,handle) != prior
                    or hashed.hexdigest() != snapshot.database_sha256):
                raise PermissionError("post_cold_snapshot_digest_changed")
            uri = f"file:/proc/self/fd/{handle}?mode=ro&immutable=1"
            with closing(sqlite3.connect(uri, uri=True, timeout=0)) as db:
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("PRAGMA query_only=ON")
                budget = iter(range(65536))
                db.set_progress_handler(lambda: next(budget, None) is None, 1000)
                if tuple(db.execute("PRAGMA quick_check(1)").fetchone() or ()) != ("ok",):
                    raise PermissionError("post_cold_snapshot_sqlite_invalid")
                yield _ClosedReadStore(db)
            if stop_lease() is not True or _checked_stamp(snapshot,root,handle) != prior:
                raise PermissionError("post_cold_snapshot_lease_lost")
        finally:
            os.close(handle)
    finally:
        os.close(root)


def _index_actual_candidates(before, after, *, task_key, method_id, task_scope):
    """Locate only fresh, exact-scope IDs. Indexing alone is not proof."""
    candidates = []
    events = after.rows("events", 513, source="laboratory", event_type="learning_result")
    if len(events) > 512:
        raise PermissionError("post_cold_event_lookup_unbounded")
    for event_id, _ in events:
        if before.get("events", event_id) is not None:
            continue
        proof = after.get("operational", learning_origin.COMMIT + event_id, {})
        session = proof.get("parent_session")
        candidate_id = proof.get("candidate")
        if (type(candidate_id) is not str or type(session) is not str
                or not session.startswith("cognition-session:")):
            continue
        record = after.get("evolution_candidates", candidate_id, {})
        if record.get("target_capability") != task_key or record.get("typed_method_id") != method_id:
            continue
        if before.get("operational", _PREFIX + candidate_id) is not None:
            raise PermissionError("post_cold_replayed_old_use")
        experiences = after.rows("experience_learning", 33, origin_id=session, task=task_key,
                                 state="applied")
        if len(experiences) > 32:
            raise PermissionError("post_cold_experience_lookup_unbounded")
        for exp_id, exp in experiences:
            # Status alone does not prove use. Readiness callers must run
            # _verify_use on the exact scoped IDs before accepting anything.
            if (exp.get("evaluation_origin") == "own_attempt"
                    and digest(["typed-observed-task/1",task_key,exp.get("sources")]) == task_scope):
                candidates.append((event_id, exp_id))
    return candidates


def locate_unique_use(before, after, task, precommit, *, stop_lease):
    """Resolve and check exactly one actual scoped outcome under the stop lease."""
    if (type(precommit) is not Precommit or not callable(stop_lease)
            or stop_lease() is not True or not _readonly(before)
            or not _readonly(after) or before.identity()["id"] != precommit.owner
            or after.identity()["id"] != precommit.owner
            or before.genome()["genome_id"] != precommit.origin_genome
            or before.genome_pointer_epoch(precommit.owner,precommit.origin_genome)
                != precommit.origin_pointer_epoch):
        raise PermissionError("post_cold_evidence_lease_required")
    with before.transaction(), after.transaction():
        matches = _index_actual_candidates(before,after,task_key=task.key,method_id=precommit.method_id,
                                           task_scope=precommit.task_scope)
        if len(matches) != 1:
            raise PermissionError("post_cold_no_unique_actual_trial")
        # Bind the native async compare to this exact verified cold reach, not
        # a model's event text, or an operation classified as still pending.
        _verify_use(after,task,precommit,*matches[0])
        if stop_lease() is not True:
            raise PermissionError("post_cold_evidence_lease_lost")
        return matches[0]
