"""Hold the ordinary Daily profile lock across one stopped assessment handoff."""
from contextlib import contextmanager
import json
from pathlib import Path
import os
import sqlite3
import stat
import time

from .daily_nomination_transfer import export
from .daily_verdict_transfer import consume
from ..memory import Store

SIDECARS = ("-wal", "-shm", "-journal", ".recovery-required")


def _stamp(path, directory=False):
    st = path.lstat()
    if (not (stat.S_ISDIR if directory else stat.S_ISREG)(st.st_mode)
            or not directory and st.st_nlink != 1
            or getattr(st, "st_file_attributes", 0) & 0x400):
        raise PermissionError("daily_profile_not_regular")
    # Directory metadata changes during normal lock creation and SQLite I/O.
    return (st.st_dev, st.st_ino) if directory else (
        st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _require_clean(database):
    if any(os.path.lexists(str(database) + suffix) for suffix in SIDECARS):
        raise PermissionError("daily_profile_not_cleanly_stopped")
    return _stamp(database)


@contextmanager
def stopped_profile(database):
    """A local application lock, not a general Windows process attestation."""
    from PySide6.QtCore import QLockFile

    database = Path(database).absolute()
    directory = database.parent
    pinned_directory = _stamp(directory, directory=True)
    if directory.resolve() != directory:
        raise PermissionError("daily_profile_alias")
    path = directory / "eva.lock"
    lock = QLockFile(str(path))
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        raise PermissionError("daily_profile_already_active")
    try:
        pinned_lock = _stamp(path)

        def held():
            try:
                return (lock.isLocked() and _stamp(directory, directory=True) == pinned_directory
                        and _stamp(path) == pinned_lock)
            except OSError:
                return False

        if not held():
            raise PermissionError("daily_profile_lock_changed")
        yield held
    finally:
        lock.unlock()


def consume_locked(database, scratch, wire, *, pinned_key, held, clock=None):
    if not held():
        raise PermissionError("daily_profile_lock_changed")
    _require_clean(database)
    # Do not permit the standard Store to recover a different DB during import.
    db = sqlite3.connect(database.as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        Store._verify(db)
    finally:
        db.close()
    store = Store(database)
    try:
        return consume(store, scratch, wire, pinned_key=pinned_key,
            clock=clock or (lambda: int(time.time())), exclusive=held)
    finally:
        store.close()


def apply_inbox_before_start(database, scratch, inbox, *, training_signer, verdict_signer, lock):
    """Import only signed replies for pending nominations while Daily is closed."""
    from .daily_protected_receipt import _hex
    from .daily_verdict_transfer import LIMIT
    from ..cognition.daily_training_nomination import KIND
    from ..perception.example_manifest import unique

    if not _hex(training_signer) or not _hex(verdict_signer):
        raise PermissionError("daily_inbox_signer_invalid")
    if not lock.isLocked():
        raise PermissionError("daily_profile_lock_changed")
    if not database.exists():
        return []
    parent = _stamp(database.parent, directory=True)
    lockfile = database.parent / "eva.lock"
    marker = _stamp(lockfile)

    def held():
        try:
            return (lock.isLocked() and _stamp(database.parent, directory=True) == parent
                    and _stamp(lockfile) == marker)
        except OSError:
            return False

    _require_clean(database)
    db = sqlite3.connect(database.as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        Store._verify(db)
        store = Store.__new__(Store)
        store.db = db
        if store.get("operational", "daily-protected-training-profile") != {
                "format": "eva-daily-protected-training-profile/1", "training_signer": training_signer}:
            raise PermissionError("daily_inbox_wrong_training_profile")
        requests = [row.get("request") for _, row in store.rows("operational", -1, kind=KIND, status="pending_evaluation")
                    if row.get("status") == "pending_evaluation"]
    finally:
        db.close()
    outcomes = []
    for request in requests:
        if not _hex(request):
            continue
        candidate = Path(inbox) / (request + ".verdict.json")
        try:
            _stamp(candidate)
            with candidate.open("rb") as stream:
                wire = stream.read(LIMIT + 1)
            if len(wire) > LIMIT or json.loads(wire, object_pairs_hook=unique).get("request") != request:
                raise ValueError("daily_inbox_request_mismatch")
            outcome = consume_locked(database, scratch, wire, pinned_key=verdict_signer, held=held)
        except FileNotFoundError:
            continue
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError, sqlite3.Error) as exc:
            # Keep a stable reason code so a stuck verdict is diagnosable
            # instead of an unexplained refusal repeated every start.
            reason = str(exc) if str(exc).replace("_", "").isalnum() and len(str(exc)) <= 80 else type(exc).__name__
            outcomes.append({"request": request, "status": "refused",
                             "reason": reason})
        else:
            outcomes.append({"request": request, "status": outcome["status"]})
    if not held():
        raise PermissionError("daily_profile_lock_changed")
    return outcomes


def assess_while_stopped(database, scratch, request, *, pinned_key, transport):
    """Trusted operator entry; the isolated transport is not selected by EVA.

    The supplied transport takes bounded nomination bytes and a live check.
    No verdict is applied if the file or lease changed before the return.
    """
    database, scratch = Path(database).absolute(), Path(scratch).absolute()
    if (database.name != "eva.db" or not scratch.is_relative_to(database.parent)
            or scratch == database.parent or scratch.resolve() != scratch
            or not callable(transport)):
        raise PermissionError("daily_profile_handoff_invalid")
    with stopped_profile(database) as held:
        pinned_database = _require_clean(database)

        def stopped():
            try:
                return held() and _require_clean(database) == pinned_database
            except OSError:
                return False

        nomination = export(database, request, exclusive=stopped)
        wire = transport(nomination, stopped)
        if not stopped():
            raise PermissionError("daily_profile_changed_during_assessment")
        return consume_locked(database, scratch, wire, pinned_key=pinned_key, held=held)
