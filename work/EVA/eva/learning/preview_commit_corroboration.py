"""Protected host verifies a closed disposable profile, never an evidence issuer."""
from contextlib import closing, contextmanager
import os
import sqlite3
import stat

from eva.kernel import digest
from eva.memory import Store
from .forward_assay_witness import _LOCAL_INSTALL_LOCATOR
from .independent_method_outcome_receipt import MAX_RECEIPT_BYTES, _expected_shape
from .method_lifecycle import _hex
from .preview_retained_snapshot import _body, _operator_root, _store_retained
from .retained_install_proof import ProtectedInstall, installed_verifier
from .standing_method_review import CLAIM_PREFIX
from .typed_method_inheritance import (
    PromotionSeal, _InstallLink, SCOPE, SLOT, evaluator_seam,
)

_MAX_DB = 32 * 1024 * 1024
_DB = "eva.sqlite"
_SIDECARS = ("-wal", "-shm", "-journal", ".recovery-required")


class _ClosedReadStore(Store):
    """Use the existing lineage/receipt predicates without Store recovery."""
    def __init__(self, db):
        self.db = db

    @contextmanager
    def transaction(self):
        if self.db.in_transaction:
            yield
            return
        self.db.execute("BEGIN")
        try:
            yield
        finally:
            self.db.rollback()


def _corroborate_closed_install(root_fd, *, pinned_file, clean_stopped,
                                  claim, review, expected, issued,
                                  current_evaluator, resolve_coordinates=None):
    """Accept original evaluator-held proof only; read local DB for committed lineage.

    Protected launcher owns root/ancestors, pins the DB inode before supervision,
    denies candidate access and attests a clean process-tree stop as a live lease.
    No new process may start until this operation and snapshot publish complete.
    A caller-selected ordinary profile or writable candidate DB is not admissible.
    """
    _operator_root(root_fd)
    if (type(pinned_file) is not tuple or len(pinned_file) != 2
            or any(type(n) is not int or n < 0 for n in pinned_file)
            or type(claim) is not str or not claim.startswith(CLAIM_PREFIX)
            or not _hex(claim[len(CLAIM_PREFIX):]) or not _hex(review)
            or type(issued) is not tuple or len(issued) != 2 or clean_stopped() is not True):
        raise PermissionError("missing protected stopped-run evidence")
    raw, signature = issued
    if (not _expected_shape(expected) or type(raw) is not bytes or not 1 <= len(raw) <= MAX_RECEIPT_BYTES
            or type(signature) is not bytes or len(signature) != 64):
        raise PermissionError("missing original issued bytes")
    locator_key = _LOCAL_INSTALL_LOCATOR + claim[len(CLAIM_PREFIX):]

    def metadata():
        for suffix in _SIDECARS:
            try:
                os.stat(_DB + suffix, dir_fd=root_fd, follow_symlinks=False)
            except FileNotFoundError:
                continue
            raise PermissionError("unsealed SQLite sidecar")
        info = os.stat(_DB, dir_fd=root_fd, follow_symlinks=False)
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or info.st_uid != os.fstat(root_fd).st_uid or info.st_mode & 0o077
                or (info.st_dev, info.st_ino) != pinned_file or not 1 <= info.st_size <= _MAX_DB):
            raise PermissionError("closed trial database does not match launcher pin")
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

    frozen = metadata()
    handle = os.open(_DB, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=root_fd)
    try:
        info = os.fstat(handle)
        if (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns) != frozen:
            raise PermissionError("trial database changed at open")
        # Linux/WSL pinned descriptor, immutable mode, no write/attach/extension.
        uri = f"file:/proc/self/fd/{handle}?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True, timeout=0)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA trusted_schema=OFF")
            steps = 4096
            def budget():
                nonlocal steps
                steps -= 1
                return steps <= 0
            db.set_progress_handler(budget, 1000)
            if tuple(db.execute("PRAGMA quick_check(1)").fetchone() or ()) != ("ok",):
                raise PermissionError("closed trial database failed SQLite check")
            store = _ClosedReadStore(db)
            with store.transaction():
                if (resolve_coordinates is not None
                        and (clean_stopped() is not True
                             or resolve_coordinates(store, expected) != (claim, review))):
                    raise PermissionError("closed research publication coordinates did not match")
                identity = store.identity()
                child = identity["current_genome"]
                head = store.get("genomes",child,{})
                seal = PromotionSeal(expected.protocol_precommit,digest([raw.hex(),signature.hex()]),
                    expected.measurement_sha256,expected.applicability_sha256,expected.intent_hash,expected.plan_hash)
                method = digest([SCOPE,seal.plan_hash,seal.applicability_sha256])
                link = _InstallLink(expected.owner,expected.evaluated_parent,expected.parent_pointer_epoch,
                                    expected.local_admission_epoch,child,method,seal)
                entry = ProtectedInstall(link,expected,raw,signature)
                _body(entry)
                if (identity["id"] != expected.owner or head.get("parent_genome_ids") != [expected.evaluated_parent]
                        or head.get(SLOT,{}).get("method_id") != method
                        or store.genome_pointer_epoch(expected.owner,child) != expected.parent_pointer_epoch + 1
                        or store.get("operational",claim) != {
                            "_local_experience":True, "kind":"standing_method_experiment",
                            "status":"adopted", "review":review}
                        or store.get("operational",locator_key) != {
                            "_local_experience":True, "child":child, "parent":expected.evaluated_parent,
                            "proof_ref":seal.proof_ref}):
                    raise PermissionError("missing exact committed trial disposition")
                retained = installed_verifier(protected_lookup=lambda ref: entry if ref==seal.proof_ref else None,
                                             current_evaluator=current_evaluator)
                evaluator_seam(verify_pending=lambda *_:None,verify_installed=retained).bind_descendant(store)
    finally:
        os.close(handle)
    if clean_stopped() is not True or metadata() != frozen or clean_stopped() is not True:
        raise PermissionError("trial shutdown or immutable profile changed")
    return entry


def _publish_closed_install(profile_fd, retained_fd, *, pinned_file, clean_stopped,
                            claim, review, expected, issued, current_evaluator, resolve_coordinates=None):
    """Join closed-profile readback to protected publication under one stop lease.

    The protected host holds the stop lease until publication has returned
    and abandons this disposable trial on any failure. It does not lend the
    profile or snapshot directory descriptors to an untrusted worker.
    """
    _operator_root(retained_fd, writer=True)
    a, b = os.fstat(profile_fd), os.fstat(retained_fd)
    if (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino):
        raise PermissionError("retained evidence must stay outside the profile")
    entry = _corroborate_closed_install(
        profile_fd, pinned_file=pinned_file, clean_stopped=clean_stopped,
        claim=claim, review=review, expected=expected, issued=issued,
        current_evaluator=current_evaluator, resolve_coordinates=resolve_coordinates)
    pin = _store_retained(
        retained_fd, entry, current_evaluator=current_evaluator,
        corroborate_committed=lambda link, outcome: (
            link == entry.link and outcome == entry.expected and clean_stopped() is True))
    if clean_stopped() is not True:
        raise PermissionError("trial shutdown lease no longer held")
    return pin
