"""Trusted supervisor handoff for a NEW disposable cold profile."""
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import stat

from eva.learning.preview_commit_corroboration import _DB, _MAX_DB, _SIDECARS
from eva.learning.preview_retained_snapshot import _NAME, _load_supervised_retained_file
from eva.learning.preview_start import _PreviewProfilePin, _start_cold_preview_from_operator_file

_DIR = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_READ = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC


@dataclass(frozen=True)
class _ClosedFiles:
    """Precise source identity and hash, pinned by the protected publisher."""
    database_id: tuple[int, int]
    database_sha256: str
    retained_sha256: str


def _directory_id(s):
    return s.st_dev, s.st_ino


def _private_dir(fd, uid):
    s = os.fstat(fd)
    if not stat.S_ISDIR(s.st_mode) or s.st_uid != uid or stat.S_IMODE(s.st_mode) != 0o700:
        raise PermissionError("preview_private_phase_directory_required")
    return _directory_id(s)


def _sealed_metadata(source_fd, source_uid, db_id):
    for suffix in _SIDECARS:
        try:
            os.stat(_DB + suffix, dir_fd=source_fd, follow_symlinks=False)
        except FileNotFoundError:
            continue
        raise PermissionError("preview_closed_database_has_sidecar")
    s = os.stat(_DB, dir_fd=source_fd, follow_symlinks=False)
    if (not stat.S_ISREG(s.st_mode) or s.st_uid != source_uid or s.st_nlink != 1
            or s.st_mode & 0o077 or _directory_id(s) != db_id or not 1 <= s.st_size <= _MAX_DB):
        raise PermissionError("preview_unpinned_source_database")
    return (s.st_dev, s.st_ino, s.st_size, s.st_ctime_ns, s.st_mtime_ns)


def _stamp(s):
    return (s.st_dev, s.st_ino, s.st_size, s.st_ctime_ns, s.st_mtime_ns)


def _consume_closed_db(source_fd, source_uid, db_id, write):
    """Read a pinned, clean DB once under the retired warm phase lease."""
    metadata = _sealed_metadata(source_fd, source_uid, db_id)
    fd = os.open(_DB, _READ, dir_fd=source_fd)
    try:
        if _stamp(os.fstat(fd)) != metadata:
            raise PermissionError("preview_closed_database_changed")
        digest = sha256()
        left = metadata[2]
        while left:
            buf = os.read(fd, min(left, 65536))
            if not buf:
                raise PermissionError("preview_closed_database_truncated")
            left -= len(buf)
            digest.update(buf)
            write(buf)
        if _stamp(os.fstat(fd)) != metadata or _sealed_metadata(source_fd, source_uid, db_id) != metadata:
            raise PermissionError("preview_closed_database_changed")
        return digest.hexdigest()
    finally:
        os.close(fd)



def _copy_to_empty_evaluator(*, source_fd, source_uid, source_root_id, source_db_id,
                             evaluator_root, evaluator_fd, evaluator_uid, evaluator_gid,
                             stopped_lease):
    """Existing founder-to-evaluator path returns just the destination pins."""
    root_id, db_id, _ = _copy_to_empty_evaluator_with_digest(
        source_fd=source_fd, source_uid=source_uid, source_root_id=source_root_id,
        source_db_id=source_db_id, evaluator_root=evaluator_root, evaluator_fd=evaluator_fd,
        evaluator_uid=evaluator_uid, evaluator_gid=evaluator_gid, stopped_lease=stopped_lease)
    return root_id, db_id


def _copy_to_empty_evaluator_with_digest(*, source_fd, source_uid, source_root_id, source_db_id,
                                         evaluator_root, evaluator_fd, evaluator_uid, evaluator_gid,
                                         stopped_lease):
    """Root copies one closed phase DB into new evaluator-owned scratch.

    Pins come from the trusted founder launch, not the profile DB. The
    existing evaluator's _checked_path checks the DB identity against the
    authorized request; the supervisor never parses founder SQLite as root.
    Do not grant access to the original directory or make its DB readable.
    A failed destination is abandoned, never cleaned or reused implicitly.
    """
    if (os.getuid() != 0 or os.geteuid() != 0 or not callable(stopped_lease)
            or stopped_lease() is not True or not all(
                type(n) is int and n > 0 for n in (source_uid, evaluator_uid, evaluator_gid))
            or source_uid == evaluator_uid or not isinstance(evaluator_root, Path)
            or not evaluator_root.is_absolute()
            or not all(type(pin) is tuple and len(pin) == 2 and
                       all(type(number) is int and number >= 0 for number in pin)
                       for pin in (source_root_id, source_db_id))):
        raise PermissionError("preview_founder_handoff_scope_unproved")
    observed_source = _private_dir(source_fd, source_uid)
    dest_id = _private_dir(evaluator_fd, evaluator_uid)
    if (observed_source != source_root_id or observed_source == dest_id or os.listdir(evaluator_fd)
            or evaluator_root.resolve(strict=True) != evaluator_root
            or _directory_id(evaluator_root.lstat()) != dest_id):
        raise PermissionError("preview_founder_handoff_pin_or_destination_changed")
    frozen = _sealed_metadata(source_fd, source_uid, source_db_id)
    if stopped_lease() is not True:
        raise PermissionError("preview_founder_handoff_lease_lost")

    flags = os.O_WRONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_CREAT | os.O_EXCL
    os.mkdir("lab", 0o700, dir_fd=evaluator_fd)
    lab = os.open("lab", _DIR, dir_fd=evaluator_fd)
    try:
        os.fchown(lab, evaluator_uid, evaluator_gid)
    finally:
        os.close(lab)
    out_fd = os.open(_DB, flags, 0o600, dir_fd=evaluator_fd)
    with os.fdopen(out_fd, "wb") as output:
        copied_sha256 = _consume_closed_db(source_fd, source_uid, source_db_id, output.write)
        if (stopped_lease() is not True or _private_dir(source_fd, source_uid) != observed_source
                or _sealed_metadata(source_fd, source_uid, source_db_id) != frozen):
            raise PermissionError("preview_founder_handoff_changed_during_copy")
        output.flush()
        os.fchown(output.fileno(), evaluator_uid, evaluator_gid)
        os.fsync(output.fileno())
        new_db_id = _directory_id(os.fstat(output.fileno()))
    os.fsync(evaluator_fd)
    if (stopped_lease() is not True or _private_dir(evaluator_fd, evaluator_uid) != dest_id
            or _directory_id(evaluator_root.lstat()) != dest_id
            or _directory_id(os.stat(_DB, dir_fd=evaluator_fd, follow_symlinks=False)) != new_db_id):
        raise PermissionError("preview_founder_handoff_destination_changed")
    return dest_id, new_db_id, copied_sha256


def _publish_stopped(*, ledger, coordinates, warm_fd, retained_fd, pinned_file,
                     stopped_lease, claim, review, current_evaluator, resolve_coordinates=None):
    """Only evaluator UID, after verified process stop, from original ledger."""
    from retained_handoff import _publish_operator_handoff

    try:
        if not callable(stopped_lease) or stopped_lease() is not True:
            raise PermissionError("preview_phase_still_live")
        source_uid = os.geteuid()
        if source_uid <= 0:
            raise PermissionError("preview_publisher_must_be_evaluator")
        _private_dir(warm_fd, source_uid)
        _private_dir(retained_fd, source_uid)
        before = _sealed_metadata(warm_fd, source_uid, pinned_file)
        proof_fd, proof_hash = _publish_operator_handoff(
            ledger=ledger, coordinates=coordinates, profile_fd=warm_fd,
            retained_fd=retained_fd, pinned_file=pinned_file, clean_stopped=stopped_lease,
            claim=claim, review=review, current_evaluator=current_evaluator,
            resolve_coordinates=resolve_coordinates)
        os.close(proof_fd)
        db_hash = _consume_closed_db(warm_fd, source_uid, pinned_file, lambda _: None)
        if (stopped_lease() is not True
                or _sealed_metadata(warm_fd, source_uid, pinned_file) != before):
            raise PermissionError("preview_closed_database_or_lease_changed")
        return _ClosedFiles(pinned_file, db_hash, proof_hash)
    except (OSError, ValueError, TypeError) as exc:
        raise PermissionError("preview_publication_refused") from exc


def _copy_to_empty_cold(*, warm_fd, retained_fd, cold_root, cold_fd, cold_uid,
                        cold_gid, evaluator_uid, closed, stopped_lease):
    """Copy only committed SQLite into pre-created EMPTY scratch. No chown of source."""
    if (type(closed) is not _ClosedFiles or not callable(stopped_lease) or stopped_lease() is not True
            or any(type(n) is not int or n <= 0 for n in (cold_uid, cold_gid, evaluator_uid))
            or cold_uid == evaluator_uid or not isinstance(cold_root, Path) or not cold_root.is_absolute()):
        raise PermissionError("preview_cold_scope_unproved")
    source_id = _private_dir(warm_fd, evaluator_uid)
    retained_id = _private_dir(retained_fd, evaluator_uid)
    dest_id = _private_dir(cold_fd, cold_uid)
    if (len({source_id, retained_id, dest_id}) != 3 or os.listdir(cold_fd)
            or cold_root.resolve(strict=True) != cold_root
            or _directory_id(cold_root.lstat()) != dest_id):
        raise PermissionError("preview_cold_destination_not_exclusive")
    proof = os.open(_NAME, _READ, dir_fd=retained_fd)
    try:
        snapshot = _load_supervised_retained_file(proof, closed.retained_sha256, operator_uid=evaluator_uid)
        flags = os.O_WRONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_CREAT | os.O_EXCL
        os.mkdir("lab", 0o700, dir_fd=cold_fd)
        lab = os.open("lab", _DIR, dir_fd=cold_fd)
        try:
            os.fchown(lab, cold_uid, cold_gid)
        finally:
            os.close(lab)
        new_fd = os.open(_DB, flags, 0o600, dir_fd=cold_fd)
        with os.fdopen(new_fd, "wb") as output:
            copied = _consume_closed_db(warm_fd, evaluator_uid, closed.database_id, output.write)
            if copied != closed.database_sha256 or stopped_lease() is not True:
                raise PermissionError("preview_closed_database_digest_mismatch")
            output.flush()
            os.fchown(output.fileno(), cold_uid, cold_gid)
            os.fsync(output.fileno())
            target_db = _directory_id(os.fstat(output.fileno()))
        os.fsync(cold_fd)
        if stopped_lease() is not True:
            raise PermissionError("preview_stopped_lease_lost")
        return _PreviewProfilePin(cold_root, dest_id, target_db, snapshot.expected.owner), proof
    except BaseException:
        # A failed scratch is never reused. In particular never remove or
        # repair arbitrary user-selected files in response to a failed trial.
        os.close(proof)
        raise


async def _run_cold(*, pin, snapshot_fd, snapshot_sha256, operator_uid,
                    current_evaluator, verify_applicability, drive, configure=None):
    if not callable(drive) or (configure is not None and not callable(configure)):
        raise PermissionError("preview_cold_missing_bounded_driver")
    app = await _start_cold_preview_from_operator_file(
        pin, snapshot_fd=snapshot_fd, snapshot_sha256=snapshot_sha256,
        operator_uid=operator_uid, current_evaluator=current_evaluator,
        verify_applicability=verify_applicability)
    try:
        # Startup alone can use the incumbent. Require the audited installed
        # binding before asking the host to drive a later ordinary activity.
        from eva.learning.preview_retained_snapshot import _load_supervised_retained_file
        from eva.learning.retained_install_proof import installed_verifier
        from eva.learning.typed_method_inheritance import evaluator_seam

        entry = _load_supervised_retained_file(snapshot_fd, snapshot_sha256, operator_uid=operator_uid)
        verify = installed_verifier(
            protected_lookup=lambda ref: entry if ref == entry.link.seal.proof_ref else None,
            current_evaluator=current_evaluator)
        binding = evaluator_seam(verify_pending=lambda *_: None, verify_installed=verify).bind_descendant(app.store)
        if binding.method_id != entry.link.method_id:
            raise PermissionError("preview_cold_wrong_installed_method")
        baseline = frozenset(row[0] for row in app.store.rows(
            "operational", 513, kind="typed_method_acquisition"))
        if len(baseline) > 512:
            raise PermissionError("preview_unbounded_prior_acquisitions")
        if configure is not None:
            configure(app, binding)
        await drive(app, baseline)
    finally:
        await app.close()


def _matched_stop_ready(store, verify, attempt, task, typed_ref, previous, epoch):
    binding = verify()
    typ = store.get("operational",typed_ref,{})
    experience = store.get("experience_learning",attempt["owner"],{})
    if (experience.get("state") != "applied" or experience.get("task") != task
            or experience.get("evaluation_origin") != "own_attempt"
            or experience.get("evaluation_attempt") != attempt):
        return False
    owner = store.identity()["id"]
    head = store.genome()["genome_id"]
    parent = store.get("generation_history",head,{}).get("previous")
    if (typ.get("status") != "adopted" or typ.get("method_id") != binding.method_id
            or typ.get("plan_sha256") != binding.plan_hash or parent != previous
            or type(epoch) is not int or store.genome_pointer_epoch(owner,head) != epoch+1):
        raise PermissionError("preview_matched_applied_head_changed")
    return True


async def _open_cold_research(*, pin, snapshot_fd, snapshot_sha256, operator_uid,
                              current_evaluator, transport, scope_index_reader=None,
                              capture_matched=False, research_receipt=None):
    """Embedding-only start; recheck retained A before starting normal cognition.

    This role discovers its own tasks. A retained method is not proof that an
    arbitrary newly chosen task is in its scope. An optional trusted host
    may supply a blind-free read-only scope index committed by A's evaluator.
    It is consulted after ordinary task selection, never at research admission.
    The explicitly enabled capture reuses the supervised one-shot sink for
    the chosen, applicable ordinary acquisition. It does not claim the
    comparison, open blind labels, or grant any adoption authority.
    """
    from continuation_lamq import Transport
    from eva.app import EVA
    from eva.learning.preview_model import restrict_model_before_start
    from eva.learning.preview_start import _checked_path
    from eva.learning.retained_install_proof import _retained_startup
    from eva.preview_model_transport import BACKEND, _FixedLAMQ

    if (type(pin) is not _PreviewProfilePin or type(transport) is not Transport
            or not callable(current_evaluator)
            or (scope_index_reader is not None and not callable(scope_index_reader))
            or type(capture_matched) is not bool
            or (capture_matched and scope_index_reader is None)):
        raise PermissionError("preview_research_cold_relay_or_pin_required")
    entry = _load_supervised_retained_file(snapshot_fd,snapshot_sha256,operator_uid=operator_uid)
    if entry.expected.owner != pin.owner:
        raise PermissionError("preview_retained_foreign_profile")
    db, lab = _checked_path(pin)

    def outside_scope(*_):
        return None

    if scope_index_reader is None:
        applies = outside_scope
    else:
        from prospective_scope_index import applicability_verifier

        def live(store, binding):
            # The holder cannot substitute a different A or retain the offer
            # after the installed-method verifier loses authority.
            try:
                actual = startup.installed_proof.bind_descendant(store)
            except InheritanceDenied:
                return False
            fields = ("method_id", "plan_hash", "applicability_sha256")
            return (store.identity()["id"] == pin.owner
                    and all(getattr(actual,k)==getattr(binding,k) for k in fields)
                    and actual.method_id == entry.link.method_id)

        from eva.learning.typed_method_inheritance import InheritanceDenied
        # This cold role is the single-installed-method lane. Composition must
        # prove the exact ordered inherited components in another trusted lane.
        applies = applicability_verifier(read_index=scope_index_reader,
                                         checked_components=lambda *_:(),live=live)
    startup = _retained_startup(
        protected_lookup=lambda ref: entry if ref == entry.link.seal.proof_ref else None,
        current_evaluator=current_evaluator,
        verify_applicability=applies)
    def receive_profile():
        uid=os.geteuid()
        fd=os.open(pin.root,_DIR)
        try:
            if (_private_dir(fd,uid)!=pin.root_id
                    or _directory_id(db.lstat())!=pin.db_id):
                raise PermissionError("preview_matched_receiving_profile_changed")
            return fd
        except BaseException:
            os.close(fd)
            raise

    if research_receipt is not None:
        profile_fd=receive_profile()
        try:
            # Receipt proves the closed B bytes for the *receiving* role, not
            # the evaluator (who owns the independent A retention descriptor).
            closed_database_sha256=_consume_closed_db(profile_fd,os.geteuid(),pin.db_id,lambda _:None)
        finally:
            os.close(profile_fd)
    app = EVA(db,lab,typed_method_startup=startup,autonomous_research=True)

    def require_inheritance():
        # Bind again to a verified descendant after an ordinary local change.
        # Reusing the first pointer-frozen lease would reject valid descendants.
        binding=startup.installed_proof.bind_descendant(app.store)
        if (binding.method_id != entry.link.method_id or binding.plan_hash != entry.expected.plan_hash
                or binding.applicability_sha256 != entry.expected.applicability_sha256):
            raise PermissionError("preview_cold_wrong_installed_method")
        return binding

    if capture_matched:
        from cold_factual_sink import FactualSink, WALL_S
        from matched_factual_capture import run_matched_actual
        from eva.cognition.experience_learning import PAIRED_CAPTURE_SPENT, PAIRED_OUTSIDE_SCOPE
        from eva.learning import Task

        spent = False
        completed = None

        def stop_ready():
            # Only an applied real acquisition can close this observation
            # boundary; publishing a computation result alone is not enough.
            if completed is None:
                return False
            attempt, task_key, typed_ref, previous, epoch = completed
            return _matched_stop_ready(app.store,require_inheritance,attempt,
                                       task_key,typed_ref,previous,epoch)

        app._protected_cold_stop_ready = stop_ready

        async def capture(task, attempt, *, task_scope, source_check):
            nonlocal spent, completed
            public_training = Task(task.key,"",task.input_type,task.output_type,task.training,[])
            source_check()
            initial = applies(app.store,require_inheritance(),public_training,task_scope)
            if initial is None:
                return PAIRED_OUTSIDE_SCOPE
            if spent:
                return PAIRED_CAPTURE_SPENT

            def still():
                source_check()
                if applies(app.store,require_inheritance(),public_training,task_scope) != initial:
                    raise PermissionError("preview_cold_factual_select_scope_changed")

            still()
            spent = True
            previous = app.store.genome()["genome_id"]
            epoch = app.store.genome_pointer_epoch(pin.owner,previous)
            with FactualSink(pin.root,pin.root_id,pin.db_id,require_live=still) as sink:
                result = await run_matched_actual(app,task,attempt,task_scope=task_scope,wall_s=WALL_S,
                        source_check=still,publish_before=sink.publish_before,publish_after=sink.publish_after)
                if (sink.phase == "completed" and sink.completion["status"] == "adopted"
                        and sink.completion["typed_method_use"]):
                    completed = (dict(attempt),task.key,sink.completion["typed_method_use"],previous,epoch)
                return result

        # This is a local prospective hook, not an action exposed to the model.
        app.experience_learning._protected_paired_acquisition = capture

    try:
        require_inheritance()
        if research_receipt is not None:
            from matched_research_projection import attach_cold_research_context

            # The embedding supervisor supplies the pre-authenticated result
            # through a separate trusted channel. No archive or evaluator
            # credentials need to be mounted into this process.
            os.close(receive_profile())
            check_research=attach_cold_research_context(app, research_receipt,
                    database_sha256=closed_database_sha256,
                    retained_sha256=snapshot_sha256, inherited=require_inheritance)
        restrict_model_before_start(app)
        original = app.registry.transports[BACKEND]
        app.registry.transports = {BACKEND:_FixedLAMQ(transport,token_utilities=True)}
        await original.aclose()
        require_inheritance()
        if research_receipt is not None:
            os.close(receive_profile())
            if check_research() is None:
                raise PermissionError("preview_matched_receiving_authority_changed")
        await app.start()
        return app, require_inheritance
    except BaseException:
        await app.close()
        raise


async def _drive_cold_research(*, seconds, transport, **retained):
    """Run the ordinary scheduler after a verified, task-agnostic cold start.

    The trusted caller must supply the supervised stop budget and approved
    model relay; there is no direct model path or fixed later-task input.
    """
    from continuation_limits import valid
    from continuation_runtime import await_ordinary_stop

    if not valid(seconds):
        raise ValueError("preview_continuation_deadline")
    app, verify = await _open_cold_research(transport=transport, **retained)
    try:
        status = await await_ordinary_stop(app, seconds, verify=verify)
    finally:
        await app.close()
    await transport.finish(status)
    return status
