"""Embedding-only normal start for one independently provisioned preview profile.

The launcher must provision and isolate a disposable Linux profile, retain its
pin outside EVA, and supply real operator capabilities. No environment, argv,
database record, model output or wire value supplies authority here.
"""
from contextlib import closing
from dataclasses import dataclass, replace
import os
from pathlib import Path
import sqlite3
import stat
import sys

from .external_outcome_request import PreparedRequest
from .forward_assay_witness import ForwardAssayContext, _HostedAdoption, _OutcomeIntake
from .protected_outcome_inspection import EvaluatorScope
from .retained_install_proof import _retained_startup
from .standing_method_review import FirstStandingGrant, ResearchStandingGrant, StandingGrant


@dataclass(frozen=True)
class _PreviewProfilePin:
    """Trusted host's externally retained pin of its own disposable profile."""
    root: Path
    root_id: tuple[int, int]
    db_id: tuple[int, int]
    owner: str


def _checked_path(pin):
    if (sys.platform != "linux" or type(pin) is not _PreviewProfilePin
            or not isinstance(pin.root, Path) or not pin.root.is_absolute()
            or type(pin.owner) is not str or not pin.owner):
        raise ValueError("preview_profile_pin_required")
    root = pin.root
    db, lab = root / "eva.sqlite", root / "lab"
    try:
        root_stat, db_stat, lab_stat = root.lstat(), db.lstat(), lab.lstat()
        if (root.resolve(strict=True) != root
                or (root_stat.st_dev, root_stat.st_ino) != pin.root_id
                or (db_stat.st_dev, db_stat.st_ino) != pin.db_id
                or not all(info.st_dev == root_stat.st_dev and info.st_uid == os.geteuid()
                           for info in (root_stat,db_stat,lab_stat))
                or not stat.S_ISDIR(root_stat.st_mode) or not stat.S_ISDIR(lab_stat.st_mode)
                or not stat.S_ISREG(db_stat.st_mode) or db_stat.st_nlink != 1
                or any(info.st_mode & 0o077 for info in (root_stat,db_stat,lab_stat))):
            raise ValueError("preview_profile_pin_changed")
        # SQLite immutable read would ignore live journals. Require proper
        # shutdown and let the operator, not this entry point, handle recovery.
        for suffix in ("-wal","-shm","-journal",".recovery-required"):
            if os.path.lexists(str(db)+suffix):
                raise ValueError("preview_profile_dirty")
        backup = db.with_suffix(db.suffix + ".backup")
        if os.path.lexists(backup):
            st = backup.lstat()
            if (not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_mode & 0o077
                    or st.st_dev != root_stat.st_dev or st.st_uid != os.geteuid()):
                raise ValueError("preview_profile_unsafe_backup")
        with closing(sqlite3.connect(db.as_uri()+"?mode=ro&immutable=1", uri=True)) as conn:
            conn.execute("PRAGMA trusted_schema=OFF")
            row=conn.execute("SELECT id FROM identity WHERE singleton=1").fetchone()
            if row != (pin.owner,) or conn.execute("PRAGMA quick_check").fetchone()!=("ok",):
                raise ValueError("preview_profile_identity_changed")
        return db,lab
    except (OSError,sqlite3.Error) as exc:
        raise ValueError("preview_profile_unavailable") from exc


async def _start_preview(pin, *, standing_grant=None, protected_lookup=None,
                         current_evaluator=None, verify_applicability=None, operator_cohort=None,
                         cold_local_model_only=False, evaluator_claim=None):
    """Return a normal EVA runtime; caller owns clean shutdown.

    The prospective and cold phases may not import each other's authority.
    No cold verification trusts a local locator or temporary pending object.
    This path is not an OS isolation boundary: the provisioner must exclude
    concurrent mutation of these paths and other access by the application.
    """
    from eva.app import EVA

    from .shadow_admission import _check_cohort_store

    standing=standing_grant is not None
    if type(cold_local_model_only) is not bool or standing and cold_local_model_only:
        raise ValueError("preview_model_restriction_is_cold_only")
    if evaluator_claim is not None and (type(evaluator_claim) is not str or not standing
                                        or operator_cohort is None):
        raise ValueError("preview_evaluator_requires_standing_cohort")
    if operator_cohort is not None and not standing:
        raise ValueError("preview_cohort_prospective_only")
    cold=(protected_lookup,current_evaluator,verify_applicability)
    if standing:
        forward = standing_grant.forward_assay if type(standing_grant) in {StandingGrant,FirstStandingGrant,ResearchStandingGrant} else None
        if (any(item is not None for item in cold) or type(forward) is not ForwardAssayContext
                or type(forward.request) is not PreparedRequest or type(forward.request.scope) is not EvaluatorScope
                or type(forward.outcome_intake) is not _OutcomeIntake
                or type(forward.hosted_adoption) is not _HostedAdoption
                or forward.hosted_adoption.request is not forward.request
                or type(pin) is not _PreviewProfilePin or forward.request.scope.owner != pin.owner):
            raise ValueError("preview_unbound_standing_start")
        if type(standing_grant) in {FirstStandingGrant,ResearchStandingGrant} and (operator_cohort is None or evaluator_claim is None):
            raise ValueError("preview_first_requires_protected_evaluator_start")
        if forward.operator_cohort is not None:
            raise ValueError("preview_cohort_must_be_provisioned_at_start")
        if operator_cohort is not None:
            standing_grant = replace(standing_grant,
                                     forward_assay=replace(forward,operator_cohort=operator_cohort))
        options={"standing_method_grants":(standing_grant,)}
    else:
        if not all(callable(callback) for callback in cold):
            raise ValueError("preview_unbound_cold_start")
        options={"typed_method_startup":_retained_startup(protected_lookup=protected_lookup,
                     current_evaluator=current_evaluator,verify_applicability=verify_applicability)}
    db,lab=_checked_path(pin)
    app=EVA(db,lab,**options)
    try:
        if cold_local_model_only:
            from .preview_model import restrict_model_before_start
            restrict_model_before_start(app)
        if operator_cohort is not None:
            _check_cohort_store(app, operator_cohort)
        if evaluator_claim is not None:
            # This is a stopped-profile inspector, not the model runtime.
            # Nothing consuming prompts, registered models, sensors or Web
            # sources starts with the private evaluation cohort mounted.
            from .standing_method_review import _authorized, start
            with app.store.transaction():
                checked = _authorized(app.store, standing_grant)
                if type(standing_grant) is ResearchStandingGrant:
                    app._preview_research_claim=evaluator_claim
                if (checked is None or checked[0] != evaluator_claim
                        or app.store.get("operational", evaluator_claim) is not None
                        or not start(app, (standing_grant,))):
                    raise PermissionError("preview_standing_evaluator_not_admitted")
        else:
            await app.start()
    except BaseException:
        await app.close()
        raise
    return app


async def _start_cold_preview_from_operator_file(
        pin, *, snapshot_fd, snapshot_sha256, operator_uid, current_evaluator,
        verify_applicability):
    """The protected supervisor passes one preopened file, not a directory.

    The host owns the FD; acceptance derives from current scoped authority
    and preserved lineage, not from possession of the FD, its hash, or argv.
    """
    from .preview_retained_snapshot import _load_supervised_retained_file

    if type(pin) is not _PreviewProfilePin or not all(
            callable(callback) for callback in (current_evaluator, verify_applicability)):
        raise ValueError("preview_unbound_cold_start")
    entry = _load_supervised_retained_file(
        snapshot_fd, snapshot_sha256, operator_uid=operator_uid)
    if entry.expected.owner != pin.owner:
        raise PermissionError("preview_retained_foreign_profile")
    return await _start_preview(
        pin, protected_lookup=lambda ref: entry if ref == entry.link.seal.proof_ref else None,
        current_evaluator=current_evaluator, verify_applicability=verify_applicability,
        cold_local_model_only=True)
