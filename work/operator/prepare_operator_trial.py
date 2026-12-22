"""Validate one independently provisioned trial and reserve it in fresh custody."""
from contextlib import ExitStack, closing
from hashlib import sha256
import os
from pathlib import Path
import sqlite3
import stat
import sys


_PRIVATE = Path("/operator-private")
_PROFILE = Path("/trial")


def _prepare(*, authority, stopped_lookup=None, predecessor=None):
    """Only called by the fixed isolated evaluator entry after supervisor GO."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from deployment_material import (
        _trial_format, _cohort, _coordinates, _data_json, _file_bytes, _profile_pin,
    )
    from evaluator_ledger import Ledger
    from eva.kernel import canonical
    from eva.learning.preview_commit_corroboration import _ClosedReadStore
    from eva.learning.independent_method_outcome_receipt import _authority_shape
    from eva.learning.preview_start import _checked_path
    from eva.learning.standing_method_review import StandingGrant, _authorized
    from method_handoff import eligible_review

    uid = os.geteuid()
    if (uid <= 0 or os.getuid() != uid or os.getgid() != os.getegid()
            or not callable(authority)):
        raise PermissionError("preview_preparation_requires_reserved_evaluator")
    # Host supervisor validated these exact native mounts before launching the
    # role. In the user/mount namespace the top-level paths are fixed, while
    # ordinary host mountinfo/UID map checks are not meaningful here.
    private, profile = _PRIVATE, _PROFILE
    # No stale ledger, previously prepared trial, retained proof or unknown
    # material. Never open/change the installed user's ordinary profile.
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    fd = os.open(private, flags)
    try:
        info = os.fstat(fd)
        if (info.st_uid != uid or stat.S_IMODE(info.st_mode) != 0o700
                or set(os.listdir(fd)) != {"cohort.sqlite","signer.ed25519","incoming.json"}):
            raise PermissionError("preview_preparation_requires_fresh_private_custody")
        raw = _file_bytes(private/"incoming.json", uid=uid, limit=131072, private=True)
        spec = _data_json(raw)
        version = _trial_format(spec)
        request, coords = _coordinates(spec)
        if type(spec["deadline"]) is not int or not 1 <= spec["deadline"] <= 720:
            raise ValueError("preview_bad_preparation_deadline")
        role = authority(request.scope)
        if (not _authority_shape(role) or role.revision != request.evaluator_revision
                or sha256(role.public_key).hexdigest() != coords[3]):
            raise PermissionError("preview_no_current_evaluator")
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        Ed25519PublicKey.from_public_bytes(role.public_key).verify(
            bytes.fromhex(spec["commitment_signature"]),
            canonical(["eva-prospective-comparison-manifest/1", request.request_sha256,
                       coords[2]]).encode("utf-8"))
        # The pre-existing signed grant must authorize the frozen real review
        # in this *closed disposable* profile. This read cannot invent one.
        if version==3:
            from research_trial_preparation import read_closed_research_material
            # Read and verify the same independently signed scope before the
            # evaluator's secret is opened or a single-use record is created.
            # Signed transport alone cannot reserve or execute a trial.
            if predecessor is not None:
                raise PermissionError("preview_research_trial_wrong_phase")
            with ExitStack() as owned:
                def open_cohort():
                    return owned.enter_context(_cohort(private,spec["cohort_sha256"]))
                _,_,lease,_=read_closed_research_material(spec,request,role,profile=profile,
                                                         open_cohort=open_cohort,stopped_lookup=stopped_lookup)
        else:
            if version==2:
                from first_trial_preparation import first_frozen_grant
                grant=first_frozen_grant(spec,request,predecessor=predecessor)
            else:
                if predecessor is not None:
                    raise PermissionError("preview_followup_cannot_use_legacy_grant")
                row = spec["grant"]
                if type(row) is not dict or set(row) != set(StandingGrant.__dataclass_fields__) - {"forward_assay"}:
                    raise ValueError("preview_invalid_frozen_grant")
                grant = StandingGrant(**{**row,"signature":bytes.fromhex(row["signature"]),
                                         "methods":tuple(row["methods"])})
            path, _ = _checked_path(_profile_pin(profile, request.scope.owner))
            with closing(sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1", uri=True, timeout=0)) as db:
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("PRAGMA query_only=ON")
                store = _ClosedReadStore(db)
                with store.transaction():
                    if version==1:
                        eligibility=eligible_review(store,grant.review_key,intent_key=grant.intent_key,
                                                    plan_hash=grant.plan_hash)
                        if eligibility["review_sha256"]!=grant.review_hash:
                            raise PermissionError("preview_preparation_review_changed")
                    authorized = _authorized(store, grant)
                    if (authorized is None or authorized[0] != spec["claim"]
                            or store.get("operational", spec["claim"]) is not None):
                        raise PermissionError("preview_preparation_live_grant_required")
        # Only legal, causally bound work can reach the protected signer.
        if version==3 and (stopped_lookup()!=lease or authority(request.scope)!=role):
            raise PermissionError("preview_research_prepare_authority_changed")
        key = Ed25519PrivateKey.from_private_bytes(
            _file_bytes(private/"signer.ed25519", uid=uid, limit=32, private=True))
        if key.public_key().public_bytes_raw() != role.public_key:
            raise PermissionError("preview_unrelated_signing_key")
        # Authenticate sealed source bytes; do not materialize labels/training.
        if version!=3:
            with _cohort(private, spec["cohort_sha256"]):
                pass
        if authority(request.scope) != role or (version==3 and stopped_lookup()!=lease):
            raise PermissionError("preview_preparation_evaluator_no_longer_current")
        ledger = Ledger.provision(private/"operator.sqlite")
        if not ledger.register(*coords):
            raise PermissionError("preview_preparation_failed_to_reserve")
        out = os.open("trial.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW |
                      os.O_CLOEXEC, 0o600, dir_fd=fd)
        with os.fdopen(out, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.fsync(fd)
    finally:
        os.close(fd)



if __name__ == "__main__":
    # No path arguments or standalone secret-reading entry exists.
    print("EVA_OPERATOR_PREPARATION_REQUIRES_SUPERVISED_WSL", file=sys.stderr)
    raise SystemExit(2)
