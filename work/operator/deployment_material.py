"""Data-only operator provisioning. No test credentials, verdicts or authority defaults."""
from contextlib import ExitStack, closing, contextmanager
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import stat
import time

from eva.kernel import canonical, digest
from eva.learning.external_outcome_request import PreparedRequest
from eva.learning.independent_method_outcome_receipt import EvaluatorAuthority, ROLE, _authority_shape
from eva.learning.method_lifecycle import _hex
from eva.learning.preview_start import _PreviewProfilePin
from eva.learning.protected_outcome_inspection import EvaluatorScope
from eva.learning.standing_method_review import StandingGrant
from eva.learning.typed_method_dispatch import Applicability
from eva.memory import Store
from evaluator_ledger import Ledger

_SCOPE_FIELDS = set(EvaluatorScope.__dataclass_fields__)
_SPEC_FIELDS = {"format", "request", "nonce", "comparison_manifest_sha256",
                "commitment_signature", "grant", "cohort_sha256", "deadline", "claim"}


def _trial_format(spec):
    if type(spec) is dict:
        if spec.keys()==_SPEC_FIELDS and spec["format"]=="eva-preview-operator-trial/1":
            return 1
        if spec.keys()==_SPEC_FIELDS|{"first_scope"} and spec["format"]=="eva-preview-operator-trial/2":
            return 2
        if spec.keys()==_SPEC_FIELDS|{"research_scope"} and spec["format"]=="eva-preview-operator-trial/3":
            return 3
    raise ValueError("preview_invalid_protected_trial")


def _unique(fields):
    result = {}
    for k, v in fields:
        if k in result:
            raise ValueError("preview_duplicate_material_field")
        result[k] = v
    return result


def _data_json(data):
    value = json.loads(data, object_pairs_hook=_unique)
    if type(value) is not dict or canonical(value).encode("utf-8") != data:
        raise ValueError("preview_noncanonical_material")
    return value


def _file_bytes(path, *, uid, limit, private):
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        s = os.fstat(fd)
        if (not stat.S_ISREG(s.st_mode) or s.st_uid != uid or s.st_nlink != 1
                or s.st_mode & (0o077 if private else 0o022)
                or not 1 <= s.st_size <= limit):
            raise PermissionError("preview_material_permissions")
        data = os.pread(fd, limit + 1, 0)
        end = os.fstat(fd)
        if len(data) != s.st_size or (end.st_size, end.st_ctime_ns, end.st_mtime_ns) != (
                s.st_size, s.st_ctime_ns, s.st_mtime_ns):
            raise PermissionError("preview_material_changed")
        return data
    finally:
        os.close(fd)


def _coordinates(spec):
    row = spec["request"]
    if type(row) is not dict or set(row) != set(PreparedRequest.__dataclass_fields__):
        raise ValueError("preview_invalid_request")
    if type(row["scope"]) is not dict or set(row["scope"]) != _SCOPE_FIELDS:
        raise ValueError("preview_invalid_request_scope")
    scope = EvaluatorScope(**row["scope"])
    request = PreparedRequest(**{**row, "scope": scope})
    coords = (spec["nonce"], request.request_sha256, spec["comparison_manifest_sha256"],
              request.evaluator_key_sha256)
    if (not all(_hex(x) for x in (*coords, spec["cohort_sha256"]))
            or request.request_sha256 != digest(["external-typed-outcome-request/1", asdict(scope),
                                                request.evaluator_key_sha256, request.evaluator_revision])):
        raise ValueError("preview_invalid_request_binding")
    return request, coords


def _authority(path, scope):
    # Protected public data, not receipt-supplied. Read again for revocation.
    try:
        row = _data_json(_file_bytes(path, uid=0, limit=8192, private=False))
        if (set(row) != {"format", "scope", "revision", "public_key", "expires_at", "eligible"}
                or row["format"] != "eva-preview-current-evaluator/1"
                or row["scope"] != asdict(scope) or row["eligible"] is not True
                or type(row["expires_at"]) is not int or not time.time() < row["expires_at"]):
            return None
        value = EvaluatorAuthority(bytes.fromhex(row["public_key"]), row["revision"], ROLE)
        return value if _authority_shape(value) else None
    except (OSError, ValueError, TypeError, KeyError):
        return None


def _expected_scope(outcome):
    return EvaluatorScope(outcome.owner, outcome.evaluated_parent, outcome.parent_pointer_epoch,
                          outcome.custody_recovery_era, outcome.custodian_trust_revision,
                          outcome.study_protocol_id, outcome.protocol_precommit,
                          outcome.evaluator_policy_sha256, outcome.plan_hash,
                          outcome.applicability_sha256, outcome.source_manifest_ref)


def _current_authority(path, expected):
    return _authority(path, _expected_scope(expected))


def _profile_pin(root, owner):
    root_stat, db_stat = root.lstat(), (root/"eva.sqlite").lstat()
    return _PreviewProfilePin(root, (root_stat.st_dev, root_stat.st_ino),
                              (db_stat.st_dev, db_stat.st_ino), owner)


def _read_scope(root, *, sealed_read_only=False):
    spec = _data_json(_file_bytes(root/"trial.json", uid=os.geteuid(), limit=131072, private=True))
    _trial_format(spec)
    request, coordinates = _coordinates(spec)
    ledger_path = root/"operator.sqlite"
    info = ledger_path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or
            info.st_nlink != 1 or info.st_mode & 0o077):
        raise PermissionError("preview_invalid_ledger_custody")
    return spec, request, coordinates, Ledger(ledger_path,sealed_read_only=sealed_read_only)


class _ReadOnlyCohort(Store):
    def __init__(self, db):
        self.db = db


@contextmanager
def _cohort(root, expected, *, filename="cohort.sqlite"):
    if filename not in {"cohort.sqlite","initial-cohort.sqlite","followup-cohort.sqlite"}:
        raise PermissionError("preview_undesignated_cohort")
    path = root/filename
    for suffix in ("-wal", "-shm", "-journal", ".recovery-required"):
        if os.path.lexists(str(path) + suffix):
            raise PermissionError("preview_unsealed_cohort")
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        here = os.fstat(fd)
        if (not stat.S_ISREG(here.st_mode) or here.st_uid != os.geteuid() or here.st_nlink != 1
                or here.st_mode & 0o277 or not 1 <= here.st_size <= 32 * 1024 * 1024):
            raise PermissionError("preview_unsealed_cohort")
        hashed = sha256()
        while block := os.read(fd, 65536):
            hashed.update(block)
        end = os.fstat(fd)
        if (hashed.hexdigest() != expected or
                (end.st_size,end.st_mtime_ns,end.st_ctime_ns) != (here.st_size,here.st_mtime_ns,here.st_ctime_ns)):
            raise PermissionError("preview_cohort_digest_mismatch")
        with closing(sqlite3.connect(f"file:/proc/self/fd/{fd}?mode=ro&immutable=1", uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA trusted_schema=OFF")
            conn.execute("PRAGMA query_only=ON")
            yield _ReadOnlyCohort(conn)
    finally:
        os.close(fd)


@contextmanager
def _prepared_warm(private, profile, *, authority_lookup, stopped_lookup=None, predecessor=None):
    """Call after live phase GO. Only the evaluator opens private material."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from warm_operator import _warm_operator_context

    spec, request, coords, ledger = _read_scope(private)
    resolve = lambda scope: authority_lookup(scope) if scope == request.scope else None
    authority = resolve(request.scope)
    if (authority is None or authority.revision != request.evaluator_revision
            or sha256(authority.public_key).hexdigest() != coords[3]):
        raise PermissionError("preview_no_current_evaluator")
    version=_trial_format(spec)
    if version==2:
        from first_trial_preparation import first_frozen_grant
        grant=first_frozen_grant(spec,request,predecessor=predecessor)
    elif version==3:
        if predecessor is not None:
            raise PermissionError("preview_research_trial_wrong_phase")
    else:
        if predecessor is not None:
            raise PermissionError("preview_followup_cannot_use_legacy_grant")
        row = spec["grant"]
        if type(row) is not dict or set(row) != set(StandingGrant.__dataclass_fields__) - {"forward_assay"}:
            raise ValueError("preview_invalid_frozen_grant")
        grant = StandingGrant(**{**row, "signature": bytes.fromhex(row["signature"]),
                                 "methods": tuple(row["methods"])})
    commitment = bytes.fromhex(spec["commitment_signature"])
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    Ed25519PublicKey.from_public_bytes(authority.public_key).verify(commitment,
        canonical(["eva-prospective-comparison-manifest/1", request.request_sha256, coords[2]]).encode("utf-8"))
    with ExitStack() as owned:
        def open_cohort():
            return owned.enter_context(_cohort(private,spec["cohort_sha256"]))
        options={}
        if version==3:
            from research_trial_preparation import read_closed_research_material
            from eva.learning.standing_method_review import ResearchStandingGrant, research_standing_claim
            pin,material,lease,cohort=read_closed_research_material(spec,request,authority,
                profile=profile,open_cohort=open_cohort,stopped_lookup=stopped_lookup)
            if spec["claim"] != research_standing_claim(request.scope.owner,material.custody):
                raise PermissionError("preview_research_trial_claim_changed")
            options["research_origin"]=material.origin
        else:
            pin=_profile_pin(profile,request.scope.owner)
            cohort=open_cohort()
        if resolve(request.scope)!=authority or (version==3 and stopped_lookup()!=lease):
            raise PermissionError("preview_no_current_evaluator")
        key = Ed25519PrivateKey.from_private_bytes(
            _file_bytes(private/"signer.ed25519", uid=os.geteuid(), limit=32, private=True))
        if key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw) != authority.public_key:
            raise PermissionError("preview_unrelated_signing_key")
        context = _warm_operator_context(request=request, nonce=coords[0], manifest=coords[2],
            commitment_signature=commitment, authority=authority, resolve_evaluator=resolve,
            signing_key=key, ledger=ledger,**options)
        if version==3:
            outer=spec["research_scope"]["statement"]
            grant=ResearchStandingGrant.freeze(outer["submission_key"],material.origin.wire,
                material.origin.pinned_submission_sha256,material.expires_at,material.groups,material.methods,
                material.custody,forward_assay=context,outer_json=material.outer_json,
                outer_signature=material.outer_signature,cohort_sha256=spec["cohort_sha256"])
        def verify_negative(store):
            from continuation_predecessor import verify_terminal
            if resolve(request.scope)!=authority:
                raise PermissionError("preview_measured_terminal_evaluator_revoked")
            if version==3:
                # The local and independent terminal refer to the same signed
                # outer review digest and observed proposal. Do not use a
                # first-trial fixture or pretend this was a v2 cohort.
                bound={"decision":grant.review_hash,"seal":grant.intent_key,
                       "intent":material.origin.pinned_submission_sha256}
            else:
                bound=spec["first_scope"]["statement"]
            verify_terminal(store,scope=request.scope,outer=bound,claim=spec["claim"],
                            disposition=ledger.read_nonadoption(coords))

        yield dict(pin=pin, grant=grant, context=context,
                   deadline=spec["deadline"], claim_key=spec["claim"], cohort=cohort,
                   **({"verified_negative":verify_negative} if version in {2,3} else {}))


def _applicability(path, binding, training, scope):
    try:
        data = _data_json(_file_bytes(path, uid=0, limit=4096, private=False))
        if set(data) != {"format", "proof", "expires_at"} or data["format"] != "eva-preview-later-task/1":
            return None
        proof = Applicability(**data["proof"])
        if (type(data["expires_at"]) is not int or time.time() >= data["expires_at"]
                or (proof.method_id, proof.plan_sha256, proof.method_applicability_sha256,
                    proof.task_scope_sha256, proof.training_sha256) != (
                    binding.method_id, binding.plan_hash, binding.applicability_sha256,
                    scope, digest(training.training))):
            return None
        return proof
    except (OSError, ValueError, TypeError, KeyError):
        return None
