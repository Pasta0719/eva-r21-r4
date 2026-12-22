"""Operator-only immutable proof handoff for a single disposable preview."""
from dataclasses import asdict
from hashlib import sha256
import json
import os
import stat
import time

from eva.kernel import canonical, digest
from .independent_method_outcome_receipt import (
    ExpectedOutcome, MAX_RECEIPT_BYTES, _expected_shape,
    _verify_signed_statement,
)
from .method_lifecycle import _hex
from .retained_install_proof import ProtectedInstall, _retained_startup
from .typed_method_inheritance import PromotionSeal, _InstallLink, SCOPE, _seal

_NAME = "retained-install.json"
_MAX_BYTES = MAX_RECEIPT_BYTES * 2 + 8192
_FORMAT = "eva-preview-retained-install/1"


def _body(entry):
    if type(entry) is not ProtectedInstall or not _expected_shape(entry.expected):
        raise ValueError("invalid retained snapshot")
    link, expected, raw, signature = entry.link, entry.expected, entry.raw, entry.signature
    if type(link) is not _InstallLink:
        raise ValueError("invalid retained install link")
    seal = _seal(link.seal)
    if (not _hex(link.installed_child) or link.installed_child == link.evaluated_parent
            or link.method_id != digest([SCOPE, seal.plan_hash, seal.applicability_sha256])
            or type(link.parent_epoch) is not int
            or (link.owner, link.evaluated_parent, link.parent_epoch, link.admission_epoch,
                seal.plan_hash, seal.intent_hash, seal.applicability_sha256, seal.protocol_ref,
                seal.evidence_sha256) != (
                    expected.owner, expected.evaluated_parent, expected.parent_pointer_epoch,
                    expected.local_admission_epoch, expected.plan_hash, expected.intent_hash,
                    expected.applicability_sha256, expected.protocol_precommit,
                    expected.measurement_sha256)
            or type(raw) is not bytes or not 1 <= len(raw) <= MAX_RECEIPT_BYTES
            or type(signature) is not bytes or len(signature) != 64
            or seal.proof_ref != digest([raw.hex(),signature.hex()])):
        raise ValueError("retained snapshot does not bind exact child")
    return canonical({"format":_FORMAT, "link":asdict(link), "expected":asdict(expected),
                      "raw":raw.hex(), "signature":signature.hex()}).encode()


def _operator_root(fd, *, writer=False):
    # The trusted launcher owns provisioning, ancestor custody, mount policy,
    # identity separation, and freshness. The candidate must never get this FD.
    info = os.fstat(fd)
    if (not stat.S_ISDIR(info.st_mode) or info.st_mode & 0o077
            or (writer and info.st_uid != os.geteuid())):
        raise PermissionError("protected operator root required")


def _store_retained(fd, entry, *, current_evaluator, corroborate_committed):
    """Persist only after operator independently observed the committed child."""
    _operator_root(fd, writer=True)
    payload = _body(entry)
    statement = json.loads(entry.raw)
    authority = current_evaluator(entry.expected)
    issued, expires = statement["issued_at"], statement["expires_at"]
    if (not _verify_signed_statement(entry.raw, entry.signature, entry.expected, authority,
                                     issued, expires)
            or not issued <= time.time() < expires
            or corroborate_committed(entry.link, entry.expected) is not True
            or current_evaluator(entry.expected) != authority
            or not issued <= time.time() < expires):
        raise PermissionError("operator has no current corroborated install")
    # Never overwrite the protected proof. No external publication or pin
    # issuance may occur before the local committed install was corroborated.
    flags = os.O_WRONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_CREAT | os.O_EXCL
    out = os.open(_NAME, flags, 0o600, dir_fd=fd)
    with os.fdopen(out, "wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.fsync(fd)
    return sha256(payload).hexdigest()


def _load_retained(fd, pinned_sha256):
    """Read once before start. Pin comes from the protected host, not EVA DB."""
    _operator_root(fd)
    if not _hex(pinned_sha256):
        raise ValueError("missing protected install pin")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK
    source = os.open(_NAME, flags, dir_fd=fd)
    with os.fdopen(source, "rb") as stream:
        info = os.fstat(stream.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077
                or info.st_uid != os.fstat(fd).st_uid or info.st_nlink != 1
                or not 1 <= info.st_size <= _MAX_BYTES):
            raise PermissionError("unsafe protected snapshot file")
        payload = stream.read(_MAX_BYTES + 1)
    return _decode_retained(payload, pinned_sha256)


def _load_supervised_retained_file(fd, pinned_sha256, *, operator_uid):
    """Read only the exact signed file; never inherit the evaluator directory."""
    import fcntl

    if (type(fd) is not int or fd <= 2 or type(operator_uid) is not int
            or operator_uid <= 0 or not _hex(pinned_sha256)
            or fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE != os.O_RDONLY):
        raise PermissionError("read-only retained file required")
    before = os.fstat(fd)
    if (not stat.S_ISREG(before.st_mode) or before.st_uid != operator_uid
            or before.st_mode & 0o077 or before.st_nlink != 1
            or not 1 <= before.st_size <= _MAX_BYTES):
        raise PermissionError("unsafe supervised retained file")
    payload = os.pread(fd, _MAX_BYTES + 1, 0)
    after = os.fstat(fd)
    if len(payload) != before.st_size or (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise PermissionError("supervised retained file changed")
    return _decode_retained(payload, pinned_sha256)


def _decode_retained(payload, pinned_sha256):
    if len(payload) > _MAX_BYTES or sha256(payload).hexdigest() != pinned_sha256:
        raise PermissionError("protected install pin mismatch")
    record = json.loads(payload)
    if type(record) is not dict or set(record) != {"format","link","expected","raw","signature"} or record["format"] != _FORMAT:
        raise ValueError("invalid retained snapshot")
    link = record["link"]
    entry = ProtectedInstall(_InstallLink(**{**link, "seal":PromotionSeal(**link["seal"])}),
                             ExpectedOutcome(**record["expected"]),
                             bytes.fromhex(record["raw"]), bytes.fromhex(record["signature"]))
    if _body(entry) != payload:
        raise ValueError("noncanonical retained snapshot")
    return entry


def _snapshot_startup(fd, pinned_sha256, *, current_evaluator, verify_applicability):
    entry = _load_retained(fd, pinned_sha256)
    return _retained_startup(protected_lookup=lambda ref: entry if ref == entry.link.seal.proof_ref else None,
                             current_evaluator=current_evaluator,
                             verify_applicability=verify_applicability)
