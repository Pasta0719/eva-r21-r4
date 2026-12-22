"""Read-only verification of externally issued, role-separated outcome receipts.

This module never signs, promotes, evaluates, installs, resolves task
applicability, or accepts an application/model-controlled authority.
"""
from dataclasses import asdict, dataclass, fields
import hashlib
import json
from sqlite3 import Error as SQLiteError
import time

from eva.kernel import canonical, digest
from eva.memory import METHOD_CUSTODY_RECOVERY_ERA, Store
from . import proposal_methods
from .local_custodian_trust import current_local_custodian
from .method_lifecycle import _hex
from .qualified_method_admission import _official_recovery_era
from .typed_method_inheritance import _live

MAX_RECEIPT_BYTES = 8192


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("method_outcome_receipt_duplicate_key")
        result[key] = value
    return result


def _reject_constant(_):
    raise ValueError("method_outcome_receipt_non_json_constant")


def _decode_wire(raw):
    if type(raw) is not bytes or not 1 <= len(raw) <= MAX_RECEIPT_BYTES:
        return None
    try:
        result = json.loads(raw.decode("utf-8","strict"), object_pairs_hook=_unique_object,
                            parse_constant=_reject_constant)
        if type(result) is not dict or canonical(result).encode("utf-8","strict") != raw:
            return None
        return result
    except (UnicodeError, ValueError, TypeError, OverflowError, RecursionError):
        return None


# Distinct from eva-independent-source-custody/1, including signer role.
DOMAIN = "eva-independent-typed-method-outcome/1"
ROLE = "independent_typed_method_outcome_evaluator"
DECISION = "authorize_exact_typed_method"
MAX_LIFETIME_SECONDS = 24 * 60 * 60


@dataclass(frozen=True)
class EvaluatorAuthority:
    """Current live trusted host authority; never reconstructed from wire."""
    public_key: bytes
    revision: str
    role: str


@dataclass(frozen=True)
class ExpectedOutcome:
    """Exact frozen host evidence supplied by a trusted independent adapter.

    The verifier does not build this from the receipt, assert a favorable
    outcome, or look up/promote a locally written result by its hash.
    """
    owner: str
    evaluated_parent: str
    parent_pointer_epoch: int
    custody_recovery_era: str | None
    source_manifest_ref: str
    custodian_trust_revision: str
    local_admission_epoch: str
    study_protocol_id: str
    assessment_protocol_id: str
    protocol_precommit: str
    intent_hash: str
    plan_hash: str
    applicability_sha256: str
    frozen_measurement_binding_sha256: str
    measurement_sha256: str
    evaluator_policy_sha256: str
    comparison_evidence_manifest_sha256: str


@dataclass(frozen=True)
class VerifiedReceipt:
    """Verification metadata only; not a promotion seal or opaque CAS ticket."""
    signed_receipt_sha256: str
    evaluator_key_sha256: str
    evaluator_revision: str
    expires_at: int


def _expected_shape(expected):
    if type(expected) is not ExpectedOutcome:
        return False
    for field in fields(expected):
        key, value = field.name, getattr(expected, field.name)
        if key in ("owner","custodian_trust_revision","local_admission_epoch"):
            valid = _official_recovery_era(value)
        elif key == "custody_recovery_era":
            valid = value is None or _official_recovery_era(value)
        elif key == "parent_pointer_epoch":
            valid = type(value) is int and 0 <= value < 2**63
        else:
            valid = _hex(value)
        if not valid:
            return False
    return True


def _authority_shape(authority):
    return (type(authority) is EvaluatorAuthority and type(authority.role) is str and authority.role == ROLE
            and type(authority.public_key) is bytes
            and len(authority.public_key) == 32 and _official_recovery_era(authority.revision))


def _scope_now(store, expected):
    state, _ = _live(store)
    if state != (expected.owner, expected.evaluated_parent,
                 expected.parent_pointer_epoch, expected.local_admission_epoch):
        return None
    return _custody_now(store, expected)


def _custody_now(store, expected):
    absent = object()
    marker = store.get("operational",METHOD_CUSTODY_RECOVERY_ERA,absent)
    if marker is absent:
        recovery = None
    elif (type(marker) is dict and set(marker) == {"_local_experience","era"}
          and marker["_local_experience"] is True and _official_recovery_era(marker["era"])):
        recovery = marker["era"]
    else:
        return None
    if recovery != expected.custody_recovery_era:
        return None
    custodian = current_local_custodian(store)
    if not custodian or custodian.revision != expected.custodian_trust_revision:
        return None
    return custodian


def _valid_window(issued, expires):
    return (type(issued) is int and type(expires) is int
            and 0 <= issued < expires < 2**63
            and 0 < expires-issued <= MAX_LIFETIME_SECONDS)


def _statement_bytes(expected, authority, issued, expires):
    """Shared encoding only; grants no authority and never sees private keys."""
    if not _expected_shape(expected) or not _authority_shape(authority) or not _valid_window(issued, expires):
        raise ValueError("method_outcome_receipt_statement_invalid")
    target = {**asdict(expected),"type":DOMAIN,"decision":DECISION,"evaluator_role":ROLE,
              "evaluator_revision":authority.revision,"issued_at":issued,"expires_at":expires}
    raw = canonical(target).encode("utf-8")
    if not 1 <= len(raw) <= MAX_RECEIPT_BYTES:
        raise ValueError("method_outcome_receipt_statement_size")
    return raw


def _verify_signed_statement(raw, signature, expected, authority, issued, expires):
    """Check the signed statement only. Never authorizes current or installed use.

    The caller must validate temporal scope, live authority and store state
    before and after calling this primitive.
    """
    if _statement_bytes(expected, authority, issued, expires) != raw:
        return False
    from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    try:
        Ed25519PublicKey.from_public_bytes(authority.public_key).verify(signature,raw)
    except (InvalidSignature,UnsupportedAlgorithm):
        return False
    return True


def verify_external_receipt(store, raw, signature, *, expected, selected_plan, current_evaluator):
    """Authenticate bytes only against live protected host facts.

    current_evaluator() is a trusted synchronous, read-only authority
    provisioned externally under the current origin transaction; no default
    authority and no signing operation exist here. This is pending-state
    verification, not historical installed-receipt verification.
    """
    return _verify_receipt(store,raw,signature,expected=expected,selected_plan=selected_plan,
                           current_evaluator=current_evaluator,scope_check=_scope_now)


def _verify_retained_install_receipt(store, raw, signature, *, expected, selected_plan,
                                     current_evaluator, original_parent):
    """Authenticate retained bytes, not lineage or permission to execute.

    The host must retrieve the original ExpectedOutcome from protected
    storage. Call only when the caller independently verifies the exact
    parent/child install link. Never use this as pending authorization.
    """
    if type(expected) is not ExpectedOutcome or expected.evaluated_parent != original_parent:
        return None

    def retained_scope(origin, binding):
        state, _ = _live(origin)
        if (state[0] != binding.owner or state[3] != binding.local_admission_epoch
                or state[1] == binding.evaluated_parent):
            return None
        return _custody_now(origin,binding)

    if not isinstance(store,Store):
        return None
    try:
        with store.transaction():
            start = _live(store)[0]
            verified = _verify_receipt(store,raw,signature,expected=expected,
                                      selected_plan=selected_plan,current_evaluator=current_evaluator,
                                      scope_check=retained_scope)
            return verified if _live(store)[0] == start else None
    except (ValueError,TypeError,AttributeError,KeyError,OverflowError,RuntimeError,SQLiteError):
        return None


def _verify_receipt(store, raw, signature, *, expected, selected_plan, current_evaluator, scope_check):
    if (not isinstance(store,Store) or not callable(current_evaluator)
            or type(signature) is not bytes or len(signature) != 64):
        return None
    try:
        if not _expected_shape(expected):
            return None
        proposal_methods._decode(selected_plan,proposal_methods.STAGE_ROLES)
        if digest(selected_plan) != expected.plan_hash:
            return None
        statement = _decode_wire(raw)
        if statement is None:
            return None
        issued, expires = statement.get("issued_at"), statement.get("expires_at")
        if not _valid_window(issued, expires):
            return None
        with store.transaction():
            custodian = scope_check(store,expected)
            authority = current_evaluator()
            if (custodian is None or not _authority_shape(authority)
                    or custodian.key == authority.public_key or custodian.revision == authority.revision):
                return None
            if (not issued <= time.time() < expires
                    or not _verify_signed_statement(raw,signature,expected,authority,issued,expires)):
                return None
            if current_evaluator()!=authority or scope_check(store,expected)!=custodian or not issued <= time.time() < expires:
                return None
            return VerifiedReceipt(digest([raw.hex(),signature.hex()]),hashlib.sha256(authority.public_key).hexdigest(),
                                   authority.revision,expires)
    except (ImportError,ValueError,TypeError,AttributeError,KeyError,OverflowError,RuntimeError,SQLiteError):
        return None
