"""Verify a scoped statement made by a trusted independent data custodian.

This verifies signed provenance, not the empirical truth of a statement,
universal novelty, a measurement, or permission to adopt. It is a host-only
adapter for QualifiedMethodAdmission. No default key or route is installed.
"""
from dataclasses import dataclass

from eva.kernel import canonical, digest
from eva.memory import METHOD_CUSTODY_RECOVERY_ERA
from eva.perception.file_access import Policy
from .method_lifecycle import _hex
from .qualified_method_admission import ScopeSeal, _official_recovery_era
from .shadow_admission import Source

DOMAIN = "eva-independent-source-custody/1"
DECLARATION = "independent_authorship_and_withheld_from_nomination_in_declared_scope"


@dataclass(frozen=True)
class Authority:
    """Current host-protected custodian identity. Never deserialized from evidence."""
    key: bytes
    revision: str


@dataclass(frozen=True)
class Attestation:
    """Transport for a detached, independently authored declaration."""
    statement: dict
    signature: bytes


def source_manifest_sha256(scope, witnesses):
    """Commit the authorized native Source/Policy records, not raw paths or labels."""
    if (type(scope) is not tuple or type(witnesses) is not tuple or not 2 <= len(witnesses) <= 8
            or len(scope) != 3 * len(witnesses) or not all(_hex(w) for w in witnesses)):
        raise ValueError("custody_invalid_source_manifest")
    rows = []
    for source, (((policy, monitor_revision), catalogue), bytes_count) in scope:
        if (type(source) is not Source or type(source.observation) is not str
                or not 1 <= len(source.observation) <= 64 or not _hex(source.sha256)
                or type(policy) is not Policy or type(policy.revision) is not int or policy.revision < 0
                or policy.recovery_disarmed is not False
                or type(catalogue) is not str or not 1 <= len(catalogue) <= 32000
                or type(bytes_count) is not int or not 0 < bytes_count <= 128000
                or monitor_revision is not None and (
                    type(monitor_revision) is not dict or set(monitor_revision) != {"revision"}
                    or type(monitor_revision["revision"]) is not int or monitor_revision["revision"] < 0)):
            raise ValueError("custody_invalid_source_manifest")
        rows.append([source.observation, source.sha256, policy.revision,
                     [str(p) for p in policy.denied], [str(p) for p in policy.on_demand],
                     monitor_revision, catalogue, bytes_count])
    return digest(["eva-independent-source-witness/1", rows, witnesses])


def verifier(store, *, current_authority):
    """Build a transaction-bound reader of a trusted host's authority.

    current_authority() must read current trust/permission in the same origin
    transaction and use a fresh immutable revision on each trust transition,
    including revoke/regrant. The trusted host/custodian defines scope and
    independence, and the model never controls either authority or signer.
    No default authority is shipped.
    """
    if not callable(current_authority):
        raise TypeError("custody_requires_protected_authority")

    def verify(study_protocol, witnesses, scope, evidence):
        if type(evidence) is not Attestation:
            return None
        if type(evidence.signature) is not bytes or len(evidence.signature) != 64:
            return None
        claim = evidence.statement
        if type(claim) is not dict or type(claim.get("applicability_sha256")) is not str:
            return None
        with store.transaction():
            authority = current_authority()
            if (type(authority) is not Authority or type(authority.key) is not bytes
                    or len(authority.key) != 32 or not _official_recovery_era(authority.revision)):
                return None
            if not _hex(study_protocol) or not _hex(claim["applicability_sha256"]):
                return None
            absent = object()
            try:
                marker = store.get("operational", METHOD_CUSTODY_RECOVERY_ERA, absent)
            except (ValueError, RecursionError):
                return None
            if marker is absent:
                era = None
            elif (type(marker) is dict and set(marker) == {"era", "_local_experience"}
                    and marker["_local_experience"] is True and _official_recovery_era(marker["era"])):
                era = marker["era"]
            else:
                return None
            owner, parent = store.identity()["id"], store.genome()["genome_id"]
            epoch = store.genome_pointer_epoch(owner, parent)
            if type(epoch) is not int or epoch < 0:
                return None
            try:
                sources = source_manifest_sha256(scope, witnesses)
            except (TypeError, ValueError, OverflowError):
                return None
            expected = {"type": DOMAIN, "assertion": DECLARATION, "owner": owner,
                        "incumbent_genome": parent, "incumbent_epoch": epoch,
                        "trust_revision": authority.revision, "custody_recovery_era": era,
                        "study_protocol_id": study_protocol,
                        "sources_sha256": sources,
                        "applicability_sha256": claim["applicability_sha256"]}
            # Only the exact bounded host-built schema is encoded or verified.
            # Missing/extra fields and bool/int substitutions do not pass.
            if (claim.keys() != expected.keys() or any(type(claim[k]) is not type(v) for k,v in expected.items())
                    or claim != expected):
                return None
            try:
                from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm
                from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
            except ImportError:
                return None  # No verify library -> no custody and no promotion.
            packet = canonical(expected).encode("utf-8")
            try:
                Ed25519PublicKey.from_public_bytes(authority.key).verify(evidence.signature, packet)
            except (InvalidSignature, UnsupportedAlgorithm, ValueError):
                return None
            # Include the pinned authority and exact signature in the proof
            # handle; changing or re-granting trust cannot keep a lease live.
            if current_authority() != authority or store.genome_pointer_epoch(owner, parent) != epoch:
                return None
            return ScopeSeal(expected["applicability_sha256"], study_protocol,
                             digest([expected, authority.key.hex(), evidence.signature.hex()]), era)
    return verify
