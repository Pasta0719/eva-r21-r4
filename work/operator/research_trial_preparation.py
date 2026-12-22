"""Protected research trial material. Decoding never provisions or spends a trial."""
from contextlib import closing
from dataclasses import dataclass
import json
import os
import sqlite3
import time

from eva.kernel import canonical, digest
from eva.learning.external_outcome_request import scoped_research_manifest
from eva.learning.forward_assay_witness import _ScopedResearchOrigin
from eva.learning.independent_source_custody import Attestation, Authority, DECLARATION, DOMAIN
from eva.learning.local_custodian_trust import current_local_custodian
from eva.learning.initial_method_observation import _cases
from eva.learning.method_lifecycle import _hex
from eva.learning.qualified_method_admission import _official_recovery_era
from eva.learning.research_submission import PREFIX, read_pending, coordinates
from eva.learning.standing_method_review import research_standing_claim

FORMAT = "eva-preview-operator-trial/3"
OUTER = "eva-preview-scoped-research-standing/1"

_FIELDS = {"statement_json", "signature", "groups_json"}
_OUTER_FIELDS = {"format", "request_sha256", "submission_key", "submission_sha256",
                 "base_comparison_sha256", "cohort_sha256", "expires_at", "nonce"}


@dataclass(frozen=True)
class ResearchTrialMaterial:
    origin: _ScopedResearchOrigin
    groups: tuple
    methods: tuple
    custody: Attestation
    outer_json: str
    outer_signature: bytes
    expires_at: int


def _canonical_object(raw, limit, kind):
    if type(raw) is not str or not 1 <= len(raw) <= limit or len(raw.encode()) > limit:
        raise PermissionError("preview_research_material_bounds")
    value = json.loads(raw)
    if type(value) is not kind or canonical(value) != raw:
        raise PermissionError("preview_research_noncanonical_material")
    return value


def _signature(raw):
    if type(raw) is not str or len(raw) != 128:
        raise PermissionError("preview_research_invalid_signature_encoding")
    value = bytes.fromhex(raw)
    if value.hex() != raw:
        raise PermissionError("preview_research_invalid_signature_encoding")
    return value


def checked_outer_coordinates(spec, request):
    """Bind the same v3 coordinates before and after execution, without opening SQLite.

    The return value is decoded, not authenticated: the caller must verify
    the detached signature using trusted custody and prove its own phase.
    """
    if type(spec) is not dict or spec.get("format") != FORMAT:
        raise PermissionError("preview_research_trial_wrong_phase")
    detached = spec.get("research_scope")
    if (type(detached) is not dict or detached.keys() != {"statement","signature"}
            or type(detached["statement"]) is not dict):
        raise PermissionError("preview_research_material_shape")
    outer = dict(detached["statement"])
    if outer.keys() != _OUTER_FIELDS or outer["format"] != OUTER:
        raise PermissionError("preview_research_outer_shape")
    key = outer["submission_key"]
    if (type(key) is not str or not key.startswith(PREFIX) or not _hex(key[len(PREFIX):])
            or not all(_hex(outer[name]) for name in ("request_sha256","submission_sha256",
                                                     "base_comparison_sha256","cohort_sha256","nonce"))
            or outer["nonce"] != spec.get("nonce")
            or outer["request_sha256"] != request.request_sha256
            or outer["cohort_sha256"] != spec.get("cohort_sha256")
            or type(outer["expires_at"]) is not int or time.time() >= outer["expires_at"]):
        raise PermissionError("preview_research_outer_coordinates")
    compound = scoped_research_manifest(request,pinned_submission_sha256=outer["submission_sha256"],
                                      comparison_manifest_sha256=outer["base_comparison_sha256"])
    if compound != spec.get("comparison_manifest_sha256"):
        raise PermissionError("preview_research_comparison_changed")
    return outer, _signature(detached["signature"])


def authenticate_research_parent(spec, request, custodian):
    """Verify v3 custody against the original parent scope, not a live head.

    The caller must supply independently pinned current custody and prove the
    appropriate SQLite/ledger phase. No profile, private corpus or key is opened
    and nothing is reserved here. This does not prove installation of a child.
    """
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    outer, outer_signature = checked_outer_coordinates(spec, request)
    row = spec.get("grant")
    scope = request.scope
    if (type(row) is not dict or row.keys() != _FIELDS or type(custodian) is not Authority
            or type(custodian.key) is not bytes or len(custodian.key) != 32
            or not _official_recovery_era(custodian.revision)
            or custodian.revision != scope.custodian_revision):
        raise PermissionError("preview_research_material_shape")
    outer_json = canonical(outer)
    statement = _canonical_object(row["statement_json"], 8192, dict)
    custody_signature = _signature(row["signature"])
    sources_sha256 = statement.get("sources_sha256")
    wanted = {"type": DOMAIN, "assertion": DECLARATION, "owner": scope.owner,
              "incumbent_genome": scope.evaluated_parent, "incumbent_epoch": scope.pointer_epoch,
              "trust_revision": scope.custodian_revision, "custody_recovery_era": scope.recovery_era,
              "study_protocol_id": scope.study_protocol_id, "sources_sha256": sources_sha256,
              "applicability_sha256": scope.applicability_sha256}
    if (not _hex(sources_sha256) or canonical(wanted) != row["statement_json"]
            or scope.source_manifest_ref != digest([wanted, custodian.key.hex(), custody_signature.hex()])):
        raise PermissionError("preview_research_parent_custody_changed")
    public_key = Ed25519PublicKey.from_public_bytes(custodian.key)
    try:
        public_key.verify(outer_signature, outer_json.encode())
        public_key.verify(custody_signature, row["statement_json"].encode())
    except InvalidSignature as exc:
        raise PermissionError("preview_research_custody_signature") from exc
    return outer, outer_json, outer_signature, Attestation(statement, custody_signature)


def authenticated_publication_coordinates(spec, request, pinned_custodian, store):
    """Resolve only claim/review, within the protected closed-profile transaction.

    The caller must hold the stopped-profile lease and pass the already pinned
    custodian; the database cannot establish custodian authority by itself.
    This does not check the installed child or permit any publication.
    """
    if current_local_custodian(store) != pinned_custodian:
        raise PermissionError("preview_research_publication_custodian_changed")
    outer, _, _, custody = authenticate_research_parent(spec, request, pinned_custodian)
    claim = research_standing_claim(request.scope.owner, custody)
    if spec.get("claim") != claim:
        raise PermissionError("preview_research_publication_claim_changed")
    return claim, digest(outer)


def publish_stopped_research(*, spec, request, pinned_custodian, ledger, coordinates,
                             warm_fd, retained_fd, pinned_file, stopped_lease,
                             current_evaluator):
    """Protected v3 publisher; no independent claim is accepted from EVA."""
    from cold_operator import _publish_stopped
    from deployment_material import _expected_scope
    if not callable(stopped_lease) or stopped_lease() is not True:
        raise PermissionError("preview_research_stop_lease_required")
    outer, _, _, custody = authenticate_research_parent(spec, request, pinned_custodian)
    claim, review = research_standing_claim(request.scope.owner, custody), digest(outer)
    if spec.get("claim") != claim:
        raise PermissionError("preview_research_publication_claim_changed")
    if coordinates != (spec["nonce"], request.request_sha256, spec["comparison_manifest_sha256"],
                       request.evaluator_key_sha256):
        raise PermissionError("preview_research_publication_ledger_coordinates_changed")

    def resolve(store, outcome):
        if (_expected_scope(outcome) != request.scope
                or outcome.intent_hash != outer["submission_sha256"]):
            raise PermissionError("preview_research_publication_outcome_changed")
        return authenticated_publication_coordinates(spec, request, pinned_custodian, store)

    return _publish_stopped(ledger=ledger, coordinates=coordinates, warm_fd=warm_fd,
                            retained_fd=retained_fd, pinned_file=pinned_file,
                            stopped_lease=stopped_lease, claim=claim, review=review,
                            current_evaluator=current_evaluator, resolve_coordinates=resolve)


def verified_research_material(spec, request, store, *, predecessor=None):
    """Verify exact, current stopped origin and signed scope before secret IO.

    This does not open any cohort, install authority, or authorize evaluation.
    The caller must separately validate the trusted evaluator commitment,
    then reread the sealed private cohort via the same custody validation as
    the draft; that check binds the source manifest, reference and methods.
    """
    if predecessor is not None:
        raise PermissionError("preview_research_trial_wrong_phase")
    scope = request.scope
    identity = store.self_state()
    if (identity["status"] != "ok" or identity["identity"]["id"] != scope.owner
            or identity["genome"]["genome_id"] != scope.evaluated_parent
            or store.genome_pointer_epoch(scope.owner,scope.evaluated_parent) != scope.pointer_epoch):
        raise PermissionError("preview_research_origin_state_changed")
    custodian = current_local_custodian(store)
    if custodian is None or custodian.revision != scope.custodian_revision:
        raise PermissionError("preview_research_custodian_changed")
    outer, outer_json, outer_signature, custody = authenticate_research_parent(spec, request, custodian)
    key = outer["submission_key"]
    row = spec["grant"]
    raw = read_pending(store,key)
    if raw is None or coordinates(raw,owner=scope.owner,parent=scope.evaluated_parent,
            epoch=scope.pointer_epoch,plan_sha256=scope.plan_sha256) != outer["submission_sha256"]:
        raise PermissionError("preview_research_submission_changed")
    _canonical_object(row["groups_json"],65536,dict)
    groups, methods = _cases(row["groups_json"])
    return ResearchTrialMaterial(_ScopedResearchOrigin(raw,outer["submission_sha256"],
        outer["base_comparison_sha256"]),tuple(groups),tuple(methods),custody,
        outer_json,outer_signature,outer["expires_at"])


def verify_research_cohort(material, spec, request, role, store, cohort):
    """Rebuild the same independently witnessed scope as in the unsigned draft."""
    from enrollment_drafts import _unsigned_research_request

    outer = spec["research_scope"]["statement"]
    rebuilt = _unsigned_research_request(store,cohort,attestation=material.custody,evaluator=role,
        policy_sha256=request.scope.policy_sha256,
        independent_comparison_sha256=outer["base_comparison_sha256"],
        submission_key=outer["submission_key"],pinned_submission_sha256=outer["submission_sha256"],
        plan_hash=request.scope.plan_sha256,group_description=json.loads(spec["grant"]["groups_json"]),
        applicability_sha256=request.scope.applicability_sha256)
    if rebuilt != (request,spec["comparison_manifest_sha256"]):
        raise PermissionError("preview_research_rebuilt_scope_changed")


def read_closed_research_material(spec, request, role, *, profile, open_cohort, stopped_lookup,
                                 predecessor=None):
    """Read under root supervisor's exact stopped-profile lease."""
    from eva.learning.preview_commit_corroboration import _ClosedReadStore
    from eva.learning.preview_start import _PreviewProfilePin, _checked_path

    lease = stopped_lookup() if callable(stopped_lookup) else None
    pins={"profile_dev","profile_ino","database_dev","database_ino"}
    if (type(lease) is not dict or lease.keys()!=pins|{"format"}
            or lease["format"]!="eva-preview-warm-stopped/1"
            or any(type(lease[n]) is not int or lease[n]<0 for n in pins)):
        raise PermissionError("preview_research_stop_lease_required")
    pin = _PreviewProfilePin(profile,(lease["profile_dev"],lease["profile_ino"]),
                            (lease["database_dev"],lease["database_ino"]),request.scope.owner)
    path,_ = _checked_path(pin)

    def stamp(info):
        return (info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns)
    fd=os.open(path,os.O_RDONLY|os.O_CLOEXEC|os.O_NOFOLLOW|os.O_NONBLOCK)
    try:
        frozen=stamp(os.fstat(fd))
        if frozen[:2]!=pin.db_id or stamp(path.lstat())!=frozen or stopped_lookup()!=lease:
            raise PermissionError("preview_research_stopped_profile_changed")
        # Open exactly the verified inode (not a second pathname).
        with closing(sqlite3.connect(f"file:/proc/self/fd/{fd}?mode=ro&immutable=1",uri=True,timeout=0)) as db:
            db.row_factory=sqlite3.Row
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA query_only=ON")
            store=_ClosedReadStore(db)
            with store.transaction():
                material=verified_research_material(spec,request,store,predecessor=predecessor)
                claim=research_standing_claim(request.scope.owner,material.custody)
                if claim!=spec["claim"] or store.get("operational",claim) is not None:
                    raise PermissionError("preview_research_trial_existing_or_changed_claim")
                if stopped_lookup()!=lease or stamp(path.lstat())!=frozen:
                    raise PermissionError("preview_research_stopped_profile_changed")
                # Open private source bytes only after this exact stopped
                # origin, both custody signatures and claim are verified.
                cohort=open_cohort()
                verify_research_cohort(material,spec,request,role,store,cohort)
        _checked_path(pin)
        if stamp(os.fstat(fd))!=frozen or stamp(path.lstat())!=frozen or stopped_lookup()!=lease:
            raise PermissionError("preview_research_stopped_profile_changed")
    finally:
        os.close(fd)
    return pin,material,lease,cohort
