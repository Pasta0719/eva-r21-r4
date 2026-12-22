"""Read-only reconciliation of protected machine intent and cold source bytes.

Does not load private blind inputs, parse the profile DB, sign, spend, or issue
authority. Call only in the locked root supervisor after keyless preflight.
"""
from dataclasses import dataclass
from hashlib import sha256
import os
import time
from types import SimpleNamespace

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from cold_later_draft import later_documents
from cold_later_sources import _MAX_BYTES, _study_scope
from deployment_material import _SPEC_FIELDS, _authority, _coordinates, _data_json, _file_bytes
from eva.kernel import canonical, digest
from eva.learning.independent_source_custody import DECLARATION, DOMAIN
from eva.learning.method_assessment_policy import envelope
from eva.learning.method_lifecycle import _hex
from eva.learning.standing_method_review import CLAIM_PREFIX, StandingGrant
from eva.learning.typed_method_inheritance import SCOPE
from local_prospective_authorization import _DOMAIN, _later_scope, _preregister
from public_founder_material import admitted_public_family


@dataclass(frozen=True)
class VerifiedMachineLater:
    """Private host compare token, not a proof of measurement or live authority."""
    state_sha256: str
    later_scope_sha256: str
    blind_commitment: str


def machine_later_witness(later_scope_sha256, blind_commitment, study_scope, method_id):
    """Deterministic commitment to an independently scoped structural study."""
    values = (later_scope_sha256, blind_commitment, study_scope, method_id)
    if not all(map(_hex,values)):
        raise ValueError("preview_machine_later_witness_scope")
    return digest(["eva-preview-machine-later-witness/1",*values])


def _coordinates_for_later(capsule, cap_public, spec, verified_pending):
    keys={"format","request","attestation","later_scope_sha256","blind_commitment","later_manifest","later_files"}
    if (type(capsule) is not dict or set(capsule)!=keys or capsule["format"]!=_DOMAIN
            or type(spec) is not dict or set(spec)!=_SPEC_FIELDS
            or spec["format"]!="eva-preview-operator-trial/1"
            or type(cap_public) is not bytes or len(cap_public)!=32 or not any(cap_public)):
        raise PermissionError("preview_machine_later_scope_invalid")
    request, coordinates = _coordinates(spec)
    scope=request.scope
    frozen=capsule["request"]
    row=capsule["attestation"]
    grant=spec["grant"]
    if (type(frozen) is not dict or set(frozen)!={"format","owner","intent_key","plan_hash","group_description",
             "cohort_sha256","review_key","applicability_sha256","custodian_key_sha256","review_sha256",
             "initial_failed_plan","initial_cohort_sha256"} or frozen["format"]!="eva-preview-enrollment-draft/1"
            or type(row) is not dict or set(row)!={"statement","signature"}
            or type(grant) is not dict or set(grant)!=set(StandingGrant.__dataclass_fields__)-{"forward_assay"}):
        raise PermissionError("preview_machine_later_custody_shape")
    statement=row["statement"]
    want={"type":DOMAIN,"assertion":DECLARATION,"owner":scope.owner,"incumbent_genome":scope.evaluated_parent,
          "incumbent_epoch":scope.pointer_epoch,"trust_revision":scope.custodian_revision,
          "custody_recovery_era":None,"study_protocol_id":scope.study_protocol_id,
          "sources_sha256":statement["sources_sha256"],"applicability_sha256":scope.applicability_sha256}
    groups=frozen["group_description"]
    if (type(statement) is not dict or canonical(want)!=canonical(statement)
            or scope.recovery_era is not None or not _hex(statement["sources_sha256"])
            or not all(map(_hex,(frozen["initial_failed_plan"],frozen["initial_cohort_sha256"])))
            or frozen["plan_hash"]==frozen["initial_failed_plan"]
            or frozen["custodian_key_sha256"]!=sha256(cap_public).hexdigest()
            or (frozen["owner"],frozen["plan_hash"],frozen["applicability_sha256"],frozen["cohort_sha256"]) !=
                (scope.owner,scope.plan_sha256,scope.applicability_sha256,spec["cohort_sha256"])
            or (grant["review_key"],grant["review_hash"],grant["intent_key"],grant["plan_hash"]) !=
                (frozen["review_key"],frozen["review_sha256"],frozen["intent_key"],frozen["plan_hash"])
            or set(groups)!={"groups","methods"} or grant["groups_json"]!=canonical(groups["groups"])
            or grant["methods"]!=groups["methods"] or grant["statement_json"]!=canonical(statement)
            or grant["signature"]!=row["signature"] or type(grant["expires_at"]) is not int
            or not time.time()<grant["expires_at"]<2**63
            or scope.source_manifest_ref!=digest([statement,cap_public.hex(),row["signature"]])
            or spec["claim"]!=CLAIM_PREFIX+digest([scope.owner,statement["sources_sha256"]])):
        raise PermissionError("preview_machine_later_custody_or_trial_changed")
    Ed25519PublicKey.from_public_bytes(cap_public).verify(bytes.fromhex(row["signature"]),
                                                        canonical(statement).encode())
    pending=verified_pending
    review={"review_key":frozen["review_key"],"review_sha256":frozen["review_sha256"]}
    if ((pending["owner"],pending["parent"],pending["epoch"],pending["trust_revision"]) !=
            (scope.owner,scope.evaluated_parent,scope.pointer_epoch,scope.custodian_revision)
            or pending["adopted_recipe_method_ids"]!=groups["methods"]):
        raise PermissionError("preview_machine_later_pending_scope_changed")
    live=[item for item in pending["items"] if
          item["intent_key"]==grant["intent_key"] and item["plan_sha256"]==grant["plan_hash"]
          and review in item["eligible_reviews"]]
    if len(live)!=1:
        raise PermissionError("preview_machine_later_pending_review_changed")
    item=live[0]
    family=admitted_public_family(scope.owner,item.get("visible_training_sha256"))
    if (family not in {"absolute_sum","absolute_median"} or not _hex(item["intent_sha256"])
            or envelope(protocol_id=scope.study_protocol_id,intent_hash=item["intent_sha256"],
                        plan_hash=scope.plan_sha256,applicability_hash=scope.applicability_sha256,wall_s=60)
                !=scope.protocol_precommit):
        raise PermissionError("preview_machine_later_intent_or_family_changed")
    files={name: body.encode("utf-8") for name,body in capsule["later_files"].items()}
    pack={"format":"eva-preview-cohort-created/1","cohort_sha256":spec["cohort_sha256"],"groups":groups["groups"]}
    later_scope=_later_scope(pending,item,review,family,pack,capsule["later_manifest"],files)
    blind=capsule["blind_commitment"]
    if later_scope!=capsule["later_scope_sha256"] or _preregister(later_scope,blind)!=scope.applicability_sha256:
        raise PermissionError("preview_machine_later_precommit_changed")
    study_scope=_study_scope(SimpleNamespace(owner=scope.owner,evaluated_parent=scope.evaluated_parent,
        parent_pointer_epoch=scope.pointer_epoch,study_protocol_id=scope.study_protocol_id,
        protocol_precommit=scope.protocol_precommit,intent_hash=item["intent_sha256"],
        plan_hash=scope.plan_sha256,applicability_sha256=scope.applicability_sha256,
        comparison_evidence_manifest_sha256=coordinates[2]))
    return request, coordinates, later_scope, blind, study_scope, files


def verify_machine_later(cfg, *, spec, verified_pending, expected=None, continuation=None):
    """Check sealed later sources against the protected prospective authorization.

    verified_pending is from authenticated pending mode *before* warm mutates
    the profile, never from CLI or the user. Use the same report immediately
    before cold, with expected set to the redacted warm token.
    """
    if os.getuid()!=0 or os.geteuid()!=0 or (expected is not None and type(expected) is not VerifiedMachineLater):
        raise PermissionError("preview_machine_later_supervisor_required")
    from eva.perception.file_access import _linux_mounts
    from wsl_preview import _trusted_path

    try:
        private=cfg["state"]/"machine-custody" if continuation is None else continuation.custody
        _trusted_path(private,private=True,directory=True)
        raw=_file_bytes(private/"prospective.json",uid=0,limit=131072,private=True)
        custody=cfg["trust"]/"custodian.pub"
        _trusted_path(custody)
        public=_file_bytes(custody,uid=0,limit=32,private=False)
        capsule=_data_json(raw)
        from deployment_material import _trial_format
        initial_raw=None
        v2=_trial_format(spec)==2
        if v2:
            from first_evaluator_enrollment import FORMAT
            from first_later_coordinates import reconcile
            fields={"format","request","attestation","first_scope","later_scope_sha256",
                    "blind_commitment","later_manifest","later_files"}
            if type(capsule) is not dict or capsule.keys()!=fields or capsule["format"]!=FORMAT:
                raise PermissionError("preview_machine_first_capsule_mismatch")
            initial_path=(cfg["private"]/"initial" if continuation is None else continuation.initial)/"initial-first.json"
            initial_raw=_file_bytes(initial_path,uid=cfg["evaluator_uid"],limit=131072,private=True)
            groups=spec["grant"]
            if (type(groups) is not dict or type(capsule["later_files"]) is not dict
                    or type(capsule["request"]) is not dict):
                raise PermissionError("preview_machine_first_sources_mismatch")
            import json
            description={"groups":json.loads(groups["groups_json"]),"methods":groups["methods"]}
            if description!=capsule["request"]["group_description"]:
                raise PermissionError("preview_machine_first_groups_changed")
            request, coords, later_scope, blind, study, files=reconcile(
                spec,verified_pending,_data_json(initial_raw),public,signed_scope=capsule["first_scope"],
                signed_custody=capsule["attestation"],groups_json=canonical(description),
                later_manifest=capsule["later_manifest"],
                later_files={name:body.encode("utf-8") for name,body in capsule["later_files"].items()},
                later_scope_sha256=capsule["later_scope_sha256"],blind_commitment=capsule["blind_commitment"],
                **({"predecessor":continuation.predecessor} if continuation is not None else {}))
        else:
            if continuation is not None:
                raise PermissionError("preview_followup_requires_first_scope")
            request, coords, later_scope, blind, study, files=_coordinates_for_later(
                capsule,public,spec,verified_pending)
        scope=request.scope
        authority=cfg["trust"]/"current-evaluator.json"
        _trusted_path(authority)
        current=_authority(authority,scope)
        authority_raw=_file_bytes(authority,uid=0,limit=8192,private=False)
        if (current is None or current.revision!=request.evaluator_revision
                or sha256(current.public_key).hexdigest()!=request.evaluator_key_sha256
                or current.public_key==public or current.revision==scope.custodian_revision):
            raise PermissionError("preview_machine_later_evaluator_not_current")
        Ed25519PublicKey.from_public_bytes(current.public_key).verify(bytes.fromhex(spec["commitment_signature"]),
            canonical(["eva-prospective-comparison-manifest/1",coords[1],coords[2]]).encode())
        directory=cfg["trust"]/"later-sources"
        _trusted_path(directory,directory=True)
        _linux_mounts(directory)
        def read(path, limit):
            _trusted_path(path)
            if path.lstat().st_mode & 0o444 != 0o444:
                raise PermissionError("preview_machine_later_source_unreadable")
            return _file_bytes(path,uid=0,limit=limit,private=False)
        if {p.name for p in directory.iterdir()} != set(files)|{"sources.json"}:
            raise PermissionError("preview_machine_later_inventory_changed")
        if any(read(directory/name,_MAX_BYTES)!=content for name,content in files.items()):
            raise PermissionError("preview_machine_later_bytes_not_precommitted")
        manifest=read(directory/"sources.json",8192)
        proof=read(cfg["trust"]/"later-task.json",4096)
        expiry=_data_json(manifest)["expires_at"]
        method=digest([SCOPE,scope.plan_sha256,scope.applicability_sha256])
        witness=machine_later_witness(later_scope,blind,study,method)
        wanted=later_documents(study,method,scope.applicability_sha256, scope.plan_sha256,expiry,witness,files)
        if canonical(wanted).encode()!=canonical([_data_json(manifest),_data_json(proof)]).encode():
            raise PermissionError("preview_machine_later_proof_not_precommitted")
        if (_file_bytes(authority,uid=0,limit=8192,private=False)!=authority_raw
                or _authority(authority,scope)!=current
                or _file_bytes(private/"prospective.json",uid=0,limit=131072,private=True)!=raw
                or (v2 and _file_bytes(initial_path,uid=cfg["evaluator_uid"],limit=131072,private=True)!=initial_raw)):
            raise PermissionError("preview_machine_later_authority_changed_during_check")
        token=VerifiedMachineLater(digest(["eva-preview-machine-later-check/1",
            sha256(raw).hexdigest(),sha256(authority_raw).hexdigest(),
            sha256(manifest).hexdigest(),sha256(proof).hexdigest(),spec,
            *([sha256(initial_raw).hexdigest()] if v2 else [])]),later_scope,blind)
        if expected is not None and token!=expected:
            raise PermissionError("preview_machine_later_changed_since_warm")
        return token
    except (InvalidSignature,ValueError,KeyError,TypeError,AttributeError) as exc:
        raise PermissionError("preview_machine_later_refused") from exc
