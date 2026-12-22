"""Stopped-profile corroboration. No keys, cohort access, or grants are issued here."""
from dataclasses import dataclass
import json

from eva.kernel import digest
from eva.learning.first_method_alternate_split import MeasuredFollowup
from eva.learning.method_lifecycle import _hex
from eva.learning.prospective_method_admission import RESULT_KIND, RESULT_PREFIX
from eva.learning.qualified_method_admission import QUALIFICATION
from eva.learning.standing_method_review import CLAIM_PREFIX, measured_nonadoptions


@dataclass(frozen=True)
class Predecessor:
    """Coordinates of an independently corroborated negative, never an outcome receipt."""
    round_number: int
    sourcepack: str
    decision: str
    terminal: str


def slot_binding(pending, previous):
    """Bind one evaluator reservation to an exact next selection and origin."""
    if (type(previous) is not Predecessor or type(pending) is not dict
            or pending.get("round") != previous.round_number
            or not all(_hex(pending.get(k)) for k in (
                "initial_sourcepack_sha256","review_sha256","plan_sha256"))):
        raise PermissionError("preview_followup_invalid_slot_binding")
    return digest(["eva-preview-protected-continuation-slot/1", previous.round_number,
                   previous.sourcepack,previous.decision,previous.terminal,
                   pending["initial_sourcepack_sha256"],pending["review_sha256"],
                   pending["plan_sha256"]])


def corroborate(store, choice, *, scope, outer, claim, disposition):
    """Join a pinned old signed trial, protected ledger and exact local rows.

    Caller authenticates outer/scope and retrieves disposition using the old
    ledger coordinates under a stopped-profile lease. This does not acquire
    authority, open source files, or turn local findings into teacher data.
    """
    if (type(choice) is not MeasuredFollowup or type(disposition) is not tuple
            or len(disposition) != 3 or not all(map(_hex, disposition))
            or type(claim) is not str or not claim.startswith(CLAIM_PREFIX)
            or not _hex(claim.removeprefix(CLAIM_PREFIX))):
        raise PermissionError("preview_followup_predecessor_incomplete")
    _, _, decision = disposition
    old_round = outer.get("round", 1)
    sourcepack = outer["trial_sourcepack"]
    selected = choice.alternate.selection
    if (type(old_round) is not int or old_round + 1 != choice.round_number
            or not _hex(sourcepack) or outer["decision"] != decision
            or decision != choice.predecessor_decision
            or selected.intent_key != outer["seal"] or selected.intent_hash != outer["intent"]
            or selected.plan_hash == scope.plan_sha256
            or (outer["owner"], outer["parent"], outer["epoch"], outer["trust"], outer["recovery"], outer["plan"]) != (
                scope.owner, scope.evaluated_parent, scope.pointer_epoch, scope.custodian_revision,
                scope.recovery_era, scope.plan_sha256)):
        raise PermissionError("preview_followup_previous_scope_changed")
    verify_terminal(store, scope=scope, outer=outer, claim=claim, disposition=disposition,
                    terminal=choice.predecessor_terminal_sha256)
    return Predecessor(choice.round_number,sourcepack,decision,choice.predecessor_terminal_sha256)


def verify_terminal(store, *, scope, outer, claim, disposition, terminal=None):
    """Require exact independent disposition and local qualification, not just a status."""
    if (type(disposition) is not tuple or len(disposition)!=3 or not all(map(_hex,disposition))
            or outer.get("decision")!=disposition[2]
            or type(claim) is not str or not claim.startswith(CLAIM_PREFIX)):
        raise PermissionError("preview_measured_terminal_not_independently_retained")
    qualification,observation,decision=disposition
    with store.transaction():
        terminals = measured_nonadoptions(store, 2, review=decision)
        if (len(terminals) != 1 or terminals[0][0] != claim
                or (terminal is not None and digest(terminals[0]) != terminal)):
            raise PermissionError("preview_followup_old_terminal_changed")
        rows = store.rows("operational", 9, kind="private_protected_method_qualification",
                          protocol_precommit=scope.protocol_precommit)
        exact = [(key, row) for key, row in rows if digest(key) == qualification]
        if len(rows) >= 9 or len(exact) != 1:
            raise PermissionError("preview_followup_old_qualification_missing")
        key, row = exact[0]
        ref = row.get("observation_ref")
        if (key != QUALIFICATION + digest({k:v for k,v in row.items() if k!="at"})
                or type(ref) is not str or not ref.startswith(RESULT_PREFIX) or digest(ref) != observation
                or row.get("_local_experience") is not True or row.get("live_adoption_allowed") is not False
                or row.get("evidence_manifest_ref") != scope.source_manifest_ref
                or row.get("scope_sha256") != scope.applicability_sha256
                or row.get("custody_recovery_era") != scope.recovery_era
                or row.get("finding") not in {"measured_selected_inexact","observed_accuracy_tie",
                                              "observed_reference_only_gain"}):
            raise PermissionError("preview_followup_old_qualification_changed")
        retained = store.get("operational",ref,{})
        logical = digest(["frozen-selected-paired-nomination/1",
            digest(["frozen-selected-method-replay/1",scope.study_protocol_id,outer["intent"],scope.plan_sha256]),60])
        if (ref != RESULT_PREFIX + digest({k:v for k,v in retained.items() if k!="at"})
                or retained.get("kind") != RESULT_KIND or retained.get("_local_experience") is not True
                or retained.get("adoption_allowed") is not False or retained.get("teacher_evidence") is not False
                or (retained.get("owner"),retained.get("evaluated_genome"),retained.get("intent_key"),
                    retained.get("intent_hash"),retained.get("plan_hash"),retained.get("protocol_ref")) != (
                    scope.owner,scope.evaluated_parent,outer["seal"],outer["intent"],scope.plan_sha256,logical)):
            raise PermissionError("preview_followup_old_observation_changed")


def authenticate_disposition(spec, ledger, *, evaluator, custodian_key):
    """Validate the retained trial against independently pinned public keys.

    Expiry of an earlier grant does not erase its outcome and this function
    cannot reactivate it. A revoked authority cannot reserve a successor.
    The caller loads the pins and the ledger from protected storage, never EVA.
    """
    from hashlib import sha256
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    from deployment_material import _coordinates, _trial_format
    from eva.kernel import canonical
    from eva.learning.independent_method_outcome_receipt import _authority_shape
    from eva.learning.independent_source_custody import DECLARATION, DOMAIN as CUSTODY
    from eva.learning.first_standing_scope import DOMAIN, FOLLOWUP_DOMAIN, _FIELDS, _PREDECESSOR, _ROUND
    from eva.learning.method_assessment_policy import envelope
    from public_founder_material import public_founder_catalog
    from evaluator_ledger import Ledger

    if (type(ledger) is not Ledger or _trial_format(spec)!=2 or not _authority_shape(evaluator)
            or type(custodian_key) is not bytes or len(custodian_key)!=32
            or custodian_key==evaluator.public_key):
        raise PermissionError("preview_followup_historical_pins_invalid")
    request, coordinates = _coordinates(spec)
    if (request.evaluator_revision!=evaluator.revision
            or sha256(evaluator.public_key).hexdigest()!=coordinates[3]):
        raise PermissionError("preview_followup_historical_evaluator_changed")
    scope, signed = request.scope, spec["first_scope"]
    if type(signed) is not dict or set(signed)!={"statement","signature"}:
        raise PermissionError("preview_followup_historical_scope_invalid")
    outer = signed["statement"]
    try:
        from first_evaluator_enrollment import _packet
        grant = spec["grant"]
        inner, inner_signature = _packet({"statement":json.loads(grant["statement_json"]),
                                         "signature":grant["signature"]})
        _, outer_signature = _packet(signed)
        inner_expected = dict(type=CUSTODY, assertion=DECLARATION, owner=scope.owner,
            incumbent_genome=scope.evaluated_parent, incumbent_epoch=scope.pointer_epoch,
            trust_revision=scope.custodian_revision,custody_recovery_era=scope.recovery_era,
            study_protocol_id=scope.study_protocol_id,applicability_sha256=scope.applicability_sha256,
            sources_sha256=inner.get("sources_sha256"))
        followup = outer.get("type") == FOLLOWUP_DOMAIN
        if (set(outer)!=(_FIELDS|_PREDECESSOR|_ROUND if followup else _FIELDS)
                or not followup and outer["type"]!=DOMAIN
                or inner!=inner_expected or any(type(inner[k]) is not type(v) for k,v in inner_expected.items())
                or not _hex(inner["sources_sha256"])
                or spec["claim"]!=CLAIM_PREFIX+digest([scope.owner,inner["sources_sha256"]])
                or scope.source_manifest_ref!=digest([inner,custodian_key.hex(),inner_signature.hex()])
                or (outer["owner"],outer["parent"],outer["epoch"],outer["trust"],outer["recovery"],outer["plan"])
                   !=(scope.owner,scope.evaluated_parent,scope.pointer_epoch,scope.custodian_revision,
                      scope.recovery_era,scope.plan_sha256)
                or outer["catalog"]!=digest(public_founder_catalog(scope.owner))
                or outer["trial_sourcepack"]!=spec["cohort_sha256"]
                or outer["custody_sha256"]!=digest([inner,grant["signature"]])
                or outer["groups_sha256"]!=digest(canonical({"groups":json.loads(grant["groups_json"]),
                                                            "methods":grant["methods"]}))
                or envelope(protocol_id=scope.study_protocol_id,intent_hash=outer["intent"],
                    plan_hash=scope.plan_sha256,applicability_hash=scope.applicability_sha256,wall_s=60)
                    !=scope.protocol_precommit
                or canonical(inner)!=grant["statement_json"]):
            raise PermissionError("preview_followup_historical_trial_changed")
        custodian = Ed25519PublicKey.from_public_bytes(custodian_key)
        custodian.verify(outer_signature,canonical(outer).encode())
        custodian.verify(inner_signature,canonical(inner).encode())
        Ed25519PublicKey.from_public_bytes(evaluator.public_key).verify(
            bytes.fromhex(spec["commitment_signature"]),
            canonical(["eva-prospective-comparison-manifest/1",coordinates[1],coordinates[2]]).encode())
    except (InvalidSignature,ValueError,TypeError,KeyError) as exc:
        raise PermissionError("preview_followup_historical_signature_invalid") from exc
    disposition = ledger.read_nonadoption(coordinates)
    if disposition is None:
        raise PermissionError("preview_followup_historical_nonadoption_missing")
    return request, coordinates, outer, disposition
