"""Stopped-supervisor first-origin reconciliation for matched reuse.

No filesystem, runtime, evaluation, signing or authority mutation. The
authenticated pending projection and pinned trial pack come from the protected
supervisor. Do not run the legacy pending parser on a first-origin grant.
"""
from hashlib import sha256
import json
from types import SimpleNamespace
import time

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from automatic_synthetic_material import _anchor_start, _target
from continuation_predecessor import Predecessor
from cold_later_sources import _study_scope
from deployment_material import _coordinates
from eva.kernel import canonical, digest
from first_trial_preparation import first_trial_coordinates
from eva.learning.independent_source_custody import DECLARATION, DOMAIN
from eva.learning.method_assessment_policy import envelope
from eva.learning.method_lifecycle import _hex
from eva.learning.standing_method_review import CLAIM_PREFIX
from eva.perception.example_manifest import parse_table
from first_prospective_coordinates import first_alternate_selection, verified_first_initial
from local_prospective_authorization import _later_scope, _preregister


def _predecessor_fields(predecessor):
    if (type(predecessor) is not Predecessor or type(predecessor.round_number) is not int
            or not 2<=predecessor.round_number<=64
            or not all(map(_hex,(predecessor.sourcepack,predecessor.decision,predecessor.terminal)))):
        raise PermissionError("preview_followup_later_bad_trusted_predecessor")
    return {"round":predecessor.round_number,"predecessor_sourcepack":predecessor.sourcepack,
            "predecessor_decision":predecessor.decision,"predecessor_terminal_sha256":predecessor.terminal}


def _followup_pending(pending, predecessor):
    fields=_predecessor_fields(predecessor)
    if (type(pending) is not dict or pending.get("format")!="eva-preview-pending-followup/1"
            or type(pending.get("round")) is not int or any(pending.get(k)!=v for k,v in fields.items())
            or pending.get("initial_sourcepack_sha256")==predecessor.sourcepack
            or pending.get("review_sha256")==predecessor.decision
            or not _hex(pending.get("failed_plan_sha256"))
            or pending.get("failed_plan_sha256")==pending.get("plan_sha256")):
        raise PermissionError("preview_followup_later_predecessor_changed")
    return fields


def followup_selection(pending, initial, *, predecessor):
    """Validate the protected next selection against the signed original intent."""
    fields=_followup_pending(pending,predecessor)
    projection={k:v for k,v in pending.items() if k not in fields}
    projection.update(format="eva-preview-pending-first-alternate/1",failed_plan_sha256=initial["plan"])
    return first_alternate_selection(projection,initial)


def followup_later_scope(pending,item,review,family,pack,later_manifest,later_files,*,predecessor):
    """Build the followup precommit from exact bytes in that round's disjoint domain."""
    fields=_followup_pending(pending,predecessor)
    ordinal=predecessor.round_number
    if (type(pack) is not dict or pack.keys()!={"format","cohort_sha256","groups"}
            or pack["format"]!="eva-preview-cohort-created/1" or not _hex(pack["cohort_sha256"])
            or pack["cohort_sha256"] in {predecessor.sourcepack,pending["initial_sourcepack_sha256"]}
            or type(pack["groups"]) is not list or len(pack["groups"])!=2
            or any(type(g) is not dict or g.keys()!={"sources","reference"} or
                g["reference"]!=_target("followup-trial",i)[0] or type(g["sources"]) is not list
                or len(g["sources"])!=3 or any(type(p) is not list or len(p)!=2 or not all(map(_hex,p))
                                               for p in g["sources"])
                for i,g in enumerate(pack["groups"]))):
        raise PermissionError("preview_followup_later_invalid_trial_pack")
    if (type(later_manifest) is not dict or later_manifest.keys()!={"format","groups"}
            or later_manifest["format"]!="eva-preview-cohort-inputs/1"
            or type(later_manifest["groups"]) is not list or len(later_manifest["groups"])!=1
            or type(later_files) is not dict):
        raise PermissionError("preview_followup_later_invalid_manifest")
    group=later_manifest["groups"][0]
    splits=("training","holdout","replay")
    phase="followup-later"
    prefix=phase if ordinal==2 else f"{phase}-r{ordinal}"
    if (type(group) is not dict or group.keys()!={"files","reference"}
            or group["reference"]!=_target(phase,0)[0] or type(group["files"]) is not dict
            or group["files"].keys()!=set(splits)
            or later_files.keys()!={f"{prefix}-0-{s}.json" for s in splits}):
        raise PermissionError("preview_followup_later_invalid_reference")
    for split,node in group["files"].items():
        name=f"{prefix}-0-{split}.json"
        body=later_files[name]
        if (type(node) is not dict or node.keys()!={"name","sha256"} or node["name"]!=name
                or type(body) is not bytes or sha256(body).hexdigest()!=node["sha256"]):
            raise PermissionError("preview_followup_later_source_changed")
        parsed=parse_table(body.decode("utf-8"))
        start=_anchor_start(phase,0,split,round_number=ordinal)
        if (not parsed or parsed[1]!=split or len(parsed[2])!=(4 if split=="replay" else 8)
                or any(type(row[0]) is not list or len(row[0])!=5 or
                       not all(type(x) in (int,float) for x in row[0]) or
                       sorted(map(abs,row[0]))[-2]>=600 or
                       not start<=max(map(abs,row[0]))<start+1000 for row in parsed[2])):
            raise PermissionError("preview_followup_later_input_outside_round")
    return digest(["eva-preview-followup-later-scope/1",fields,pending["owner"],pending["parent"],
        pending["epoch"],pending["trust_revision"],pending["recovery"],pending["initial_sourcepack_sha256"],
        pending["failed_plan_sha256"],item["intent_sha256"],item["plan_sha256"],review["review_sha256"],
        family,item["visible_training_sha256"],pack["cohort_sha256"],later_manifest])


def reconcile(spec, pending, original, public, *, signed_scope, signed_custody, groups_json,
              later_manifest, later_files, later_scope_sha256, blind_commitment, predecessor=None):
    """Return old matched comparison coordinates, but only from v2 evidence.

    Transport must select this explicitly, with these packets pinned across
    warm→cold. This is not evidence that either matched arm executed or won.
    """
    try:
        if type(spec) is not dict or spec.get("format") != "eva-preview-operator-trial/2":
            raise PermissionError("preview_first_later_wrong_trial_format")
        initial=verified_first_initial(original,public)
        if predecessor is None:
            item,review,family=first_alternate_selection(pending,initial)
        else:
            item,review,family=followup_selection(pending,initial,predecessor=predecessor)
        request, coords=_coordinates(spec)
        scope=request.scope
        if (type(signed_scope) is not dict or signed_scope.keys()!={"statement","signature"}
                or type(signed_custody) is not dict or signed_custody.keys()!={"statement","signature"}
                or type(groups_json) is not str
                or not 1<=len(groups_json.encode())<=65536):
            raise PermissionError("preview_first_later_grant_shape")
        if spec.get("first_scope")!=signed_scope:
            raise PermissionError("preview_first_later_detached_scope_mismatch")
        verified=first_trial_coordinates(spec,request,predecessor=predecessor)
        if (verified.groups_json!=groups_json
                or verified.custody_json!=canonical(signed_custody["statement"])
                or verified.custody_signature.hex()!=signed_custody["signature"]):
            raise PermissionError("preview_first_later_detached_grant_mismatch")
        raw,sig=verified.statement_json,verified.signature
        row=json.loads(raw)
        packet=json.loads(verified.groups_json)
        if (type(packet) is not dict or packet.keys()!={"groups","methods"} or canonical(packet)!=groups_json
                or type(packet["methods"]) is not list or not 1<=len(packet["methods"])<=8
                or not all(map(_hex,packet["methods"])) or len(set(packet["methods"]))!=len(packet["methods"])
                or packet["methods"]!=pending["adopted_recipe_method_ids"]):
            raise PermissionError("preview_first_later_groups_format")
        if ((row["owner"],row["parent"],row["epoch"],row["trust"],row["recovery"]) !=
                (scope.owner,scope.evaluated_parent,scope.pointer_epoch,scope.custodian_revision,scope.recovery_era)
                or (row["owner"],row["parent"],row["epoch"],row["trust"],row["recovery"]) !=
                (pending["owner"],pending["parent"],pending["epoch"],pending["trust_revision"],pending["recovery"])
                or scope.recovery_era is not None
                or (row["seal"],row["family"],row["intent"],row["plan"],row["decision"],
                    row["initial_sourcepack"],row["catalog"]) !=
                (item["intent_key"],family,item["intent_sha256"],scope.plan_sha256,review["review_sha256"],
                    initial["sourcepack_sha256"],pending["catalog_sha256"])
                or row["plan"]!=item["plan_sha256"]):
            raise PermissionError("preview_first_later_origin_changed")
        statement=signed_custody["statement"]
        wanted={"type":DOMAIN,"assertion":DECLARATION,"owner":scope.owner,
                "incumbent_genome":scope.evaluated_parent,"incumbent_epoch":scope.pointer_epoch,
                "trust_revision":scope.custodian_revision,"custody_recovery_era":None,
                "study_protocol_id":scope.study_protocol_id,"sources_sha256":statement["sources_sha256"],
                "applicability_sha256":scope.applicability_sha256}
        signature_hex=signed_custody["signature"]
        signature=bytes.fromhex(signature_hex)
        if (type(statement) is not dict or canonical(wanted)!=canonical(statement)
                or signature.hex()!=signature_hex or not _hex(statement["sources_sha256"])
                or row["custody_sha256"]!=digest([statement,signature_hex])
                or scope.source_manifest_ref!=digest([statement,public.hex(),signature_hex])
                or spec["claim"]!=CLAIM_PREFIX+digest([scope.owner,statement["sources_sha256"]])
                or envelope(protocol_id=scope.study_protocol_id,intent_hash=item["intent_sha256"],
                        plan_hash=scope.plan_sha256,applicability_hash=scope.applicability_sha256,wall_s=60)
                    !=scope.protocol_precommit):
            raise PermissionError("preview_first_later_custody_changed")
        key=Ed25519PublicKey.from_public_bytes(public)
        key.verify(sig,raw.encode())
        key.verify(signature,canonical(statement).encode())
        pack={"format":"eva-preview-cohort-created/1","cohort_sha256":spec["cohort_sha256"],"groups":packet["groups"]}
        if predecessor is None:
            later_scope=_later_scope(pending,item,review,family,pack,later_manifest,later_files)
        else:
            later_scope=followup_later_scope(pending,item,review,family,pack,later_manifest,later_files,
                                             predecessor=predecessor)
        if later_scope!=later_scope_sha256 or _preregister(later_scope,blind_commitment)!=scope.applicability_sha256:
            raise PermissionError("preview_first_later_precommit_changed")
        if not time.time()<row["expires"]:
            raise PermissionError("preview_first_later_grant_expired")
        study_scope=_study_scope(SimpleNamespace(owner=scope.owner,evaluated_parent=scope.evaluated_parent,
            parent_pointer_epoch=scope.pointer_epoch,study_protocol_id=scope.study_protocol_id,
            protocol_precommit=scope.protocol_precommit,intent_hash=item["intent_sha256"],
            plan_hash=scope.plan_sha256,applicability_sha256=scope.applicability_sha256,
            comparison_evidence_manifest_sha256=coords[2]))
        return request, coords, later_scope, blind_commitment, study_scope, later_files
    except (InvalidSignature,ValueError,KeyError,TypeError,AttributeError) as exc:
        raise PermissionError("preview_first_later_refused") from exc
