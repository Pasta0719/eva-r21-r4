"""Publish only an authenticated, stopped enrollment's scoped public output."""
from dataclasses import asdict
from hashlib import sha256
import os
from pathlib import Path
import time

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from cold_later_draft import _trial_scope, later_documents
from deployment_material import _SPEC_FIELDS, _coordinates, _data_json, _file_bytes
from eva.kernel import canonical
from local_custody_bootstrap import _publish
from local_evaluator_enrollment import _manifest, _POLICY
from local_initial_authorization import _DIR, _put
from machine_later_verification import _coordinates_for_later, machine_later_witness


def _public_output(prospective, incoming, ready):
    """The reserved READY role has exited. No private key is read by root."""
    from first_evaluator_enrollment import FORMAT, TRIAL, first_manifest
    first=prospective.get("format")==FORMAT
    req = prospective["request"]
    statement = prospective["attestation"]["statement"]
    if (type(ready) is not dict or set(ready)!={"format","authority","later_coordinates"}
            or ready["format"]!="eva-preview-registered-evaluator/1"
            or type(incoming) is not dict or set(incoming)!=(_SPEC_FIELDS | {"first_scope"} if first else _SPEC_FIELDS)
            or incoming["format"]!=(TRIAL if first else "eva-preview-operator-trial/1")
            or (first and incoming["first_scope"]!=prospective["first_scope"])):
        raise PermissionError("preview_evaluator_publication_wrong_output")
    authority = ready["authority"]
    request,coords = _coordinates(incoming)
    scope=request.scope
    if (type(authority) is not dict or set(authority)!={"format","scope","revision","public_key","expires_at","eligible"}
            or authority["format"]!="eva-preview-current-evaluator/1"
            or authority["scope"]!=asdict(scope) or authority["revision"]!=request.evaluator_revision
            or authority["revision"]==statement["trust_revision"] or authority["eligible"] is not True
            or type(authority["expires_at"]) is not int or not int(time.time()) < authority["expires_at"] <= int(time.time())+2700
            or request.evaluator_key_sha256!=sha256(bytes.fromhex(authority["public_key"])).hexdigest()
            or scope.policy_sha256!=_POLICY or scope.plan_sha256!=req["plan" if first else "plan_hash"]
            or scope.applicability_sha256!=req["applicability_sha256"]
            or (scope.owner,scope.evaluated_parent,scope.pointer_epoch)!=(req["owner"],
                statement["incumbent_genome"],statement["incumbent_epoch"])
            or incoming["cohort_sha256"]!=req["cohort_sha256"]
            or coords[2]!=(first_manifest(req,prospective["attestation"],prospective["first_scope"],coords[0],_POLICY)
                           if first else _manifest(req,prospective["attestation"],coords[0]))
            or (first and authority["expires_at"]!=req["expires"])):
        raise PermissionError("preview_evaluator_publication_scope_changed")
    signed = ["eva-prospective-comparison-manifest/1", coords[1], coords[2]]
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(authority["public_key"])).verify(
        bytes.fromhex(incoming["commitment_signature"]),canonical(signed).encode())
    draft={"format":"eva-preview-unsigned-enrollment/1","kind":"trial","signable_utf8":canonical(signed),
           "draft":{"incoming_template":{k:v for k,v in incoming.items() if k!="commitment_signature"},
                    "later_coordinates":ready["later_coordinates"],"commitment_statement":signed}}
    study, method, applicable, plan = _trial_scope(draft)
    files = {k:v.encode("utf-8") for k,v in prospective["later_files"].items()}
    manifest_files = prospective["later_manifest"]["groups"][0]["files"]
    if ({row["name"]:row["sha256"] for row in manifest_files.values()} !=
            {k:sha256(v).hexdigest() for k,v in files.items()}):
        raise PermissionError("preview_evaluator_publication_later_sources_changed")
    witness = machine_later_witness(prospective["later_scope_sha256"],
                                   prospective["blind_commitment"],study,method)
    manifest, proof = later_documents(study,method,applicable,plan,authority["expires_at"],witness,files)
    return authority, manifest, proof, files


def register_local_evaluator(cfg, warm, *, predecessor_lookup=None, continuation=None):
    """The root supervisor runs under its existing global phase lock."""
    from cold_operator import _sealed_metadata
    from supervise_phase import _supervise_phase
    from wsl_preview import _check_warm_pin, _idle, _read_stopped_pending, _role_uids, _trusted_path, _protected_evaluator_options
    from eva.learning.preview_operator_host import _private_path

    if os.getuid()!=0 or os.geteuid()!=0:
        raise PermissionError("preview_evaluator_publication_requires_root")
    if (predecessor_lookup is None) != (continuation is None):
        raise PermissionError("preview_enrollment_followup_missing_protected_binding")
    uids = _role_uids(cfg)
    uid,gid = cfg["evaluator_uid"],cfg["evaluator_gid"]
    pin = _check_warm_pin(cfg)
    warmfd = os.open(cfg["warm"],_DIR)
    try:
        named = _sealed_metadata(warmfd,uid,tuple(pin["db"]))
        def available():
            return (_check_warm_pin(cfg)==pin and
                    _sealed_metadata(warmfd,uid,tuple(pin["db"]))==named)
        def stopped():
            return ({"format":"eva-preview-warm-stopped/1","profile_dev":pin["root"][0],
                     "profile_ino":pin["root"][1],"database_dev":pin["db"][0],
                     "database_ino":pin["db"][1]} if available()
                        and _idle(*(role for role in uids if role!=uid)) else None)
        if not _idle(*uids) or not available():
            raise PermissionError("preview_evaluator_publication_origin_not_stopped")
        trust = cfg["trust"]
        drafts,trial = (cfg["private"]/name for name in ("drafts","trial"))
        _private_path(drafts,evaluator=uid,owner=uid)
        _private_path(trial,evaluator=uid,owner=uid)
        _trusted_path(trust,directory=True)
        card = (cfg["state"]/"machine-custody" if continuation is None else continuation.custody)/"prospective.json"
        _trusted_path(card)
        raw = _file_bytes(card,uid=0,limit=131072,private=True)
        prospective = _data_json(raw)
        if {p.name for p in trust.iterdir()}!={"custodian.pub"}:
            raise PermissionError("preview_evaluator_publication_authority_exists")
        public = _file_bytes(trust/"custodian.pub",uid=0,limit=32,private=False)
        from first_evaluator_enrollment import FORMAT
        first=prospective.get("format")==FORMAT
        if first:
            from first_prospective_coordinates import verified_first_initial
            initial=(cfg["private"]/"initial" if continuation is None else continuation.initial)/"initial-first.json"
            original_raw=_file_bytes(initial,uid=uid,limit=131072,private=True)
            original=_data_json(original_raw)
            scope=verified_first_initial(original,public)
            pending=(_data_json(_read_stopped_pending(cfg,warm,pin,first_origin=True,
                          first_sourcepack=scope["sourcepack_sha256"]).encode()) if continuation is None
                     else continuation.pending)
        elif continuation is not None:
            raise PermissionError("preview_evaluator_followup_requires_first_origin")
        else:
            pending=_data_json(_read_stopped_pending(cfg,warm,pin).encode())
        warm.preflight()
        draftfd=os.open(drafts,_DIR)
        try:
            request = {k:v for k,v in prospective.items() if k not in {"later_manifest","later_files"}}
            _put(draftfd,"evaluator.request.json",request,uid,gid)
            launch=warm.role(mode="register-local-evaluator")
            command, options = _protected_evaluator_options(launch, predecessor_lookup)
            _supervise_phase(argv=command,role_executable=launch.executable,home=launch.home,
                uid=launch.uid,gid=launch.gid,isolated=True,deadline=min(launch.deadline,60),
                authority_lookup=lambda scope:None,stopped_lookup=stopped, **options)
            if not _idle(*uids) or not available() or _file_bytes(card,uid=0,limit=131072,private=True)!=raw:
                raise PermissionError("preview_evaluator_publication_not_stopped_or_scope_changed")
            ready=_data_json(_file_bytes(Path(f"/proc/self/fd/{draftfd}/evaluator.ready.json"),
                                         uid=uid,limit=16384,private=True))
        finally:
            os.close(draftfd)
        incoming=_data_json(_file_bytes(trial/"incoming.json",uid=uid,limit=131072,private=True))
        if first:
            from first_later_coordinates import reconcile
            if _file_bytes(initial,uid=uid,limit=131072,private=True)!=original_raw:
                raise PermissionError("preview_evaluator_publication_first_original_changed")
            reconcile(incoming,pending,original,public,signed_scope=prospective["first_scope"],
                signed_custody=prospective["attestation"],groups_json=canonical(prospective["request"]["group_description"]),
                later_manifest=prospective["later_manifest"],
                later_files={k:v.encode("utf-8") for k,v in prospective["later_files"].items()},
                later_scope_sha256=prospective["later_scope_sha256"],blind_commitment=prospective["blind_commitment"],
                **({"predecessor":predecessor_lookup()} if predecessor_lookup is not None else {}))
        else:
            _coordinates_for_later(prospective,public,incoming,pending)
        authority,manifest,proof,sources=_public_output(prospective,incoming,ready)
        if authority["public_key"]==public.hex() or _file_bytes(trust/"custodian.pub",uid=0,limit=32,private=False)!=public:
            raise PermissionError("preview_evaluator_publication_custody_changed")
        trustfd=os.open(trust,_DIR)
        try:
            os.mkdir("later-sources",0o755,dir_fd=trustfd)
            later=os.open("later-sources",_DIR,dir_fd=trustfd)
            try:
                os.fchmod(later,0o755)
                for name,body in sources.items():
                    _publish(later,name,body,0o644)
                _publish(later,"sources.json",canonical(manifest).encode(),0o644)
            finally:
                os.close(later)
            _publish(trustfd,"later-task.json",canonical(proof).encode(),0o644)
            if not available() or not _idle(*uids):
                raise PermissionError("preview_evaluator_publication_origin_changed")
            # Current authority is the last file. A partially copied pack
            # contains no current trust entry and <prepare> must refuse it.
            _publish(trustfd,"current-evaluator.json",canonical(authority).encode(),0o644)
        finally:
            os.close(trustfd)
    finally:
        os.close(warmfd)
