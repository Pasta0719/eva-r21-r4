"""Protected comparison registration core.

Call only in the evaluator role, after native READY/GO and with the existing
stopped-origin / read-only cohort lease. No measurement, outcome signature,
directory selection, custody approval, or adoption is provided by this module.
"""
from dataclasses import asdict
from hashlib import sha256
from secrets import token_hex
from time import time
from uuid import uuid4

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from deployment_material import _SPEC_FIELDS, _coordinates
from enrollment_drafts import _unsigned_trial
from eva.kernel import canonical, digest
from eva.learning.independent_method_outcome_receipt import ROLE, EvaluatorAuthority
from eva.learning.independent_source_custody import Attestation
from eva.learning.method_assessment_policy import METRIC, VERSION
from eva.learning.method_lifecycle import _hex


_SELECTION = {"intent_key", "plan_hash", "review_key", "group_description", "cohort_sha256",
              "applicability_sha256", "custodian_key_sha256", "review_sha256",
              "initial_failed_plan", "initial_cohort_sha256"}
_POLICY = digest(["eva-preview-local-comparison-policy/1", VERSION, METRIC, 60,
                  "original-protected-native-measurement", "no-automatic-retry"])


def _manifest(req, detached, nonce):
    return digest(["eva-preview-frozen-comparison-material/1", nonce,
                   req["cohort_sha256"], req["group_description"],
                   req["plan_hash"], req["review_sha256"], req["applicability_sha256"],
                   detached["statement"], detached["signature"], _POLICY])


def _register(origin, cohort, prospective, *, wall_limit=360):
    """Derive the pre-measurement commitment from verified data, never a raw draft.

    Returns the private key for evaluator-only persistence, and the existing
    prepare input and public authorization record. The caller must not publish
    authority until the evaluator has exited and supervisors check the output.
    """
    required = {"format", "request", "attestation", "later_scope_sha256", "blind_commitment"}
    if (type(prospective) is not dict or set(prospective) != required
            or prospective["format"] != "eva-preview-machine-prospective/1"
            or type(wall_limit) is not int or not 1 <= wall_limit <= 720):
        raise PermissionError("preview_evaluator_registration_wrong_envelope")
    req = prospective["request"]
    if (type(req) is not dict or set(req) != _SELECTION | {"format", "owner"}
            or req["format"] != "eva-preview-enrollment-draft/1"
            or not all(_hex(req[k]) for k in _SELECTION - {
                "intent_key", "review_key", "group_description"})):
        raise PermissionError("preview_evaluator_registration_wrong_selection")
    from local_prospective_authorization import _preregister
    if _preregister(prospective["later_scope_sha256"], prospective["blind_commitment"]) != req["applicability_sha256"]:
        raise PermissionError("preview_evaluator_registration_later_commitment_changed")
    detached = prospective["attestation"]
    if (type(detached) is not dict or set(detached) != {"signature", "statement"}
            or type(detached["statement"]) is not dict or type(detached["signature"]) is not str
            or len(detached["signature"]) != 128
            or detached["statement"].get("owner") != req["owner"]):
        raise PermissionError("preview_evaluator_registration_bad_custody")
    attestation = Attestation(detached["statement"], bytes.fromhex(detached["signature"]))
    key = Ed25519PrivateKey.generate()
    evaluator = EvaluatorAuthority(key.public_key().public_bytes_raw(), str(uuid4()), ROLE)
    nonce = token_hex(32)
    manifest = _manifest(req, detached, nonce)
    # The existing gate reads the stopped profile and independently rederives
    # custody, source partitions, applicability, live review/grant, and scope.
    now = int(time())
    draft = _unsigned_trial(origin, cohort, attestation=attestation, evaluator=evaluator,
                            policy_sha256=_POLICY, manifest_sha256=manifest, nonce=nonce,
                            deadline=wall_limit, grant_expires=now+2*wall_limit+1200,
                            **{k:req[k] for k in _SELECTION})
    incoming = draft["incoming_template"]
    request, coordinates = _coordinates(incoming)
    statement = ["eva-prospective-comparison-manifest/1", request.request_sha256, manifest]
    if (set(incoming) != _SPEC_FIELDS - {"commitment_signature"} or
            draft["commitment_statement"] != statement or
            coordinates != (nonce, request.request_sha256, manifest, sha256(evaluator.public_key).hexdigest()) or
            request.scope.owner != req["owner"] or request.scope.policy_sha256 != _POLICY or
            request.scope.plan_sha256 != req["plan_hash"] or
            request.scope.applicability_sha256 != req["applicability_sha256"] or
            request.evaluator_revision != evaluator.revision or incoming["cohort_sha256"] != req["cohort_sha256"]):
        raise PermissionError("preview_evaluator_registration_scope_changed")
    signed = {**incoming, "commitment_signature": key.sign(canonical(statement).encode()).hex()}
    authority = {"format":"eva-preview-current-evaluator/1", "scope":asdict(request.scope),
                 "revision":evaluator.revision, "public_key":evaluator.public_key.hex(),
                 "expires_at":now+2*wall_limit+1200, "eligible":True}
    return key, signed, authority, draft


def _run(stopped,*,predecessor=None):
    """Fixed protected entry: no private inputs opened until the stop lease."""
    import os
    from pathlib import Path
    import stat

    from deployment_material import _data_json, _file_bytes
    from enrollment_drafts import _protected_draft_inputs
    from eva.learning.preview_start import _PreviewProfilePin
    from local_initial_authorization import _DIR, _put
    from local_custody_bootstrap import _publish

    uid, gid = os.getuid(), os.getgid()
    lease = stopped()
    if uid <= 0 or uid != os.geteuid() or gid <= 0 or gid != os.getegid() or lease is None:
        raise PermissionError("preview_evaluator_registration_no_stopped_lease")
    frozen = Path("/trial")
    private = Path("/operator-private")
    drafts = Path("/drafts")
    with_directory = []
    try:
        for directory in (private, drafts):
            fd = os.open(directory, _DIR)
            with_directory.append(fd)
            info = os.fstat(fd)
            if info.st_uid != uid or stat.S_IMODE(info.st_mode) != 0o700:
                raise PermissionError("preview_evaluator_registration_wrong_directory")
        trialfd,draftfd = with_directory
        if set(os.listdir(trialfd)) != {"cohort.sqlite"} or "evaluator.ready.json" in os.listdir(draftfd):
            raise PermissionError("preview_evaluator_registration_not_fresh")
        read = Path(f"/proc/self/fd/{draftfd}/evaluator.request.json")
        prospective = _data_json(_file_bytes(read, uid=uid, limit=131072, private=True))
        request = prospective["request"]
        pin = _PreviewProfilePin(frozen, (lease["profile_dev"], lease["profile_ino"]),
                                 (lease["database_dev"], lease["database_ino"]), request["owner"])
        from first_evaluator_enrollment import FORMAT, register_first
        first = prospective.get("format")==FORMAT
        if predecessor is not None and not first:
            raise PermissionError("preview_followup_cannot_use_legacy_grant")
        # The stopped lease and exact source hash are checked before and after
        # the existing independent enrollment computation; the read is immutable.
        with _protected_draft_inputs(pin, clean_stopped=lambda:stopped()==lease,
                                     private=private, cohort_sha256=request["cohort_sha256"],
                                     initial=False,first_registration=prospective if first else None,
                                     predecessor=predecessor) as (db, cohort):
            if first:
                key,signed,authority,draft=register_first(db,cohort,prospective,
                                                         clean_stopped=lambda:stopped()==lease,predecessor=predecessor)
            else:
                key,signed,authority,draft=_register(db,cohort,prospective)
        if stopped() != lease:
            raise PermissionError("preview_evaluator_registration_stopped_lease_changed")
        _publish(trialfd, "signer.ed25519", key.private_bytes_raw(), 0o600)
        _put(trialfd, "incoming.json", signed, uid, gid)
        _put(draftfd, "evaluator.ready.json",
             {"format":"eva-preview-registered-evaluator/1", "authority":authority,
              "later_coordinates":draft["later_coordinates"]}, uid, gid)
    finally:
        for fd in reversed(with_directory):
            os.close(fd)
