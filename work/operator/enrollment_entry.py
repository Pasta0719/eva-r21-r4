"""Fixed post-GO draft actions. Reads no signer, evaluator ledger, or authority files."""
import os
from dataclasses import asdict
from pathlib import Path
import stat

from deployment_material import _data_json, _file_bytes
from enrollment_drafts import (_protected_draft_inputs, _unsigned_initial, _unsigned_initial_first,
                               _unsigned_custody, _unsigned_trial, _unsigned_research_custody,
                               _unsigned_research_request)
from eva.kernel import canonical
from eva.learning.independent_method_outcome_receipt import EvaluatorAuthority, ROLE
from eva.learning.independent_source_custody import Attestation
from eva.learning.preview_start import _PreviewProfilePin

_DRAFTS = Path("/drafts")
_PROFILE = Path("/trial")
_COHORT = Path("/draft-cohort")
_PRECOMMIT = Path("/trusted/research-precommit.json")
_KINDS = frozenset(("initial", "initial-first", "custody", "trial"))
_COMMON = {"format","owner","intent_key","plan_hash","group_description","cohort_sha256"}
_FIELDS = {
    "initial": _COMMON | {"expires","wall","seconds"},
    "initial-first":{"format","owner","statement","group_description","cohort_sha256","custodian_key_sha256"},
    "custody": _COMMON | {"review_key","applicability_sha256"},
    "trial": _COMMON | {"review_key","applicability_sha256","attestation","evaluator",
                       "policy_sha256","manifest_sha256","nonce","deadline","grant_expires"},
}
_RESEARCH_FORMAT = "eva-preview-research-enrollment-draft/1"
_RESEARCH_V3 = "eva-preview-research-enrollment-draft/3"
_RESEARCH_COMMON = {"format","owner","cohort_sha256","submission_key","pinned_submission_sha256",
                    "plan_hash","group_description","applicability_sha256"}
_RESEARCH_TRIAL = _RESEARCH_COMMON | {"attestation","evaluator","policy_sha256",
                                     "independent_comparison_sha256"}
_MAXIMUM = 131072


def _check_research_draft(kind, row):
    """Use the existing stopped draft channel, never the run/adoption channel."""
    from eva.learning.method_lifecycle import _hex
    from eva.learning.research_submission import PREFIX
    from eva.cognition.parent_result import _uuid

    key = row.get("submission_key")
    if (kind not in {"custody","trial"}
            or set(row) != (_RESEARCH_TRIAL if kind=="trial" else _RESEARCH_COMMON)
            or not _uuid(row["owner"]) or type(key) is not str or not key.startswith(PREFIX)
            or not _hex(key[len(PREFIX):])
            or not all(_hex(row[field]) for field in
                       ("cohort_sha256","pinned_submission_sha256","plan_hash","applicability_sha256"))
            or (kind=="trial" and not all(_hex(row[field]) for field in
                                          ("policy_sha256","independent_comparison_sha256")))):
        raise PermissionError("preview_invalid_scoped_research_draft")



def _bound_research_precommit():
    from wsl_cold_entry import _namespace_uid

    uid = _namespace_uid(0, Path("/proc/self/uid_map").read_text(),
                         int(Path("/proc/sys/kernel/overflowuid").read_text()))
    row = _data_json(_file_bytes(_PRECOMMIT,uid=uid,limit=24576,private=False))
    if (type(row) is not dict or set(row) != {"format","index","pin","retained_components"}
            or row["format"] != "eva-preview-bound-research-precommit/1"
            or type(row["retained_components"]) is not list):
        raise PermissionError("preview_research_draft_bad_precommit")
    return {"index":row["index"],"independently_pinned_sha256":row["pin"],
            "retained_components":tuple(row["retained_components"])}


def _run_enrollment_draft(mode, root_service, *, predecessor=None):
    """Only immutable evaluator entry exposes this after preflight and GO."""
    kind = mode.removeprefix("draft-")
    if kind not in _KINDS or mode != "draft-" + kind:
        raise PermissionError("preview_unsigned_enrollment_mode")
    lease = root_service.stopped()
    if lease is None:
        raise PermissionError("preview_enrollment_no_stopped_lease")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    directory = os.open(_DRAFTS, flags)
    try:
        info = os.fstat(directory)
        allowed = ({k+s for k in _KINDS for s in (".request.json",".draft.json")}
                   | {"initial.pack.json","trial.pack.json"})
        if predecessor is not None:
            allowed.add("followup-trial.pack.json")
        if (info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode)!=0o700
                or not set(os.listdir(directory)) <= allowed):
            raise PermissionError("preview_enrollment_wrong_draft_directory")
        infile = Path(f"/proc/self/fd/{directory}/{kind}.request.json")
        row = _data_json(_file_bytes(infile, uid=os.geteuid(), limit=_MAXIMUM, private=True))
        from first_evaluator_enrollment import REQUEST, _FOLLOWUP_REQUEST, _request, unsigned_first_custody
        first = kind=="custody" and row.get("format") in {REQUEST, _FOLLOWUP_REQUEST}
        is_v3 = row.get("format")==_RESEARCH_V3
        is_research = is_v3 or row.get("format")==_RESEARCH_FORMAT
        if predecessor is not None and not first:
            raise PermissionError("preview_followup_draft_requires_custody")
        if is_research:
            _check_research_draft(kind, row)
        has_precommit = os.path.lexists(_PRECOMMIT)
        if is_v3 and not has_precommit:
            raise PermissionError("preview_research_draft_precommit_required")
        if has_precommit and not is_v3:
            raise PermissionError("preview_research_precommit_wrong_draft")
        precommit = _bound_research_precommit() if is_v3 else None
        if precommit is not None and row["applicability_sha256"] != precommit["independently_pinned_sha256"]:
            raise PermissionError("preview_research_draft_applicability_changed")
        if first:
            _request(row, predecessor=predecessor)
        keys = _FIELDS[kind]
        machine_initial = kind == "initial" and "custodian_key_sha256" in row
        if machine_initial:
            from eva.learning.method_lifecycle import _hex
            if not _hex(row["custodian_key_sha256"]):
                raise PermissionError("preview_initial_machine_custody_key_shape")
            keys = keys | {"custodian_key_sha256"}
        prospective = {"custodian_key_sha256", "review_sha256", "initial_failed_plan", "initial_cohort_sha256"}
        if kind in {"custody","trial"} and prospective.intersection(row):
            from eva.learning.method_lifecycle import _hex
            if not all(_hex(row.get(key)) for key in prospective):
                raise PermissionError("preview_prospective_machine_custody_scope_shape")
            keys = keys | prospective
        if not (first or is_research) and (set(row) != keys or row["format"] != "eva-preview-enrollment-draft/1"):
            raise PermissionError("preview_enrollment_wrong_draft_fields")
        pin = _PreviewProfilePin(_PROFILE, (lease["profile_dev"],lease["profile_ino"]),
                                  (lease["database_dev"],lease["database_ino"]),row["owner"])
        values = {k:v for k,v in row.items() if k not in {"format","owner"}}
        if kind == "trial":
            attn, pub = values["attestation"], values["evaluator"]
            if (type(attn) is not dict or set(attn) != {"statement","signature"}
                    or type(attn["statement"]) is not dict or type(attn["signature"]) is not str
                    or len(attn["signature"]) != 128
                    or type(pub) is not dict or set(pub) != {"public_key","revision"}
                    or type(pub["public_key"]) is not str or len(pub["public_key"]) != 64):
                raise PermissionError("preview_enrollment_bad_detached_custody")
            values["attestation"] = Attestation(attn["statement"],bytes.fromhex(attn["signature"]))
            values["evaluator"] = EvaluatorAuthority(bytes.fromhex(pub["public_key"]),pub["revision"],ROLE)
        with _protected_draft_inputs(pin, clean_stopped=lambda:root_service.stopped()==lease,
                private=_COHORT, cohort_sha256=row["cohort_sha256"], initial=kind in {"initial","initial-first"}) as (db, cohort):
            if is_research:
                if db.identity()["id"]!=row["owner"]:
                    raise PermissionError("preview_research_draft_wrong_owner")
                values.pop("cohort_sha256")
                if precommit is not None:
                    from prospective_enrollment_coordinates import unsigned_research_coordinates
                    values.pop("applicability_sha256")
                    auth = ({k:values.pop(k) for k in (
                        "attestation","evaluator","policy_sha256","independent_comparison_sha256",
                    )} if kind=="trial" else None)
                    result = unsigned_research_coordinates(db,cohort,phase=kind,selection=values,
                                                          authorization=auth,**precommit)
                    if kind=="custody":
                        signable=result
                        output={"statement":signable,"status":"unsigned_research_draft"}
                    else:
                        request, manifest=result
                        signable=["eva-prospective-comparison-manifest/1",request.request_sha256,manifest]
                        output={"request":asdict(request),"comparison_manifest_sha256":manifest,
                                "status":"unsigned_research_draft"}
                elif kind=="custody":
                    signable=_unsigned_research_custody(db,cohort,**values)
                    output={"statement":signable,"status":"unsigned_research_draft"}
                else:
                    request, manifest=_unsigned_research_request(db,cohort,**values)
                    signable=["eva-prospective-comparison-manifest/1",request.request_sha256,manifest]
                    # No grant, registration, nonce or signature is created.
                    # Existing prepare/evaluate reject these draft-only fields.
                    output={"request":asdict(request),"comparison_manifest_sha256":manifest,
                            "status":"unsigned_research_draft"}
            elif kind == "initial":
                output = _unsigned_initial(db,cohort,**values)
                signable = output["statement"]
            elif kind == "initial-first":
                if (type(values["statement"]) is not dict or values["cohort_sha256"]!=
                        values["statement"].get("sourcepack_sha256")):
                    raise PermissionError("preview_first_draft_cohort_digest_mismatch")
                values.pop("cohort_sha256")
                output=_unsigned_initial_first(db,cohort,clean_stopped=lambda:root_service.stopped()==lease,**values)
                signable=output["statement"]
            elif first:
                output=unsigned_first_custody(db,cohort,row,clean_stopped=lambda:root_service.stopped()==lease,
                                              **({"predecessor":predecessor} if predecessor is not None else {}))
                signable=output
            elif kind == "custody":
                values.pop("cohort_sha256")
                output = _unsigned_custody(db,cohort,**values)
                signable = output
            else:
                output = _unsigned_trial(db,cohort,**values)
                signable = output["commitment_statement"]
        raw = canonical({"format":"eva-preview-unsigned-enrollment/1",
            "kind":kind,"draft":output,"signable_utf8":canonical(signable)}).encode("utf-8")
        if len(raw)>_MAXIMUM or root_service.stopped()!=lease:
            raise PermissionError("preview_enrollment_unpublishable_draft")
        out = os.open(kind+".draft.json", os.O_WRONLY | os.O_NOFOLLOW|os.O_CLOEXEC |
                      os.O_EXCL | os.O_CREAT, 0o600, dir_fd=directory)
        with os.fdopen(out,"wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.fsync(directory)
        if is_research and root_service.stopped()!=lease:
            # A published draft is inert, not authority. Never report a
            # successful scoped handoff after loss of its stopped lease.
            raise PermissionError("preview_research_draft_publication_lease_lost")
    finally:
        os.close(directory)
