"""Fixed protected-data attestation and a sealed cold-source precommit.

No evaluator-key access, trial initialization, candidate adoption or signing RPC.
Only the locked WSL supervisor may use this once on the disposable profile.
"""
import os
from hashlib import sha256
from pathlib import Path
import time

from automatic_synthetic_material import _target, synthetic_cohort
from deployment_material import _data_json, _file_bytes
from eva.kernel import canonical, digest
from eva.learning.independent_source_custody import DECLARATION, DOMAIN
from eva.learning.method_lifecycle import _hex
from eva.learning.proposal_methods import generate, propose
from public_founder_material import admitted_public_family
from local_initial_authorization import _DIR, _put, _private_leaf
from later_blind_partition import prepare_later_blind

_DOMAIN = "eva-preview-machine-prospective/1"


def _selection(report, initial):
    # Authenticated pending inspector already bound both intent and measured review.
    if ((report["owner"],report["parent"],report["epoch"],report["trust_revision"]) !=
            tuple(initial[k] for k in ("owner","parent","epoch","trust"))):
        raise PermissionError("preview_prospective_initial_scope_changed")
    methods = report["adopted_recipe_method_ids"]
    if (type(methods) is not list or not 1 <= len(methods) <= 8
            or not all(map(_hex,methods)) or len(set(methods)) != len(methods)):
        raise PermissionError("preview_prospective_no_adopted_methods")
    references = [_target("trial",n)[0] for n in range(2)] + [_target("later",0)[0]]
    # Pure capability-shape check. It uses only predetermined programs, not
    # protected labels, experimental data, scores or candidate performance.
    capable = {digest(plan) for plan in propose("nums","num") if all(
        ref in generate(plan)["proposals"] for ref in references)}
    for item in report["items"]:
        if ((item["intent_key"],item["intent_sha256"]) != (initial["intent"],initial["intent_sha256"])
                or item["plan_sha256"] == initial["plan"] or item["plan_sha256"] not in capable):
            continue
        family = admitted_public_family(report["owner"], item.get("visible_training_sha256"))
        if family not in {"absolute_sum","absolute_median"}:
            continue
        for review in item["eligible_reviews"]:
            if _hex(review["review_sha256"]):
                return item, review, family
    raise PermissionError("preview_prospective_no_measured_applicable_alternative")


def _later_scope(report, item, review, family, pack, later_manifest, later_files):
    from eva.perception.example_manifest import parse_table
    if (type(pack) is not dict or set(pack) != {"format","cohort_sha256","groups"}
            or pack["format"]!="eva-preview-cohort-created/1" or not _hex(pack["cohort_sha256"])
            or type(pack["groups"]) is not list or len(pack["groups"])!=2
            or any(type(g) is not dict or set(g)!={"sources","reference"} or
                g["reference"] != _target("trial",n)[0] or type(g["sources"]) is not list or len(g["sources"])!=3
                or any(type(pair) is not list or len(pair)!=2 or not all(map(_hex,pair)) for pair in g["sources"])
                for n,g in enumerate(pack["groups"]))):
        raise PermissionError("preview_prospective_unproved_generated_trial_pack")
    if (type(later_manifest) is not dict or set(later_manifest)!={"format","groups"}
            or later_manifest["format"]!="eva-preview-cohort-inputs/1" or len(later_manifest["groups"])!=1):
        raise PermissionError("preview_prospective_later_scope")
    group=later_manifest["groups"][0]
    if (set(group)!={"files","reference"} or group["reference"]!=_target("later",0)[0]
            or set(group["files"])!={"training","holdout","replay"} or len(later_files)!=3):
        raise PermissionError("preview_prospective_later_reference")
    for split, node in group["files"].items():
        if (node["name"]!=f"later-0-{split}.json" or node["name"] not in later_files
                or node["sha256"]!=sha256(later_files[node["name"]]).hexdigest()):
            raise PermissionError("preview_prospective_later_bytes_changed")
        parsed=parse_table(later_files[node["name"]].decode())
        if (not parsed or parsed[1]!=split or any(
                not 13000<=max(map(abs,row[0]))<16000 for row in parsed[2])):
            raise PermissionError("preview_prospective_later_not_fresh_domain")
    # Scope binds future applicability, not the conclusion that reuse works.
    return digest([_DOMAIN,"pre-adoption-later-scope",report["owner"],report["parent"],report["epoch"],
        item["intent_sha256"],item["plan_sha256"],review["review_sha256"],family,
        item["visible_training_sha256"],pack["cohort_sha256"],later_manifest])



def _preregister(later_scope_sha256, blind_commitment):
    if not all(map(_hex,(later_scope_sha256,blind_commitment))):
        raise PermissionError("preview_prospective_missing_blind_precommit")
    return digest([_DOMAIN,"structural-applicability",later_scope_sha256,blind_commitment])


def _checked_draft(draft, request, report):
    fields={"type","assertion","owner","incumbent_genome","incumbent_epoch","trust_revision",
            "custody_recovery_era","study_protocol_id","sources_sha256","applicability_sha256"}
    row=draft.get("draft")
    if (type(row) is not dict or set(row)!=fields or draft != {
            "format":"eva-preview-unsigned-enrollment/1","kind":"custody","draft":row,
            "signable_utf8":canonical(row)} or row["type"]!=DOMAIN or row["assertion"]!=DECLARATION
            or (row["owner"],row["incumbent_genome"],row["incumbent_epoch"],row["trust_revision"]) !=
                (report["owner"],report["parent"],report["epoch"],report["trust_revision"])
            or type(row["incumbent_epoch"]) is not int or row["custody_recovery_era"] is not None
            or row["applicability_sha256"]!=request["applicability_sha256"]
            or not _hex(row["study_protocol_id"]) or not _hex(row["sources_sha256"])):
        raise PermissionError("preview_prospective_unbound_custody_draft")
    return row


def authorize_local_prospective(cfg, warm, *, continuation=None, predecessor_lookup=None):
    """Requires prior initial observation and authenticated measured reconsideration."""
    if os.getuid()!=0 or os.geteuid()!=0:
        raise PermissionError("preview_prospective_root_supervisor_required")
    from cold_operator import _sealed_metadata
    from eva.learning.preview_operator_host import _private_path
    from supervise_phase import _supervise_phase
    from wsl_preview import _check_warm_pin, _draft_enrollment, _idle, _read_stopped_pending, _role_uids, _trusted_path
    from first_evaluator_enrollment import (FORMAT as FIRST_FORMAT, REQUEST as FIRST_REQUEST,
        _FOLLOWUP_REQUEST, _prior_fields, outer_statement)
    from first_prospective_coordinates import first_alternate_selection, verified_first_initial
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    if (continuation is None) != (predecessor_lookup is None):
        raise PermissionError("preview_prospective_requires_reserved_followup")
    predecessor=predecessor_lookup() if continuation is not None else None
    uids, uid, gid=_role_uids(cfg), cfg["evaluator_uid"],cfg["evaluator_gid"]
    if not _idle(*uids):
        raise PermissionError("preview_role_already_active")
    _private_path(cfg["private"],evaluator=0,owner=uid)
    pin=_check_warm_pin(cfg)
    key_home=cfg["state"]/"machine-custody"
    _trusted_path(key_home,private=True,directory=True)
    pubpath=cfg["trust"]/"custodian.pub"
    _trusted_path(pubpath)
    public=_file_bytes(pubpath,uid=0,limit=32,private=False)
    destination=key_home if continuation is None else continuation.custody
    _trusted_path(destination,private=True,directory=True)
    keyfd=os.open(key_home,_DIR)
    outfd=None
    try:
        outfd=os.open(destination,_DIR)
        if (set(os.listdir(outfd))!=({"custodian.ed25519"} if continuation is None else set())
                or "custodian.ed25519" not in os.listdir(keyfd)):
            raise PermissionError("preview_prospective_requires_fresh_key_scope")
        private=os.open(cfg["private"],_DIR)
        try:
            trialfd=_private_leaf(private,"trial",uid)
            try:
                draftfd=os.open("drafts",_DIR,dir_fd=private)
                try:
                    _private_path(cfg["private"]/"drafts",evaluator=uid,owner=uid)
                    initial_root=cfg["private"]/"initial" if continuation is None else continuation.initial
                    first=os.path.lexists(initial_root/"initial-first.json")
                    if first and os.path.lexists(initial_root/"initial.json"):
                        raise PermissionError("preview_prospective_multiple_initial_grants")
                    initial_file=initial_root/("initial-first.json" if first else "initial.json")
                    kind="initial-first" if first else "initial"
                    if continuation is not None and not first:
                        raise PermissionError("preview_prospective_followup_requires_first_origin")
                    if set(os.listdir(draftfd))!=({kind+".request.json",kind+".draft.json","initial.pack.json"}
                                                   if continuation is None else set()):
                        raise PermissionError("preview_prospective_requires_fresh_draft_scope")
                    raw=_file_bytes(initial_file,uid=uid,limit=131072,private=True)
                    initial=_data_json(raw)
                    if first:
                        origin=verified_first_initial(initial,public)
                    else:
                        from eva.learning.initial_method_observation import DOMAIN as initial_domain, FIELDS
                        origin=initial["statement"]
                        if set(initial)!={"format","statement","groups","seconds","signature"} or (
                                initial["format"]!="eva-preview-initial-observation/1" or
                                set(origin)!=FIELDS or origin["type"]!=initial_domain):
                            raise PermissionError("preview_prospective_no_initial_grant")
                        Ed25519PublicKey.from_public_bytes(public).verify(bytes.fromhex(initial["signature"]),
                                                                        canonical(origin).encode())
                    warmfd=os.open(cfg["warm"],_DIR)
                    try:
                        frozen=_sealed_metadata(warmfd,uid,tuple(pin["db"]))
                        def check():
                            if (not _idle(*uids) or _check_warm_pin(cfg)!=pin or
                                    _sealed_metadata(warmfd,uid,tuple(pin["db"]))!=frozen or
                                    _file_bytes(initial_file,uid=uid,limit=131072,private=True)!=raw
                                    or predecessor_lookup is not None and predecessor_lookup()!=predecessor):
                                raise PermissionError("preview_prospective_stopped_scope_changed")

                        def phase(mode, *, extra=(), returns=False):
                            check()
                            role=warm.role(mode=mode)
                            value=_supervise_phase(argv=(*role.command,*extra),role_executable=role.executable,
                                home=role.home,uid=role.uid,gid=role.gid,isolated=True,
                                deadline=min(role.deadline,60),pending_coordinates=returns)
                            check()
                            return value

                        if predecessor is not None:
                            from first_later_coordinates import followup_selection, followup_later_scope
                            report=continuation.pending
                            item,review,family=followup_selection(report,origin,predecessor=predecessor)
                            check()
                        elif first:
                            check()
                            report=_data_json(_read_stopped_pending(cfg,warm,pin,first_origin=True,
                                first_sourcepack=origin["sourcepack_sha256"]).encode())
                            item,review,family=first_alternate_selection(report,origin)
                            check()
                        else:
                            report=_data_json(phase("pending",extra=(canonical(pin),),returns=True).encode())
                            item, review, family=_selection(report,origin)
                        warm.preflight()
                        if predecessor is None:
                            phase("pack-automatic-trial")
                            pack_name="trial.pack.json"
                        else:
                            phase("pack-automatic-followup-trial",extra=(str(predecessor.round_number),))
                            pack_name="followup-trial.pack.json"
                        if (set(os.listdir(trialfd))!={"cohort.sqlite"} or pack_name not in os.listdir(draftfd)):
                            raise PermissionError("preview_prospective_missing_automatic_trial_pack")
                        pack=_data_json(_file_bytes(Path(f"/proc/self/fd/{draftfd}/{pack_name}"),
                                                    uid=uid,limit=65536,private=True))
                        if predecessor is None:
                            later_manifest,later_files=synthetic_cohort("later")
                            later_scope=_later_scope(report,item,review,family,pack,later_manifest,later_files)
                            blind=prepare_later_blind(later_scope)
                        else:
                            ordinal=predecessor.round_number
                            later_manifest,later_files=synthetic_cohort("followup-later",round_number=ordinal)
                            later_scope=followup_later_scope(report,item,review,family,pack,later_manifest,
                                                           later_files,predecessor=predecessor)
                            blind=prepare_later_blind(later_scope,followup=True,round_number=ordinal)
                        precommit=_preregister(later_scope,blind["blind_commitment"])
                        request={"format":"eva-preview-enrollment-draft/1","owner":report["owner"],
                            "intent_key":item["intent_key"],"plan_hash":item["plan_sha256"],
                            "group_description":{"groups":pack["groups"],"methods":report["adopted_recipe_method_ids"]},
                            "cohort_sha256":pack["cohort_sha256"],"review_key":review["review_key"],
                            "applicability_sha256":precommit,"custodian_key_sha256":sha256(public).hexdigest(),
                            "review_sha256":review["review_sha256"],"initial_failed_plan":origin["plan"],
                            "initial_cohort_sha256":origin.get("cohort_sha256")}
                        if first:
                            if pack["cohort_sha256"]==origin["sourcepack_sha256"]:
                                raise PermissionError("preview_prospective_first_pack_not_fresh")
                            request={"format":FIRST_REQUEST,"owner":report["owner"],"seal":item["intent_key"],
                                "family":family,"initial_sourcepack":origin["sourcepack_sha256"],
                                "cohort_sha256":pack["cohort_sha256"],"decision":review["review_sha256"],
                                "plan":item["plan_sha256"],"intent":item["intent_sha256"],
                                "group_description":request["group_description"],"applicability_sha256":precommit,
                                "expires":int(time.time())+2400}
                        if predecessor is not None:
                            request.update(_prior_fields(predecessor),format=_FOLLOWUP_REQUEST)
                        _put(draftfd,"custody.request.json",request,uid,gid)
                        warm.preflight()
                        check()
                        _draft_enrollment(cfg,warm,"draft-custody",
                            **({"predecessor_lookup":predecessor_lookup} if predecessor is not None else {}))
                        check()
                        draft=_data_json(_file_bytes(Path(f"/proc/self/fd/{draftfd}/custody.draft.json"),
                                                     uid=uid,limit=131072,private=True))
                        statement=_checked_draft(draft,request,report)
                        if _file_bytes(pubpath,uid=0,limit=32,private=False)!=public:
                            raise PermissionError("preview_prospective_custodian_key_changed")
                        check()
                        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
                        secret=_file_bytes(Path(f"/proc/self/fd/{keyfd}/custodian.ed25519"),
                                           uid=0,limit=32,private=True)
                        key=Ed25519PrivateKey.from_private_bytes(secret)
                        if key.public_key().public_bytes_raw()!=public:
                            raise PermissionError("preview_prospective_custodian_key_mismatch")
                        attestation={"statement":statement,
                                     "signature":key.sign(canonical(statement).encode()).hex()}
                        check()
                        # Root-only witness material. Trial signer must verify links
                        # and publish narrowly scoped sources before any measurement.
                        _put(outfd,"prospective-blind.json",blind,0,0)
                        check()
                        extra={}
                        if first:
                            outer=outer_statement(request,attestation,predecessor=predecessor)
                            extra["first_scope"]={"statement":outer,"signature":key.sign(canonical(outer).encode()).hex()}
                        _put(outfd,"prospective.json",{"format":FIRST_FORMAT if first else _DOMAIN,"request":request,**extra,
                            "later_scope_sha256":later_scope,"blind_commitment":blind["blind_commitment"],
                            "attestation":attestation,"later_manifest":later_manifest,
                            "later_files":{name:body.decode("utf-8") for name,body in later_files.items()}},0,0)
                    finally:
                        os.close(warmfd)
                finally:
                    os.close(draftfd)
            finally:
                os.close(trialfd)
        finally:
            os.close(private)
    finally:
        if outfd is not None:
            os.close(outfd)
        os.close(keyfd)
