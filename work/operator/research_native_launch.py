"""Protected native coordinator from approved stock to ordinary growth."""
import os
from hashlib import sha256
from secrets import token_hex
from time import time

from deployment_material import _data_json, _file_bytes
from eva.kernel import canonical, digest
from first_alternate_sequence import _require_existing_lock
from research_begin_publication import read_begin
from research_begin_stage import stage_begin
from research_exposure_join import checked as checked_exposure
from research_finalize_stage import _pinned, _stamp, stage_final
from research_native_approval import approve_transferred_candidate
from research_rebuild_stage import run_rebuild
from research_registration_sandbox import _BEGIN, _FINAL
from research_registration_supervisor import register_and_run
from research_stock_precommit import approved_material_from_custody


def run_approved(cfg, warm, *, lock_fd):
    """Run only exact preapproved staged material. Never create approvals from the model."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from eva.learning.independent_method_outcome_receipt import EvaluatorAuthority, ROLE
    from local_custody_bootstrap import _DIR
    from local_evaluator_enrollment import _POLICY
    from research_growth_window import check as check_window
    from wsl_preview import _idle, _role_uids, _trusted_path

    _require_existing_lock(cfg,lock_fd)
    if os.getuid()!=0 or os.geteuid()!=0 or not _idle(*_role_uids(cfg)):
        raise PermissionError("preview_v3_native_stop_required")
    from research_reviewed_intake import stage_if_present
    stage_if_present(cfg,warm,lock_fd=lock_fd)
    phase_root=cfg["state"]/"v3-registration"
    for p in (phase_root,phase_root/"draft",phase_root/"approval"):
        _trusted_path(p,directory=True)
    # Output slots are dedicated to this single disposable attempt and are
    # provisioned by material custody. Never repurpose an existing trial.
    from eva.learning.preview_operator_host import _private_path
    for name in ("draft","begin","finalize"):
        p=cfg["private"]/("v3-reg-"+name+"-out")
        _private_path(p,evaluator=cfg["evaluator_uid"],owner=cfg["evaluator_uid"])
        if any(p.iterdir()):
            raise PermissionError("preview_v3_native_output_not_empty")

    def reseal(name):
        if name not in {"begin","finalize"}:
            raise ValueError("wrong registration phase")
        path=phase_root/name
        if not os.path.lexists(path):
            return
        _trusted_path(path,directory=True)
        fd=os.open(path,_DIR)
        try:
            if not os.path.samestat(os.fstat(fd),path.lstat()):
                raise PermissionError("preview_v3_native_directory_changed")
            os.fchmod(fd,0o700)
            os.fsync(fd)
        finally:
            os.close(fd)

    context=approve_transferred_candidate(cfg,warm,lock_fd=lock_fd)
    lease, report=context.stopped_lookup(), context.read_stopped_report()
    if type(lease) is not dict or type(report) is not dict:
        raise PermissionError("preview_v3_native_lost_origin")
    custodian=context.pinned_custodian
    packet=_data_json(context.approval)
    approval_path=cfg["state"]/"v3-registration"/"approval"/"research-custody.json"
    index_path=cfg["trust"]/"scope-index.json"
    key_path=cfg["state"]/"machine-custody"/"custodian.ed25519"
    for path in (approval_path,index_path):
        _trusted_path(path)
    index_raw=_file_bytes(index_path,uid=0,limit=16384,private=False)

    def material():
        return approved_material_from_custody(cfg,request=packet["request"],stop=report,stopped_lookup=context.stopped_lookup)

    frozen=material()
    stock,binding,inventory=frozen
    if context.transferred_birth is None:
        raise PermissionError("preview_v3_exposure_join_no_birth")

    def exposure():
        return checked_exposure(cfg, public=custodian.key, birth=context.transferred_birth(),
                                report=report, stopped_lookup=context.stopped_lookup,
                                stock=stock, blind_inventory=inventory)

    exposure_pin=context.exposure_pin
    if exposure_pin is None or exposure()!=exposure_pin:
        raise PermissionError("preview_v3_exposure_join_transit_changed")
    if digest(_data_json(index_raw))!=stock["applicability_sha256"]:
        raise PermissionError("preview_v3_native_bad_index")
    seconds=cfg["warm_seconds"]-1
    until=min(stock["expires_at"],int(time())+2*seconds+1198)
    check_window(cfg,a_seconds=seconds,outer_expiry=until)
    reservation={"nonce":token_hex(32),"deadline":seconds,"expires_at":until}
    def live():
        _require_existing_lock(cfg,lock_fd)
        return (time()<until and context.stopped_lookup()==lease
                and context.read_stopped_report()==report
                and _file_bytes(approval_path,uid=0,limit=131072,private=True)==context.approval
                and _file_bytes(index_path,uid=0,limit=16384,private=False)==index_raw
                and material()==frozen and exposure()==exposure_pin)

    cohort=cfg["state"]/"v3-registration"/"draft"/"cohort.sqlite"
    _trusted_path(cohort,leaf_uid=cfg["evaluator_uid"])
    source_fd=os.open(cohort.parent,_DIR)
    try:
        cohort_pin=_stamp(cohort.lstat())
        _pinned(source_fd,cohort.name,cfg["evaluator_uid"],cohort_pin,0o400,32*1024*1024)
        if not live():
            raise PermissionError("preview_v3_native_material_changed_before_begin")
        warm.preflight()
        begin=stage_begin(cfg,lock_fd=lock_fd,stopped_lookup=context.stopped_lookup,
                          stopped_report=report,pinned_custodian=custodian,
                          approved_cohort_pin=cohort_pin,reservation=reservation)
    finally:
        os.close(source_fd)

    final={}
    def authorize_phase(mode,observed):
        if observed!=lease or not live():
            return None
        if mode==_BEGIN:
            return begin.admission
        if mode==_FINAL:
            return final.get("admit")
        return None

    def stage_finalize(observed):
        if observed!=lease or not live():
            raise PermissionError("preview_v3_native_material_changed_before_rebuild")
        reseal("begin")
        rebuilt=run_rebuild(cfg,warm,lock_fd=lock_fd,stopped_lookup=context.stopped_lookup,
                            begin=begin,stopped_report=report,pinned_custodian=custodian)
        stage,ready,_=read_begin(cfg,request=begin.request,lock_fd=lock_fd,stopped_lookup=context.stopped_lookup)
        role=EvaluatorAuthority(bytes.fromhex(ready["public_key"]),ready["revision"],ROLE)
        warm.preflight()
        if (not live() or not _idle(*_role_uids(cfg)) or rebuilt.outer!=stage["outer"]
                or rebuilt.proof["stage_sha256"]!=digest(stage)):
            raise PermissionError("preview_v3_native_lost_rebuild")
        _trusted_path(key_path)
        signer=Ed25519PrivateKey.from_private_bytes(_file_bytes(key_path,uid=0,limit=32,private=True))
        if signer.public_key().public_bytes_raw()!=custodian.key or not live():
            raise PermissionError("preview_v3_native_wrong_custodian")
        signature=signer.sign(canonical(rebuilt.outer).encode()).hex()
        del signer
        detached={"statement":rebuilt.outer,"signature":signature}
        commitment=digest([binding["stock_sha256"],rebuilt.admit,detached])
        def authorize_final(value,request,outer,returned_ready):
            if (value==lease and outer==detached and returned_ready==ready and live()
                    and request.request_sha256==rebuilt.outer["request_sha256"]):
                return commitment
            return None
        admit,final_cohort,final_signer=stage_final(
            cfg,lock_fd=lock_fd,stopped_lookup=context.stopped_lookup,begin=begin,
            rebuilt=rebuilt,detached_outer=detached,pinned_custodian=custodian,authorize_final=authorize_final)
        final.update(admit=admit,cohort=final_cohort,signer=final_signer,outer=detached,role=role,stage=stage)
        return admit

    def pinned_activation(admit,observed):
        reseal("finalize")
        if observed!=lease or admit!=final.get("admit") or not live():
            return None
        return {"cohort_pin":final["cohort"],"signer_pin":final["signer"],"pins":{
            "approved_outer":final["outer"],"approval_sha256":begin.request["approval_sha256"],
            "draft_sha256":digest(final["stage"]),"cohort_sha256":begin.request["cohort_sha256"],
            "policy_sha256":_POLICY,"deadline":seconds,"expires_at":until,
            "pinned_custodian":custodian,"pinned_evaluator":final["role"],"check_live":live,
            "index_encoded_sha256":sha256(index_raw).hexdigest()}}

    try:
        return register_and_run(cfg,warm,lock_fd=lock_fd,authorize_phase=authorize_phase,
                                stage_finalize=stage_finalize,pinned_activation=pinned_activation)
    finally:
        reseal("begin")
        reseal("finalize")

