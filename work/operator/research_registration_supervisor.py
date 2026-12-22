"""Sequence the sealed v3 registration roles under one stopped-root lease.

The independent stock issuer owns phase input staging and custody signatures.
This controller never manufactures either from a mutable evaluator output.
"""
from eva.kernel import digest
from research_registration_sandbox import _BEGIN, _FINAL, _supervise_registration
from research_registration_activate import activate


def register(cfg, warm, *, lock_fd, stopped_lookup, authorize_phase,
             stage_finalize, pinned_activation):
    """Return exact registered bytes to normal prepare. No public CLI here.

    stage_finalize authenticates evaluator ready under current approved stock,
    creates the exact detached outer approval and seals the next phase. Its
    return value is an independent commitment, not data copied from the stage.
    pinned_activation resolves independently held live root pins after exit.
    """
    from first_alternate_sequence import _require_existing_lock
    from wsl_preview import _check_warm_pin, _idle, _role_uids

    _require_existing_lock(cfg,lock_fd)
    pin=_check_warm_pin(cfg)
    lease={"format":"eva-preview-warm-stopped/1","profile_dev":pin["root"][0],
          "profile_ino":pin["root"][1],"database_dev":pin["db"][0],"database_ino":pin["db"][1]}
    def stopped():
        return stopped_lookup() == lease and _check_warm_pin(cfg) == pin and _idle(*_role_uids(cfg))
    def begin_authority(mode,value):
        return authorize_phase(mode,value) if mode==_BEGIN and value==lease else None
    if not stopped():
        raise PermissionError("preview_v3_registration_supervisor_needs_clean_stop")
    # The public entry already ran keyless native preflight (including unrelated
    # roles); each private stage consumes a fresh evaluator-only proof.
    _supervise_registration(cfg,warm,_BEGIN,lock_fd=lock_fd,
        stopped_lookup=stopped_lookup,authorize_phase=begin_authority)
    if not stopped():
        raise PermissionError("preview_v3_registration_supervisor_lost_begin_lease")
    binding=stage_finalize(lease)
    from eva.learning.method_lifecycle import _hex
    if not _hex(binding) or not stopped():
        raise PermissionError("preview_v3_registration_supervisor_no_independent_finalize_binding")

    def final_authority(mode,value):
        if mode!=_FINAL or value!=lease:
            return None
        admission=authorize_phase(mode,value)
        return digest([_FINAL,admission,binding]) if admission==binding else None

    warm.preflight()
    if not stopped() or final_authority(_FINAL,lease) is None:
        raise PermissionError("preview_v3_registration_supervisor_custody_rejected")
    _supervise_registration(cfg,warm,_FINAL,lock_fd=lock_fd,
        stopped_lookup=stopped_lookup,authorize_phase=final_authority)
    if not stopped() or final_authority(_FINAL,lease) is None:
        raise PermissionError("preview_v3_registration_supervisor_stopped_binding_lost")
    approved=pinned_activation(binding,lease)
    if type(approved) is not dict or approved.keys()!={"pins","cohort_pin","signer_pin"} or not stopped():
        raise PermissionError("preview_v3_registration_supervisor_activation_unapproved")
    return activate(cfg,lock_fd=lock_fd,stopped_lookup=stopped_lookup,**approved)


def register_and_run(cfg, warm, *, lock_fd, authorize_phase, stage_finalize, pinned_activation):
    """Protected caller only: registration and evaluation share the same lock.

    Call after native keyless preflight. Callbacks must come from preapproved
    independent custody, not CLI arguments, EVA state or proposed material.
    Refusal propagates without a fallback or a new evaluation request.
    """
    from first_alternate_sequence import _require_existing_lock
    from research_registered_launch import run_registered
    from wsl_preview import _check_warm_pin, _research_stopped_lease

    _require_existing_lock(cfg, lock_fd)
    stopped = _research_stopped_lease(cfg, _check_warm_pin(cfg))
    registered = register(cfg, warm, lock_fd=lock_fd, stopped_lookup=stopped,
                          authorize_phase=authorize_phase, stage_finalize=stage_finalize,
                          pinned_activation=pinned_activation)
    _require_existing_lock(cfg, lock_fd)
    if stopped() is None or type(registered) is not bytes or not registered:
        raise PermissionError("preview_v3_registration_to_run_binding_lost")
    return run_registered(cfg, warm, lock_fd=lock_fd, registered_bytes=registered)
