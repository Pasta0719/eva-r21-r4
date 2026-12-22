"""Fixed launch adapters: only a previously pinned disposable warm profile."""
from eva.kernel import canonical
from protected_first_alternate_role import COMMIT, PREPARE, Phase
from supervise_phase import _supervise_phase


def _phase(cfg,warm,pin,mode,phase):
    from wsl_preview import _check_warm_pin, _idle, _role_uids

    uids = _role_uids(cfg)
    if not _idle(*uids) or _check_warm_pin(cfg)!=pin:
        raise PermissionError("preview_first_alternate_not_stopped_or_pin_changed")
    role = warm.role(mode=mode)
    result = _supervise_phase(argv=(*role.command,canonical(pin)),
        role_executable=role.executable,home=role.home,uid=role.uid,gid=role.gid,
        isolated=True,deadline=min(role.deadline,15),protected_alternate=phase)
    if not _idle(*uids) or _check_warm_pin(cfg)!=pin:
        raise PermissionError("preview_first_alternate_role_shutdown_unproved")
    return result


def prepare_offer(cfg,warm,pin,*,followup=False):
    from first_alternate_sequence import PreparedFirstOffer

    offer = _phase(cfg,warm,pin,PREPARE,Phase(followup=followup))
    if isinstance(offer,str):
        return offer
    return PreparedFirstOffer(*offer)


def commit_choice(cfg,warm,pin,offer,reply,*,followup=False):
    return _phase(cfg,warm,pin,COMMIT,Phase(reply,offer.sealed_offer,followup))
