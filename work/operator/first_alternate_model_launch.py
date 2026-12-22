"""Trusted WSL host gate, no access to profile DB, keys, or model selectors."""
import os

from first_alternate_model_channel import ModelPacket, ModelReply
from supervise_phase import _supervise_phase


def run_model_role(cfg,warm,packet,*,timeout,live):
    """Root host only, within the existing exclusive supervisor launch lock."""
    from wsl_preview import _idle, _role_uids

    if (os.geteuid()!=0 or os.getuid()!=0 or not callable(live) or live() is not True):
        raise PermissionError("first_alternate_model_protected_host_required")
    evaluator,cold,founder=_role_uids(cfg)
    all_stopped=lambda: live() is True and _idle(evaluator,cold,founder)
    others_stopped=lambda: live() is True and _idle(evaluator,cold)
    if not all_stopped():
        raise PermissionError("first_alternate_model_caller_roles_active")
    message=ModelPacket(packet,timeout)
    message.frame()
    role=warm.alternate_model(cfg["founder_uid"],cfg["founder_gid"])
    reply=_supervise_phase(argv=role.command,role_executable=role.executable,home=role.home,
                           uid=role.uid,gid=role.gid,isolated=False,deadline=timeout+12,
                           model_packet=message,model_prior_stopped=others_stopped)
    if type(reply) is not ModelReply or not all_stopped():
        raise PermissionError("first_alternate_model_complete_stop_unproved")
    return reply
