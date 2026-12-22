"""Continue a root-activated v3 registration through existing trial machinery.

Internal supervisor entry only: the public command must supply the registered
bytes from completed custody/activation. It may not choose its own expected
trial by reading evaluator-produced files.
"""
from hashlib import sha256

from deployment_material import _coordinates, _data_json, _file_bytes, _trial_format


def prepare_registered(cfg, warm, *, lock_fd, registered_bytes):
    """Reserve the exact signed request with the existing independent evaluator."""
    from first_alternate_sequence import _require_existing_lock
    from wsl_preview import _authority_lookup, _check_warm_pin, _idle, _prepare_trial, _role_uids

    _require_existing_lock(cfg, lock_fd)
    uid = cfg["evaluator_uid"]
    trial = cfg["private"]/"trial"
    pin = _check_warm_pin(cfg)
    signed = _data_json(registered_bytes)
    if _trial_format(signed) != 3:
        raise PermissionError("preview_registered_launch_requires_v3")
    request, coords = _coordinates(signed)
    resolve = _authority_lookup(cfg)
    role = resolve(request.scope)
    def live():
        return (_idle(*_role_uids(cfg)) and _check_warm_pin(cfg) == pin
                and resolve(request.scope) == role)
    def same(name):
        return _file_bytes(trial/name,uid=uid,limit=131072,private=True) == registered_bytes
    if (role is None or role.revision != request.evaluator_revision
            or sha256(role.public_key).hexdigest() != coords[3] or not live() or not same("incoming.json")):
        raise PermissionError("preview_registered_launch_incoming_not_authenticated")
    warm.preflight()
    if not live() or not same("incoming.json"):
        raise PermissionError("preview_registered_launch_changed_before_reserve")
    _prepare_trial(cfg,warm)
    if not live() or not same("incoming.json") or not same("trial.json"):
        raise PermissionError("preview_registered_launch_reserved_a_different_trial")
    return signed


def run_registered(cfg, warm, *, lock_fd, registered_bytes):
    """Only a newly authenticated registration may enter the protected growth lane."""
    from first_alternate_sequence import _require_existing_lock
    from research_blind_preflight import checked_inventory
    from research_cold_handoff import _index
    from research_growth_window import check
    from research_trial_preparation import checked_outer_coordinates
    from wsl_preview import _trial

    _require_existing_lock(cfg,lock_fd)
    spec=_data_json(registered_bytes)
    if _trial_format(spec)!=3:
        raise PermissionError("preview_registered_launch_requires_v3")
    request,_=_coordinates(spec)
    outer,_=checked_outer_coordinates(spec,request)
    params={"a_seconds":spec["deadline"],"outer_expiry":outer["expires_at"]}
    check(cfg,**params)
    index=_index(cfg)
    root=cfg["state"]/"research-blind"
    before=checked_inventory(root,index,request.scope)
    if prepare_registered(cfg,warm,lock_fd=lock_fd,registered_bytes=registered_bytes)!=spec:
        raise PermissionError("preview_registered_launch_prepared_output_changed")
    def revalidate():
        _require_existing_lock(cfg,lock_fd)
        if index!=_index(cfg) or before!=checked_inventory(root,index,request.scope):
            raise PermissionError("preview_registered_launch_blind_inventory_changed")
        check(cfg,**params)

    revalidate()
    # The native probe can take time. Recheck authenticated stock and signed
    # time *after* the probe, before entering the protected evaluation.
    warm.preflight()
    revalidate()
    return _trial(cfg,warm,growth_lock=lock_fd,registration=registered_bytes)
