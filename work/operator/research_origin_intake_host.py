"""Protected host adapter: read exact ordinary proposal with no evaluator authority."""
import os

from deployment_material import _file_bytes
from eva.kernel import canonical
from research_origin_report import INVENTORY, MODE, checked_report, request


def read_stopped_report(cfg, warm, *, lock_fd, stopped_lookup, owner, submission_key, trust_revision):
    """The protected custody caller already selected the exact proposal coordinates."""
    return _read_stopped(cfg, warm, lock_fd=lock_fd, stopped_lookup=stopped_lookup,
                         owner=owner, selector={"submission_key":submission_key},
                         trust_revision=trust_revision)


def read_stopped_inventory(cfg, warm, *, lock_fd):
    """Root/internal only: derive origin from authentic transferred birth."""
    from first_alternate_sequence import _require_existing_lock
    from research_birth_report import read_transferred_birth
    from wsl_preview import _check_warm_pin, _research_stopped_lease

    if os.getuid() != 0 or os.geteuid() != 0:
        raise PermissionError("preview_research_origin_reader_requires_root")
    _require_existing_lock(cfg,lock_fd)
    pin = _check_warm_pin(cfg)
    stop = _research_stopped_lease(cfg,pin)
    frozen = stop()
    if type(frozen) is not dict:
        raise PermissionError("preview_research_origin_reader_lease_lost")

    def birth():
        _require_existing_lock(cfg,lock_fd)
        return read_transferred_birth(cfg,founder_pin=_check_warm_pin(cfg,founder=True),
                                      warm_pin=_check_warm_pin(cfg),include_transfer=True)
    origin = birth()

    def live_stop():
        return frozen if stop() == frozen and birth() == origin and stop() == frozen else None

    return _read_stopped(cfg,warm,lock_fd=lock_fd,stopped_lookup=live_stop,owner=origin["owner"],
                         selector={"format":INVENTORY},trust_revision=origin["revision"])


def _read_stopped(cfg, warm, *, lock_fd, stopped_lookup, owner, selector, trust_revision):
    from first_alternate_sequence import _require_existing_lock
    from supervise_phase import _supervise_phase
    from wsl_preview import _check_warm_pin, _idle, _research_stopped_lease, _role_uids
    from wsl_warm_launch import _trusted_path

    if os.getuid() != 0 or os.geteuid() != 0:
        raise PermissionError("preview_research_origin_reader_requires_root")
    _require_existing_lock(cfg, lock_fd)
    if (warm.trial_root != cfg["warm"] or warm.evaluator_uid != cfg["evaluator_uid"]
            or warm.evaluator_gid != cfg["evaluator_gid"] or not _idle(*_role_uids(cfg))):
        raise PermissionError("preview_research_origin_reader_roles_not_stopped")
    lease = _research_stopped_lease(cfg, _check_warm_pin(cfg))
    frozen = lease()
    if type(frozen) is not dict:
        raise PermissionError("preview_research_origin_reader_lease_lost")
    pubfile = cfg["trust"] / "custodian.pub"

    def current_key():
        _trusted_path(pubfile)
        return _file_bytes(pubfile, uid=0, limit=32, private=False)

    public = current_key()

    def live():
        _require_existing_lock(cfg, lock_fd)
        return (stopped_lookup() == frozen and lease() == frozen
                and current_key() == public and _idle(*_role_uids(cfg)))

    if not live():
        raise PermissionError("preview_research_origin_reader_lease_lost")
    wire = canonical({"owner": owner, **selector,
                      "custodian_hex": public.hex(), "trust_revision": trust_revision,
                      "lease": frozen}).encode()
    row = request(wire)
    warm.preflight()
    launch = warm.role(mode=MODE)
    if not live():
        raise PermissionError("preview_research_origin_reader_lease_lost")
    raw = _supervise_phase(argv=(*launch.command, wire.decode()), role_executable=launch.executable,
        home=launch.home, uid=launch.uid, gid=launch.gid, isolated=True, deadline=15,
        pending_coordinates=True)
    if not live():
        raise PermissionError("preview_research_origin_reader_lease_lost")
    return checked_report(raw.encode(), row)
