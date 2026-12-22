"""One fixed preview phase sequence; no signing, publication, or adoption."""
from dataclasses import dataclass
import os
import re
import stat
import time

from eva.kernel import canonical
from eva.learning.first_method_alternate_split import SealedOffer
from eva.learning.method_lifecycle import _hex
from eva.learning.ordinary_setback import COMPLETED
from first_alternate_model_channel import ModelPacket, ModelReply
from first_alternate_model_launch import run_model_role
from wsl_first_alternate_model_entry import _strict_json

_HELD = re.compile(r"lock:\s+\d+: FLOCK\s+ADVISORY\s+WRITE\s+(\d+)\s+[0-9a-f:]+:(\d+)\s+0\s+EOF\s*",re.I)


@dataclass(frozen=True)
class PreparedFirstOffer:
    sourcepack_sha256: str
    sealed_offer: SealedOffer
    public_packet: str


def _descriptor_holds_lock(fd,inode):
    # Kernel descriptor lock record, not a caller boolean.
    with open(f"/proc/self/fdinfo/{fd}",encoding="ascii") as handle:
        rows=handle.read(4096).splitlines()
    return any((m:=_HELD.fullmatch(row)) and (int(m[1]),int(m[2]))==(os.getpid(),inode) for row in rows)


def _require_existing_lock(cfg,fd):
    """Reuse _locked_phase's existing fd; never acquire/release/reopen the lock."""
    if os.getuid()!=0 or os.geteuid()!=0 or type(fd) is not int or fd<=2:
        raise PermissionError("preview_initial_sequence_needs_root_lock")
    actual=os.fstat(fd)
    recorded=(cfg["state"]/"preview.lock").lstat()
    if (not all(stat.S_ISREG(s.st_mode) and s.st_uid==0 and s.st_nlink==1 and not s.st_mode&0o077
                for s in (actual,recorded))
            or (actual.st_dev,actual.st_ino)!=(recorded.st_dev,recorded.st_ino)):
        raise PermissionError("preview_initial_sequence_lock_path_changed")
    if not _descriptor_holds_lock(fd,actual.st_ino):
        raise PermissionError("preview_initial_sequence_not_already_locked")


def _scope_file_pin(cfg):
    initial=cfg["private"]/"initial"
    path=initial/"initial-first.json"
    if not os.path.lexists(path):
        return None
    s=path.lstat()
    if (os.path.lexists(initial/"initial.json") or not stat.S_ISREG(s.st_mode)
            or s.st_uid!=cfg["evaluator_uid"] or s.st_nlink!=1 or s.st_mode & 0o077
            or not 1<=s.st_size<=131072):
        raise PermissionError("preview_initial_sequence_scope_file_refused")
    # Atime is irrelevant: the evaluator needs to read the signed scope file.
    return (s.st_dev,s.st_ino,s.st_size,s.st_mode,s.st_uid,s.st_ctime_ns,s.st_mtime_ns)


def run_initial_first_alternate(cfg,warm,*,lock_fd,prepare_offer,commit_choice,timeout,followup=False,resume_initial=False):
    """Run first observation→sealed offer→model→commit→protected projection.

    The caller is the existing locked supervisor. The two dedicated callbacks
    execute isolated roles, never open a profile in root, and return only:
        prepare_offer(cfg,warm,pin) -> PreparedFirstOffer | protected disposition
        commit_choice(cfg,warm,pin,offer,reply) -> "selected" | "declined"
    The selected projection is verified but not returned to the user/CLI.
    Technical exceptions fail closed and bubble up to the existing launcher.
    """
    from wsl_preview import _check_warm_pin, _idle, _observe_initial, _read_stopped_pending, _role_uids
    if (not all(map(callable,(prepare_offer,commit_choice))) or type(timeout) is not int
            or not 1<=timeout<=90 or type(warm.deadline) is not int or not 10<=warm.deadline<=720):
        raise ValueError("preview_initial_sequence_bad_bounds")
    _require_existing_lock(cfg,lock_fd)
    uids=_role_uids(cfg)
    if not _idle(*uids):
        raise PermissionError("preview_initial_sequence_prior_roles_active")
    scope_pin=_scope_file_pin(cfg)
    if scope_pin is None:
        return "not_first_origin"
    pin=_check_warm_pin(cfg)
    # Native observation gets the existing phase cap. Remaining time covers
    # three bounded isolated passes/commit plus the model request. Every
    # boundary rechecks the same lock, pin, phase type, and complete stop.
    deadline=time.monotonic()+warm.deadline+timeout+240

    def current():
        _require_existing_lock(cfg,lock_fd)
        return (time.monotonic()<deadline and _scope_file_pin(cfg)==scope_pin and _check_warm_pin(cfg)==pin)

    def stopped():
        if current() is not True or not _idle(*uids):
            raise PermissionError("preview_initial_sequence_stop_pin_or_deadline_lost")

    def prep():
        stopped()
        if not warm._passed:  # Every live WarmStage role consumes one preflight.
            warm.preflight()
        stopped()

    def observe():
        prep()
        try:
            observed=_observe_initial(cfg,warm)
        except RuntimeError as exc:
            if str(exc)!="preview_phase_exit_failed":
                raise
            stopped()
            return False
        stopped()
        return observed is True

    def request_offer():
        prep()
        # Conservatively bound the public inference by the private offer lease.
        end=time.monotonic()+90
        value=prepare_offer(cfg,warm,pin)
        stopped()
        return end,value

    if not followup and not resume_initial and not observe():
        return "failed"
    offer_until,offer=request_offer()
    if resume_initial and not followup and offer=="initial_unmeasured":
        if not observe():
            return "failed"
        offer_until,offer=request_offer()
        if offer=="initial_unmeasured":
            raise PermissionError("preview_initial_measurement_not_retained")
    if offer is None:
        return "exhausted"
    if type(offer) is str:
        from protected_first_alternate_role import PREPARE_DISPOSITIONS
        if offer not in PREPARE_DISPOSITIONS:
            raise PermissionError("preview_initial_sequence_bad_prepare_disposition")
        return offer
    if (type(offer) is not PreparedFirstOffer or not _hex(offer.sourcepack_sha256)
            or type(offer.sealed_offer) is not SealedOffer or not _hex(offer.sealed_offer.sha256)):
        raise PermissionError("preview_initial_sequence_bad_prepared_offer")
    prep()
    left=int(min(deadline,offer_until-30)-time.monotonic())
    if left<1:
        raise TimeoutError("preview_initial_sequence_model_deadline")
    requested=min(timeout,left)
    ModelPacket(offer.public_packet,requested).frame()
    reply=run_model_role(cfg,warm,offer.public_packet,timeout=requested,
                         live=lambda:current() is True and time.monotonic()<offer_until)
    stopped()
    if type(reply) is not ModelReply:
        raise PermissionError("preview_initial_sequence_bad_model_reply")
    choice=_strict_json(reply.response).get("choice")
    if type(choice) is not str:
        raise PermissionError("preview_initial_sequence_bad_model_reply")
    prep()
    if time.monotonic()>=offer_until:
        raise TimeoutError("preview_initial_sequence_offer_deadline")
    decided=commit_choice(cfg,warm,pin,offer,reply)
    stopped()
    if decided!=("declined" if choice=="none" else "selected"):
        raise PermissionError("preview_initial_sequence_wrong_commit_disposition")
    if decided=="declined" or followup:
        return decided
    prep()
    checked=_read_stopped_pending(cfg,warm,pin,first_origin=True,first_sourcepack=offer.sourcepack_sha256)
    stopped()
    if type(checked) is not str or not 1<=len(checked.encode("utf-8"))<=4096:
        raise PermissionError("preview_initial_sequence_missing_verified_projection")
    opened=_strict_json(checked)
    if (canonical(opened)!=checked or opened.get("format")!="eva-preview-pending-first-alternate/1"
            or opened.get("initial_sourcepack_sha256")!=offer.sourcepack_sha256
            or type(opened.get("seal")) is not str or not opened["seal"].startswith(COMPLETED)
            or not all(_hex(opened.get(k)) for k in ("choice_sha256","review_sha256","plan_sha256"))):
        raise PermissionError("preview_initial_sequence_projection_refused")
    return "selected"
