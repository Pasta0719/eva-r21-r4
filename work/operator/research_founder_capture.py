"""Protected start/stop evidence for the existing one-use isolated Founder relay.

No local signature is issued here. Checking the receipt cannot establish
unseen evaluation content or external provider/shared-history properties.
"""
from hashlib import sha256
import os
from time import time

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from continuation_limits import frames
from deployment_material import _data_json, _file_bytes
from eva.kernel import canonical, digest
from eva.learning.method_lifecycle import _hex
from first_alternate_sequence import _require_existing_lock
from research_exposure_issuer import _PRESEAL, reviewed_preseal
from research_trial_preparation import _signature
from research_wire_trace import MAX_CUSTODY_BYTES, RelayTrace

PRESEAL = "research-founder-preseal.json"
START = "research-founder-capture-start.json"
CLOSED = "research-founder-capture-closed.json"
WIRE_REVIEW = "research-founder-protected-wire-review.json"
BASELINE = "research-founder-birth-snapshot.json"
UNTRACED = "research-founder-untraced-start.json"
_SIGNED = "eva-preview-v3-founder-preseal-binding/1"
INPUT_PROJECTION = "research-founder-protected-inputs.json"
PRESEAL_REVIEW = "research-founder-preseal-review.json"
PRESEAL_REVIEW_PIN = "research-founder-preseal-review.sha256"
A_POLICY_PIN = "research-formal-a-policy.sha256"


def armed(cfg):
    state = cfg["state"]
    return any(os.path.lexists(state / name) for name in (
        PRESEAL, START, CLOSED, WIRE_REVIEW, INPUT_PROJECTION, PRESEAL_REVIEW,
        PRESEAL_REVIEW_PIN, A_POLICY_PIN, "v3-registration/preseal"))


def _read(path, *, limit=8192, private=True):
    from wsl_preview import _trusted_path
    _trusted_path(path)
    return _file_bytes(path, uid=0, limit=limit, private=private)


def birth_snapshot(cfg, birth, pin):
    """Hash the exact new founder DB, never parse or output its contents."""
    from wsl_preview import _check_warm_pin, _trusted_path
    path = cfg["founder"] / "eva.sqlite"
    _trusted_path(path, leaf_uid=cfg["founder_uid"])
    def stamp(s):
        return s.st_dev,s.st_ino,s.st_uid,s.st_mode,s.st_size,s.st_mtime_ns,s.st_ctime_ns,s.st_nlink
    before = stamp(path.lstat())
    if any(os.path.lexists(path.with_name(path.name + s)) for s in
           ("-wal", "-shm", "-journal", ".recovery-required")):
        raise PermissionError("preview_founder_birth_snapshot_not_stopped")
    data = _file_bytes(path, uid=cfg["founder_uid"], limit=32*1024*1024, private=True)
    if (before != stamp(path.lstat()) or pin != _check_warm_pin(cfg, founder=True)
            or any(os.path.lexists(path.with_name(path.name + s)) for s in
                   ("-wal", "-shm", "-journal", ".recovery-required"))):
        raise PermissionError("preview_founder_birth_snapshot_changed")
    return {"birth_sha256": digest(birth), "database_sha256": sha256(data).hexdigest()}


def checked_preseal(raw, public, birth, *, now):
    try:
        row = _data_json(raw)
        statement = row["statement"]
        if (set(row) != {"statement", "signature"} or type(statement) is not dict
                or set(statement) != {"format", "birth_sha256", "preseal"}
                or statement["format"] != _SIGNED or statement["birth_sha256"] != digest(birth)
                or len(public) != 32 or sha256(public).hexdigest() != birth["public_sha256"]):
            raise ValueError()
        inner = canonical(statement["preseal"]).encode()
        pin = sha256(inner).hexdigest()
        p = reviewed_preseal(inner,pin)
        if (any(not _hex(p[k]) or p[k] == "0"*64 for k in
                ("cohort_sha256", "sources_sha256", "blind_pool_sha256"))
                or any(type(p[k]) is not int for k in ("frozen_at", "expires_at"))
                or not 0 < p["frozen_at"] <= now < p["expires_at"]):
            raise ValueError()
        Ed25519PublicKey.from_public_bytes(public).verify(
            _signature(row["signature"]), canonical(statement).encode())
        return pin, p["expires_at"]
    except (InvalidSignature, TypeError, ValueError, KeyError, PermissionError, OverflowError, RecursionError):
        raise PermissionError("preview_founder_preseal_unproved") from None


def _commit(cfg, name, row):
    from wsl_preview import _DIR, _write_profile_pin
    _write_profile_pin(cfg, name, row)
    fd = os.open(cfg["state"], _DIR)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def note_untraced_start(cfg, *, lock_fd):
    """Never treat a launch outside the relay as a fresh captured birth."""
    _require_existing_lock(cfg, lock_fd)
    state = cfg["state"]
    if os.path.lexists(state / BASELINE) and not os.path.lexists(state / UNTRACED):
        _commit(cfg, UNTRACED, {"format":"eva-preview-v3-founder-untraced-start/1"})


def run(cfg, warm, *, lock_fd, review_visible=None, review_factory=None, check_material=None):
    from research_birth_report import read_birth, read_transferred_birth
    from wsl_preview import _check_warm_pin, _idle, _role_uids, _run_founder

    if (not callable(review_visible) and not callable(review_factory)
            or review_visible is not None and review_factory is not None
            or check_material is not None and not callable(check_material)):
        raise PermissionError("preview_founder_capture_reviewer_unavailable")
    _require_existing_lock(cfg, lock_fd)
    state = cfg["state"]
    if (not _idle(*_role_uids(cfg)) or any(os.path.lexists(state / name)
            for name in (START, CLOSED, WIRE_REVIEW, UNTRACED, "profile.json", "research-birth-transfer.json"))):
        raise PermissionError("preview_founder_capture_already_started")
    found = _check_warm_pin(cfg, founder=True)
    birth = read_birth(cfg, founder_pin=found)
    public_path = cfg["trust"] / "custodian.pub"
    public = _read(public_path, limit=32, private=False)
    preseal_path = state / PRESEAL
    raw = _read(preseal_path)
    timestamp = int(time())
    preseal, expires = checked_preseal(raw, public, birth, now=timestamp)
    base = _data_json(_read(state / BASELINE, limit=2048))
    if base != birth_snapshot(cfg, birth, found):
        raise PermissionError("preview_founder_prestart_history_changed")

    def guard():
        _require_existing_lock(cfg, lock_fd)
        if (time() >= expires or not _idle(*_role_uids(cfg)) or read_birth(cfg, founder_pin=found) != birth
                or _read(preseal_path) != raw or _read(public_path, limit=32, private=False) != public):
            raise PermissionError("preview_founder_preseal_changed")

    guard()
    seal=_data_json(raw)["statement"]["preseal"]
    materials=check_material(seal) if check_material is not None else None
    if check_material is not None and materials is None:
        raise PermissionError("preview_founder_preseal_material_unavailable")
    if review_factory is not None:
        review_visible=review_factory(seal,birth)
    if not callable(review_visible):
        raise PermissionError("preview_founder_capture_reviewer_unavailable")
    guard()
    start = {"format":"eva-preview-v3-founder-capture-start/1", "birth_sha256":digest(birth),
             "baseline_sha256":digest(base), "preseal_sha256":preseal, "started_at":timestamp}
    def verify_material():
        if check_material is not None and check_material(seal)!=materials:
            raise PermissionError("preview_founder_preseal_material_changed")
    verify_material()
    _commit(cfg, START, start)
    guard()
    verify_material()
    maximum = frames(cfg["warm_seconds"])
    trace = RelayTrace(maximum=maximum, custody_bytes=MAX_CUSTODY_BYTES)
    captured = _run_founder(cfg, warm, relay_trace=trace)
    guard()
    if (type(captured) is not dict or set(captured) != {"relay", "visible_sources_sha256"}
            or not _hex(captured["visible_sources_sha256"]) or _data_json(_read(state / START)) != start):
        raise PermissionError("preview_founder_capture_not_closed")
    moved = read_transferred_birth(cfg, founder_pin=found, warm_pin=_check_warm_pin(cfg), include_transfer=True)
    if ({k:v for k,v in moved.items() if k != "transfer_sha256"} != birth
            or not _hex(moved.get("transfer_sha256"))):
        raise PermissionError("preview_founder_capture_transfer_changed")
    guard()
    if captured["relay"] != trace.receipt():
        raise PermissionError("preview_founder_capture_relay_changed")
    from research_relay_review import review
    from wsl_preview import _research_stopped_lease
    warm_pin = _check_warm_pin(cfg)
    current = _research_stopped_lease(cfg, warm_pin)
    lease = current()
    if type(lease) is not dict or not lease:
        raise PermissionError("preview_founder_capture_lease_missing")
    lease = dict(lease)

    def stopped():
        guard()
        return (current() == lease and _check_warm_pin(cfg) == warm_pin
                and read_transferred_birth(cfg, founder_pin=found, warm_pin=warm_pin,
                                           include_transfer=True) == moved
                and current() == lease)

    # The independent approver supplies the reviewed policy, not a decision
    # from the model. The transcript exists only during this call.
    checked = review(trace.take_custody_records(), expected=captured["relay"], maximum=maximum,
                     still_stopped=stopped, review_visible=review_visible)
    if not stopped():
        raise PermissionError("preview_founder_capture_lease_lost")
    _commit(cfg, WIRE_REVIEW, {"format":"eva-preview-v3-founder-wire-review/1",
                              "start_sha256":digest(start), "birth_transfer_sha256":digest(moved),
                              "lease_sha256":digest(lease), "relay_sha256":checked,
                              "visible_sources_sha256":captured["visible_sources_sha256"]})
    if not stopped():
        raise PermissionError("preview_founder_capture_lease_lost")
    guard()
    _commit(cfg, CLOSED, {"format":"eva-preview-v3-founder-capture-closed/1", "start_sha256":digest(start),
                         "birth_transfer_sha256":digest(moved), "closed_at":int(time()), **captured})


def match_review(cfg, statement, birth, public, *, closed_dossier=False):
    """No approval without joining independently reviewed and observed fields."""
    state = cfg["state"]
    founder = {k:v for k,v in birth.items() if k != "transfer_sha256"}
    try:
        if os.path.lexists(state / UNTRACED):
            raise PermissionError("preview_founder_untraced_start")
        artifacts = tuple(_read(state/name) for name in (PRESEAL, START, CLOSED, WIRE_REVIEW))
        preseal, _ = checked_preseal(artifacts[0], public, founder, now=time())
        start, closed, reviewed = map(_data_json, artifacts[1:])
        relay = closed["relay"]
        if (set(start) != {"format","birth_sha256","baseline_sha256","preseal_sha256","started_at"}
                or start["format"] != "eva-preview-v3-founder-capture-start/1"
                or start["birth_sha256"] != digest(founder) or start["preseal_sha256"] != preseal
                or not _hex(start["baseline_sha256"])
                or set(closed) != {"format","start_sha256","birth_transfer_sha256","closed_at","relay","visible_sources_sha256"}
                or closed["format"] != "eva-preview-v3-founder-capture-closed/1"
                or closed["start_sha256"] != digest(start) or closed["birth_transfer_sha256"] != digest(birth)
                or type(start["started_at"]) is not int or type(closed["closed_at"]) is not int
                or not 0 < start["started_at"] <= closed["closed_at"] <= time()
                or (closed_dossier and (statement["capture_started_at"],statement["capture_ended_at"])
                    != (start["started_at"],closed["closed_at"]))
                or type(relay) is not dict or set(relay) != {"count","relay_sha256","terminal"}
                or type(relay["count"]) is not int or relay["count"] <= 0
                or relay["terminal"] != "founder_evidence_ready" or not _hex(relay["relay_sha256"])
                or (statement["preseal_sha256"],statement["visible_sources_sha256"],statement["model_input_history_sha256"])
                    != (preseal,closed["visible_sources_sha256"],relay["relay_sha256"])
                or reviewed != {"format":"eva-preview-v3-founder-wire-review/1",
                                "start_sha256":digest(start), "birth_transfer_sha256":digest(birth),
                                "lease_sha256":statement["lease_sha256"], "relay_sha256":relay["relay_sha256"],
                                "visible_sources_sha256":closed["visible_sources_sha256"]}
                or not _hex(reviewed["lease_sha256"]) or not _hex(reviewed["visible_sources_sha256"])
                or tuple(_read(state/name) for name in (PRESEAL, START, CLOSED, WIRE_REVIEW)) != artifacts):
            raise ValueError()
    except (FileNotFoundError, KeyError, TypeError, ValueError, PermissionError):
        raise PermissionError("preview_founder_capture_review_mismatch") from None
