"""V3 isolated post-GO stage entry. Never activates an evaluator authority."""

from contextlib import closing, contextmanager
import os
from pathlib import Path
import sqlite3
import stat
from time import time

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from deployment_material import _cohort, _data_json, _file_bytes
from eva.kernel import canonical, digest
from eva.learning.independent_source_custody import Authority
from eva.learning.method_lifecycle import _hex
from eva.learning.local_custodian_trust import current_local_custodian
from eva.learning.preview_commit_corroboration import _ClosedReadStore
from eva.learning.preview_start import _PreviewProfilePin, _checked_path
from local_custody_bootstrap import _DIR, _publish
from research_evaluator_registration import begin, finalize
from research_registration_sandbox import _BEGIN, _FINAL, _REBUILD


_IN = Path("/registration-input")
_OUT = Path("/registration-output")
_COHORT = Path("/draft-cohort")
_PROFILE = Path("/trial")
_FORMAT = "eva-preview-supervised-v3-registration/1"
_PINS = {"profile_dev", "profile_ino", "database_dev", "database_ino"}
_FIELDS = {"format", "stage", "owner", "cohort_sha256", "applicability_sha256", "approval_sha256",
           "custodian_revision", "deadline", "expires_at", "nonce"}


@contextmanager
def _stopped_origin(owner, lease, live):
    if (type(lease) is not dict or lease.keys() != {"format"} | _PINS
            or lease["format"] != "eva-preview-warm-stopped/1"
            or any(type(lease[key]) is not int or lease[key] < 0 for key in _PINS)
            or live() is not True):
        raise PermissionError("preview_v3_registration_stop_required")
    pin = _PreviewProfilePin(_PROFILE, (lease["profile_dev"], lease["profile_ino"]),
                             (lease["database_dev"], lease["database_ino"]), owner)
    path, _ = _checked_path(pin)

    def stamp(s):
        return s.st_dev, s.st_ino, s.st_nlink, s.st_size, s.st_mtime_ns, s.st_ctime_ns

    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        frozen = stamp(os.fstat(fd))
        if frozen[:2] != pin.db_id or not 1 <= frozen[3] <= 32*1024*1024 or stamp(path.lstat()) != frozen:
            raise PermissionError("preview_v3_registration_origin_changed")
        def validate():
            return live() is True and stamp(os.fstat(fd)) == frozen and stamp(path.lstat()) == frozen

        with closing(sqlite3.connect(f"file:/proc/self/fd/{fd}?mode=ro&immutable=1",
                                      uri=True, timeout=0)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA query_only=ON")
            yield _ClosedReadStore(db), validate
        if not validate():
            raise PermissionError("preview_v3_registration_origin_changed")
        _checked_path(pin)
    finally:
        os.close(fd)


def run_registration(mode, supervisor):
    """Only the exact phase-mounted evaluator may execute this entry."""
    uid = os.geteuid()
    if (uid <= 0 or uid != os.getuid() or os.getegid() != os.getgid()
            or mode not in {_BEGIN, _FINAL, _REBUILD}):
        raise PermissionError("preview_v3_registration_unprotected_role")
    lease = supervisor.stopped()
    if lease is None:
        raise PermissionError("preview_v3_registration_no_stopped_lease")
    def public(name, maximum):
        return _file_bytes(_IN/name, uid=uid, limit=maximum, private=True)
    row = _data_json(public("request.json", 8192))
    fields = _FIELDS | {_BEGIN:set(), _REBUILD:{"stage_sha256","rebuild_binding_sha256"},
                        _FINAL:{"stage_sha256","outer_sha256"}}[mode]
    if (row.keys() != fields or row["format"] != _FORMAT or row["stage"] != mode
            or type(row["owner"]) is not str or not row["owner"]
            or not _hex(row["nonce"])
            or not all(_hex(row[k]) for k in fields if k.endswith("_sha256"))
            or type(row["deadline"]) is not int or not 1 <= row["deadline"] <= 720
            or type(row["expires_at"]) is not int or not time() < row["expires_at"]):
        raise PermissionError("preview_v3_registration_bad_supervised_request")
    def live():
        return supervisor.stopped() == lease and time() < row["expires_at"]

    ofd = os.open(_OUT, _DIR)
    try:
        info = os.fstat(ofd)
        if info.st_uid != uid or stat.S_IMODE(info.st_mode) != 0o700 or os.listdir(ofd):
            raise PermissionError("preview_v3_registration_output_not_empty")
        approved = _data_json(public("custody-approval.json", 131072))
        if digest(approved) != row["approval_sha256"]:
            raise PermissionError("preview_v3_registration_frozen_approval_changed")
        public_key = public("custodian.pub", 32)
        if len(public_key) != 32 or not live():
            raise PermissionError("preview_v3_registration_bad_custody_key")
        custodian = Authority(public_key, row["custodian_revision"])

        def open_cohort():
            return _cohort(_COHORT, row["cohort_sha256"])

        with _stopped_origin(row["owner"], lease, live) as (origin, bound):
            pins = dict(cohort_pin=row["cohort_sha256"], applicability_pin=row["applicability_sha256"],
                        pinned_custodian=custodian, check_live=bound)
            if mode == _BEGIN:
                with open_cohort() as cohort:
                    key, stage = begin(origin, cohort, approved, deadline=row["deadline"],
                                       expires_at=row["expires_at"], nonce=row["nonce"], **pins)
                output = (("reserved-evaluator.ed25519", key.private_bytes_raw()),
                          ("stage.json", canonical(stage).encode()),
                          ("evaluator-begin-ready.json", canonical({
                              "format":"eva-preview-v3-begin-ready/1","stage_sha256":digest(stage),
                              "nonce":row["nonce"],"public_key":stage["public_key"],
                              "revision":stage["spec"]["request"]["evaluator_revision"],
                          }).encode()))
            elif mode == _REBUILD:
                from eva.learning.independent_method_outcome_receipt import ROLE, EvaluatorAuthority, _authority_shape
                from research_outer_custody import rebuild_outer

                stage = _data_json(public("stage.json", 131072))
                rec = _data_json(public("rebuild-binding.json", 16384))
                if (digest(stage)!=row["stage_sha256"] or digest(rec)!=row["rebuild_binding_sha256"]
                        or rec.keys()!={"format","stop","stock","stock_sha256","evaluator"}
                        or rec["format"]!="eva-preview-v3-rebuild-binding/1"
                        or type(rec["stop"]) is not dict or type(rec["stock"]) is not dict
                        or rec["stop"].get("owner")!=row["owner"]
                        or rec["stop"].get("trust_revision")!=row["custodian_revision"]
                        or not _hex(rec["stock_sha256"]) or digest(rec["stock"])!=rec["stock_sha256"]
                        or rec["stock"].get("cohort_sha256")!=row["cohort_sha256"]
                        or rec["stock"].get("applicability_sha256")!=row["applicability_sha256"]
                        or type(rec["evaluator"]) is not dict
                        or rec["evaluator"].keys()!={"public_key","revision"}
                        or not _hex(rec["evaluator"]["public_key"]) or not bound()):
                    raise PermissionError("preview_v3_registration_rebuild_binding_changed")
                evaluator=EvaluatorAuthority(bytes.fromhex(rec["evaluator"]["public_key"]),rec["evaluator"]["revision"],ROLE)
                if not _authority_shape(evaluator):
                    raise PermissionError("preview_v3_registration_rebuild_evaluator")
                expected={"stop_sha256":digest(rec["stop"]),"stock_sha256":rec["stock_sha256"],
                          "expires_at":rec["stock"].get("expires_at")}
                with open_cohort() as cohort:
                    result, proof=rebuild_outer(origin,cohort,approved,stage,stop=rec["stop"],stock=rec["stock"],
                        authenticated_stock_sha256=rec["stock_sha256"],pinned_custodian=custodian,
                        pinned_evaluator=evaluator,reservation={k:row[k] for k in ("nonce","deadline","expires_at")},
                        read_live_binding=lambda:expected if bound() else None)
                if proof!=expected or not bound():
                    raise PermissionError("preview_v3_registration_rebuild_lease_changed")
                output=(("rebuilt.json",canonical({"format":"eva-preview-v3-rebuild-result/1",
                    "stage_sha256":row["stage_sha256"],"binding_sha256":row["rebuild_binding_sha256"],
                    "outer_sha256":digest(result)}).encode()),)
            else:
                stage = _data_json(public("stage.json", 131072))
                outer = _data_json(public("detached-outer.json", 16384))
                if (digest(stage) != row["stage_sha256"] or digest(outer) != row["outer_sha256"]
                        or type(stage.get("spec")) is not dict or type(stage.get("outer")) is not dict
                        or stage["spec"].get("deadline") != row["deadline"]
                        or stage["outer"].get("expires_at") != row["expires_at"]
                        or stage["outer"].get("nonce") != row["nonce"] or not bound()):
                    raise PermissionError("preview_v3_registration_frozen_stage_changed")
                # Authenticate both signatures and the stopped candidate locally
                # before opening either evaluator secret or private corpus.
                from deployment_material import _coordinates
                from research_trial_preparation import verified_research_material

                candidate = {**stage["spec"], "research_scope": outer}
                prepared, _ = _coordinates(candidate)
                with origin.transaction():
                    if current_local_custodian(origin) != custodian:
                        raise PermissionError("preview_v3_registration_custodian_changed")
                    verified_research_material(candidate, prepared, origin)
                if not bound():
                    raise PermissionError("preview_v3_registration_lease_changed")
                key = Ed25519PrivateKey.from_private_bytes(_file_bytes(
                    _IN/"reserved-evaluator.ed25519", uid=uid, limit=32, private=True))
                signed, authority = finalize(origin, open_cohort, approved, stage, outer, key=key, **pins)
                output = (("incoming.json", canonical(signed).encode()),
                          ("evaluator-ready.json", canonical(authority).encode()))
            if not bound():
                raise PermissionError("preview_v3_registration_lease_changed")
            for name, data in output:
                _publish(ofd, name, data, 0o600)
                if not bound():
                    raise PermissionError("preview_v3_registration_lease_changed")
    finally:
        os.close(ofd)
