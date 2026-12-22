"""Read only a protected custody statement closing the disposable exposure scope.

No model data, corpus labels or private key crosses this boundary. Evidence
digests attest what the independent producer has checked, not what the candidate
reports. The producer must witness sealing before exposure and withhold a
statement on an incomplete history.
"""
import os
from time import time

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from deployment_material import _data_json, _file_bytes
from eva.kernel import canonical, digest
from eva.learning.method_lifecycle import _hex
from research_trial_preparation import _signature

DOMAIN = "eva-preview-v3-disposable-exposure/1"
_EVIDENCE = {
    "preseal_sha256", "visible_sources_sha256", "model_input_history_sha256",
    "shared_history_sha256",
}


def verify(raw, *, public, birth, report, lease, stock, blind_inventory, now):
    """Tie the independent evidence to this live run's verified coordinates."""
    try:
        if type(raw) is not bytes or not 1 <= len(raw) <= 4096:
            raise ValueError()
        row = _data_json(raw)
        if (type(row) is not dict or set(row) != {"statement", "signature"}
                or type(row["statement"]) is not dict or canonical(row).encode() != raw):
            raise ValueError()
        statement = row["statement"]
        if not (type(birth) is dict and type(report) is dict and
                type(lease) is dict and lease and type(stock) is dict and
                type(blind_inventory) is tuple and blind_inventory and
                type(public) is bytes and len(public) == 32 and
                birth.get("owner") == report.get("owner") and birth.get("owner") and
                _hex(birth.get("transfer_sha256"))):
            raise ValueError()
        expected = {"format": DOMAIN, "birth_sha256": digest(birth),
                    "origin_sha256": digest(report), "lease_sha256": digest(lease),
                    "stock_sha256": digest(stock), "reservations_sha256": digest(blind_inventory),
                    "expires_at": stock["expires_at"]}
        if (set(statement) != _EVIDENCE | expected.keys()
                or any(statement[k] != v for k, v in expected.items())
                or any(not _hex(statement[k]) for k in _EVIDENCE)
                or type(statement["expires_at"]) is not int or now >= statement["expires_at"]):
            raise ValueError()
        Ed25519PublicKey.from_public_bytes(public).verify(
            _signature(row["signature"]), canonical(statement).encode())
    except (InvalidSignature, KeyError, TypeError, ValueError, OverflowError):
        raise PermissionError("preview_v3_exposure_join_unproved") from None
    return digest(row)


def checked(cfg, *, public, birth, report, stopped_lookup, stock, blind_inventory):
    """Read a root-only independent statement twice under the caller's stop."""
    from wsl_preview import _trusted_path

    lease = stopped_lookup()
    if type(lease) is not dict or not lease:
        raise PermissionError("preview_v3_exposure_join_unstopped")
    lease = dict(lease)
    path = cfg["state"] / "research-exposure-approval.json"

    def read():
        _trusted_path(path)
        return _file_bytes(path, uid=0, limit=4096, private=True)

    try:
        raw = read()
        result = verify(raw, public=public, birth=birth, report=report, lease=lease,
                        stock=stock, blind_inventory=blind_inventory, now=time())
        from research_founder_capture import BASELINE, UNTRACED, armed, match_review
        if armed(cfg) or any(os.path.lexists(cfg["state"]/n) for n in (BASELINE, UNTRACED)):
            match_review(cfg, _data_json(raw)["statement"], birth, public)
        if (stopped_lookup() == lease and read() == raw and stopped_lookup() == lease
                and time() < stock["expires_at"]):
            return result
    except FileNotFoundError:
        raise PermissionError("preview_v3_exposure_join_missing") from None
    raise PermissionError("preview_v3_exposure_join_changed")
