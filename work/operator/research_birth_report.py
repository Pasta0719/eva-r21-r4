"""Fresh-identity trust pin; authenticated via the existing READY socket."""
import os
from pathlib import Path
import stat

from eva.cognition.parent_result import _uuid
from eva.kernel import canonical
from eva.learning.qualified_method_admission import _official_recovery_era


def coordinates(profile, *, uid):
    root = Path(profile).lstat()
    db = (Path(profile) / "eva.sqlite").lstat()
    if (not stat.S_ISDIR(root.st_mode) or not stat.S_ISREG(db.st_mode)
            or root.st_uid != uid or db.st_uid != uid or db.st_nlink != 1
            or stat.S_IMODE(root.st_mode) != 0o700 or stat.S_IMODE(db.st_mode) != 0o600):
        raise PermissionError("preview_birth_profile_untrusted")
    if any(os.path.lexists(Path(profile) / ("eva.sqlite" + suffix))
           for suffix in ("-wal", "-shm", "-journal", ".recovery-required")):
        raise PermissionError("preview_birth_database_not_cleanly_stopped")
    return {"root": [root.st_dev, root.st_ino], "db": [db.st_dev, db.st_ino]}


def checked_birth(raw, expected_public):
    from hashlib import sha256
    from deployment_material import _data_json
    try:
        row = _data_json(raw)
    except (ValueError, UnicodeError):
        raise PermissionError("preview_birth_report_invalid") from None
    if (type(row) is not dict or set(row) != {"owner", "revision", "public_sha256", "profile"}
            or canonical(row).encode() != raw or not _uuid(row["owner"])
            or not _official_recovery_era(row["revision"])
            or row["public_sha256"] != sha256(expected_public).hexdigest()
            or type(row["profile"]) is not dict or set(row["profile"]) != {"root", "db"}
            or any(type(pair) is not list or len(pair) != 2 or
                   any(type(v) is not int or not 0 <= v < 2**64 for v in pair)
                   for pair in row["profile"].values())):
        raise PermissionError("preview_birth_report_invalid")
    return row


def send_birth(gate, *, owner, revision, public, profile):
    from hashlib import sha256
    packet = canonical({"owner": owner, "revision": revision,
                        "public_sha256": sha256(public).hexdigest(), "profile": profile}).encode()
    checked_birth(packet, public)
    if gate.send(packet) != len(packet) or gate.recv(3) != b"OK":
        raise PermissionError("preview_birth_report_not_acknowledged")


def read_birth(cfg, *, founder_pin):
    """Read the immutable root witness, never recover trust from the live DB."""
    from deployment_material import _file_bytes
    from wsl_warm_launch import _trusted_path

    path = cfg["state"] / "research-birth.json"
    public = cfg["trust"] / "custodian.pub"
    for item in (path, public):
        _trusted_path(item)
    raw = _file_bytes(path, uid=0, limit=2048, private=True)
    key = _file_bytes(public, uid=0, limit=32, private=False)
    if len(key) != 32 or key == bytes(32):
        raise PermissionError("preview_birth_report_invalid")
    row = checked_birth(raw, key)
    if row["profile"] != founder_pin:
        raise PermissionError("preview_birth_profile_binding_changed")
    return row


def read_transferred_birth(cfg, *, founder_pin, warm_pin, include_transfer=False):
    """Connect authentic birth to the supervisor's exact founder→warm transfer."""
    from deployment_material import _data_json, _file_bytes
    from eva.kernel import digest
    from eva.learning.method_lifecycle import _hex
    from wsl_warm_launch import _trusted_path

    row = read_birth(cfg, founder_pin=founder_pin)
    path = cfg["state"] / "research-birth-transfer.json"
    _trusted_path(path)
    raw = _file_bytes(path, uid=0, limit=2048, private=True)
    try:
        receipt = _data_json(raw)
    except (ValueError, UnicodeError):
        raise PermissionError("preview_birth_transfer_invalid") from None
    if (type(receipt) is not dict or set(receipt) != {"birth_sha256", "warm", "copied_sha256"}
            or canonical(receipt).encode() != raw or receipt["birth_sha256"] != digest(row)
            or receipt["warm"] != warm_pin or not _hex(receipt["copied_sha256"])):
        raise PermissionError("preview_birth_transfer_invalid")
    return {**row, "transfer_sha256": digest(receipt)} if include_transfer else row
