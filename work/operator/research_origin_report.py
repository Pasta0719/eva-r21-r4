"""Read-only v3 origin report over the existing supervised pending channel."""
from eva.cognition.parent_result import _uuid
from eva.kernel import canonical
from eva.learning.method_lifecycle import _hex
from eva.learning.qualified_method_admission import _official_recovery_era
from eva.learning.research_submission import PREFIX

MODE = "pending-research"
ENTRY = "/eva/operator/wsl_evaluator_entry.py"
FIELDS = {"owner", "parent", "epoch", "plan", "submission_key", "submission_sha256",
          "trust_revision", "recovery_era"}
INVENTORY = "eva-preview-research-origin-inventory/1"
MAX_ITEMS = 4
MAX_SCAN = 16
ITEM = {"submission_key", "submission_sha256", "plan"}
PINS = {"profile_dev", "profile_ino", "database_dev", "database_ino"}


def _key(key):
    return type(key) is str and key.startswith(PREFIX) and _hex(key[len(PREFIX):])


def request(raw):
    from deployment_material import _data_json
    try:
        row = _data_json(raw)
    except (UnicodeError, ValueError):
        raise PermissionError("preview_research_origin_report_bad_request") from None
    inventory = type(row) is dict and row.get("format") == INVENTORY
    if (type(row) is not dict or set(row) !=
            {"owner", "format" if inventory else "submission_key", "custodian_hex", "trust_revision", "lease"}
            or canonical(row).encode() != raw or not _uuid(row["owner"])
            or (not inventory and not _key(row["submission_key"])) or not _hex(row["custodian_hex"])
            or not _official_recovery_era(row["trust_revision"])
            or type(row["lease"]) is not dict or set(row["lease"]) != PINS | {"format"}
            or row["lease"]["format"] != "eva-preview-warm-stopped/1"
            or any(type(row["lease"][k]) is not int or row["lease"][k] < 0 for k in PINS)):
        raise PermissionError("preview_research_origin_report_bad_request")
    return row


def checked_report(raw, row):
    from deployment_material import _data_json
    try:
        if len(raw) > 2048:
            raise ValueError("oversized report")
        report = _data_json(raw)
    except (UnicodeError, ValueError):
        raise PermissionError("preview_research_origin_report_bad_payload") from None
    if row.get("format") == INVENTORY:
        from eva.kernel import digest
        if (type(report) is not dict or set(report) != (FIELDS - ITEM) | {"format", "request_sha256", "items"}
                or canonical(report).encode() != raw
                or report["format"] != INVENTORY or report["request_sha256"] != digest(row)
                or any(report[k] != row[k] for k in ("owner", "trust_revision"))
                or not _hex(report["parent"]) or type(report["epoch"]) is not int
                or not 0 <= report["epoch"] < 2**63
                or (report["recovery_era"] is not None and not _official_recovery_era(report["recovery_era"]))
                or type(report["items"]) is not list or len(report["items"]) > MAX_ITEMS
                or any(type(item) is not dict or set(item) != ITEM or not _key(item["submission_key"])
                       or not all(_hex(item[k]) for k in ("submission_sha256", "plan"))
                       for item in report["items"])):
            raise PermissionError("preview_research_origin_report_bad_inventory")
        keys = [item["submission_key"] for item in report["items"]]
        if keys != sorted(set(keys)):
            raise PermissionError("preview_research_origin_report_bad_inventory")
        return report
    if (type(report) is not dict or set(report) != FIELDS
            or canonical(report).encode() != raw
            or any(report[k] != row[k] for k in ("owner", "submission_key", "trust_revision"))
            or not all(_hex(report[k]) for k in ("parent", "plan", "submission_sha256"))
            or type(report["epoch"]) is not int or not 0 <= report["epoch"] < 2**63
            or (report["recovery_era"] is not None and not _official_recovery_era(report["recovery_era"]))):
        raise PermissionError("preview_research_origin_report_bad_payload")
    return report


def run(sock, raw):
    from eva.learning.independent_source_custody import Authority
    from research_registration_entry import _stopped_origin
    from stopped_research_intake import read_proposal_coordinates, read_proposal_inventory

    row = request(raw)
    # Immutable child bind checks destination and inode before and after
    # reading; the parent holds the stop/phase lock and rechecks on return.
    with _stopped_origin(row["owner"], row["lease"], lambda: True) as (origin, live):
        custodian = Authority(bytes.fromhex(row["custodian_hex"]), row["trust_revision"])
        if row.get("format") == INVENTORY:
            coordinates = read_proposal_inventory(origin, row, pinned_custodian=custodian, stop_lease=live)
        else:
            coordinates = read_proposal_coordinates(origin, row["submission_key"],
                pinned_custodian=custodian, stop_lease=live)
    packet = canonical(coordinates).encode()
    checked_report(packet, row)
    if sock.send(packet) != len(packet) or sock.recv(3) != b"OK":
        raise PermissionError("preview_research_origin_report_not_acknowledged")
