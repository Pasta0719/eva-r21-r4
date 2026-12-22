"""Bridge the protected stopped custody draft to the existing stock signer."""
import os
from hashlib import sha256

from deployment_material import _data_json, _file_bytes
from enrollment_entry import _RESEARCH_V3, _check_research_draft
from eva.kernel import canonical, digest
from eva.learning.method_lifecycle import _hex
from local_custody_bootstrap import _DIR
from research_custody_approval import publish_first_approval
from research_stock_precommit import approved_material_from_custody
from research_v3_draft_launch import run_custody_draft
from wsl_warm_launch import _trusted_path


def approve_native_draft(cfg, role, *, lock_fd, stopped_lookup, read_stopped_report,
                         closed_exposure=None):
    """Resolve fixed custody staging and approve the exact isolated draft.

    The protected caller supplies a live stopped report from the actual DB
    under the current phase lease, never an operator/EVA-supplied summary.
    This phase opens no evaluator key and grants no evaluator authority.
    """
    from first_alternate_sequence import _require_existing_lock

    if os.getuid() != 0 or os.geteuid() != 0:
        raise PermissionError("preview_v3_custody_needs_root")
    _require_existing_lock(cfg, lock_fd)
    stopped = stopped_lookup()
    if type(stopped) is not dict or not stopped:
        raise PermissionError("preview_v3_custody_no_stopped_report")
    stopped = dict(stopped)
    path = cfg["state"] / "v3-registration" / "draft"
    approval_dir = cfg["state"] / "v3-registration" / "approval"
    request = path / "custody.request.json"
    precommit = path / "research-precommit.json"
    index = cfg["trust"] / "scope-index.json"
    _trusted_path(approval_dir, directory=True, private=True)

    def read_inputs():
        for f, uid in ((request, role.evaluator_uid), (precommit, 0), (index, 0)):
            _trusted_path(f, leaf_uid=uid)
        return (_file_bytes(request, uid=role.evaluator_uid, limit=131072, private=True),
                _file_bytes(precommit, uid=0, limit=24576, private=False),
                _file_bytes(index, uid=0, limit=16384, private=False))

    initial = read_inputs()
    row, lock, trusted_index = map(_data_json, initial)
    if (any(canonical(value).encode() != blob for value, blob in zip((row, lock, trusted_index), initial))
            or row.get("format") != _RESEARCH_V3
            or lock != {"format":"eva-preview-bound-research-precommit/1", "index":trusted_index,
                        "pin":row.get("applicability_sha256"), "retained_components":[]}
            or _hex(lock.get("pin")) is not True or digest(trusted_index) != lock["pin"]):
        raise PermissionError("preview_v3_custody_wrong_current_precommit")
    _check_research_draft("custody", row)
    current = read_stopped_report()
    names = {"owner":"owner", "plan":"plan_hash", "submission_key":"submission_key",
             "submission_sha256":"pinned_submission_sha256"}
    if type(current) is not dict or any(current.get(key) != row[field] for key, field in names.items()):
        raise PermissionError("preview_v3_custody_wrong_stopped_candidate")
    current = dict(current)

    def checked():
        _require_existing_lock(cfg, lock_fd)
        if (stopped_lookup() != stopped or read_stopped_report() != current or read_inputs() != initial):
            raise PermissionError("preview_v3_custody_binding_changed")
        return approved_material_from_custody(cfg, request=row, stop=current, stopped_lookup=stopped_lookup)

    stock, binding, inventory = checked()
    exposure_pin = None if closed_exposure is None else closed_exposure(current, stock, inventory)
    if closed_exposure is not None and not _hex(exposure_pin):
        raise PermissionError("preview_v3_custody_exposure_unproved")

    def live():
        try:
            new_stock, new_binding, new_inventory = checked()
            if (closed_exposure is not None
                    and closed_exposure(current, new_stock, new_inventory) != exposure_pin):
                return None
        except (OSError, ValueError):
            return None
        return binding if (stock, binding, inventory) == (new_stock, new_binding, new_inventory) else None

    def authorized_pins(lease):
        if lease == stopped and live() == binding:
            return {"request_sha256":sha256(initial[0]).hexdigest(),
                    "precommit_sha256":sha256(initial[1]).hexdigest()}
        return None

    raw = run_custody_draft(cfg, role, lock_fd=lock_fd, stopped_lookup=stopped_lookup,
                            authorized_pins=authorized_pins)
    draft = _data_json(raw)
    if canonical(draft).encode() != raw or live() != binding:
        raise PermissionError("preview_v3_custody_binding_changed")
    fd = os.open(approval_dir, _DIR)
    try:
        info = os.fstat(fd)
        if not os.path.samestat(info, approval_dir.lstat()) or os.listdir(fd) or live() != binding:
            raise PermissionError("preview_v3_custody_publication_unproved")
        publish_first_approval(
            request=row, draft=draft, stop=current, independently_pinned_sha256=lock["pin"],
            stock=stock, authenticated_stock_sha256=binding["stock_sha256"], read_live_binding=live,
            root_key_path=cfg["state"] / "machine-custody" / "custodian.ed25519",
            root_public_path=cfg["trust"] / "custodian.pub", approval_dir=fd)
        from pathlib import Path
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        from research_trial_preparation import _signature
        from research_custody_approval import FORMAT
        packet_raw = _file_bytes(Path(f"/proc/self/fd/{fd}/research-custody.json"),
                                 uid=0, limit=131072, private=True)
        packet = _data_json(packet_raw)
        statement = draft["draft"]["statement"]
        attestation = packet.get("attestation")
        if (canonical(packet).encode() != packet_raw or set(packet) != {"format","request","attestation"}
                or packet["format"] != FORMAT or packet["request"] != row
                or type(attestation) is not dict or set(attestation) != {"statement","signature"}
                or attestation["statement"] != statement):
            raise PermissionError("preview_v3_custody_publication_unproved")
        try:
            public = _file_bytes(cfg["trust"] / "custodian.pub", uid=0, limit=32, private=False)
            Ed25519PublicKey.from_public_bytes(public).verify(
                _signature(attestation["signature"]), canonical(statement).encode())
        except (ValueError, InvalidSignature):
            raise PermissionError("preview_v3_custody_publication_unproved") from None
        if live() != binding or not os.path.samestat(info, approval_dir.lstat()):
            raise PermissionError("preview_v3_custody_binding_changed")
        return packet_raw
    finally:
        os.close(fd)
