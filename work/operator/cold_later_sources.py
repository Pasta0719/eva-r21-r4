"""Fixed data-only admission of new proof-bound later observations."""
from hashlib import sha256
from pathlib import Path
import json
import re
import time

from deployment_material import _data_json, _file_bytes
from eva.kernel import canonical, digest
from eva.learning.method_lifecycle import _hex
from eva.learning import input_signature
from eva.perception.example_manifest import parse_selected_table
from eva.perception.file_access import _linux_mounts, policy
from wsl_preview import _trusted_path

_NAME = re.compile(r"[A-Za-z0-9_-]{1,70}\.(?:json|csv)")
_MAX_BYTES = 32000


def _study_scope(expected):
    # All fields are frozen before measurement, so the independent operator
    # can register later data before the original short-lived receipt exists.
    return digest(["eva-preview-later-source-scope/1", expected.owner,
                   expected.evaluated_parent, expected.parent_pointer_epoch,
                   expected.study_protocol_id, expected.protocol_precommit,
                   expected.intent_hash, expected.plan_hash, expected.applicability_sha256,
                   expected.comparison_evidence_manifest_sha256])


async def _admit_later_sources(app, trust, receipt, *, authority):
    """Only the cold trusted driver may admit these root-authorized paths.

    Readiness and signed installed-lineage verification must precede this
    operation. No permissions are changed and the existing observation API
    checks the bytes before indexing. No session/diagnosis is selected here.
    """
    root = Path(trust) / "later-sources"
    _trusted_path(root, directory=True)
    _linux_mounts(root)
    manifest = root / "sources.json"
    current = lambda: _file_bytes(manifest, uid=0, limit=8192, private=False)
    raw = current()
    control = _data_json(raw)
    expires = json.loads(receipt.raw)["expires_at"]

    scope = _study_scope(receipt.expected)

    def require_current():
        if (time.time() >= min(expires, control["expires_at"]) or current() != raw
                or authority(receipt.expected) is None):
            raise PermissionError("preview_later_source_authority_changed")

    if (set(control) != {"format", "study_scope", "method_id", "expires_at", "files"}
            or control["format"] != "eva-preview-later-sources/1"
            or control["study_scope"] != scope
            or control["method_id"] != receipt.link.method_id
            or type(control["expires_at"]) is not int
            or not time.time() < min(expires, control["expires_at"])
            or type(control["files"]) is not dict
            or len(control["files"]) != 3
            or not all(type(name) is str and _NAME.fullmatch(name) and name != "sources.json"
                       and _hex(hexdigest) for name, hexdigest in control["files"].items())
            or len(set(control["files"].values())) != len(control["files"])):
        raise PermissionError("preview_later_source_manifest_unbound")
    require_current()
    file_control = policy(app.store)
    pending, schemas, splits, seen_inputs = [], set(), set(), set()
    for name, hexdigest in sorted(control["files"].items()):
        path = file_control.local(root/name, scope="manual")
        _trusted_path(path)
        content = _file_bytes(path, uid=0, limit=_MAX_BYTES, private=False)
        if sha256(content).hexdigest() != hexdigest:
            raise PermissionError("preview_later_source_digest_changed")
        parsed = parse_selected_table(content.decode("utf-8-sig","strict"), path.suffix)
        if not parsed:
            raise PermissionError("preview_later_source_untyped")
        spec, split, rows = parsed
        names = [input_signature(row[0]) for row in rows]
        if split in splits or len(set(names)) != len(names) or seen_inputs.intersection(names):
            raise PermissionError("preview_later_source_split_overlap")
        schemas.add(canonical(spec))
        splits.add(split)
        seen_inputs.update(names)
        obs = digest(["eva-preview-cold-observation/1", scope, name, hexdigest])
        if app.store.get("observed_documents", obs) or app.store.get("events", obs):
            raise PermissionError("preview_later_source_already_observed")
        pending.append((path, hexdigest, obs))

    if len(schemas) != 1 or splits != {"training", "holdout", "replay"}:
        raise PermissionError("preview_later_source_scope_mixed")
    for path, hexdigest, obs in pending:
        require_current()
        if policy(app.store) != file_control:
            raise PermissionError("preview_later_source_h2_changed")
        await app.observe_file(path, job_id=obs, expected_sha256=hexdigest)
    require_current()

    def source_lease():
        try:
            require_current()
        except (OSError, ValueError, TypeError):
            return False
        return policy(app.store) == file_control

    return source_lease
