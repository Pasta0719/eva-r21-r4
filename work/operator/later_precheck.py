"""Read only the prepared metadata and scoped later files before consuming the trial."""
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

from cold_later_sources import _MAX_BYTES, _NAME, _study_scope
from deployment_material import _trial_format, _authority, _coordinates, _data_json, _file_bytes
from eva.kernel import digest
from eva.learning.typed_method_inheritance import SCOPE
from eva.learning.preview_operator_host import _private_path
from eva.perception.file_access import _linux_mounts
from method_handoff import read_pending
from wsl_preview import _trusted_path


def _read_trial_spec(cfg):
    uid = cfg["evaluator_uid"]
    protected_trial = cfg["private"]/"trial"
    _trusted_path(cfg["private"], leaf_uid=uid, private=True, directory=True)
    _private_path(protected_trial, evaluator=uid, owner=uid)
    spec = _data_json(_file_bytes(protected_trial/"trial.json", uid=uid, limit=131072, private=True))
    _trial_format(spec)
    return spec


def _require_later_before_warm(cfg, pin):
    from cold_later_draft import later_documents

    uid = cfg["evaluator_uid"]
    spec = _read_trial_spec(cfg)
    if _trial_format(spec)!=1:
        raise PermissionError("preview_first_trial_requires_machine_scope")
    request, coords = _coordinates(spec)
    scope = request.scope
    enrolled = _authority(cfg["trust"]/"current-evaluator.json", scope)
    if (enrolled is None or enrolled.revision != request.evaluator_revision
            or sha256(enrolled.public_key).hexdigest() != request.evaluator_key_sha256):
        raise PermissionError("preview_later_no_current_evaluator")
    pending = read_pending(cfg["warm"], pin, supervisor_uid=uid)
    if (pending["owner"], pending["parent"], pending["epoch"]) != (
            scope.owner, scope.evaluated_parent, scope.pointer_epoch):
        raise PermissionError("preview_later_trial_origin_changed")
    grant = spec["grant"]
    live = [item for item in pending["items"]
            if item["intent_key"] == grant["intent_key"] and item["plan_sha256"] == scope.plan_sha256
            and {"review_key": grant["review_key"], "review_sha256": grant["review_hash"]}
                in item["eligible_reviews"]]
    if len(live) != 1:
        raise PermissionError("preview_later_live_trial_changed")
    study_scope = _study_scope(SimpleNamespace(
        owner=scope.owner, evaluated_parent=scope.evaluated_parent, parent_pointer_epoch=scope.pointer_epoch,
        study_protocol_id=scope.study_protocol_id, protocol_precommit=scope.protocol_precommit,
        intent_hash=live[0]["intent_sha256"], plan_hash=scope.plan_sha256,
        applicability_sha256=scope.applicability_sha256, comparison_evidence_manifest_sha256=coords[2]))
    method_id = digest([SCOPE, scope.plan_sha256, scope.applicability_sha256])
    root = cfg["trust"]/"later-sources"
    _trusted_path(root, directory=True)
    _linux_mounts(root)
    def read(path, limit):
        _trusted_path(path)
        if Path(path).stat().st_mode & 0o444 != 0o444:
            raise PermissionError("preview_later_file_not_readable")
        return _file_bytes(path, uid=0, limit=limit, private=False)

    manifest = _data_json(read(root/"sources.json", 8192))
    proof = _data_json(read(cfg["trust"]/"later-task.json", 4096))
    names = manifest.get("files")
    if (type(names) is not dict or len(names) != 3
            or any(not _NAME.fullmatch(name) or name=="sources.json" for name in names)
            or {p.name for p in root.iterdir()} != {*names, "sources.json"}):
        raise PermissionError("preview_later_file_inventory")
    files = {name: read(root/name, _MAX_BYTES) for name in names}
    wanted = later_documents(study_scope, method_id, scope.applicability_sha256, scope.plan_sha256,
                             manifest["expires_at"], proof["proof"]["applicability_witness_sha256"], files)
    if wanted != (manifest, proof) or _authority(cfg["trust"]/"current-evaluator.json", scope) != enrolled:
        raise PermissionError("preview_later_precheck_mismatch")
