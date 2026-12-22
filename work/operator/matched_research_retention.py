"""Protection-side retention of stopped evaluator outputs, not adoption authority."""
import os
from pathlib import Path
from secrets import token_hex

from deployment_material import _data_json, _file_bytes
from eva.kernel import canonical
from eva.learning.method_lifecycle import _hex
from matched_research_projection import Anchor, WIRE, project_for_research, valid_result


def _name(request):
    if not _hex(request):
        raise PermissionError("preview_matched_retention_bad_request")
    return f"matched-result-{request}.json"


def _check_record(raw, request):
    if type(raw) is not bytes or not 1 <= len(raw) <= 4096:
        raise PermissionError("preview_matched_retention_bad_record")
    try:
        record = _data_json(raw)
    except ValueError as exc:
        raise PermissionError("preview_matched_retention_bad_record") from exc
    if (type(record) is not dict or set(record) != {"format", "anchor", "result"}
            or record["format"] != WIRE or not valid_result(record["result"])
            or type(record["anchor"]) is not dict
            or set(record["anchor"]) != set(Anchor.__dataclass_fields__)
            or record["anchor"]["request_sha256"] != request
            or canonical(record).encode() != raw):
        raise PermissionError("preview_matched_retention_bad_record")
    Anchor(**record["anchor"]).check()
    return record


def _state_fd(state):
    from wsl_preview import _DIR, _trusted_path
    if os.getuid() != 0 or os.geteuid() != 0:
        raise PermissionError("preview_matched_retention_requires_supervisor")
    _trusted_path(state, directory=True)
    before = state.lstat()
    fd = os.open(state, _DIR)
    opened = os.fstat(fd)
    if ((opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino)
            or opened.st_uid != 0 or opened.st_mode & 0o022):
        os.close(fd)
        raise PermissionError("preview_matched_retention_state_changed")
    return fd


def _append(fd, request, raw, *, live):
    """Write once. Publish only a complete record with a live stop lease."""
    name = _name(request)
    _check_record(raw, request)
    if live() is not True:
        raise PermissionError("preview_matched_lease_lost_after_result")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
    staged = f".matched-staged-{token_hex(16)}"
    opened = os.open(staged, flags, 0o600, dir_fd=fd)
    try:
        with os.fdopen(opened, "wb") as file:
            file.write(raw)
            file.flush()
            os.fsync(file.fileno())
        if live() is not True:
            raise PermissionError("preview_matched_lease_lost_during_retention")
        # Link without replacing. Until the staging name is removed, readback
        # rejects the two-link file. A role never gets writable access here.
        try:
            os.link(staged, name, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
        except FileExistsError as exc:
            try:
                old = _file_bytes(Path(f"/proc/self/fd/{fd}/{name}"),
                                  uid=os.fstat(fd).st_uid, limit=4096, private=True)
                _check_record(old, request)
            except (OSError, ValueError) as interrupted:
                raise PermissionError("preview_matched_retention_interrupted") from interrupted
            reason = "already_recorded" if old == raw else "conflict"
            raise PermissionError(f"preview_matched_retention_{reason}") from exc
    finally:
        os.unlink(staged, dir_fd=fd)
    os.fsync(fd)
    if live() is not True:
        # Leave evidence in the protected archive. A later consumer must
        # independently prove its lineage and live authority to project it.
        raise PermissionError("preview_matched_lease_lost_after_retention")


def retain_stopped(state, request, raw, *, live):
    """Caller has already checked provenance and request against the protected run."""
    fd = _state_fd(state)
    try:
        _append(fd, request, raw, live=live)
    finally:
        os.close(fd)


def read_research_result(state, *, expected, authenticated_sha256, live):
    """Read protected output only against caller-reconstructed receiving lineage."""
    if type(expected) is not Anchor:
        raise PermissionError("preview_matched_retention_anchor_required")
    fd = _state_fd(state)
    try:
        request = expected.request_sha256
        raw = _file_bytes(Path(f"/proc/self/fd/{fd}/{_name(request)}"),
                          uid=0, limit=4096, private=True)
        return project_for_research(_check_record(raw, request), expected=expected,
                                    authenticated_sha256=authenticated_sha256, live=live)
    finally:
        os.close(fd)
