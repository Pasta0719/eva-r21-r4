"""On-demand local history. No replay, learning, inference, or write path."""
from __future__ import annotations

import hashlib
import json
import math
import re

from . import archive_evidence

SCOPE = "recorded_archive_history_only"
PAGE_SIZE = 20
ARCHIVE_BYTES = 96 * 1024
EXPERIMENT_BYTES = 512 * 1024
SEAL_BYTES = 4096
MIN_ROWID, MAX_ROWID = -(1 << 63), (1 << 63) - 1


def _rowid(value):
    return type(value) is int and MIN_ROWID <= value <= MAX_ROWID


def _decode_text(raw):
    try:
        return raw.decode("utf-8", errors="strict") if type(raw) is bytes else None
    except UnicodeError:
        return None


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("ambiguous archive JSON")
        result[key] = value
    return result


def _finite(raw):
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("nonfinite archive JSON")
    return value


def _prepare(body):
    decoded = _decode_text(body)
    if decoded is None:
        return None
    try:
        obj = json.loads(decoded, object_pairs_hook=_unique, parse_float=_finite, parse_constant=_finite)
        if type(obj) is not dict:
            return None
        # JSON syntax permits escaped lone surrogates; UTF-8 and Qt text do
        # not. Reject the entire ambiguous record before any field is used.
        stack = [obj]
        while stack:
            value = stack.pop()
            if type(value) is str:
                value.encode("utf-8", errors="strict")
            elif type(value) is dict:
                stack.extend(value.keys())
                stack.extend(value.values())
            elif type(value) is list:
                stack.extend(value)
        return obj
    except (ValueError, RecursionError):
        return None


def _task(artifact):
    label = artifact.get("task") if artifact is not None else None
    return label if type(label) is str and 1<=len(label)<=120 and "\0" not in label else None


def _fingerprint(body):
    return hashlib.sha256(body).hexdigest() if body is not None else None


def page(store, *, before=None):
    """Bounded descending SQLite storage order; no full count or offset."""
    if before is not None and not _rowid(before):
        raise ValueError("アーカイブのページ位置が無効です")
    seek = "" if before is None else "WHERE rowid < ?"
    parameters = ((ARCHIVE_BYTES, PAGE_SIZE + 1) if before is None
                  else (ARCHIVE_BYTES, before, PAGE_SIZE + 1))
    # Read at most 21 capped BLOBs on the rowid B-tree. Decode each row
    # separately, never asking SQLite to convert its text or pick one of its
    # duplicate JSON fields. Only projected labels leave this local reader.
    found = store.db.execute(f"""
        SELECT rowid AS position,
               CASE WHEN typeof(id)='text' AND length(CAST(id AS BLOB)) BETWEEN 1 AND 256
                    THEN CAST(id AS BLOB) END AS record_id,
               CASE WHEN typeof(updated)='text' AND length(CAST(updated AS BLOB)) BETWEEN 1 AND 64
                    THEN CAST(updated AS BLOB) END AS stamp,
               CASE WHEN length(CAST(body AS BLOB)) <= ? THEN CAST(body AS BLOB) END AS limited
          FROM archive {seek} ORDER BY rowid DESC LIMIT ?
    """, parameters).fetchall()
    rows = []
    for item in found[:PAGE_SIZE]:
        key, stamp = _decode_text(item["record_id"]), _decode_text(item["stamp"])
        body = item["limited"]
        artifact = _prepare(body)
        task = _task(artifact)
        if body is None:
            state = "inspection_limit"
        elif not task or not key or not stamp or "\0" in key or "\0" in stamp:
            state = "invalid_record"
        else:
            marker = artifact.get("behavior_probe")
            if marker is None:
                state = "historical_only"
            elif (type(marker) is dict and type(marker.get("version")) is int
                  and marker["version"] == archive_evidence.VERSION):
                state = "verification_not_requested"
            else:
                state = "binding_unavailable"
        selection = ([key,item["position"],stamp,_fingerprint(body)]
                     if key and stamp and "\0" not in key and "\0" not in stamp else None)
        rows.append((str(item["position"]), {"task": task, "updated": stamp,
                     "status": state, "selection": selection}))
    return {"scope": SCOPE, "rows": rows,
            "next_before": found[PAGE_SIZE-1]["position"] if len(found)>PAGE_SIZE else None}


class _EvidenceReader:
    """Only two capped point reads, using the canonical verifier unchanged."""
    def __init__(self, store, experiment):
        self.store = store
        self.keys = {"experiments": (experiment, EXPERIMENT_BYTES),
                     "operational": ("isolated-learning-check:"+experiment, SEAL_BYTES)}
        self.values, self.oversized = {}, False

    def get(self, table, key, default=None):
        if table not in self.keys or self.keys[table][0] != key:
            return default
        if table not in self.values:
            record = self.store.db.execute(
                f"SELECT CASE WHEN length(CAST(body AS BLOB))<=? THEN CAST(body AS BLOB) END AS limited"
                f" FROM {table} WHERE id=?",
                (self.keys[table][1], key),
            ).fetchone()
            self.oversized |= bool(record is not None and record["limited"] is None)
            self.values[table] = _prepare(record["limited"]) if record is not None else None
        return self.values[table] if self.values[table] is not None else default


def detail(store, selection):
    """Verify one retained historical receipt; never unpack the current keyed dataset."""
    if (type(selection) not in (list, tuple) or len(selection)!=4
            or type(selection[0]) is not str or not 1<=len(selection[0])<=256 or "\0" in selection[0]
            or not _rowid(selection[1]) or type(selection[2]) is not str or not 1<=len(selection[2])<=64
            or "\0" in selection[2]
            or (selection[3] is not None and
                (type(selection[3]) is not str or not re.fullmatch(r"[0-9a-f]{64}",selection[3])))):
        raise ValueError("アーカイブの選択が無効です")
    ident, position, updated, revision = selection
    try:
        ident.encode("utf-8",errors="strict")
        updated.encode("utf-8",errors="strict")
    except UnicodeError as exc:
        raise ValueError("アーカイブの選択が無効です") from exc
    record = store.db.execute("""
        SELECT CASE WHEN length(CAST(body AS BLOB))<=? THEN CAST(body AS BLOB) END AS limited
          FROM archive WHERE id=? AND rowid=? AND updated=?
    """, (ARCHIVE_BYTES, ident, position, updated)).fetchone()
    base = {"scope": SCOPE, "updated": updated}
    if record is None or _fingerprint(record["limited"])!=revision:
        return {**base, "status": "selection_changed"}
    if record["limited"] is None:
        return {**base, "status": "inspection_limit"}
    artifact = _prepare(record["limited"])
    task = _task(artifact)
    if task is None:
        return {**base, "status": "invalid_record"}
    base["task"] = task
    marker = artifact.get("behavior_probe")
    if marker is None:
        return {**base, "status": "historical_only"}
    if (not isinstance(marker, dict) or type(marker.get("version")) is not int
            or marker["version"]!=archive_evidence.VERSION or type(marker.get("experiment")) is not str
            or not 1<=len(marker["experiment"])<=64):
        return {**base, "status": "binding_unavailable"}
    reader = _EvidenceReader(store, marker["experiment"])
    verified = archive_evidence.archived(reader, artifact)
    if not verified:
        if reader.oversized:
            return {**base, "status": "inspection_limit"}
        seal = reader.values.get("operational")
        reason = ("task_binding_not_recorded" if seal and "archive_task" not in seal else
                  "original_proof_unavailable")
        return {**base, "status": "binding_unavailable", "reason": reason}
    old = reader.values["experiments"]
    return {**base, "status": "historical_measurement_verified",
            "case_count": verified.receipt["case_count"],
            "input_type": artifact["program"]["input_type"], "output_type": artifact["program"]["output_type"],
            "old_acceptance": old.get("passed") if type(old.get("passed")) is bool else None}
