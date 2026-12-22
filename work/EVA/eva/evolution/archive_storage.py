"""Bounded ranking inputs for the local evolutionary archive."""
from dataclasses import dataclass
from math import isfinite

from .archive_inspection import _decode_text, _prepare

CAPACITY = 96
SCAN_LIMIT = 256
# Current and prior workers accepted up to 512 kB of input and returned up
# to 12 MB of output. Keep room for that record plus its small envelope,
# and a separate aggregate work bound for older records.
ROW_BYTES = 12_600_000
SCAN_BYTES = 24_000_000
COMPARE = ("program","task","behavior_probe")


@dataclass(frozen=True)
class Cell:
    key: str | None
    quality: int | float | None
    comparison: dict


def _quality(record):
    value = record.get("quality") if record is not None else None
    try:
        return value if type(value) in (int,float) and isfinite(value) else None
    except OverflowError:
        return None


def scan(store):
    """Individually decode bounded rows, preserving established tie order."""
    # Reject an oversized inventory using only a bounded unsorted rowid
    # walk. In particular, a giant common updated timestamp must not force
    # SQLite to sort/scan the full group to discover the ORDER BY limit.
    if len(store.db.execute("SELECT rowid FROM archive LIMIT ?",(SCAN_LIMIT+1,)).fetchall())>SCAN_LIMIT:
        return None
    cursor = store.db.execute("""
        SELECT CASE WHEN typeof(id)='text' AND length(CAST(id AS BLOB)) BETWEEN 1 AND 256
                    THEN CAST(id AS BLOB) END AS key_blob,
               CASE WHEN typeof(updated)='text' AND length(CAST(updated AS BLOB)) BETWEEN 1 AND 64
                    THEN CAST(updated AS BLOB) END AS stamp_blob,
               CASE WHEN length(CAST(body AS BLOB)) <= ? THEN CAST(body AS BLOB) END AS limited
          FROM archive ORDER BY updated DESC,id LIMIT ?
    """, (ROW_BYTES,SCAN_LIMIT+1))
    records, bytes_seen = [], 0
    for row in cursor:
        if len(records)>=SCAN_LIMIT:
            return None
        raw = row["limited"]
        key, stamp = _decode_text(row["key_blob"]), _decode_text(row["stamp_blob"])
        if raw is not None:
            bytes_seen += len(raw)
            if bytes_seen>SCAN_BYTES:
                return None
        candidate = _prepare(raw) if key and stamp and "\0" not in key and "\0" not in stamp else None
        rank = _quality(candidate)
        records.append(Cell(key,rank,{k:candidate[k] for k in COMPARE if k in candidate} if rank is not None else {}))
    return records
