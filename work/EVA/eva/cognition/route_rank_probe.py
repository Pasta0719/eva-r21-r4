"""Diagnostic-only alternate advisory ranking over the already sampled pool."""
import json
import sqlite3
from math import isfinite

from ..kernel import digest
from .route_lifecycle import HEAD, STATE


def _current(store, lineage):
    trial_id,eva_id,genome,epoch,head_hash,_ = lineage
    # One bounded SQLite read snapshot, not a TX/lock spanning live ranking
    # or delivery. Only reports which revision this observation checked.
    try:
        row=store.db.execute("""
            SELECT e.revision,
               CASE WHEN length(CAST(h.body AS BLOB))<=1024 THEN h.body END,
               CASE WHEN length(CAST(s.body AS BLOB))<=16384 THEN s.body END
            FROM identity AS i
            JOIN genome_pointer_epoch AS e ON e.singleton=i.singleton AND e.eva_id=i.id
            JOIN operational AS h ON h.id=?
            JOIN operational AS s ON s.id=?
            WHERE i.singleton=1 AND i.id=? AND i.current_genome=?
        """,(HEAD,STATE,eva_id,genome)).fetchone()
        return (row is not None and row[0]==epoch
                and json.loads(row[1])=={"id":trial_id,"record_hash":head_hash}
                and digest(json.loads(row[2]))==head_hash)
    except (sqlite3.Error, ValueError, TypeError, RecursionError):
        return False


def observation(scored, chosen, probes, *, store):
    result={"thought_id":chosen,"scope":"sort_only_same_draw",
            "utility":"unmeasured","activation_allowed":False}
    # No inference, state change, or additional draws. An incomplete or mixed
    # projection cannot be treated as a comparison of the entire eligible pool.
    rows=[]
    common=None
    for (score,_),(row,_) in scored:
        key=row["id"]
        entry=probes.get(key,{})
        if not entry or not isfinite(entry["delta"]):
            return {**result,"status":"incomparable_pool"}
        lineage=tuple(entry.get(k) for k in ("id","eva_id","genome","epoch","head_hash","active_skill"))
        if common is None:
            common=lineage
        elif common!=lineage:
            return {**result,"status":"incomparable_pool"}
        rows.append((score+entry["delta"],key))
    if not _current(store,common):
        return {**result,"status":"stale_projection"}
    other=max(rows,key=lambda pair:pair[0])[1]
    status=("unchanged_winner" if other==chosen else "changed_winner")
    return {**result,"status":status,"alternative_id":other,"review_id":common[0]}
