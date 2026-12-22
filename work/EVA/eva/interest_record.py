"""Canonical persisted interest shape. Priors for scoring are not measurements."""
from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from math import isfinite

VERSION=1
FRACTIONS=("strength","uncertainty","learning_progress","last_measured_progress","stagnation_score","recent_information_gain")

def fraction(value, default=None):
    return value if type(value) in (int,float) and 0 <= value <= 1 and isfinite(value) else default

def nonnegative_int(value):
    return value if type(value) is int and value >= 0 else 0

def _counter_map(value):
    return {k: x for k,x in value.items() if type(k) is str and type(x) is int and x >= 0} if isinstance(value,Mapping) else {}

def _ids(value):
    return list(dict.fromkeys(x for x in value if isinstance(x,str) and x)) if isinstance(value,(list,tuple)) else []

def _timestamp(value):
    if not isinstance(value,str):
        return None
    try:
        when=datetime.fromisoformat(value)
        if when.tzinfo is None:
            return None
    except (ValueError,OverflowError):
        return None
    return value

def normalize_interest(cid, raw):
    """Project old values without a write; only valid persisted signals are shown."""
    row=dict(raw) if isinstance(raw,Mapping) else {}
    row["schema_version"] = VERSION
    row["concept_ids"] = list(dict.fromkeys([cid,*_ids(row.get("concept_ids"))]))
    for name in FRACTIONS:
        row[name]=fraction(row.get(name))
    if row["uncertainty"] is None:
        row["uncertainty_status"]="not_measured"
    elif row.get("uncertainty_status") not in {"event_estimate","legacy_record"}:
        row["uncertainty_status"]="legacy_record"
    if row.get("learning_status")!="measured" or row["learning_progress"] is None:
        row.update(learning_status="not_measured",learning_progress=None,last_measured_progress=None)
    counts=row.get("learning_evidence")
    row["learning_evidence"]={k:_ids(x) for k,x in counts.items() if isinstance(k,str)} if isinstance(counts,Mapping) else {}
    row["learning_counts"]=_counter_map(row.get("learning_counts"))
    row["method_attempts"]=_counter_map(row.get("method_attempts"))
    row["unproductive_attempts"]=nonnegative_int(row.get("unproductive_attempts"))
    row["last_activity"]=_timestamp(row.get("last_activity"))
    return row
