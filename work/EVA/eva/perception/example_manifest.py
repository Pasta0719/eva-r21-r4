"""Pure manifest validation shared by observation ingress and the evaluator.

A name, extension, metadata hint, or partial prologue is not evidence of a
protected split. Parse the bounded full manifest before assigning its role.
"""
from __future__ import annotations

import csv
import io
import json

from ..dsl import TYPES, typecheck
from ..kernel import canonical

LABELLED_LIMIT = 32000
PRIVATE_SPLITS = frozenset({"holdout", "replay"})

# Prevent JSON duplicate keys from silently changing a split or a label.
def unique(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate JSON field")
        out[key] = value
    return out


def parse_selected_table(text, ext):
    """Alternate interchange for explicitly selected local files only.
    Split and schema come from the selected manifest, never from the model.
    """
    if ext==".json":
        return parse_table(text)
    if ext!=".csv" or len(text)>LABELLED_LIMIT:
        return None
    try:
        # csv.writer CRLF followed by Windows newline translation. Only
        # recognize uniform doubled terminators outside complete CSV rows.
        if "\r\r\n" in text:
            lines=text.split("\r\r\n")
            if any("\r" in line or "\n" in line for line in lines):
                return None
            for line in lines:
                list(csv.reader([line],strict=True))
            text="\r\n".join(lines)
        rows=list(csv.reader(io.StringIO(text,newline=""),strict=True))
        header,data_header,*records=rows
        marker,dataset,split,input_type,output_type,context,criterion=header
        if marker!="eva-observed-examples/1" or data_header!=(["input"] if split=="replay" else ["input","expected"]):
            return None
        parsed=[[json.loads(cell,object_pairs_hook=unique) for cell in row] for row in records]
        return parse_table(canonical({"format":marker,"split":split,"schema":{
            "dataset":dataset,"context":context,"criterion":criterion,"input_type":input_type,
            "output_type":output_type},"rows":parsed}))
    except (ValueError,TypeError,UnicodeError,OverflowError,RecursionError,csv.Error):
        return None


def parse_table(text):
    if len(text) > LABELLED_LIMIT:
        return None
    try:
        row = json.loads(text, object_pairs_hook=unique)
    except (ValueError, RecursionError):
        return None
    if type(row) is not dict or row.get("format") != "eva-observed-examples/1":
        return None
    spec = row.get("schema")
    records = row.get("rows")
    if (type(spec) is not dict or type(records) is not list or not 1 <= len(records) <= 24
            or row.get("split") not in ("training", "holdout", "replay")):
        return None
    if not all(type(spec.get(k)) is str and 1 <= len(spec[k]) <= bound for k, bound in
               (("dataset", 64), ("context", 240), ("criterion", 160), ("input_type", 8), ("output_type", 8))):
        return None
    if any(any(0xD800 <= ord(c) <= 0xDFFF for c in spec[k]) for k in ("context","criterion","dataset")):
        return None
    if spec["input_type"] not in TYPES or spec["output_type"] not in TYPES:
        return None
    # Keep enough room for the existing laboratory worker's complete JSON packet.
    if not all(type(entry) is list and len(entry) == (1 if row["split"] == "replay" else 2)
           and len(canonical(entry).encode()) <= 1024 and typecheck(entry[0], spec["input_type"])
           and (len(entry) == 1 or typecheck(entry[1], spec["output_type"])) for entry in records):
        return None
    return spec, row["split"], records


def evaluation_split(text):
    if type(text) is not str or len(text) > LABELLED_LIMIT or "eva-observed-examples/1" not in text:
        return None
    # Classification is by a valid declaration and data, not the filename.
    # Validate this schema even for byte-identical observations using aliases.
    parsed = parse_selected_table(text, ".json" if text.lstrip().startswith("{") else ".csv")
    return parsed[1] if parsed and parsed[1] in PRIVATE_SPLITS else None
