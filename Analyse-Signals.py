#!/usr/bin/env python3
"""Read-only signal scan over a stopped profile (analysis only).

Mirrors Analyse-Diagnostics.py: opens the SQLite store without importing
the eva package (opening the Store would run initialisation/recovery),
runs the deterministic signal adapter, and prints the candidate records
that *would* fire. Nothing is written and no session is admitted; use
this to calibrate thresholds on real logs before enabling admission.

Usage:
    python Analyse-Signals.py <eva.db> [--out report.json]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sqlite3
import sys
from pathlib import Path


def _load_adapter():
    path = (Path(__file__).resolve().parent
            / "work/EVA/eva/cognition/signal_adapter.py")
    spec = importlib.util.spec_from_file_location("signal_adapter", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _rows(con, table, where=""):
    try:
        rows = con.execute(
            f"SELECT id, body FROM {table} {where} ORDER BY updated DESC"
        ).fetchall()
    except sqlite3.Error:
        return {}
    out = {}
    for key, body in rows:
        try:
            out[key] = json.loads(body)
        except (TypeError, ValueError):
            continue
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", help="path to a stopped profile's SQLite store")
    parser.add_argument("--out", help="write JSON report here instead of stdout")
    args = parser.parse_args(argv)

    adapter = _load_adapter()
    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    try:
        sessions = _rows(
            con, "operational",
            "WHERE json_extract(body, '$.kind') = 'cognition_session'")
        skills = _rows(con, "skills")
        interests = _rows(con, "interests")
        claims = _rows(con, "knowledge_claims")
    finally:
        con.close()

    result = adapter.scan(list(sessions.values()), skills, interests, claims,
                          mode="shadow_read_only")
    report = {
        "mode": "shadow_read_only",
        "summary": result["summary"],
        "candidates": result["candidates"],
    }
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True,
                      default=str)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
