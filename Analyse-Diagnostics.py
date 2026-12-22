#!/usr/bin/env python3
"""Aggregate EVA session diagnostics by reason code, read-only.

Reads a stopped profile's SQLite store without importing the eva package
(opening the Store would run initialisation/recovery). Session journals in
the operational table are the canonical record; the optional citation
diagnostics JSONL is aggregated separately and never double-counted with
the DB.

Usage:
    python Analyse-Diagnostics.py <eva.db> [--jsonl r4-citation-diagnostics.jsonl]
                                  [--since 2026-12-23] [--out report.json]

Output is JSON with reason-code distributions for retrieval traces,
citation binding, retrieval assessment, inference budget failures, and
learning-task criterion acceptance. Counts are cumulative over the DB;
use --since (ISO date/datetime, compared against each entry's "at") to
limit the window.
"""
from __future__ import annotations

import argparse
import collections
import json
import sqlite3
import sys


def _counter():
    return collections.Counter()


def aggregate_db(path, since=None):
    uri = f"file:{path}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        rows = con.execute(
            "SELECT body FROM operational "
            "WHERE json_extract(body, '$.kind') = 'cognition_session'"
        ).fetchall()
    finally:
        con.close()

    out = {
        "sessions": 0,
        "journal_entries": 0,
        "retrieval_status": _counter(),
        "search_matches": _counter(),
        "search_known_without_usable_excerpt_reason": _counter(),
        "search_truncated": _counter(),
        "search_term_feedback_class": _counter(),
        "retrieval_assessment_status": _counter(),
        "interpretation_status": _counter(),
        "citation_code": _counter(),
        "citation_rejection_code": _counter(),
        "secondary_spans_bound_total": 0,
        "primary_failed_secondary_bound": 0,
        "technical_failure_status": _counter(),
        "inference_failure_stage": _counter(),
        "inference_error": _counter(),
        "learning_task_acceptance_status": _counter(),
        "learning_preparation_status": _counter(),
        "method_failure_status": _counter(),
    }

    for (body,) in rows:
        try:
            session = json.loads(body)
        except (TypeError, ValueError):
            continue
        out["sessions"] += 1
        for entry in session.get("journal") or []:
            if not isinstance(entry, dict):
                continue
            if since and str(entry.get("at") or "") < since:
                continue
            out["journal_entries"] += 1
            kind = entry.get("kind")
            status = entry.get("status")
            if kind == "retrieval":
                out["retrieval_status"][status] += 1
                trace = entry.get("search") or {}
                if isinstance(trace, dict):
                    out["search_matches"][trace.get("matches")] += 1
                    out["search_truncated"][bool(trace.get("truncated"))] += 1
                    for item in trace.get("known_without_usable_excerpt") or []:
                        if isinstance(item, dict):
                            out["search_known_without_usable_excerpt_reason"][
                                item.get("reason")] += 1
                    feedback = trace.get("term_feedback") or {}
                    if feedback:
                        if feedback.get("terms_seen_nowhere"):
                            klass = "term_seen_nowhere"
                        elif feedback.get("best_window_term_count", 0) < feedback.get("term_count", 0):
                            klass = "terms_not_co_located"
                        else:
                            klass = "full_window_not_retrieved"
                        out["search_term_feedback_class"][klass] += 1
            elif kind == "retrieval_assessment":
                out["retrieval_assessment_status"][status] += 1
            elif kind == "interpretation":
                out["interpretation_status"][status] += 1
                out["citation_code"][entry.get("citation")] += 1
                for rejection in entry.get("citation_rejections") or []:
                    if isinstance(rejection, dict):
                        out["citation_rejection_code"][rejection.get("code")] += 1
                bound = entry.get("secondary_spans_bound") or 0
                if isinstance(bound, int):
                    out["secondary_spans_bound_total"] += bound
                    if status == "unbound_proposal" and bound:
                        # A later span would have bound; measures whether
                        # primary promotion (not implemented) would matter.
                        out["primary_failed_secondary_bound"] += 1
            elif kind in ("technical_failure", "format_failure"):
                out["technical_failure_status"][status] += 1
                for attempt in entry.get("diagnostics") or []:
                    if isinstance(attempt, dict):
                        out["inference_failure_stage"][
                            attempt.get("failure_stage")] += 1
                        out["inference_error"][attempt.get("error")] += 1
            elif kind == "learning_task_acceptance":
                out["learning_task_acceptance_status"][status] += 1
            elif kind == "learning_preparation":
                out["learning_preparation_status"][status] += 1
            elif kind == "method_failure":
                out["method_failure_status"][status] += 1
    return {k: (dict(v) if isinstance(v, collections.Counter) else v)
            for k, v in out.items()}


def aggregate_jsonl(path):
    out = {
        "lines": 0,
        "kind": _counter(),
        "rejection_code": _counter(),
        "failure_stage": _counter(),
        "search_assessment": _counter(),
    }
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            out["lines"] += 1
            out["kind"][rec.get("kind")] += 1
            if rec.get("kind") == "citation_assessment":
                out["rejection_code"][rec.get("rejection_code")] += 1
                assessment = rec.get("search_assessment") or {}
                if isinstance(assessment, dict):
                    out["search_assessment"][assessment.get("assessment")] += 1
            if rec.get("failure_stage"):
                out["failure_stage"][rec.get("failure_stage")] += 1
    return {k: (dict(v) if isinstance(v, collections.Counter) else v)
            for k, v in out.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", help="path to a stopped profile's SQLite store")
    parser.add_argument("--jsonl", help="optional r4-citation-diagnostics.jsonl")
    parser.add_argument("--since", help="only count journal entries at/after this ISO timestamp")
    parser.add_argument("--out", help="write JSON report here instead of stdout")
    args = parser.parse_args(argv)

    report = {"db": aggregate_db(args.db, since=args.since)}
    if args.jsonl:
        report["citation_jsonl"] = aggregate_jsonl(args.jsonl)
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
