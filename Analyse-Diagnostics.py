#!/usr/bin/env python3
"""Aggregate EVA session diagnostics by reason code, read-only.

Reads a stopped profile's SQLite store without importing the eva package
(opening the Store would run initialisation/recovery). Session journals in
the operational table are the canonical record; the optional citation
diagnostics JSONL is aggregated separately and never double-counted with
the DB.

Usage:
    python Analyse-Diagnostics.py <eva.db> [--jsonl r4-citation-diagnostics.jsonl]
                                  [--since 2026-12-23] [--dsl] [--out report.json]

Output is JSON with reason-code distributions for retrieval traces,
citation binding, retrieval assessment, inference budget failures, and
learning-task criterion acceptance. Counts are cumulative over the DB;
use --since (ISO date/datetime, compared against each entry's "at") to
limit the window.

With --dsl, a "dsl" section is added: retrospective DSL expression-limit
measurement over existing records only (learning_results,
evolution_candidates, experiments, skills, genomes, operational).
Episodes are classified into the rejection taxonomy as far as the
stored fields allow; anything the records cannot separate is reported
in an explicit *_unseparated / unclassifiable bucket rather than
guessed. Compression opportunity (repeated exact/structure subtrees,
MDL-style node saving) is computed from stored skill ASTs. This is
measurement only: it reads a stopped DB, imports no eva package, and
feeds nothing back into learning, evaluation, or adoption.
"""
from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys


def _counter():
    return collections.Counter()


def _key(value):
    """Counter key as a string, so sort_keys=True never mixes types.

    Stored records may omit a field (status/citation/reason/...), which
    used to put None next to string keys and crash json.dumps. Missing
    values go to the explicit "<none>" bucket (the same bucket the DSL
    operational-kind aggregation already used) instead of being dropped,
    so counts still add up. Booleans keep the "true"/"false" spelling
    JSON object keys had before, and other scalars (e.g. an integer
    match count) are stringified, matching how JSON rendered them.
    """
    if value is None:
        return "<none>"
    if isinstance(value, bool):
        return "true" if value else "false"
    return value if isinstance(value, str) else str(value)


def _counter_dict(counter):
    """Counter -> plain dict with string keys, merging collisions."""
    out = {}
    for key, count in counter.items():
        out[_key(key)] = out.get(_key(key), 0) + count
    return out


def _validate_since(since):
    """--since must be a real ISO date/datetime; a typo must not silently
    produce an empty or full window via string comparison."""
    if since is None:
        return None
    text = str(since).strip()
    try:
        if len(text) == 10:
            datetime.date.fromisoformat(text)
        else:
            datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        raise ValueError(
            f"--since はISO形式の日付/日時で指定してください: {since!r}") from None
    return text


def _connect_ro(path):
    """Read-only connect that handles ?/# in paths and refuses missing
    files instead of letting sqlite create/report a confusing error."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"データベースが見つかりません: {path}")
    return sqlite3.connect(target.resolve().as_uri() + "?mode=ro", uri=True)


def _tables_present(con):
    return {row[0] for row in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}


def _as_dict(value):
    return value if isinstance(value, dict) else {}


def _as_list(value):
    return value if isinstance(value, list) else []


def aggregate_db(path, since=None):
    since = _validate_since(since)
    con = _connect_ro(path)
    rows, history, operational = [], [], []
    missing_tables = []
    try:
        if "operational" not in _tables_present(con):
            missing_tables.append("operational")
        else:
            # One streaming pass over operational; the three fetchall
            # scans (sessions/history/all) are derived in Python.
            try:
                cursor = con.execute("SELECT id, body FROM operational")
            except sqlite3.Error:
                cursor = ((None, body) for (body,) in
                          con.execute("SELECT body FROM operational"))
            for key, body in cursor:
                operational.append((key or "", body))
                try:
                    parsed = json.loads(body)
                    kind = parsed.get("kind") if isinstance(parsed, dict) else None
                except (TypeError, ValueError):
                    kind = None
                if kind == "cognition_session":
                    rows.append((body,))
                elif kind == "session_input_history":
                    history.append((body,))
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
        "paraphrase_mapping": _counter(),
        "spec_mapping": _counter(),
        "research_mapping": _counter(),
        "general_mapping": _counter(),
        "learning_preparation_status": _counter(),
        "method_failure_status": _counter(),
        # Funnel: offered is in session_input_history (not aggregated
        # here); selected/decoded/dropped must be separable or a zero
        # learning_preparation count cannot be attributed.
        "selected_action": _counter(),
        "method_failure_action": _counter(),
        "method_failure_detail": _counter(),
        "search_error_cause": _counter(),
        "search_repairs": _counter(),
        "budget_phase_error": _counter(),
        "recall_attempts": 0,
        # Funnel denominator: how often each action was offered and
        # what split selection picked, from session_input_history
        # receipts. Without this a zero prepare_learning count cannot
        # be attributed to not-offered vs offered-not-chosen vs
        # chosen-but-complete-failed.
        "offered_action": _counter(),
        "preparation_gate": _counter(),
        "split_selected_action": _counter(),
        "reason_turns": 0,
        # Where things are stuck, in program-vs-EVA attributable terms:
        # session state/reason, every journal kind/status, PC approvals,
        # self-rewrite proposals, signal candidates, evaluation requests
        # and ingress failures were previously invisible here.
        "session_state_reason": _counter(),
        "journal_kind_status": _counter(),
        "pc_operation_status": _counter(),
        "self_rewrite_status": _counter(),
        "signal_candidate_state": _counter(),
        "evaluation_request_state": _counter(),
        "ingress_reason": _counter(),
        "exposure_incomplete_reason": _counter(),
        "sessions_total": 0,
        "broken_records": _counter(),
        "missing_tables": missing_tables,
        "since": since,
        # Which sections honour --since and which are current-state
        # snapshots; mixing them silently misreads the window.
        "scope": {
            "windowed": ["journal_*", "retrieval_*", "citation_*",
                         "learning_*", "offered_action", "reason_turns",
                         "sessions"],
            "current_state_snapshot": ["pc_operation_status",
                                       "self_rewrite_status",
                                       "signal_candidate_state",
                                       "evaluation_request_state",
                                       "ingress_reason",
                                       "exposure_incomplete_reason"],
        },
    }
    for key, body in operational:
        try:
            row = json.loads(body)
        except (TypeError, ValueError):
            out["broken_records"]["operational_unparseable"] += 1
            continue
        if not isinstance(row, dict):
            out["broken_records"]["operational_not_object"] += 1
            continue
        if key.startswith("pc_operation_pending_approval:"):
            out["pc_operation_status"][_key(row.get("status"))] += 1
        elif key.startswith("self_rewrite_proposal:"):
            out["self_rewrite_status"][
                _key(row.get("status")) + "/" + _key(row.get("reason"))] += 1
        elif row.get("kind") == "signal_candidate":
            out["signal_candidate_state"][_key(row.get("state"))] += 1
        elif row.get("kind") == "daily-evaluation-request":
            out["evaluation_request_state"][
                _key(row.get("status")) + "/" + _key(row.get("supply_state"))
                + "/" + _key(row.get("held_reason"))] += 1
        elif key.startswith("daily-evaluation-ingress"):
            out["ingress_reason"][_key(row.get("reason"))] += 1
        elif key.startswith("daily-evaluation-exposure"):
            # Incomplete wire exposure was previously invisible here.
            out["exposure_incomplete_reason"][_key(row.get("reason"))] += 1
        reason_text = row.get("reason")
        if isinstance(reason_text, str) and "evaluation_exposure_incomplete" in reason_text:
            out["exposure_incomplete_reason"][_key(reason_text)] += 1
    seen_turns = set()
    for (body,) in history:
        try:
            receipt = json.loads(body)
        except (TypeError, ValueError):
            out["broken_records"]["history_unparseable"] += 1
            continue
        if not isinstance(receipt, dict):
            out["broken_records"]["history_not_object"] += 1
            continue
        if since and str(receipt.get("at") or "") < since:
            continue
        turn = (_key(receipt.get("session_id")), _key(receipt.get("reason_call")))
        if turn in seen_turns:
            continue
        seen_turns.add(turn)
        out["reason_turns"] += 1
        audit = _as_dict(receipt.get("input_audit"))
        offered = audit.get("offered_actions")
        if not isinstance(offered, list):
            offered = _as_list(_as_dict(receipt.get("discovery")).get("actions"))
        for action in offered:
            out["offered_action"][_key(action)] += 1
        if audit.get("preparation_gate"):
            out["preparation_gate"][_key(audit["preparation_gate"])] += 1
        if audit.get("selected_action"):
            out["split_selected_action"][_key(audit["selected_action"])] += 1

    for (body,) in rows:
        try:
            session = json.loads(body)
        except (TypeError, ValueError):
            out["broken_records"]["session_unparseable"] += 1
            continue
        if not isinstance(session, dict):
            out["broken_records"]["session_not_object"] += 1
            continue
        out["sessions_total"] += 1
        journal = _as_list(session.get("journal"))
        if since and not any(isinstance(e, dict)
                              and str(e.get("at") or "") >= since for e in journal):
            continue  # sessions counts the window, sessions_total all
        out["sessions"] += 1
        out["session_state_reason"][
            _key(session.get("state")) + "/" + _key(session.get("reason"))] += 1
        for entry in journal:
            if not isinstance(entry, dict):
                out["broken_records"]["journal_entry_not_object"] += 1
                continue
            if since and str(entry.get("at") or "") < since:
                continue
            out["journal_entries"] += 1
            kind = entry.get("kind")
            status = entry.get("status")
            out["journal_kind_status"][_key(kind) + "/" + _key(status)] += 1
            if kind == "pc_operation":
                out["pc_operation_status"]["journal/" + _key(status)] += 1
            elif kind == "self_rewrite_proposal":
                out["self_rewrite_status"][
                    "journal/" + _key(status) + "/" + _key(entry.get("reason"))] += 1
            if kind == "retrieval":
                out["retrieval_status"][_key(status)] += 1
                trace = entry.get("search") or {}
                if isinstance(trace, dict):
                    out["search_matches"][_key(trace.get("matches"))] += 1
                    out["search_truncated"][_key(bool(trace.get("truncated")))] += 1
                    for item in _as_list(trace.get("known_without_usable_excerpt")):
                        if isinstance(item, dict):
                            out["search_known_without_usable_excerpt_reason"][
                                _key(item.get("reason"))] += 1
                    feedback = _as_dict(trace.get("term_feedback"))
                    if feedback:
                        if feedback.get("terms_seen_nowhere"):
                            klass = "term_seen_nowhere"
                        elif (isinstance(feedback.get("best_window_term_count"), (int, float))
                                and isinstance(feedback.get("term_count"), (int, float))
                                and feedback["best_window_term_count"] < feedback["term_count"]):
                            klass = "terms_not_co_located"
                        else:
                            klass = "full_window_not_retrieved"
                        out["search_term_feedback_class"][klass] += 1
            elif kind == "retrieval_assessment":
                out["retrieval_assessment_status"][_key(status)] += 1
            elif kind == "interpretation":
                out["interpretation_status"][_key(status)] += 1
                out["selected_action"][_key(entry.get("action")) if entry.get("action") else "pre_measurement"] += 1
                out["citation_code"][_key(entry.get("citation"))] += 1
                for rejection in _as_list(entry.get("citation_rejections")):
                    if isinstance(rejection, dict):
                        out["citation_rejection_code"][_key(rejection.get("code"))] += 1
                bound = entry.get("secondary_spans_bound") or 0
                if isinstance(bound, int) and not isinstance(bound, bool):
                    out["secondary_spans_bound_total"] += bound
                    if status == "unbound_proposal" and bound:
                        # A later span would have bound; measures whether
                        # primary promotion (not implemented) would matter.
                        out["primary_failed_secondary_bound"] += 1
            elif kind in ("technical_failure", "format_failure"):
                out["technical_failure_status"][_key(status)] += 1
                for attempt in _as_list(entry.get("diagnostics")):
                    if isinstance(attempt, dict):
                        out["inference_failure_stage"][
                            _key(attempt.get("failure_stage"))] += 1
                        out["inference_error"][_key(attempt.get("error"))] += 1
                        out["budget_phase_error"][
                            _key(attempt.get("budget_phase")) + "/" +
                            _key(attempt.get("error"))] += 1
            elif kind == "learning_task_acceptance":
                out["learning_task_acceptance_status"][_key(status)] += 1
                acceptance = _as_dict(entry.get("acceptance"))
                out["paraphrase_mapping"][_key(
                    acceptance.get("paraphrase_mapping")
                    or ("exact" if status == "criterion_triple_authorized"
                        else "unmapped"))] += 1
                out["spec_mapping"][_key(
                    acceptance.get("spec_mapping") or "none")] += 1
                out["research_mapping"][_key(
                    acceptance.get("research_mapping") or "none")] += 1
                out["general_mapping"][_key(
                    acceptance.get("general_mapping") or "none")] += 1
            elif kind == "learning_preparation":
                out["learning_preparation_status"][_key(status)] += 1
            elif kind == "method_failure":
                out["method_failure_status"][_key(status)] += 1
                out["method_failure_action"][_key(entry.get("action"))] += 1
                detail_value = entry.get("detail")
                for detail in (detail_value if isinstance(detail_value, list)
                               else [detail_value] if detail_value else []):
                    out["method_failure_detail"][_key(detail)] += 1
                cause = _as_dict(entry.get("search_error")).get("cause")
                if cause:
                    out["search_error_cause"][_key(cause)] += 1
            if kind == "retrieval":
                out["recall_attempts"] += 1
                for repair in _as_list(_as_dict(entry.get("conditions")).get("repairs")):
                    out["search_repairs"][_key(repair)] += 1
            elif kind == "method_failure" and entry.get("action") in ("recall", "switch"):
                out["recall_attempts"] += 1
    return {k: (_counter_dict(v) if isinstance(v, collections.Counter) else v)
            for k, v in out.items()}


def aggregate_jsonl(path):
    out = {
        "lines": 0,
        "kind": _counter(),
        "rejection_code": _counter(),
        "failure_stage": _counter(),
        "search_assessment": _counter(),
        "broken_lines": 0,
    }
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                out["broken_lines"] += 1
                continue
            if not isinstance(rec, dict):
                out["broken_lines"] += 1
                continue
            out["lines"] += 1
            out["kind"][_key(rec.get("kind"))] += 1
            if rec.get("kind") == "citation_assessment":
                out["rejection_code"][_key(rec.get("rejection_code"))] += 1
                assessment = _as_dict(rec.get("search_assessment"))
                if isinstance(assessment, dict):
                    out["search_assessment"][_key(assessment.get("assessment"))] += 1
            if rec.get("failure_stage"):
                out["failure_stage"][_key(rec.get("failure_stage"))] += 1
    return {k: (_counter_dict(v) if isinstance(v, collections.Counter) else v)
            for k, v in out.items()}


# ---------------------------------------------------------------------------
# DSL expression-limit retrospective measurement (stage 0, read-only).
# Taxonomy categories follow the measurement design; buckets suffixed
# _unseparated / unclassifiable mean the stored record cannot distinguish
# the underlying causes, which is itself the stage-0 finding.
# ---------------------------------------------------------------------------

def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      allow_nan=False, separators=(",", ":"))


def _digest(value):
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def _table_rows(con, table):
    if table not in _tables_present(con):
        return None
    try:
        cursor = con.execute(f"SELECT id, body, updated FROM {table}")
    except sqlite3.Error:
        return None
    out = []
    for row_id, body, updated in cursor:
        try:
            parsed = json.loads(body)
        except (TypeError, ValueError):
            parsed = None
        out.append((row_id, parsed if isinstance(parsed, dict) else None, updated))
    return out


def _classify_episode(row):
    """learning_results row -> (category, detail). Deterministic, no guessing."""
    status = row.get("status")
    reason = row.get("reason")
    if status == "adopted":
        return "adopted", None
    if status in ("abstained", "interrupted"):
        return "interrupted", reason
    if status == "validated":
        # Written before adoption commit; a surviving row means the
        # adoption transaction did not complete.
        return "interrupted", "validated_not_adopted"
    if status != "rejected":
        return "unclassifiable_unknown_status", status
    if reason == "already_covered_by_inherited_skill":
        return "already_covered", None
    if isinstance(reason, str) and reason.startswith("independent_recipe_"):
        return "recipe_ineligible", reason
    if reason == "no_new_training_candidate":
        # Synthesis returned nothing new; budget vs generator vs
        # expression cannot be separated from this record.
        return "search_no_fit", "previously_rejected_no_new_candidate_unseparated"
    if reason:
        return "rejected_other_reason", _key(reason)
    score = row.get("holdout_score")
    if isinstance(score, bool):
        score = None
    if score is None:
        return "unclassifiable_missing_score", None
    if isinstance(score, (int, float)) and score > 0:
        # A candidate existed and scored; holdout failure vs regression
        # failure is not separated in learning_results.
        return "holdout_or_regression_unseparated", None
    # holdout_score == 0: no candidate at all, or a candidate that
    # scored zero. Search failure and generalisation failure coincide.
    return "rejected_zero_unseparated", None


def _classify_candidate(row):
    status = row.get("status")
    measured = row.get("measured_results")
    if status == "adopted":
        return "adopted", None
    if status in ("interrupted", "rolled_back", "evaluated"):
        return "interrupted", status
    if status != "rejected":
        return "unclassifiable_unknown_status", status
    if not isinstance(measured, dict) or "passed" not in measured:
        return "unclassifiable_missing_measured", None
    if measured.get("passed"):
        # Passed holdout yet rejected: regression preservation failed.
        return "regression_rejected", None
    return "holdout_rejected", ("error" if measured.get("error") else None)


def _classify_experiment_error(error):
    if not error:
        return "no_error"
    text = str(error)
    if "上限" in text:
        return "resource_limit"
    if any(mark in text for mark in ("許可されない", "無効な命令", "型不一致", "無効な引数")):
        # Free-text validation failure; subcode (unknown_op etc.) is not
        # recoverable retrospectively.
        return "validate_rejected_subcode_unknown"
    if any(mark in text for mark in ("ZeroDivisionError", "StatisticsError",
                                      "IndexError", "math domain", "OverflowError")):
        return "runtime_error"
    return "other_error"


def _args(ast):
    args = ast.get("args") if isinstance(ast, dict) else None
    return [a for a in args if isinstance(a, dict)] if isinstance(args, list) else []


def _node_count(ast, depth=0):
    if not isinstance(ast, dict) or depth > 200:
        return 0
    return 1 + sum(_node_count(child, depth + 1) for child in _args(ast))


def _structure(ast, depth=0):
    if not isinstance(ast, dict) or depth > 200:
        return [None, None, []]
    return [ast.get("op"), ast.get("type"),
            [_structure(child, depth + 1) for child in _args(ast)]]


def _subtrees(ast, path=()):
    if not isinstance(ast, dict) or len(path) > 200:
        return
    yield path, ast
    for index, child in enumerate(_args(ast)):
        yield from _subtrees(child, path + (index,))


def _free_locals(ast, bound=frozenset()):
    """item/acc references not bound by a map/fold inside this subtree.

    A subtree containing its own map/fold binder is extractable as a
    whole; only references to an enclosing binder block extraction.
    """
    if not isinstance(ast, dict):
        return set()
    op = ast.get("op")
    if op in ("item", "acc"):
        return set() if op in bound else {op}
    args = _args(ast)
    found = set()
    for index, child in enumerate(args):
        inner = bound
        if op == "map" and index == 1:
            inner = bound | {"item"}
        elif op == "fold" and index == 2:
            inner = bound | {"item", "acc"}
        found |= _free_locals(child, inner)
    return found


def _const_leaves(ast, depth=0):
    if not isinstance(ast, dict) or depth > 200:
        return 0
    count = 1 if ast.get("op") == "const" else 0
    return count + sum(_const_leaves(child, depth + 1) for child in _args(ast))


def _patterns(skills, key_fn, *, exact):
    """Repeated extractable subtrees with MDL-style net node saving."""
    occurrences = collections.defaultdict(list)
    for skill_id in sorted(skills):
        program = _as_dict(skills[skill_id].get("executable_representation"))
        ast = program.get("ast")
        if not isinstance(ast, dict):
            continue
        for path, subtree in _subtrees(ast):
            if _node_count(subtree) >= 3 and not _free_locals(subtree):
                occurrences[key_fn(subtree)].append((skill_id, path, subtree))
    patterns = []
    for pattern_hash, hits in occurrences.items():
        if len(hits) < 2:
            continue
        size = _node_count(hits[0][2])
        distinct = {skill_id for skill_id, _, _ in hits}
        if len(distinct) == 1 and len(hits) < 3:
            continue
        saving = len(hits) * (size - 1) - size
        if saving <= 0:
            continue
        patterns.append({
            "pattern_hash": pattern_hash,
            "pattern_structure": _structure(hits[0][2]),
            "pattern_nodes": size,
            "occurrences": len(hits),
            "distinct_skills": len(distinct),
            "distinct_tasks": len({skills[s].get("task") for s in distinct}),
            "net_saving_nodes": saving,
            "output_type": hits[0][2].get("type"),
            "const_leaves": _const_leaves(hits[0][2]),
            "declared_effects": [],
            "_hits": [(s, p) for s, p, _ in hits],
        })
    patterns.sort(key=lambda r: (-r["net_saving_nodes"], r["pattern_hash"]))
    return patterns


def _greedy_saving(patterns):
    """Simultaneously realisable saving: largest first, drop overlaps."""
    claimed = collections.defaultdict(list)  # skill_id -> [path, ...]
    total = 0
    used = 0
    for pattern in patterns:
        kept = []
        for skill_id, path in pattern["_hits"]:
            overlap = any(path[:len(other)] == other or other[:len(path)] == path
                           for other in claimed[skill_id])
            if not overlap:
                kept.append((skill_id, path))
        saving = len(kept) * (pattern["pattern_nodes"] - 1) - pattern["pattern_nodes"]
        if kept and saving > 0:
            total += saving
            used += 1
            for skill_id, path in kept:
                claimed[skill_id].append(path)
    return total, used


def _compression(skills, basis):
    corpus_nodes = 0
    corpus_bytes = 0
    call_sites = _counter()
    op_counts = _counter()
    node_sizes = []
    for skill_id in sorted(skills):
        program = _as_dict(skills[skill_id].get("executable_representation"))
        ast = program.get("ast")
        if not isinstance(ast, dict):
            continue
        size = _node_count(ast)
        corpus_nodes += size
        node_sizes.append(size)
        try:
            corpus_bytes += len(_canonical(program).encode())
        except (TypeError, ValueError):
            pass
        for _, subtree in _subtrees(ast):
            op_counts[_key(subtree.get("op"))] += 1
            if subtree.get("op") == "call":
                call_sites[_key(subtree.get("skill"))] += 1
    exact = _patterns(skills, _digest, exact=True)
    structural = _patterns(skills, lambda a: _digest(_structure(a)), exact=False)
    greedy_total, greedy_used = _greedy_saving(exact)
    for pattern in exact + structural:
        pattern.pop("_hits", None)
    return {
        "basis": basis,
        "skill_count": len(node_sizes),
        "corpus_nodes": corpus_nodes,
        "corpus_bytes": corpus_bytes,
        "skill_nodes_max": max(node_sizes) if node_sizes else 0,
        "skill_nodes_mean": (round(sum(node_sizes) / len(node_sizes), 2)
                             if node_sizes else 0),
        "op_counts": _counter_dict(op_counts),
        "call_sites_in_corpus": _counter_dict(call_sites),
        "exact_patterns_top": exact[:20],
        "exact_patterns_total": len(exact),
        "greedy_simultaneous_saving_nodes": greedy_total,
        "greedy_patterns_used": greedy_used,
        "greedy_saving_ratio": (round(greedy_total / corpus_nodes, 4)
                                if corpus_nodes else 0),
        "structure_patterns_top": structural[:20],
        "structure_patterns_total": len(structural),
        "note": ("structure patterns abstract constants away; with "
                 "single-argument call they are demand signals for "
                 "parameterised macros, not directly extractable savings"),
    }


def _field_presence(rows, fields):
    total = len(rows)
    return {field: {"present": sum(1 for r in rows if r.get(field) is not None),
                    "total": total,
                    "missing_rate": (round(1 - sum(1 for r in rows
                                                   if r.get(field) is not None) / total, 4)
                                     if total else None)}
            for field in fields}


def aggregate_dsl(path, since=None):
    since = _validate_since(since)
    con = _connect_ro(path)
    try:
        tables = {name: _table_rows(con, name) for name in (
            "learning_results", "evolution_candidates", "experiments",
            "skills", "genomes", "operational", "improvement_methods")}
    finally:
        con.close()

    def rows_of(name, *, windowed=False):
        rows = [(row, updated) for _, row, updated in (tables[name] or [])
                if row is not None]
        if since and windowed:
            # Window by the row's own timestamp, falling back to the
            # table's updated column; undated rows are excluded from a
            # windowed count rather than silently counted as current.
            rows = [(row, updated) for row, updated in rows
                    if str(row.get("recorded_at") or row.get("at")
                           or updated or "") >= since]
        return [row for row, _ in rows]

    episodes = rows_of("learning_results", windowed=True)
    episode_outcome = _counter()
    episode_detail = _counter()
    attempts_at_budget = 0
    for row in episodes:
        category, detail = _classify_episode(row)
        episode_outcome[category] += 1
        if detail:
            episode_detail[f"{category}:{_key(detail)}"] += 1
        if isinstance(row.get("attempts"), (int, float)) and row["attempts"] >= 40:
            attempts_at_budget += 1
    # Pre-learning model-alone baseline: was the adopted capability
    # already within the bare model, or beyond it?
    baseline_classification = _counter()
    capability_claim = _counter()
    # Pre-learning inherited-skill check: how often a task was
    # returned before candidate search because one inherited skill
    # already solved the probe cases, vs checked and not covered.
    skill_precheck_status = _counter()
    skill_precheck_source = _counter()
    for row in episodes:
        precheck = row.get("skill_precheck")
        if isinstance(precheck, dict):
            skill_precheck_status[_key(precheck.get("status") or None)] += 1
            skill_precheck_source[_key(
                str(precheck.get("probe_source") or "").split(":")[0]
                or None)] += 1
    for row in episodes:
        baseline = row.get("model_baseline")
        if isinstance(baseline, dict):
            baseline_classification[_key(
                baseline.get("classification") or None)] += 1
        claim = row.get("capability_claim")
        if isinstance(claim, dict) and row.get("status") == "adopted":
            capability_claim[_key(claim.get("claim") or None)] += 1
    # Prior-skill contribution: with vs without the inherited skill
    # on identical blind comparison cases, per composite adoption.
    contribution_status = _counter()
    contributions = []
    for row in rows_of("operational", windowed=True):
        if row.get("kind") != "daily-growth-attribution":
            continue
        contribution_status[_key(row.get("status") or None)] += 1
        if isinstance(row.get("contribution"), (int, float)):
            contributions.append(row["contribution"])
    classifiable = sum(n for c, n in episode_outcome.items()
                       if not c.endswith("_unseparated")
                       and not c.startswith("unclassifiable"))
    # Categories that would prove an expression limit if present.
    proof_categories = ("validate_rejected", "resource_limit",
                        "search_budget_exhausted")
    proof_episodes = sum(episode_outcome[c] for c in proof_categories)

    candidates = rows_of("evolution_candidates", windowed=True)
    candidate_outcome = _counter()
    candidate_detail = _counter()
    for row in candidates:
        category, detail = _classify_candidate(row)
        candidate_outcome[category] += 1
        if detail:
            candidate_detail[f"{category}:{_key(detail)}"] += 1

    experiments = rows_of("experiments", windowed=True)
    experiment_errors = _counter()
    experiment_passed = _counter()
    for row in experiments:
        experiment_errors[_classify_experiment_error(row.get("error"))] += 1
        experiment_passed[bool(row.get("passed"))] += 1

    # Learning-method evidence: which methods (built-in or EVA-proposed)
    # were used, proposed, and adopted.
    method_used = _counter()
    for row in episodes:
        method_used[_key(row.get("method") or None)] += 1
    method_proposed = _counter()
    for row in rows_of("operational", windowed=True):
        if row.get("kind") == "proposed_learning_method":
            method_proposed[_key(row.get("status") or None)] += 1

    operational = rows_of("operational", windowed=True)
    operational_kind = _counter()
    operational_status = _counter()
    for row in operational:
        operational_kind[_key(row.get("kind") or None)] += 1
        if row.get("status"):
            operational_status[_key(row["status"])] += 1

    all_skills = {row.get("id") or row_id: row
                  for row_id, row, _ in (tables["skills"] or []) if row}
    genomes = rows_of("genomes")
    inherited_ids = None
    generation = None
    for genome in genomes:
        gen = genome.get("generation")
        if isinstance(gen, (int, float)) and (generation is None or gen > generation):
            generation = gen
            inherited_ids = genome.get("inherited_skill_ids")
    if isinstance(inherited_ids, list) and inherited_ids:
        corpus = {sid: all_skills[sid] for sid in inherited_ids
                  if isinstance(sid, str) and sid in all_skills}
        basis = f"inherited skills of max generation genome ({generation})"
        if not corpus:
            corpus, basis = all_skills, "all skills (inherited ids not in skills table)"
    else:
        corpus, basis = all_skills, "all skills (no genome inherited list found)"
    compression = _compression(corpus, basis)
    compression["skills_table_total"] = len(all_skills)
    compression["genome_generation_max"] = generation
    # Practical (real-data) verification, separate from the symbol
    # adoption proof: a skill with no record is unverified, never
    # counted as practically verified.
    practical_status_counts = _counter()
    practical_skills = []
    for skill_id in sorted(corpus):
        row = corpus[skill_id]
        record = row.get("practical_verification")
        status = (record.get("status")
                  if isinstance(record, dict) else None)
        if status not in ("verified", "missed", "unmeasured"):
            status = "unverified"
        practical_status_counts[status] += 1
        practical_skills.append({
            "id": skill_id, "task": row.get("task"), "status": status,
            "kind": record.get("kind") if isinstance(record, dict)
            else None,
            "stages": record.get("stages")
            if isinstance(record, dict) else None,
            "judge_version": record.get("judge_version")
            if isinstance(record, dict) else None,
            "score": record.get("score") if isinstance(record, dict)
            else None})
    practical_verification = {
        "status": _counter_dict(practical_status_counts),
        "skills": practical_skills,
    }
    # Certification: provisional skills are not capabilities and
    # do not count as parts; only certified ones do.  A missing
    # record is provisional (un-audited), never certified.
    certification_counts = _counter()
    certification_skills = []
    for skill_id in sorted(corpus):
        row = corpus[skill_id]
        record = row.get("certification")
        status = (record.get("status")
                  if isinstance(record, dict) else None)
        if status not in ("certified", "rejected", "undetermined"):
            status = "provisional"
        certification_counts[status] += 1
        certification_skills.append({
            "id": skill_id, "task": row.get("task"),
            "status": status,
            "gates": ({name: gate.get("status")
                       for name, gate in
                       (record.get("gates") or {}).items()}
                      if isinstance(record, dict) else None),
            "generation_certified": (
                record.get("generation_certified")
                if isinstance(record, dict) else None)})
    certification = {
        "status": _counter_dict(certification_counts),
        "skills": certification_skills,
    }

    return {
        "schema": "eva-dsl-retro/1",
        "since": since,
        "scope": {
            "windowed": ["episodes", "candidates", "experiments",
                         "operational", "method_proposed_status"],
            "cumulative_snapshot": ["compression", "missingness.skills"],
        },
        "tables_present": {name: rows is not None
                           for name, rows in tables.items()},
        "episodes": {
            "total": len(episodes),
            "outcome": _counter_dict(episode_outcome),
            "method_used": _counter_dict(method_used),
            "method_proposed_status": _counter_dict(method_proposed),
            "detail": _counter_dict(episode_detail),
            "attempts_at_or_over_budget_40": attempts_at_budget,
            "classifiable": classifiable,
            "classifiable_rate": (round(classifiable / len(episodes), 4)
                                  if episodes else None),
            "expression_proof_episodes": proof_episodes,
            "model_baseline_classification": _counter_dict(
                baseline_classification),
            "adopted_capability_claim": _counter_dict(capability_claim),
            "skill_precheck": {
                "status": _counter_dict(skill_precheck_status),
                "probe_source": _counter_dict(skill_precheck_source),
            },
            "prior_skill_contribution": {
                "status": _counter_dict(contribution_status),
                "measured": len(contributions),
                "mean_contribution": (round(sum(contributions)
                                            / len(contributions), 4)
                                      if contributions else None),
                "positive": sum(1 for c in contributions if c > 0),
                "zero": sum(1 for c in contributions if c == 0),
                "negative": sum(1 for c in contributions if c < 0),
            },
            "note": ("search_no_fit here still mixes budget, generator "
                     "and expression causes; rejected_zero_unseparated "
                     "mixes search failure with zero-score candidates"),
        },
        "candidates": {
            "total": len(candidates),
            "outcome": _counter_dict(candidate_outcome),
            "detail": _counter_dict(candidate_detail),
        },
        "experiments": {
            "total": len(experiments),
            "error_class": _counter_dict(experiment_errors),
            "passed": {str(k): v for k, v in experiment_passed.items()},
        },
        "operational": {
            "total": len(operational),
            "kind_top": _counter_dict(dict(operational_kind.most_common(20))),
            "status": _counter_dict(operational_status),
            "training_no_fit": operational_status.get("training_no_fit", 0),
        },
        "compression": compression,
        "practical_verification": practical_verification,
        "certification": certification,
        "missingness": {
            "learning_results": _field_presence(
                episodes, ("status", "reason", "attempts", "holdout_score",
                           "used_skills", "recorded_at", "model_baseline",
                           "capability_claim", "skill_precheck")),
            "evolution_candidates": _field_presence(
                candidates, ("status", "measured_results", "proposed_structure",
                             "target_capability")),
            "experiments": _field_presence(
                experiments, ("passed", "score", "steps", "error")),
            "skills": _field_presence(
                list(all_skills.values()),
                ("executable_representation", "dependencies", "task",
                 "generation_acquired", "practical_verification")),
        },
        "thresholds": {
            "trigger_a_proven_expression_limit": {
                "evaluable": False,
                "reason": "no validation subcodes are stored retrospectively",
                "observed_proof_episodes": proof_episodes,
            },
            "trigger_b_search_failure_after_ablation": {
                "evaluable": False,
                "reason": "no budget/generator ablation records exist yet",
                "search_no_fit_episodes": episode_outcome.get("search_no_fit", 0),
                "rejected_zero_unseparated": episode_outcome.get(
                    "rejected_zero_unseparated", 0),
            },
            "trigger_c_compression": {
                "evaluable": True,
                "single_snapshot_only": True,
                "best_pattern_saving_nodes": (
                    compression["exact_patterns_top"][0]["net_saving_nodes"]
                    if compression["exact_patterns_top"] else 0),
                "greedy_saving_ratio": compression["greedy_saving_ratio"],
                "thresholds": {"pattern_nodes": 30, "ratio": 0.15,
                               "persistence_generations": 2},
            },
            "trigger_d_task_form": {
                "evaluable": False,
                "reason": ("task-form rejection is not stored in the "
                           "learning DB; see learning_task_acceptance "
                           "in the session section"),
            },
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", help="path to a stopped profile's SQLite store")
    parser.add_argument("--jsonl", help="optional r4-citation-diagnostics.jsonl")
    parser.add_argument("--since", help="only count journal entries at/after this ISO timestamp")
    parser.add_argument("--dsl", action="store_true",
                        help="add retrospective DSL expression-limit measurement")
    parser.add_argument("--out", help="write JSON report here instead of stdout")
    parser.add_argument("--force", action="store_true",
                        help="allow --out to overwrite an existing file")
    args = parser.parse_args(argv)

    try:
        report = {"db": aggregate_db(args.db, since=args.since)}
        if args.dsl:
            report["dsl"] = aggregate_dsl(args.db, since=args.since)
        if args.jsonl:
            report["citation_jsonl"] = aggregate_jsonl(args.jsonl)
    except (FileNotFoundError, ValueError, sqlite3.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True,
                      default=str)
    if args.out:
        target = Path(args.out)
        if target.exists() and not args.force:
            print(f"error: --out already exists (use --force to overwrite): {target}",
                  file=sys.stderr)
            return 2
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_text(text + "\n", encoding="utf-8")
        os.replace(temporary, target)
        print(f"wrote {target}", file=sys.stderr)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
