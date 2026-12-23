"""Analyse-Diagnostics must not crash on records with missing fields.

Regression: on a real profile, journal entries without status/citation/
reason put None next to string keys in the reason-code counters, and
json.dumps(..., sort_keys=True) raised
TypeError: '<' not supported between instances of 'NoneType' and 'str'.
Missing values must land in an explicit "<none>" bucket (not be dropped,
so counts still add up) and every counter key must be a string.
"""
import importlib.util
import json
import sqlite3
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "analyse_diagnostics",
    Path(__file__).resolve().parents[1] / "Analyse-Diagnostics.py")
analyse = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyse)


def _db(tmp_path):
    path = tmp_path / "eva.db"
    con = sqlite3.connect(path)
    for name in ("learning_results", "evolution_candidates", "experiments",
                 "skills", "genomes", "operational", "improvement_methods"):
        con.execute(
            f"CREATE TABLE {name} (id TEXT PRIMARY KEY, body TEXT, updated TEXT)")

    def put(table, key, body):
        con.execute(f"INSERT INTO {table} VALUES (?,?,?)",
                    (key, json.dumps(body), "2026-12-23T00:00:00+00:00"))

    journal = [
        {"kind": "retrieval", "status": None, "at": "2026-12-23",
         "search": {"matches": None, "truncated": False,
                    "known_without_usable_excerpt": [{"reason": None}]}},
        {"kind": "retrieval", "status": "no_local_match", "at": "2026-12-23",
         "search": {"matches": 0, "truncated": True,
                    "known_without_usable_excerpt": [
                        {"reason": "excerpt_too_short"}]}},
        {"kind": "retrieval_assessment", "status": None, "at": "2026-12-23"},
        {"kind": "interpretation", "status": None, "at": "2026-12-23",
         "citation": None, "citation_rejections": [{"code": None}]},
        {"kind": "interpretation", "status": "unbound_proposal",
         "at": "2026-12-23", "citation": "span_selected",
         "citation_rejections": [{"code": "invalid_unknown_citation_span_id"}]},
        {"kind": "technical_failure", "status": None, "at": "2026-12-23",
         "diagnostics": [{"failure_stage": None, "error": None},
                         {"failure_stage": "generation", "error": "timeout"}]},
        {"kind": "learning_task_acceptance", "status": None,
         "at": "2026-12-23"},
        {"kind": "learning_preparation", "status": None, "at": "2026-12-23"},
        {"kind": "method_failure", "status": None, "at": "2026-12-23"},
    ]
    put("operational", "s1", {"kind": "cognition_session", "journal": journal})
    # DSL section: skill AST with a missing op and a call with no skill id,
    # plus operational rows with missing kind / non-string status.
    put("skills", "skill-a", {
        "id": "skill-a", "task": "lab:a",
        "executable_representation": {"ast": {
            "op": None, "type": "num",
            "args": [{"op": "call", "type": "num", "args": []}]}}})
    put("operational", "op-none", {"kind": None, "status": 123})
    put("operational", "op-status", {"status": "training_no_fit"})
    put("experiments", "ex0", {"passed": True, "error": None})
    con.commit()
    con.close()
    return str(path)


def _assert_string_keys(value):
    if isinstance(value, dict):
        assert all(isinstance(k, str) for k in value), value
        for item in value.values():
            _assert_string_keys(item)
    elif isinstance(value, list):
        for item in value:
            _assert_string_keys(item)


def test_missing_fields_land_in_none_bucket(tmp_path):
    out = analyse.aggregate_db(_db(tmp_path), since="2026-12-23")
    assert out["retrieval_status"] == {"<none>": 1, "no_local_match": 1}
    assert out["search_matches"] == {"<none>": 1, "0": 1}
    assert out["search_truncated"] == {"false": 1, "true": 1}
    assert out["search_known_without_usable_excerpt_reason"] == {
        "<none>": 1, "excerpt_too_short": 1}
    assert out["citation_code"] == {"<none>": 1, "span_selected": 1}
    assert out["citation_rejection_code"] == {
        "<none>": 1,
        "invalid_unknown_citation_span_id": 1}
    assert out["inference_failure_stage"] == {"<none>": 1, "generation": 1}
    assert out["inference_error"] == {"<none>": 1, "timeout": 1}
    for field in ("retrieval_assessment_status", "interpretation_status",
                  "technical_failure_status",
                  "learning_task_acceptance_status",
                  "learning_preparation_status", "method_failure_status"):
        assert out[field]["<none>"] == 1, field
    _assert_string_keys(out)
    # The exact call that crashed on the real profile.
    json.dumps(out, ensure_ascii=False, sort_keys=True)


def test_jsonl_missing_fields_land_in_none_bucket(tmp_path):
    path = tmp_path / "r4-citation-diagnostics.jsonl"
    path.write_text("\n".join(json.dumps(rec) for rec in (
        {"kind": None},
        {"kind": "citation_assessment", "rejection_code": None,
         "search_assessment": {"assessment": None}},
        {"kind": "citation_assessment", "rejection_code": "quote_mismatch",
         "search_assessment": {"assessment": "usable"},
         "failure_stage": "binding"},
    )) + "\n", encoding="utf-8")
    out = analyse.aggregate_jsonl(str(path))
    assert out["kind"] == {"<none>": 1, "citation_assessment": 2}
    assert out["rejection_code"] == {"<none>": 1, "quote_mismatch": 1}
    assert out["search_assessment"] == {"<none>": 1, "usable": 1}
    _assert_string_keys(out)
    json.dumps(out, ensure_ascii=False, sort_keys=True)


def test_dsl_missing_fields_land_in_none_bucket(tmp_path):
    report = analyse.aggregate_dsl(_db(tmp_path))
    compression = report["compression"]
    assert compression["op_counts"] == {"<none>": 1, "call": 1}
    assert compression["call_sites_in_corpus"] == {"<none>": 1}
    assert report["operational"]["kind_top"]["<none>"] == 2
    assert report["operational"]["status"]["123"] == 1
    assert report["operational"]["training_no_fit"] == 1
    _assert_string_keys(report)
    json.dumps(report, ensure_ascii=False, sort_keys=True)


def test_main_end_to_end_with_dsl_and_jsonl(tmp_path):
    jsonl = tmp_path / "r4-citation-diagnostics.jsonl"
    jsonl.write_text(json.dumps({"kind": None}) + "\n", encoding="utf-8")
    out_path = tmp_path / "diagnostics.json"
    rc = analyse.main([_db(tmp_path), "--since", "2026-12-23", "--dsl",
                       "--jsonl", str(jsonl), "--out", str(out_path)])
    assert rc == 0
    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert report["db"]["retrieval_status"]["<none>"] == 1
    assert report["citation_jsonl"]["kind"] == {"<none>": 1}
    _assert_string_keys(report)
