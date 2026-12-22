"""Stage-0 DSL expression-limit retrospective measurement (Analyse-Diagnostics --dsl).

Read-only aggregation over existing records: episodes are classified only
as far as stored fields allow, unseparated causes stay in explicit
buckets, and compression is computed from stored skill ASTs. Nothing
here feeds back into learning, evaluation, or adoption.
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
        con.execute(f"CREATE TABLE {name} (id TEXT PRIMARY KEY, body TEXT, updated TEXT)")

    def put(table, key, body):
        con.execute(f"INSERT INTO {table} VALUES (?,?,?)",
                    (key, json.dumps(body), "2026-12-23T00:00:00+00:00"))

    map_abs = {"op": "map", "type": "nums", "args": [
        {"op": "input", "type": "nums"},
        {"op": "abs", "type": "num", "args": [{"op": "item", "type": "num"}]}]}
    for suffix, outer in (("a", "sum"), ("b", "mean")):
        program = {"input_type": "nums", "output_type": "num", "ast": {
            "op": "add", "type": "num", "args": [
                {"op": outer, "type": "num", "args": [map_abs]},
                {"op": outer, "type": "num", "args": [map_abs]}]}}
        put("skills", f"skill-{suffix}", {
            "id": f"skill-{suffix}", "task": f"lab:{suffix}",
            "executable_representation": program, "dependencies": [],
            "generation_acquired": 1})
    put("genomes", "g1", {"genome_id": "g1", "generation": 1,
                          "inherited_skill_ids": ["skill-a", "skill-b"]})
    put("learning_results", "lr0", {"task": "lab:a", "status": "adopted",
                                    "attempts": 3, "holdout_score": 1.0})
    put("learning_results", "lr1", {"task": "lab:b", "status": "rejected",
                                    "reason": "already_covered_by_inherited_skill",
                                    "holdout_score": 1.0})
    put("learning_results", "lr2", {"task": "lab:c", "status": "rejected",
                                    "holdout_score": 0.0, "attempts": 40})
    put("learning_results", "lr3", {"task": "lab:d", "status": "rejected",
                                    "holdout_score": 0.5, "attempts": 40})
    put("learning_results", "lr4", {"task": "lab:e", "status": "rejected",
                                    "reason": "no_new_training_candidate",
                                    "holdout_score": 0.0})
    put("evolution_candidates", "c0", {
        "id": "c0", "status": "rejected", "target_capability": "lab:d",
        "measured_results": {"passed": True, "score": 1.0, "error": None}})
    put("evolution_candidates", "c1", {
        "id": "c1", "status": "rejected", "target_capability": "lab:d",
        "measured_results": {"passed": False, "score": 0.5, "error": None}})
    put("experiments", "ex0", {"passed": False, "score": 0.0, "steps": 0.0,
                               "error": "ValueError: DSL構文のサイズまたは深さの上限"})
    put("experiments", "ex1", {"passed": True, "score": 1.0, "steps": 3.0,
                               "error": None})
    put("operational", "learned:lab:c", {"status": "training_no_fit"})
    con.commit()
    con.close()
    return str(path)


def test_episode_classification_keeps_unseparated_causes_explicit(tmp_path):
    report = analyse.aggregate_dsl(_db(tmp_path))
    outcome = report["episodes"]["outcome"]
    assert outcome["adopted"] == 1
    assert outcome["already_covered"] == 1
    # Zero score cannot separate search failure from a zero-score candidate.
    assert outcome["rejected_zero_unseparated"] == 1
    # Positive score cannot separate holdout from regression failure here.
    assert outcome["holdout_or_regression_unseparated"] == 1
    assert outcome["search_no_fit"] == 1
    assert report["episodes"]["expression_proof_episodes"] == 0
    assert report["episodes"]["attempts_at_or_over_budget_40"] == 2


def test_candidate_level_separates_holdout_from_regression(tmp_path):
    report = analyse.aggregate_dsl(_db(tmp_path))
    assert report["candidates"]["outcome"] == {
        "regression_rejected": 1, "holdout_rejected": 1}


def test_experiment_error_classes_and_training_no_fit(tmp_path):
    report = analyse.aggregate_dsl(_db(tmp_path))
    assert report["experiments"]["error_class"] == {
        "resource_limit": 1, "no_error": 1}
    assert report["operational"]["training_no_fit"] == 1


def test_compression_finds_repeated_extractable_subtree(tmp_path):
    compression = analyse.aggregate_dsl(_db(tmp_path))["compression"]
    assert compression["skill_count"] == 2
    assert compression["corpus_nodes"] == 22
    top = compression["exact_patterns_top"][0]
    assert top["occurrences"] == 4
    assert top["pattern_nodes"] == 4
    assert top["net_saving_nodes"] == 4 * 3 - 4
    assert compression["greedy_simultaneous_saving_nodes"] == 8


def test_thresholds_report_evaluability_honestly(tmp_path):
    thresholds = analyse.aggregate_dsl(_db(tmp_path))["thresholds"]
    assert thresholds["trigger_a_proven_expression_limit"]["evaluable"] is False
    assert thresholds["trigger_b_search_failure_after_ablation"]["evaluable"] is False
    assert thresholds["trigger_c_compression"]["evaluable"] is True
    assert thresholds["trigger_d_task_form"]["evaluable"] is False


def test_missing_tables_are_reported_not_fatal(tmp_path):
    path = tmp_path / "empty.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE operational (id TEXT PRIMARY KEY, body TEXT, updated TEXT)")
    con.commit()
    con.close()
    report = analyse.aggregate_dsl(str(path))
    assert report["tables_present"]["skills"] is False
    assert report["episodes"]["total"] == 0
    assert report["compression"]["corpus_nodes"] == 0
