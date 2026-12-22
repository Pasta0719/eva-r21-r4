"""Local life-cycle cost observations, never labels or permission to deploy."""
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import math
from sqlite3 import Error as SQLiteError

from ..cognition.learning_origin import COMMIT, _hash_event
from ..dsl import TYPES
from ..kernel import canonical, digest, now, uid
from . import Task, input_signature, meta, recipe_grounding
from .skill_identity import verified_registration
from .teacher_dispatch import RECIPE_TASK

SCHEMA = "eva.method-lifecycle/1"
VISIBLE = "method_visible_cost"
PREFIX = "method-visible-cost:"
WINDOW = 48
FOLD_OUTCOMES = frozenset((
    "inconclusive", "correctness_harm", "not_exact", "no_recipe_contribution",
    "correctness_benefit", "exact_fewer_attempts", "exact_more_attempts", "indistinguishable",
))
NON_SUPPORT = frozenset(("correctness_harm", "not_exact", "no_recipe_contribution",
                         "exact_more_attempts", "indistinguishable"))
PREFLIGHT_OUTCOMES = frozenset(("insufficient_distinct_training", "inconclusive", "supported"))
TYPE_SHAPES = frozenset(f"{inp}>{out}" for inp in TYPES for out in TYPES)
BAD = (AttributeError, KeyError, TypeError, ValueError, ArithmeticError, SQLiteError, RecursionError)


def _hex(value):
    return type(value) is str and len(value) == 64 and not set(value) - set("0123456789abcdef")


def _bounded_int(value, low, high):
    return type(value) is int and low <= value <= high


def _date(value):
    if not isinstance(value, str) or len(value) > 40:
        return None
    try:
        parsed = datetime.fromisoformat(value)
        return parsed.astimezone(timezone.utc).isoformat() if parsed.tzinfo is not None else None
    except (ValueError, OverflowError):
        return None


def _active(store, genome):
    value = genome.get("learning_policy", {}).get("recipe_skill_id")
    if (not _hex(value) or value not in genome.get("inherited_skill_ids", ()) or
            not recipe_grounding._verified_gate(store, {"skill_id": value})):
        return None
    return value


def _fold_rows(values):
    if not isinstance(values, list) or len(values) > 2:
        return None
    normalized = []
    for value in values:
        if (not isinstance(value, dict) or value.get("status") not in FOLD_OUTCOMES
                or not all(_bounded_int(value.get(k), 4, recipe_grounding.MAX_FOLD)
                           for k in ("fit_examples", "probe_examples"))
                or not all(value.get(k) is None or _bounded_int(value[k], 0, recipe_grounding.FIT_CAP)
                           for k in ("incumbent_attempts", "seeded_attempts"))):
            return None
        normalized.append({k: value.get(k) for k in
                           ("status", "incumbent_attempts", "seeded_attempts", "fit_examples", "probe_examples")})
    return normalized


def _preflight_fields(receipt):
    """A trusted native caller can project a contrast completion, not arbitrary text."""
    outcome = receipt.get("grounding")
    if outcome not in PREFLIGHT_OUTCOMES:
        return None
    folds = _fold_rows(receipt.get("training_checks", []))
    calls = receipt.get("admission_worker_calls", 0)
    if (folds is None or not _bounded_int(calls, 0, len(folds)) or
            ((outcome == "insufficient_distinct_training") != (len(folds) == 0))):
        return None
    if outcome == "supported" and (calls != 2 or
            any(v["status"] not in {"correctness_benefit", "exact_fewer_attempts"} for v in folds)):
        return None
    steps = receipt.get("measured_isolated_program_steps")
    if steps is not None and (not _bounded_int(steps, 0, 1_600_000) or (not calls and steps)):
        return None
    return {"outcome": outcome, "folds": folds, "isolated_check_invocations": calls,
            "observed_isolated_program_steps": steps}


def visible_training_fingerprint(input_type, output_type, rows):
    """Bind only the evaluated training pairs, never the held-out partition."""
    from ..dsl import typecheck

    if (f"{input_type}>{output_type}" not in TYPE_SHAPES or type(rows) is not list
            or not 4 <= len(rows) <= 60
            or any(type(pair) not in (tuple, list) or len(pair) != 2
                   or not typecheck(pair[0], input_type)
                   or not typecheck(pair[1], output_type) for pair in rows)):
        raise ValueError("method_visible_training_invalid")
    pairs = sorted(canonical([input_signature(x), input_signature(y)]) for x,y in rows)
    return digest(["eva-visible-training/1", input_type, output_type, pairs])


def record_visible_cost(store, training_only, parent, receipt, *, source_check=None, admitted=None):
    """Record only at the trusted internal contrast return, before any held-out read.

    No model/tool/remote input calls this hook. The caller must supply the same
    file witness used by the native comparison when one exists. A missing cost
    row is not an error in, or a reason to influence, the original decision.
    """
    if not isinstance(training_only, Task) or training_only.holdout or not isinstance(receipt, dict):
        return None
    if not isinstance(training_only.key,str) or training_only.key.startswith(("policy:", "telemetry:")):
        return None
    shape = f"{training_only.input_type}>{training_only.output_type}"
    if shape not in TYPE_SHAPES:
        return None
    if (receipt.get("status") != "evaluated" or receipt.get("slot") != RECIPE_TASK or
            receipt.get("genome") != parent or admitted is not None and not callable(admitted)):
        return None
    try:
        cost = _preflight_fields(receipt)
        training_ref = visible_training_fingerprint(training_only.input_type, training_only.output_type,
                                                    training_only.training)
    except BAD:
        return None
    if cost is None:
        return None
    try:
        with store.local_experience(), store.transaction():
            if source_check is not None:
                source_check()
            genome = store.genome()
            method = _active(store, genome)
            if (genome.get("genome_id") != parent or method is None or method != receipt.get("skill_id") or
                    admitted is not None and admitted() is not True):
                return None
            row = {"kind": VISIBLE, "schema": SCHEMA, "method_id": method, "nonce": uid(),
                   "phase": "recurring_preflight", "paired_scope": "none", "at": now(),
                   "type_shape": shape, "visible_training_sha256": training_ref,
                   "_local_experience": True, **cost}
            key = PREFIX + digest(row)
            store.put("operational", key, row)
            # This new telemetry is a bounded recent window, not the original evaluation ledger.
            rows = store.rows("operational", WINDOW + 1, kind=VISIBLE, schema=SCHEMA)
            for obsolete, _ in rows[WINDOW:]:
                if obsolete.startswith(PREFIX):
                    store.delete("operational", obsolete)
            return key
    except BAD:
        # Forecasting cost is optional. Do not change ordinary acquisition if
        # historical cost telemetry fails. ReadDenied is NOT swallowed.
        return None


@contextmanager
def _read_snapshot(store):
    db = store.db
    begin = not db.in_transaction
    if begin:
        db.execute("BEGIN")
    try:
        yield
    finally:
        if begin:
            db.rollback()


def _verified_visible(key, value, method):
    if (not key.startswith(PREFIX) or value.get("schema") != SCHEMA or value.get("kind") != VISIBLE
            or value.get("method_id") != method or value.get("phase") != "recurring_preflight"
            or value.get("paired_scope") != "none" or value.get("type_shape") not in TYPE_SHAPES
            or _date(value.get("at")) is None):
        return None
    if ("visible_training_sha256" in value and not _hex(value["visible_training_sha256"])):
        return None
    if value.get("_local_experience") is not True or key != PREFIX + digest(value):
        return None
    checked = _preflight_fields({"grounding": value["outcome"], "training_checks": value["folds"],
                                "admission_worker_calls": value["isolated_check_invocations"],
                                "measured_isolated_program_steps": value["observed_isolated_program_steps"]})
    return checked if checked is not None else None


def _report_measurement(store, event_id, event, method):
    """Hash-bound native adoption with its original exact local Lab receipt."""
    if event.get("id") != event_id or event.get("source") != "laboratory" or event.get("event_type") != "learning_result":
        return None
    proof = store.get("operational", COMMIT + event_id, {})
    if _hash_event(event) != proof["event_hash"]:
        return None
    report = store.get("learning_results", proof["report"], {})
    candidate = store.get("evolution_candidates", proof["candidate"], {})
    task = report.get("task")
    genome_id, parent = proof["genome"], candidate["parent_genome_id"]
    saved = store.get("genomes", genome_id, {})
    previous = store.get("genomes", parent, {})
    history = store.get("generation_history", genome_id, {})
    if (not isinstance(task, str) or len(task) > 120
            or candidate.get("id") != proof["candidate"] or digest(candidate) != proof["candidate_hash"]
            or digest(report) != proof["report_hash"] or candidate.get("target_capability") != task
            or candidate.get("status") != "adopted" or report.get("status") != "adopted"
            or history.get("status") != "adopted" or history.get("candidate") != proof["candidate"]
            or history.get("previous") != parent or history.get("generation") != report.get("generation")
            or event.get("content", {}).get("candidate") != proof["candidate"]):
        return None
    owner = saved if task == RECIPE_TASK else previous
    if (owner.get("learning_policy", {}).get("recipe_skill_id") != method or
            method not in owner.get("inherited_skill_ids", ())):
        return None
    once = task == RECIPE_TASK
    if (not once and task.startswith(("policy:", "telemetry:")) or
            (once and method not in history.get("skills", ()))):
        return None
    experiment, = candidate["experiment_ids"]
    if experiment != proof["experiment"]:
        return None
    measured = store.get("experiments", experiment, {})
    seal = store.get("operational", "isolated-learning-check:" + experiment, {})
    when = _date(measured.get("timestamp"))
    n = len(measured.get("inputs", ()))
    if (when is None or not 0 < n <= 128 or measured.get("error") is not None
            or any(measured.get(k) is not True for k in ("repeatable", "independent_replay", "all_examples_matched", "passed"))
            or digest(measured) != proof["experiment_hash"] or digest(measured) != seal.get("experiment_hash")
            or digest(candidate["proposed_structure"]) != seal.get("program_hash")
            or seal.get("archive_task") != task or measured != candidate.get("measured_results")
            or not math.isfinite(measured.get("steps", -1)) or measured["steps"] < 0
            or not math.isfinite(measured.get("runtime", -1)) or measured["runtime"] < 0):
        return None
    registered = [(key, store.get("skills", key, {})) for key in history.get("skills", ())[:8]]
    if not any(verified_registration(v, task, key) and
               v.get("executable_representation") == candidate["proposed_structure"] and
               experiment in v.get("evaluation_results", ()) for key, v in registered):
        return None
    attempts = report.get("attempts")
    payload = {"evidence_ref": digest(["local-evaluator", experiment]), "at": when,
               "exact_cases": n, "isolated_evaluator_elapsed_seconds": measured["runtime"],
               "candidate_mean_dsl_steps_per_case": measured["steps"],
               "final_strategy_fit_probes": attempts if _bounded_int(attempts, 0, 128) else None}
    if not once:
        trace = report.get("recipe_policy", {})
        seeded = trace.get("skill_id") == method and trace.get("grounding") == "supported" and trace.get("seeded_search") is True
        payload["recipe_actually_used"] = bool(seeded and report.get("reused_recipe") is True)
    return once, payload, report.get("acquisition_method_trial")


def _paired_initial_search(store, trial, task):
    ref = trial.get("local_receipt_id")
    if not _hex(ref):
        return None
    checked = meta._verify_pair(store, ref, task, current_only=True)
    if checked is None:
        return None
    _, _, arms, _, _, attempts = checked
    contrast = meta._contrast(arms, attempts)
    return {"evidence_ref": digest(["native-signed-search-pair", ref]),
            "scope": "candidate_generation_and_isolated_holdout_only",
            "verdict": contrast.correctness, "search_probes_baseline": attempts[0],
            "search_probes_with_recipe": attempts[1], "end_to_end_counterfactual": False}


def _cost_summary(values):
    subtotal = 0
    missing_fits = 0
    negative = 0
    for item in values:
        for phase in item["folds"]:
            for name in ("incumbent_attempts", "seeded_attempts"):
                if phase[name] is None:
                    missing_fits += 1
                else:
                    subtotal += phase[name]
            if phase["status"] in NON_SUPPORT:
                negative += 1
    known_steps = [x["observed_isolated_program_steps"] for x in values
                   if x["observed_isolated_program_steps"] is not None]
    return {"verified_measurements": len(values), "outcomes": dict(Counter(x["outcome"] for x in values)),
            "observed_fit_probes_subtotal": subtotal, "unmeasured_fold_arm_counts": missing_fits,
            "isolated_check_invocations": sum(x["isolated_check_invocations"] for x in values),
            "observed_isolated_program_steps_subtotal": sum(known_steps) if known_steps else None,
            "measurements_missing_program_steps": len(values) - len(known_steps),
            "decisive_non_supporting_folds": negative, "this_is_not_total_deployment_cost": True}


def _view(store):
    method = _active(store, store.genome())
    packet = {"schema": SCHEMA, "scope": "trusted_local_aggregate_only",
              "status": "no_active_method" if method is None else "no_verified_measurements",
              "method_ref": digest(["recipe-method", method]) if method else None,
              "at": None, "acquisition": None, "isolated_pairs": [],
              "recurring": {"paired_scope": "none", "end_to_end_total": None, "first_vs_later": "unclassified",
                            "verified_adoptions": [], "visible_receipt_refs": [],
                            "observed_preflights": _cost_summary([])},
              "causal_lifecycle": "unmeasured",
              "reconsideration": {"status": "not_ready", "signals": [], "trigger_ref": None,
                                  "trigger_evidence_ref": None, "admissible_use": "diagnostic_only"},
              "coverage": {"scope": "bounded_recent_visible_and_adoption_window", "row_limit": WINDOW,
                           "historical_total_known": False, "adoption_window_truncated": False,
                           "visible_window_at_capacity": False, "skipped_unverified": 0}}
    if method is None:
        return packet
    preflights = []
    latest_non_support = None
    latest_pattern = None
    dates = []
    visible = store.rows("operational", WINDOW, schema=SCHEMA, kind=VISIBLE)
    packet["coverage"]["visible_window_at_capacity"] = len(visible) == WINDOW
    for key, row in visible:
        if not isinstance(row, dict) or row.get("method_id") != method:
            continue
        try:
            proof = _verified_visible(key, row, method)
        except BAD:
            proof = None
        if proof is None:
            packet["coverage"]["skipped_unverified"] += 1
            continue
        preflights.append(proof)
        if len(packet["recurring"]["visible_receipt_refs"]) < 8:
            packet["recurring"]["visible_receipt_refs"].append(key)
        at = _date(row["at"])
        dates.append(at)
        decisive = sorted(digest(fold) for fold in proof["folds"] if fold["status"] in NON_SUPPORT)
        if decisive:
            rank = (at, key)
            if latest_non_support is None or latest_non_support < rank:
                latest_non_support = rank
                latest_pattern = digest(["local-visible-cost-pattern/1", method, row["type_shape"], decisive])
    packet["recurring"]["observed_preflights"] = _cost_summary(preflights)
    events = store.rows("events", WINDOW + 1, event_type="learning_result")
    packet["coverage"]["adoption_window_truncated"] = len(events) > WINDOW
    acquired = []
    adoptions, pairs = {}, {}
    for key, event in events[:WINDOW]:
        try:
            record = _report_measurement(store, key, event, method)
        except BAD:
            continue
        if record is None:
            continue
        one_off, payload, trial = record
        dates.append(payload["at"])
        if one_off:
            acquired.append(payload)
            continue
        adoptions[payload["evidence_ref"]] = payload
        if isinstance(trial, dict):
            try:
                report = store.get("learning_results", store.get("operational", COMMIT+key)["report"])
                pair = _paired_initial_search(store, trial, report["task"])
            except BAD:
                pair = None
            if pair is not None:
                pairs[pair["evidence_ref"]] = pair
    if acquired:
        packet["acquisition"] = {"scope": "method_independent_adoption_only",
                                 "observed_receipt": sorted(acquired, key=lambda r:(r["at"], r["evidence_ref"]))[0],
                                 "end_to_end_setup_total": None}
    ordered = sorted(adoptions.values(), key=lambda r:(r["at"],r["evidence_ref"]))
    packet["recurring"]["first_vs_later"] = "observed_order_only" if ordered else "unclassified"
    packet["recurring"]["verified_adoptions"] = [
        {**value,"ordinal_in_verified_window":ordinal}
        for ordinal,value in list(enumerate(ordered,1))[-8:]]
    packet["isolated_pairs"] = sorted(pairs.values(),key=lambda r:r["evidence_ref"])[:8]
    if dates:
        packet["at"] = max(dates)
        packet["status"] = "evidence_for_review"
        review = packet["reconsideration"]
        review["status"] = "review_partial_cost_evidence"
        review["signals"] = ["missing_end_to_end_comparison"]
        if packet["acquisition"]:
            review["signals"].append("one_off_independently_evaluated")
        if preflights:
            review["signals"].append("per_use_preflight_measured")
        if latest_non_support is not None:
            review["signals"].append("preflight_cost_without_supporting_fold")
            review["trigger_ref"] = latest_pattern
            review["trigger_evidence_ref"] = latest_non_support[1]
        if pairs:
            review["signals"].append("initial_search_pair_is_not_deployment_pair")
    return packet


def retrospective(store):
    """Stable JSON-ready reviewer input. Never authorize or teach from this view."""
    try:
        with _read_snapshot(store):
            packet = _view(store)
    except BAD:
        packet = {"schema": SCHEMA, "scope": "trusted_local_aggregate_only",
                  "status": "unavailable", "method_ref": None, "at": None, "acquisition": None,
                  "isolated_pairs": [], "recurring": {"paired_scope":"none", "end_to_end_total":None},
                  "causal_lifecycle": "unmeasured",
                  "reconsideration": {"status":"not_ready", "signals":[], "trigger_ref":None,
                                      "trigger_evidence_ref":None, "admissible_use":"diagnostic_only"},
                  "coverage": {"historical_total_known":False, "scope":"unavailable"}}
    def meaning(value):
        if isinstance(value, dict):
            return {k:meaning(v) for k,v in value.items() if k != "at"}
        if isinstance(value, list):
            return [meaning(v) for v in value]
        return value

    # A change only in the display clock or inventory coverage must not
    # produce a new reconsideration receipt; it adds no supporting work.
    evidence_meaning = meaning({k:v for k,v in packet.items() if k!="coverage"})
    return {**packet, "receipt_ref": digest(evidence_meaning)}
