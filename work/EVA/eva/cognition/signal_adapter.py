"""Deterministic signal adapter: failure mining, compression, learning
progress, and a curiosity channel over EVA's own structured logs.

Design contract (EVA_信号アダプタ設計.md, spec section 11 stage 1):

- Signal computation is deterministic code only. No model judgement, no
  network, no text interpretation. Only structured fields are read
  (journal kind/status/action, session counters, skill AST shape,
  interest fractions, contradiction links). Journal free text (quotes,
  questions, dataset names) is never read, so evaluation material and
  private wording cannot leak into a candidate record.
- The adapter allocates *attention*: it emits candidate records and,
  when a threshold is crossed, a session seed compatible with
  ``session.new()``. It never writes a learning task, a criterion, or a
  research question. Verbalising a candidate into a task remains EVA's
  judgement inside the fired session; producing no candidate is a
  recorded outcome, not a failure.
- Infrastructure failures (inference unavailable, budget, format) are
  counted separately and never mined as capability gaps.
- Thresholds adapt only on the false-positive rate (the signal was
  wrong), never on candidate yield, so exploration is not optimised
  away. The curiosity/combination channel has a reserved admission
  quota and is exempt from yield-based adjustment.

Signal computation is pure: callers pass plain dict rows (as stored in
the SQLite JSON tables) and receive plain dicts. The admission/outcome
helpers at the end operate on a store-like protocol (get/put/rows) with
session creation injected by the caller, so the firing circuit can be
tested without importing the full session machinery; the actual session
seed is admitted through the ordinary ``session.new()`` path.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone

try:  # Real repository: reuse the kernel's canonical digest/now.
    from ..kernel import digest, now
except ImportError:  # Standalone draft/tests: identical definitions.
    def digest(value) -> str:
        canonical = json.dumps(value, sort_keys=True, ensure_ascii=False,
                               allow_nan=False, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()

    def now() -> str:
        return datetime.now(timezone.utc).isoformat()


SCHEMA_VERSION = 1
# Live admission (stage 1): scans record candidates, and the ordinary
# admission path (session._admit, after human inquiries and local public
# evidence, before center._seed) may fire at most one signal session per
# cooldown. EVA cannot flip this itself; it is an operator mechanism
# decision recorded in code.
MODE = "live"
SEED_TABLE = "signal_candidate"
CANDIDATE_KIND = "signal_candidate"
STATE_KIND = "signal_adapter_state"
SCAN_KIND = "signal_scan"

# --- Journal outcome taxonomy -------------------------------------------
# Capability-relevant failures: repeated occurrences may indicate a
# missing or weak capability, a missing search/grounding method, etc.
FAILURE_KINDS = {"method_failure", "no_progress", "execution_failure"}
FAILURE_STATUSES = {
    "no_local_match", "no_new_information", "repeated_intent",
    "duplicate_information", "not_tied_to_retrieved_source",
    "not_tied_to_new_information", "unscoped_interpretation",
    "criterion_not_witnessed_in_quote", "unbound_proposal",
    "learning_preparation_requires_grounded_gap",
    "no_distinct_grounded_question",
    "criterion_triple_outside_approved_references",
}
# Environment failures: counted for operations visibility, never mined.
INFRA_KINDS = {"technical_failure", "format_failure"}
INFRA_STATUSES = {
    "generation_incomplete", "prompt_budget_exceeded",
    "inference_unavailable", "action_not_offered",
}
SUCCESS_KINDS = {"skill_result", "measured_result", "public_result"}
# Only outcomes that actually happened count as success: a proposal
# that was merely made (proposed_not_evaluated, self-rewrite
# proposed/pending) or a page merely shown (pc presented) is neutral,
# not a success, and must not inflate progress/failure-rate stats.
SUCCESS_STATUSES = {"records_retrieved", "records_retrieved_unassessed",
                    "criterion_witnessed_provisional",
                    "quote_bound_interpretation_provisional", "reproduced"}
# A session counts as "resolved" for a family when any of these appear
# after the failures in the same session.
RESOLUTION_KINDS = SUCCESS_KINDS | {"learning_preparation", "related_activity"}


@dataclass(frozen=True)
class Config:
    """All thresholds in one versioned place. Changing a value is a
    mechanism change by the operator, never by EVA itself."""
    version: int = 1
    window_days: int = 14          # recent window for every signal
    prior_days: int = 14           # comparison window (learning progress)
    max_sessions_scanned: int = 400
    # failure mining
    failure_min_count: int = 5
    failure_min_sessions: int = 3
    failure_score_threshold: float = 3.0
    # costly success (optimisation candidates)
    costly_min_sessions: int = 3
    costly_min_mean_cost: float = 9.0   # reason+action calls, budget max 13
    costly_score_threshold: float = 2.0
    # compression (MDL over skill ASTs)
    compression_min_occurrences: int = 3
    compression_min_skills: int = 2
    compression_min_subtree_nodes: int = 3
    compression_min_saving_nodes: int = 8
    # learning progress
    progress_min_attempts: int = 8      # in each of recent/prior windows
    progress_min_delta: float = 0.15
    progress_band: tuple = (0.15, 0.85)  # middle band of recent success rate
    # experience pool: every recorded experience (dialogue, search,
    # success, failure, daily activity) enters the pool; nothing is
    # discarded at the entrance. Clustering + thresholds below only
    # bound how many become presented candidates, never what is kept.
    experience_min_count: int = 3
    experience_failure_min_count: int = 2
    experience_verified_min_count: int = 1
    # curiosity channel
    curiosity_min_uncertainty: float = 0.7
    curiosity_min_strength: float = 0.4
    curiosity_stale_days: int = 7
    # admission / firing
    admission_cooldown_hours: float = 2.0
    curiosity_quota_every: int = 4       # >=1 of every N admissions
    refire_min_new_evidence: int = 3     # new failures before re-firing
    # Candidate identity bucket: coarser than the refire threshold so a
    # growing cluster does not mint a new candidate id (and supersede
    # the pending one) every few new records. The experience pool
    # itself is unchanged; only candidate granularity coarsens.
    candidate_bucket_evidence: int = 12
    scan_interval_minutes: int = 10
    scan_min_new_entries: int = 20
    # threshold adaptation (false-positive driven only)
    adapt_min_outcomes: int = 8
    adapt_fp_raise_rate: float = 0.5
    adapt_fp_lower_rate: float = 0.1
    adapt_step: float = 1.25
    adapt_multiplier_bounds: tuple = (0.5, 4.0)
    # per-signal-type threshold multipliers, adapted deterministically
    multipliers: dict = field(default_factory=dict)

    def threshold(self, signal_type: str, base: float) -> float:
        return base * float(self.multipliers.get(signal_type, 1.0))


def _parse_time(value):
    if not isinstance(value, str):
        return None
    try:
        when = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return when if when.tzinfo else when.replace(tzinfo=timezone.utc)


def _family(session: dict, entry: dict) -> str:
    """Coarse, structured-only task family. Deliberately not semantic:
    semantic grouping is EVA's judgement inside the fired session."""
    # PC-operation / self-rewrite entries keep their own family even
    # inside a learning session: folding them into the session's
    # learn:* family hid repeated PC gaps inside the learning type.
    if entry.get("kind") == "pc_operation" or (
            entry.get("kind") == "method_failure"
            and entry.get("status") == "pc_operation_not_offered"):
        return f"pc:{entry.get('capability') or 'unknown'}"
    if entry.get("kind") == "self_rewrite_proposal":
        return "self_rewrite"
    task = session.get("learning_preparation") or {}
    if task.get("input_type") and task.get("output_type"):
        return f"learn:{task['input_type']}->{task['output_type']}"
    action = entry.get("action")
    if action:
        return f"action:{action}"
    seed_table = (session.get("seed") or {}).get("table") or "unknown"
    return f"seed:{seed_table}:{entry.get('kind') or 'unknown'}"


# PC-operation and self-rewrite outcomes are capability-relevant:
# repeated refusals/failures are exactly the kind of gap the failure
# channel exists to surface, and successes count as resolutions.
PC_FAILURE_STATUSES = {"refused", "launch_failed",
                       "pc_operation_not_offered"}
# "presented" only put something on screen; it is not evidence the
# operation achieved anything.  Unknown statuses are neutral too --
# never success by default.
PC_SUCCESS_STATUSES = {"done"}
SELF_REWRITE_FAILURE_STATUSES = {"refused", "rejected", "invalid_proposal",
                                "archive_failed"}
# proposed / pending_external_review / ready_to_adopt have not been
# adopted yet; only an actual adoption is a success.
SELF_REWRITE_SUCCESS_STATUSES = {"adopted"}
# Interpretation citation outcomes that are errors.  Successful
# bindings (exact, span_selected, wrapper_removed, ...) and abstention
# (not_provided) are deliberately absent: they are not failures.
CITATION_ERROR_CODES = {"source_changed", "unbound_proposal"}


def classify_entry(entry: dict) -> str:
    """failure | infra_failure | success | neutral (deterministic)."""
    kind, status = entry.get("kind"), entry.get("status")
    if kind == "pc_operation":
        if status in PC_FAILURE_STATUSES:
            return "failure"
        if status in PC_SUCCESS_STATUSES:
            return "success"
        return "neutral"
    if kind == "self_rewrite_proposal":
        if status in SELF_REWRITE_FAILURE_STATUSES:
            return "failure"
        if status in SELF_REWRITE_SUCCESS_STATUSES:
            return "success"
        return "neutral"
    if kind in INFRA_KINDS or status in INFRA_STATUSES:
        return "infra_failure"
    if kind in SUCCESS_KINDS or status in SUCCESS_STATUSES:
        return "success"
    if kind in FAILURE_KINDS or status in FAILURE_STATUSES:
        return "failure"
    if kind == "retrieval" and status not in (
            None, "records_retrieved", "records_retrieved_unassessed"):
        return "failure"
    if kind == "interpretation":
        # The citation field carries the binding outcome code, not a
        # failure flag: exact / span_selected are successful bindings
        # and not_provided is an abstention.  Only error codes
        # (invalid_*, source_changed, unbound_proposal, ...) are
        # failures; counting successes as failures mined a phantom
        # gap out of every grounded interpretation.
        citation = entry.get("citation")
        if isinstance(citation, str) and (
                citation.startswith("invalid_")
                or citation in CITATION_ERROR_CODES):
            return "failure"
    return "neutral"


def normalise_sessions(sessions: list[dict]) -> list[dict]:
    """Project session rows to structured attempts. Free text is dropped
    here, at the boundary, so nothing downstream can read it."""
    out = []
    for session in sessions:
        if not isinstance(session, dict):
            continue
        journal = [e for e in session.get("journal") or []
                   if isinstance(e, dict)]
        entries = []
        for index, entry in enumerate(journal):
            entries.append({
                "index": index,
                "at": _parse_time(entry.get("at")),
                "kind": entry.get("kind"),
                "status": entry.get("status"),
                "action": entry.get("action"),
                "capability": entry.get("capability"),
                "outcome": classify_entry(entry),
                "family": _family(session, entry),
            })
        out.append({
            "id": session.get("id"),
            "seed_table": (session.get("seed") or {}).get("table"),
            "state": session.get("state"),
            "reason_calls": _int(session.get("reason_calls")),
            "action_calls": _int(session.get("action_calls")),
            "failed_intents": len(session.get("failed_intents") or []),
            "entries": entries,
            "resolved": any(e["kind"] in RESOLUTION_KINDS for e in entries),
        })
    return out


def _int(value) -> int:
    return value if type(value) is int and value >= 0 else 0


def _in_window(at, start, end) -> bool:
    return at is not None and start <= at < end


BUCKET_SCHEME = 2


def _candidate(signal_type, cluster_key, score, threshold, evidence,
               label, experience, diversity=None):
    evidence = {**evidence, "bucket_scheme": BUCKET_SCHEME}
    fingerprint = digest([signal_type, cluster_key, BUCKET_SCHEME,
                          evidence.get("evidence_bucket", 0)])
    return {
        "id": "signal-candidate:" + fingerprint,
        "kind": CANDIDATE_KIND,
        "mode": MODE,
        "schema_version": SCHEMA_VERSION,
        "signal_type": signal_type,
        "cluster_key": cluster_key,
        "score": round(score, 4),
        "threshold": round(threshold, 4),
        "evidence": evidence,
        "diversity": diversity or {},
        "label": label[:160],
        "experience": experience[:600],
        "state": "pending",
        "created_at": now(),
    }


# --- Signal 1: failure mining + costly success --------------------------

def failure_candidates(sessions, moment, config: Config) -> list[dict]:
    start = moment - timedelta(days=config.window_days)
    clusters: dict[tuple, dict] = {}
    family_attempts: Counter = Counter()
    infra = 0
    for session in sessions:
        for entry in session["entries"]:
            if not _in_window(entry["at"], start, moment):
                continue
            if entry["outcome"] == "infra_failure":
                infra += 1
                continue
            if entry["outcome"] in ("failure", "success"):
                family_attempts[entry["family"]] += 1
            if entry["outcome"] != "failure":
                continue
            key = (entry["kind"], entry["status"], entry["family"])
            cluster = clusters.setdefault(key, {
                "count": 0, "sessions": set(), "unresolved_sessions": set(),
                "first_at": entry["at"], "last_at": entry["at"],
                "seed_tables": set(),
            })
            cluster["count"] += 1
            cluster["sessions"].add(session["id"])
            if not session["resolved"]:
                cluster["unresolved_sessions"].add(session["id"])
            cluster["first_at"] = min(cluster["first_at"], entry["at"])
            cluster["last_at"] = max(cluster["last_at"], entry["at"])
            if session["seed_table"]:
                cluster["seed_tables"].add(session["seed_table"])

    threshold = config.threshold("failure", config.failure_score_threshold)
    out = []
    for (kind, status, family), c in sorted(clusters.items(),
                                            key=lambda kv: str(kv[0])):
        n_sessions = len(c["sessions"])
        if c["count"] < config.failure_min_count:
            continue
        if n_sessions < config.failure_min_sessions:
            continue
        attempts = max(family_attempts[family], c["count"])
        rate = c["count"] / attempts
        unresolved_ratio = len(c["unresolved_sessions"]) / n_sessions
        score = (min(c["count"], 20) / 5 + min(n_sessions, 10) / 5
                 + unresolved_ratio + rate)
        if score < threshold:
            continue
        cluster_key = f"failure:{kind}:{status}:{family}"
        origin = failure_origin_of(kind=kind, status=status)
        evidence = {
            "count": c["count"], "sessions": n_sessions,
            **({"origin": origin} if origin else {}),
            "session_ids": sorted(s for s in c["sessions"] if s)[:10],
            "family_attempts": attempts, "failure_rate": round(rate, 4),
            "unresolved_ratio": round(unresolved_ratio, 4),
            "first_at": c["first_at"].isoformat(),
            "last_at": c["last_at"].isoformat(),
            "window_days": config.window_days,
            "infra_failures_in_window": infra,
            # Re-firing requires materially new evidence, not the same
            # cluster rescanned (see refire_min_new_evidence).
            "evidence_bucket": c["count"] // config.candidate_bucket_evidence,
        }
        label = (f"繰り返す失敗の型 {kind}/{status}（{family}）: "
                 f"直近{config.window_days}日に{c['count']}回・{n_sessions}セッション")
        experience = (
            f"信号アダプタの集計（決定論的計算、結論ではない）: {family} で "
            f"{kind}/{status} が{c['count']}回、{n_sessions}セッションに現れ、"
            f"未解決セッション割合は{unresolved_ratio:.0%}、同種試行中の失敗割合は"
            f"{rate:.0%}。共通する不足があるか、単なる偶然か、信号の誤検知かは"
            "未判定。候補を出すことは必須ではない。")
        candidate = _candidate("failure", cluster_key, score, threshold,
                               evidence, label, experience,
                               diversity={
                                   "seed_tables": sorted(c["seed_tables"]),
                                   "novelty": 1.0 if len(c["seed_tables"]) > 1
                                              else 0.5,
                               })
        if origin in FAILURE_ORIGINS:
            candidate["failure_origin"] = origin
            candidate["prevention_reflection"] = prevention_reflection(
                origin)
        out.append(candidate)
    return out


def costly_success_candidates(sessions, moment, config: Config) -> list[dict]:
    start = moment - timedelta(days=config.window_days)
    by_family: dict[str, list[dict]] = defaultdict(list)
    for session in sessions:
        if not session["resolved"]:
            continue
        recent = [e for e in session["entries"]
                  if _in_window(e["at"], start, moment)]
        if not recent:
            continue
        cost = session["reason_calls"] + session["action_calls"]
        families = {e["family"] for e in recent
                    if e["outcome"] in ("failure", "success")}
        for family in families:
            by_family[family].append({
                "id": session["id"], "cost": cost,
                "failed_intents": session["failed_intents"],
            })
    threshold = config.threshold("costly_success",
                                 config.costly_score_threshold)
    out = []
    for family, rows in sorted(by_family.items()):
        costly = [r for r in rows if r["cost"] >= config.costly_min_mean_cost]
        if len(costly) < config.costly_min_sessions:
            continue
        mean_cost = sum(r["cost"] for r in costly) / len(costly)
        score = min(len(costly), 10) / 5 + min(mean_cost, 13) / 6.5
        if score < threshold:
            continue
        evidence = {
            "sessions": len(costly), "mean_cost_calls": round(mean_cost, 2),
            "session_ids": sorted(r["id"] for r in costly if r["id"])[:10],
            "window_days": config.window_days,
            "evidence_bucket": len(costly) // config.candidate_bucket_evidence,
        }
        label = (f"成功だが高コストな型（{family}）: "
                 f"{len(costly)}セッション、平均{mean_cost:.1f}回呼び出し")
        experience = (
            f"信号アダプタの集計: {family} は成功に至るが推論・行動呼び出しが"
            f"平均{mean_cost:.1f}回（上限13回）と多い。手順の短縮や既存能力の"
            "再利用で安くできるかは未判定。候補を出すことは必須ではない。")
        out.append(_candidate("costly_success", f"costly:{family}", score,
                              threshold, evidence, label, experience))
    return out


# --- Signal 2: compression (MDL over skill ASTs) ------------------------

def _subtree_key(node, abstract_consts=True):
    """Canonical shape of an AST subtree; constants abstracted so the
    same procedure with different literals counts as one pattern."""
    if not isinstance(node, dict):
        return None
    op, kind = node.get("op"), node.get("type")
    if not isinstance(op, str) or not isinstance(kind, str):
        return None
    if op == "const" and abstract_consts:
        return ("const", kind)
    if op == "call":
        # A call is already a macro use; its identity matters.
        return ("call", kind, node.get("skill"))
    args = node.get("args") or []
    children = tuple(_subtree_key(a, abstract_consts) for a in args)
    if any(c is None for c in children):
        return None
    return (op, kind, children)


def _subtree_size(key) -> int:
    if len(key) < 3 or not isinstance(key[2], tuple):
        return 1
    return 1 + sum(_subtree_size(c) for c in key[2])


def _collect_subtrees(node, skill_id, found):
    key = _subtree_key(node)
    if key is not None and _subtree_size(key) >= 2:
        found[key].append(skill_id)
    if isinstance(node, dict):
        for arg in node.get("args") or []:
            _collect_subtrees(arg, skill_id, found)


def compression_candidates(skills, config: Config) -> list[dict]:
    """Repeated AST subtrees across adopted skills. Saving estimate is
    in description-length nodes: extracting a subtree of size s seen k
    times costs s (definition) + k (call sites) instead of k*s."""
    found: dict[tuple, list[str]] = defaultdict(list)
    for skill_id, skill in sorted((skills or {}).items()):
        program = (skill or {}).get("executable_representation") or {}
        _collect_subtrees(program.get("ast"), skill_id, found)
    out = []
    for key, owners in sorted(found.items(), key=lambda kv: str(kv[0])):
        occurrences = len(owners)
        distinct_skills = sorted(set(owners))
        size = _subtree_size(key)
        if occurrences < config.compression_min_occurrences:
            continue
        if len(distinct_skills) < config.compression_min_skills:
            continue
        if size < config.compression_min_subtree_nodes:
            continue
        saving = occurrences * size - (size + occurrences)
        if saving < config.compression_min_saving_nodes:
            continue
        # Keep only maximal patterns: drop a pattern fully contained in
        # another candidate with at least the same saving. (Simple v1
        # filter; exact MDL set cover is out of scope.)
        shape = _shape_text(key)
        evidence = {
            "occurrences": occurrences, "skills": distinct_skills[:10],
            "subtree_nodes": size, "saving_nodes": saving,
            "shape": shape[:200],
            "evidence_bucket": occurrences // config.candidate_bucket_evidence,
        }
        score = min(saving, 60) / 10
        label = (f"スキル群に繰り返す部分構造 {shape[:60]}: "
                 f"{occurrences}回・{len(distinct_skills)}スキル、"
                 f"記述長削減の推定{saving}ノード")
        experience = (
            "信号アダプタの集計: 獲得済みスキルのASTに同じ部分構造が"
            f"{occurrences}回現れる。共通能力として切り出す価値があるか、"
            "偶然の一致かは未判定。候補を出すことは必須ではない。")
        out.append(_candidate("compression",
                              "compression:" + digest(key)[:16],
                              score, config.compression_min_saving_nodes / 10,
                              evidence, label, experience,
                              diversity={"combination": True}))
    # Maximal-pattern filter by saving, deterministic order.
    out.sort(key=lambda c: (-c["evidence"]["saving_nodes"], c["cluster_key"]))
    kept, covered = [], set()
    for cand in out:
        skills_set = set(cand["evidence"]["skills"])
        if skills_set and skills_set <= covered and kept:
            continue
        kept.append(cand)
        covered |= skills_set
    return kept


def _shape_text(key) -> str:
    if len(key) < 3 or not isinstance(key[2], tuple):
        return str(key[0])
    inner = ",".join(_shape_text(c) for c in key[2])
    return f"{key[0]}({inner})" if inner else str(key[0])


# --- Signal 3: learning progress ----------------------------------------

def progress_candidates(sessions, moment, config: Config) -> list[dict]:
    recent_start = moment - timedelta(days=config.window_days)
    prior_start = recent_start - timedelta(days=config.prior_days)
    stats: dict[str, dict[str, list[int]]] = defaultdict(
        lambda: {"recent": [0, 0], "prior": [0, 0]})  # [success, attempts]
    for session in sessions:
        for entry in session["entries"]:
            if entry["outcome"] not in ("failure", "success"):
                continue
            if _in_window(entry["at"], recent_start, moment):
                bucket = stats[entry["family"]]["recent"]
            elif _in_window(entry["at"], prior_start, recent_start):
                bucket = stats[entry["family"]]["prior"]
            else:
                continue
            bucket[1] += 1
            if entry["outcome"] == "success":
                bucket[0] += 1
    out = []
    lo, hi = config.progress_band
    for family, s in sorted(stats.items()):
        (r_ok, r_n), (p_ok, p_n) = s["recent"], s["prior"]
        if r_n < config.progress_min_attempts or p_n < config.progress_min_attempts:
            continue
        recent_rate, prior_rate = r_ok / r_n, p_ok / p_n
        delta = recent_rate - prior_rate
        if delta < config.progress_min_delta or not lo <= recent_rate <= hi:
            continue
        score = delta * 4 + min(r_n, 20) / 10
        evidence = {
            "recent_success": r_ok, "recent_attempts": r_n,
            "recent_rate": round(recent_rate, 4),
            "prior_success": p_ok, "prior_attempts": p_n,
            "prior_rate": round(prior_rate, 4),
            "delta": round(delta, 4),
            "window_days": config.window_days,
            "evidence_bucket": r_n // config.candidate_bucket_evidence,
        }
        label = (f"伸びている領域（{family}）: 成功率"
                 f"{prior_rate:.0%}→{recent_rate:.0%}")
        experience = (
            f"信号アダプタの集計: {family} の成功率が直近{config.window_days}日で"
            f"{recent_rate:.0%}（その前{prior_rate:.0%}）と中間帯で伸びている。"
            "学習進捗の定義（MASTER_SPEC 5.4: 同一課題群の移動平均差）に基づく"
            "集計であり、次に何を研究するかは未判定。")
        out.append(_candidate("learning_progress", f"progress:{family}",
                              score, config.progress_min_delta * 4,
                              evidence, label, experience))
    return out


# --- Curiosity / diversity channel --------------------------------------
# Not scored by expected capability yield. Reserved admission quota.

def curiosity_candidates(interests, claims, skills, moment,
                         config: Config) -> list[dict]:
    out = []
    stale_before = moment - timedelta(days=config.curiosity_stale_days)
    # Monthly evidence bucket: an unchanged curiosity target can fire
    # again next month instead of being suppressed forever by its id,
    # without minting a superseding candidate every week.
    week_bucket = int(moment.timestamp() // (28 * 86400))
    for interest_id, row in sorted((interests or {}).items()):
        if not isinstance(row, dict):
            continue
        uncertainty, strength = row.get("uncertainty"), row.get("strength")
        if not (isinstance(uncertainty, (int, float))
                and isinstance(strength, (int, float))):
            continue
        if uncertainty < config.curiosity_min_uncertainty:
            continue
        if strength < config.curiosity_min_strength:
            continue
        last = _parse_time(row.get("last_activity"))
        gain = row.get("recent_information_gain")
        stale = last is None or last < stale_before
        if not stale and not (isinstance(gain, (int, float)) and gain >= 0.5):
            continue
        subject = str(row.get("label") or row.get("subject")
                      or row.get("name") or interest_id)[:80]
        evidence = {
            "interest_id": interest_id, "interest_subject": subject,
            "uncertainty": uncertainty, "strength": strength,
            "last_activity": row.get("last_activity"),
            "recent_information_gain": gain,
            "evidence_bucket": week_bucket,
        }
        label = f"未解決のまま残る関心「{subject}」（不確実性{uncertainty:.0%}・強さ{strength:.0%}）"
        experience = (
            f"信号アダプタの集計: 関心「{subject}」は強さ{strength:.0%}・"
            f"不確実性{uncertainty:.0%}とともに高く、しばらく活動のないまま"
            "残っている。研究効率とは無関係に、未知性と長期的関心の観点で"
            "注意を向ける候補。候補を出すことは必須ではない。")
        out.append(_candidate("curiosity", f"curiosity:interest:{interest_id}",
                              uncertainty + strength, 1.0, evidence, label,
                              experience,
                              diversity={"unknownness": uncertainty,
                                         "long_term_interest": strength}))
    for claim_id, row in sorted((claims or {}).items()):
        if not isinstance(row, dict):
            continue
        contradictions = [c for c in row.get("contradictions") or []
                          if isinstance(c, str)]
        if not contradictions:
            continue
        subject = str(row.get("label") or row.get("subject")
                      or row.get("name") or claim_id)[:80]
        evidence = {"claim_id": claim_id, "claim_subject": subject,
                    "contradiction_ids": contradictions[:10],
                    "evidence_bucket": max(
                        week_bucket,
                        len(contradictions)
                        // config.candidate_bucket_evidence)}
        label = (f"既存知識「{subject}」との矛盾{len(contradictions)}件が"
                 "未解決のまま残っている")
        experience = (
            f"信号アダプタの集計: 知識主張「{subject}」に矛盾リンクが"
            f"{len(contradictions)}件あり未解決である。どちらが正しいか、"
            "条件の違いかは未判定。候補を出すことは必須ではない。")
        out.append(_candidate("curiosity", f"curiosity:contradiction:{claim_id}",
                              1.0 + min(len(contradictions), 5) / 5, 1.0,
                              evidence, label, experience,
                              diversity={"contradiction": True}))
    out.extend(_combination_candidates(skills or {}, week_bucket))
    return out


def _combination_candidates(skills: dict, week_bucket=0) -> list[dict]:
    """Type-compatible skill pairs that have never been combined.
    Deterministic and bounded; pairs already linked by a dependency in
    either direction are excluded."""
    items = sorted(skills.items())
    combined = set()
    for skill_id, skill in items:
        for dep in (skill or {}).get("dependencies") or []:
            combined.add(frozenset((skill_id, dep)))
    out = []
    for a_id, a in items:
        for b_id, b in items:
            if a_id == b_id or frozenset((a_id, b_id)) in combined:
                continue
            if (a or {}).get("output_type") != (b or {}).get("input_type"):
                continue
            if not (a or {}).get("output_type"):
                continue
            pair = tuple(sorted((a_id, b_id)))
            evidence = {"skills": list(pair),
                        "via_type": a["output_type"],
                        "evidence_bucket": week_bucket}
            label = (f"既存能力の未試行の組み合わせ: {pair[0]} → {pair[1]}"
                     f"（{a['output_type']}型で接続可能）")
            experience = (
                f"信号アダプタの集計: 獲得済み能力 {pair[0]} の出力"
                f"（{a['output_type']}）と {pair[1]} の入力が接続可能だが、"
                "まだ組み合わされた記録がない。新しい可能性になるかは"
                "未判定。候補を出すことは必須ではない。")
            out.append(_candidate(
                "curiosity", "curiosity:combination:" + digest(pair)[:16],
                1.0, 1.0, evidence, label, experience,
                diversity={"combination": True}))
            return out  # one combination candidate per scan; quota-bound
    return out


# --- Scan orchestration --------------------------------------------------


# --- Experience pool: everything EVA experiences is learning material ---
# Human memory keeps what was seen, within capacity, and it may become
# learning later; web information becomes learning once it turns out to
# be correct. So every recorded experience enters this pool: dialogue,
# search/fetch, success, failure and ordinary daily activity. Entry is
# never refused. What is bounded is presentation: records are clustered
# (deduplicated) by structured shape, prioritised (unanswered dialogue
# and failure first, later-verified information next, repeated success
# and neutral activity last), and only the top few are ever shown.
# Adoption as a capability still requires independent evaluation; this
# pool only supplies candidate material and never a conclusion.
# Free text is dropped at the boundary, as everywhere in this module:
# only structured fields (source/kind/status/route) are read, so private
# wording cannot leak into a candidate record.

EXPERIENCE_SOURCES = ("episodes", "events", "history", "thoughts",
                      "observed_documents", "research_sources",
                      "learning_results", "dialogue_traces",
                      "session_journal")
# Statuses that mean information was later confirmed correct: a web /
# search result whose answer was supported by its sources, a reproduced
# measured result, a witnessed criterion, an adopted learning result.
VERIFIED_STATUSES = {"supported", "supported_rephrase", "reproduced",
                     "criterion_witnessed_provisional",
                     "quote_bound_interpretation_provisional",
                     "adopted", "verified", "confirmed"}
UNANSWERED_STATUSES = {"reply_failed", "unanswered", "clarification",
                       "no_supported_answer", "unsupported_number"}
EXPERIENCE_FAILURE_STATUSES = FAILURE_STATUSES | PC_FAILURE_STATUSES | {
    "failed", "failure", "error", "refused", "rejected", "invalid",
    "invalid_proposal", "no_local_match", "timeout"}
EXPERIENCE_SUCCESS_STATUSES = SUCCESS_STATUSES | PC_SUCCESS_STATUSES | {
    "processed", "done", "completed", "success", "records_retrieved"}

# Failure origins: three concrete shortfalls that can start a new act,
# presented with the same weight as document-derived material (a
# later-verified document needs one confirmation and weighs 3.0; see
# experience_candidates).  The origin names where the shortfall was
# observed, never what to learn: EVA writes that itself, including
# which act would have prevented the failure (prevention_action).
FAILURE_ORIGINS = ("practical_miss", "dialogue_unanswered",
                   "search_failure")
# Dialogue that could not be answered.  reply_failed alone is excluded:
# it also covers inference/budget outages (infrastructure), so it stays
# generic unanswered material needing repetition, not a named origin.
DIALOGUE_UNANSWERED_STATUSES = {"unanswered", "clarification",
                                "no_supported_answer",
                                "unsupported_number"}
# Search that came back empty-handed.  web_* codes are the dialogue /
# public-lane retrieval failure codes; hosts and queries are dropped.
SEARCH_FAILURE_STATUSES = {
    "web_no_relevant_page", "web_no_attribute_page",
    "web_edge_search_failed", "web_candidate_timeout",
    "web_candidate_failures", "search_failed", "no_search_results",
    "retrieval_failed"}
SEARCH_KINDS = {"retrieval", "search", "web_search", "public_lookup"}
# Trace phases that are infrastructure, not a capability shortfall.
TRACE_INFRA_STATUSES = {"not_generated", "input_budget",
                        "generation_limit", "not_reached"}


def _is_search_failure(kind, status) -> bool:
    if status in SEARCH_FAILURE_STATUSES:
        return True
    if isinstance(status, str) and status.startswith("web_"):
        return True
    return kind in SEARCH_KINDS and bool(status) and status not in (
        EXPERIENCE_SUCCESS_STATUSES | VERIFIED_STATUSES)


def failure_origin_of(kind=None, status=None, outcome=None,
                      source=None, cluster_key=None,
                      evidence=None) -> str | None:
    """Which failure origin a record/candidate came from, or None.

    Structured fields only.  Practical misses are recognised by their
    cluster/evidence markers (they are minted outside the pool);
    dialogue/search origins by kind/status/outcome."""
    evidence = evidence if isinstance(evidence, dict) else {}
    origin = evidence.get("origin") or evidence.get("failure_origin")
    if origin in FAILURE_ORIGINS:
        return origin
    if (str(cluster_key or "").startswith("practical_miss:")
            or evidence.get("kind") == "practical_miss"
            or evidence.get("outcome") == "missed_on_real_data"
            or kind == "practical_miss"):
        return "practical_miss"
    kind = kind or evidence.get("kind")
    status = status or evidence.get("status")
    outcome = outcome or evidence.get("outcome")
    if outcome == "search_failure" or _is_search_failure(kind, status):
        return "search_failure"
    if status in DIALOGUE_UNANSWERED_STATUSES or (
            outcome == "unanswered"
            and status in DIALOGUE_UNANSWERED_STATUSES):
        return "dialogue_unanswered"
    return None


def prevention_reflection(origin) -> dict:
    """The field EVA fills in itself: which act would have prevented
    this failure.  A prompt and a field name only -- the mechanism
    supplies no conclusion about what to learn, and leaving it empty
    (偶然・誤検知) is a legitimate judgement."""
    return {
        "field": "prevention_action",
        "failure_origin": origin,
        "prompt": (
            "この失敗は、どの行為があれば防げたかを自分の言葉で書く欄。"
            "prepare_learningを選ぶ場合はlearning_taskの"
            "prevention_actionに書ける。防げた行為が思いつかない、"
            "偶然や誤検知だと思う場合は、その理由を書いて候補を"
            "選ばなくてよい。何を学ぶかの結論は与えられていない。"),
        "required": False,
    }


def _experience_outcome(row: dict) -> str:
    status = row.get("status") or row.get("state") or row.get("reason")
    kind = row.get("kind") or row.get("event_type") or row.get("type")
    if _is_search_failure(kind, status):
        return "search_failure"
    if row.get("reply_failed") or status in UNANSWERED_STATUSES:
        return "unanswered"
    if status in VERIFIED_STATUSES or row.get("verified") is True:
        return "verified"
    # Web/search information that turned out correct: an answer whose
    # provenance carries citations/source refs was supported by the
    # retrieved sources, so the stored information is confirmed.
    provenance = row.get("provenance") or {}
    if isinstance(provenance, dict) and (
            provenance.get("citations") or provenance.get("source_refs")):
        return "verified"
    if status in EXPERIENCE_FAILURE_STATUSES:
        return "failure"
    if status in EXPERIENCE_SUCCESS_STATUSES:
        return "success"
    kind = row.get("kind") or row.get("event_type") or row.get("type")
    if kind in SUCCESS_KINDS:
        return "success"
    if kind in FAILURE_KINDS:
        return "failure"
    return "neutral"


def normalise_experiences(rows_by_source) -> list[dict]:
    """Project records from every source table to pool entries.

    ``rows_by_source`` maps a source name to plain dict rows. Every row
    becomes one pool entry; nothing is filtered out here. Only
    structured fields survive."""
    out = []
    seen_documents = set()
    for source, rows in (rows_by_source or {}).items():
        for row in rows or []:
            if not isinstance(row, dict):
                continue
            # Dialogue traces nest their outcome in phases; the top
            # level carries no kind/status, so without this projection
            # a search failure or an unanswered turn inside a trace
            # entered the pool as neutral and could never be mined.
            # Only structured codes survive: candidate-failure hosts
            # and all wording are dropped.
            phases = row.get("phases")
            if isinstance(phases, dict):
                before = len(out)
                at = _parse_time(row.get("at") or row.get("timestamp")
                                 or row.get("created_at"))
                retrieval = phases.get("retrieval") or {}
                if isinstance(retrieval, dict):
                    codes = []
                    for item in retrieval.get("candidate_failures") or []:
                        code = (item[1] if isinstance(item, (list, tuple))
                                and len(item) > 1 else item)
                        if isinstance(code, str) and code not in codes:
                            codes.append(code)
                    for code in codes:
                        out.append({
                            "source": str(source), "kind": "retrieval",
                            "status": code, "route": "web",
                            "outcome": "search_failure", "at": at,
                            "origin": "search_failure"})
                    support = retrieval.get("answer_support")
                    if support in DIALOGUE_UNANSWERED_STATUSES:
                        out.append({
                            "source": str(source), "kind": "dialogue",
                            "status": support, "route": "web",
                            "outcome": "unanswered", "at": at,
                            "origin": "dialogue_unanswered"})
                    elif (not codes and _is_search_failure(
                            "retrieval", retrieval.get("status"))):
                        out.append({
                            "source": str(source), "kind": "retrieval",
                            "status": str(retrieval.get("status")),
                            "route": "web",
                            "outcome": "search_failure", "at": at,
                            "origin": "search_failure"})
                response = phases.get("response") or {}
                if isinstance(response, dict):
                    status = response.get("status")
                    # One turn, one dialogue-origin entry: the
                    # retrieval support code already recorded it.
                    already = any(
                        e.get("origin") == "dialogue_unanswered"
                        for e in out[before:])
                    if status in DIALOGUE_UNANSWERED_STATUSES \
                            and not already:
                        out.append({
                            "source": str(source), "kind": "dialogue",
                            "status": status, "route": "",
                            "outcome": "unanswered", "at": at,
                            "origin": "dialogue_unanswered"})
                    elif status in TRACE_INFRA_STATUSES:
                        out.append({
                            "source": str(source), "kind": "dialogue",
                            "status": status, "route": "",
                            "outcome": "infra_failure", "at": at,
                            "origin": None})
                if len(out) > before:
                    continue
            # One document written to several tables (research source,
            # episode, knowledge claims) is one experience, not three.
            document_key = (row.get("document_id") or row.get("source_id")
                            or (row.get("id") if source in (
                                "research_sources", "observed_documents")
                                else None))
            if document_key:
                if document_key in seen_documents:
                    continue
                seen_documents.add(document_key)
            provenance = row.get("provenance") or {}
            if not isinstance(provenance, dict):
                provenance = {}
            kind = (row.get("kind") or row.get("event_type")
                    or row.get("type") or "record")
            status = (row.get("status") or row.get("state")
                      or row.get("reason") or "")
            route = (row.get("route") or row.get("provider")
                     or row.get("capability")
                     or provenance.get("route")
                     or provenance.get("model") or "")
            outcome = _experience_outcome(row)
            out.append({
                "source": str(source), "kind": str(kind),
                "status": str(status), "route": str(route),
                "outcome": outcome,
                "origin": failure_origin_of(
                    kind=str(kind), status=str(status), outcome=outcome,
                    source=str(source)),
                "at": _parse_time(row.get("at") or row.get("timestamp")
                                  or row.get("created_at")),
            })
    return out


# Priority weights: what most deserves to become learning first.
# Failure-origin clusters are re-weighted to the verified-document
# weight (3.0) in experience_candidates: same weight as documents,
# neither buried under them nor inflated above them.
_EXPERIENCE_WEIGHT = {"unanswered": 4.0, "failure": 3.5,
                      "search_failure": 3.0,
                      "verified": 3.0, "success": 1.0, "neutral": 0.5}
DOCUMENT_WEIGHT = _EXPERIENCE_WEIGHT["verified"]


def experience_pool_summary(experiences) -> dict:
    """Counts proving what entered the pool, by source and outcome."""
    return {
        "total": len(experiences),
        "by_source": dict(Counter(e["source"] for e in experiences)),
        "by_outcome": dict(Counter(e["outcome"] for e in experiences)),
    }


def experience_candidates(experiences, moment, config: Config) -> list[dict]:
    """Cluster pool entries into candidate material.

    Deduplication is by structured shape (source/kind/status/route/
    outcome): a thousand similar records become one cluster with a
    count, not a thousand candidates. A cluster becomes a candidate
    when it repeats enough for its outcome class; later-verified
    information needs only one confirmation, because the confirmation
    itself is the event that turns stored information into learning
    material. Entries below the bar stay in the pool (counted in the
    scan summary) and can cross it later as more accumulate."""
    start = moment - timedelta(days=config.window_days)
    clusters: dict[tuple, dict] = {}
    for entry in experiences:
        # Undated records are kept, not discarded: memory without a
        # timestamp can still become learning later.
        if entry["at"] is not None and not _in_window(
                entry["at"], start, moment):
            continue
        key = (entry["source"], entry["kind"], entry["status"],
               entry["route"], entry["outcome"],
               entry.get("origin") or failure_origin_of(
                   kind=entry["kind"], status=entry["status"],
                   outcome=entry["outcome"], source=entry["source"]))
        cluster = clusters.setdefault(key, {
            "count": 0, "first_at": entry["at"], "last_at": entry["at"]})
        cluster["count"] += 1
        for field in ("first_at", "last_at"):
            if entry["at"] is not None and (
                    cluster[field] is None
                    or (entry["at"] < cluster[field]
                        if field == "first_at"
                        else entry["at"] > cluster[field])):
                cluster[field] = entry["at"]
    out = []
    for (source, kind, status, route, outcome, origin), c in sorted(
            clusters.items(), key=lambda kv: str(kv[0])):
        # Infrastructure failures enter the pool and are counted, but
        # are never presented as a capability gap to learn from.
        if kind in INFRA_KINDS or status in INFRA_STATUSES:
            continue
        if outcome == "infra_failure":
            continue
        if origin in FAILURE_ORIGINS:
            # Same bar as a later-verified document: one concrete
            # shortfall is enough to be presented.  Clustering by
            # structured code bounds how many such candidates exist.
            minimum = config.experience_verified_min_count
        elif outcome == "verified":
            minimum = config.experience_verified_min_count
        elif outcome in ("unanswered", "failure"):
            minimum = config.experience_failure_min_count
        else:
            minimum = config.experience_min_count
        if c["count"] < minimum:
            continue
        weight = (DOCUMENT_WEIGHT if origin in FAILURE_ORIGINS
                  else _EXPERIENCE_WEIGHT[outcome])
        score = weight + min(c["count"], 30) / 10
        cluster_key = (f"experience:{source}:{kind}:{status}:"
                       f"{route}:{outcome}")
        evidence = {
            "count": c["count"], "source": source, "kind": kind,
            "status": status, "route": route, "outcome": outcome,
            **({"origin": origin} if origin else {}),
            "window_days": config.window_days,
            "first_at": c["first_at"].isoformat() if c["first_at"] else None,
            "last_at": c["last_at"].isoformat() if c["last_at"] else None,
            "evidence_bucket": c["count"] // config.candidate_bucket_evidence,
        }
        what = {"practical_miss": "実資料テストの空振りの記録",
                "dialogue_unanswered": "対話で答えられなかった記録",
                "search_failure": "検索で答えに届かなかった記録"}.get(
                    origin) or {
                "unanswered": "対話で答えられなかった記録",
                "failure": "失敗の記録",
                "search_failure": "検索で答えに届かなかった記録",
                "verified": "後で正しいと確認できた情報",
                "success": "成功の記録",
                "neutral": "日常活動の記録"}[outcome]
        label = (f"{what}（{source}/{kind}"
                 f"{'/' + status if status else ''}）: {c['count']}件")
        experience = (
            f"経験プールの集計（結論ではない）: {what}が{c['count']}件"
            f"蓄積している（{source}、種類{kind}"
            f"{'、状態' + status if status else ''}）。"
            "ここから何を学べるか、学ぶ価値があるかは未判定。"
            "候補を出すことは必須ではない。")
        candidate = _candidate("experience", cluster_key, score, minimum,
                               evidence, label, experience)
        if origin in FAILURE_ORIGINS:
            candidate["failure_origin"] = origin
            candidate["prevention_reflection"] = prevention_reflection(
                origin)
        out.append(candidate)
    out.sort(key=lambda c: -c["score"])
    return out


def scan(sessions, skills=None, interests=None, claims=None, *,
         experiences=None,
         moment=None, config: Config = Config(),
         known_candidate_ids=frozenset(), mode=None) -> dict:
    """One deterministic scan. Returns new candidates plus a summary
    record (the summary is evidence even when nothing fires)."""
    moment = moment or datetime.now(timezone.utc)
    normalised = normalise_sessions(list(sessions)[:config.max_sessions_scanned])
    # The experience pool takes everything: explicit records from every
    # source table, plus every session-journal entry (search, PC
    # operation, success, failure, daily activity inside sessions).
    pool = normalise_experiences(experiences)
    pool += normalise_experiences({"session_journal": [
        {"kind": e["kind"], "status": e["status"],
         "capability": e["capability"],
         "at": e["at"].isoformat() if e["at"] else None}
        for s_ in normalised for e in s_["entries"]]})
    candidates = (
        experience_candidates(pool, moment, config)
        + failure_candidates(normalised, moment, config)
        + costly_success_candidates(normalised, moment, config)
        + compression_candidates(skills or {}, config)
        + progress_candidates(normalised, moment, config)
        + curiosity_candidates(interests or {}, claims or {}, skills or {},
                               moment, config)
    )
    # Same event mined as failure + experience: cross-reference both
    # ways at birth so either one's digestion can close the other.
    related = cross_reference_map(candidates)
    by_id = {c["id"]: c for c in candidates}
    for candidate in candidates:
        others = related.get(candidate["id"])
        if others:
            candidate["related_candidate_ids"] = others
            candidate["related_cluster_keys"] = sorted(
                {by_id[o]["cluster_key"] for o in others if o in by_id})
    fresh = [c for c in candidates if c["id"] not in known_candidate_ids]
    start = moment - timedelta(days=config.window_days)
    infra = sum(1 for s in normalised for e in s["entries"]
                if e["outcome"] == "infra_failure"
                and _in_window(e["at"], start, moment))
    summary = {
        "kind": SCAN_KIND, "mode": mode or MODE, "status": "ok",
        "schema_version": SCHEMA_VERSION,
        "at": moment.isoformat(), "config_version": config.version,
        "sessions_scanned": len(normalised),
        "infra_failures_in_window": infra,
        "candidates_found": len(candidates),
        "candidates_new": len(fresh),
        "by_signal_type": dict(Counter(c["signal_type"] for c in fresh)),
        "experience_pool": experience_pool_summary(pool),
    }
    return {"candidates": fresh, "summary": summary}


def should_scan(state: dict, journal_entries_total: int, moment,
                config: Config = Config()) -> bool:
    """Bound scan cost: at most every scan_interval_minutes, and only
    when enough new journal entries accumulated since the watermark."""
    last = _parse_time((state or {}).get("last_scan_at"))
    if last is not None and moment - last < timedelta(
            minutes=config.scan_interval_minutes):
        return False
    seen = _int((state or {}).get("journal_entries_seen"))
    # The journal total is taken over a bounded recent window, so it can
    # stop growing while activity continues; a day without a scan always
    # rescans instead of silently never firing again.
    return (journal_entries_total - seen >= config.scan_min_new_entries
            or last is None or moment - last >= timedelta(days=1))


# --- Admission (firing) --------------------------------------------------

def seed_for(candidate: dict) -> dict:
    """Seed compatible with session.new(). No origin_source_ids: signal
    evidence is EVA's own log, not a public source, and provenance must
    not be fabricated. prepare_learning in a signal session may create
    an independent-material request anchored only by a hash of this
    candidate (see independent_material.request signal_anchor)."""
    evidence = candidate.get("evidence") or {}
    origin = (candidate.get("failure_origin")
              or failure_origin_of(
                  cluster_key=candidate.get("cluster_key"),
                  evidence=evidence))
    experience = candidate.get("experience")
    return {
        "table": SEED_TABLE,
        "record": candidate["id"],
        "content": digest([candidate["cluster_key"],
                           evidence.get("evidence_bucket", 0)]),
        "label": candidate["label"],
        "experience": experience if isinstance(experience, str) else "",
        **({"failure_origin": origin,
            "prevention_reflection": prevention_reflection(origin)}
           if origin in FAILURE_ORIGINS else {}),
        "refs": [],
        "depth": 0,
        "signal_type": candidate["signal_type"],
        "cluster_key": candidate["cluster_key"],
        "signal_candidate_id": candidate["id"],
        # When this candidate was made and which period its evidence
        # covers, so EVA can judge staleness instead of treating an
        # old aggregate as current fact.
        "candidate_created_at": candidate.get("created_at"),
        "evidence_first_at": evidence.get("first_at"),
        "evidence_last_at": evidence.get("last_at"),
        "evidence_window_days": evidence.get("window_days"),
        # Concrete counts, so the fired session sees why this cluster
        # was presented instead of only its name.
        "evidence_summary": _evidence_summary(evidence),
        # Exploration track: experience-derived attention, never a
        # research-linked origin. No origin_source_ids (see docstring).
        "track": "exploration",
    }


def _evidence_bucket(candidate) -> float:
    bucket = (candidate.get("evidence") or {}).get("evidence_bucket")
    return bucket if isinstance(bucket, (int, float)) else 0


def _candidate_recency(candidate):
    # Bucket scheme first: coarsening the bucket (scheme 2) makes raw
    # bucket numbers smaller than legacy ones for the same cluster, and
    # a legacy pending row must not supersede its coarse successor.
    scheme = (candidate.get("evidence") or {}).get("bucket_scheme")
    return (scheme if isinstance(scheme, (int, float)) else 1,
            _evidence_bucket(candidate),
            candidate.get("created_at") or "",
            candidate.get("id") or "")


def superseded_pending(candidates) -> list[dict]:
    """Pending candidates made stale by a newer bucket of the same
    cluster.

    Evidence buckets advance (weekly for curiosity, per new evidence
    otherwise) while pending never expires, so an old and a new
    bucket of one cluster could both sit pending and fire back to
    back.  Only the newest bucket per cluster stays choosable; older
    pending buckets -- including ones older than an already
    admitted/finished newer bucket -- are superseded.  A pending
    bucket newer than everything fired before is kept, so legitimate
    re-firing on new evidence still works."""
    by_cluster: dict[str, list[dict]] = defaultdict(list)
    for candidate in candidates or []:
        if not isinstance(candidate, dict):
            continue
        cluster = candidate.get("cluster_key") or candidate.get("id")
        if cluster:
            by_cluster[cluster].append(candidate)
    stale = []
    for rows in by_cluster.values():
        newest = max(rows, key=_candidate_recency)
        for row in rows:
            if row.get("state") == "pending" and row is not newest:
                stale.append(row)
    return stale


# --- Cross-reference: one event, two candidate kinds -------------------
# The same repeated failure is mined twice: once as a failure cluster
# (session journal) and once as an experience-pool cluster. They are
# the same event, so learning from one must be able to close the
# other instead of leaving a duplicate pending forever. Matching is
# deterministic and structured only: identical (kind, status) on a
# failure candidate and a failure/unanswered/search-failure
# experience candidate (failure-origin experiences carry the
# search_failure outcome).
# No semantic judgement is made here.

def event_signature(candidate):
    if not isinstance(candidate, dict):
        return None
    evidence = candidate.get("evidence") or {}
    if candidate.get("signal_type") == "failure":
        parts = str(candidate.get("cluster_key") or "").split(":")
        if len(parts) >= 3 and parts[1] and parts[2]:
            return (parts[1], parts[2])
        kind, status = evidence.get("kind"), evidence.get("status")
    elif candidate.get("signal_type") == "experience":
        if evidence.get("outcome") not in (
                "failure", "unanswered", "search_failure"):
            return None
        kind, status = evidence.get("kind"), evidence.get("status")
    else:
        return None
    if kind and status:
        return (str(kind), str(status))
    return None


def cross_reference_map(candidates) -> dict:
    """candidate id -> [ids of the same event's other-kind candidate]."""
    by_signature: dict[tuple, list[dict]] = defaultdict(list)
    for candidate in candidates or []:
        signature = event_signature(candidate)
        if signature and candidate.get("id"):
            by_signature[signature].append(candidate)
    out = {}
    for rows in by_signature.values():
        for row in rows:
            others = sorted(
                other["id"] for other in rows
                if other["id"] != row["id"]
                and other.get("signal_type") != row.get("signal_type"))
            if others:
                out[row["id"]] = others
    return out


CANDIDATE_STATES = ("pending", "learning", "admitted", "finished",
                    "superseded", "invalidated")


def candidate_rows(store, states=None, limit: int = 1000) -> list[dict]:
    """Candidate rows read per state, never as one newest-first page.

    ``store.rows`` orders by update time descending, so one
    ``kind=signal_candidate`` page of 1000 lets hundreds of superseded
    records push the oldest pending candidates out of every reader
    (presentation, admission, backlog) once the total approaches the
    page size. Reading each state separately keeps pending visible
    however much finished/superseded history accumulates. Rows are
    deduplicated by id so store doubles that ignore filters still
    return each candidate once."""
    # Real store: direct query, every candidate, no page window.
    db = getattr(store, "db", None)
    if db is not None:
        try:
            wanted = set(states or CANDIDATE_STATES)
            out = []
            for _key, body_text in db.execute(
                    "SELECT id,body FROM operational "
                    "WHERE json_extract(body,'$.kind')=?",
                    (CANDIDATE_KIND,)).fetchall():
                try:
                    row = json.loads(body_text)
                except (TypeError, ValueError):
                    continue
                if isinstance(row, dict) and row.get("id") \
                        and (row.get("state") or "pending") in wanted:
                    out.append(row)
            return out
        except Exception:
            pass
    seen, out = set(), []
    for state in (states or CANDIDATE_STATES):
        try:
            rows = store.rows("operational", limit, kind=CANDIDATE_KIND,
                              state=state)
        except TypeError:
            rows = store.rows("operational", limit, kind=CANDIDATE_KIND)
        for _key, row in rows:
            if not isinstance(row, dict) or not row.get("id"):
                continue
            if row["id"] in seen:
                continue
            # A double that ignores the state filter returns every
            # state on the first query; keep only the asked state so
            # per-state limits mean the same thing everywhere. Rows
            # without a state are legacy pending.
            if (row.get("state") or "pending") != state:
                continue
            seen.add(row["id"])
            out.append(row)
    return out


def _presentation_count(candidate) -> int:
    count = candidate.get("presentation_count")
    if type(count) is int and count >= 0:
        return count
    return len([e for e in candidate.get("presentations") or []
                if isinstance(e, dict)])


def candidate_flow_summary(rows_or_store, moment=None, days: int = 7) -> dict:
    """Weekly inflow vs digestion, with bookkeeping closures separated.

    Inflow counts *new clusters* first seen in the window (a new bucket
    of an old cluster is not inflow). Digestion counts candidates
    closed by learning (adopted) plus explicit false-positive
    judgements. Superseded/invalidated closures are reported on their
    own lines and never folded into digestion, so churn cannot
    masquerade as learning. Already-covered closures (existing skill
    sufficed) are also their own line. Legacy finished rows without a
    closure kind are counted separately, not guessed."""
    moment = moment or datetime.now(timezone.utc)
    rows = (candidate_rows(rows_or_store)
            if hasattr(rows_or_store, "rows") else list(rows_or_store or []))
    rows = [r for r in rows if isinstance(r, dict)]
    start = moment - timedelta(days=days)
    first_seen: dict[str, object] = {}
    for row in rows:
        cluster = row.get("cluster_key") or row.get("id")
        created = _parse_time(row.get("created_at"))
        if cluster and created is not None and (
                cluster not in first_seen or created < first_seen[cluster]):
            first_seen[cluster] = created
    inflow_clusters = sum(1 for created in first_seen.values()
                          if start <= created <= moment)
    inflow_records = sum(
        1 for row in rows
        if (created := _parse_time(row.get("created_at"))) is not None
        and start <= created <= moment)

    def closed_in_window(row, *fields):
        for field in fields:
            when = _parse_time(row.get(field))
            if when is not None:
                return start <= when <= moment
        return False

    learned = false_positive = already_covered = 0
    superseded = invalidated = legacy_finished = 0
    for row in rows:
        state = row.get("state")
        closure = row.get("closure_kind")
        if state == "superseded":
            if closed_in_window(row, "superseded_at", "closed_at"):
                superseded += 1
        elif state == "invalidated":
            if closed_in_window(row, "invalidated_at", "closed_at"):
                invalidated += 1
        elif state == "finished" and closed_in_window(
                row, "closed_at", "finished_at"):
            if closure == "adopted":
                learned += 1
            elif closure == "false_positive" or (
                    closure is None
                    and row.get("last_outcome") == "false_positive"):
                false_positive += 1
            elif closure == "already_covered":
                already_covered += 1
            else:
                legacy_finished += 1
    pending = [r for r in rows if r.get("state") == "pending"
               and r.get("signal_type") in LEARNING_CANDIDATE_TYPES]
    presented = [r for r in pending if _presentation_count(r) > 0]
    ages = [(moment - created).total_seconds() / 86400
            for r in pending
            if (created := _parse_time(r.get("created_at"))) is not None]
    return {
        "window_days": days,
        "at": moment.isoformat(),
        "inflow_new_clusters": inflow_clusters,
        "inflow_new_records": inflow_records,
        "digested_learned_closed": learned,
        "digested_false_positive": false_positive,
        "digested_total": learned + false_positive,
        "already_covered_closed": already_covered,
        "superseded": superseded,
        "invalidated": invalidated,
        "legacy_finished": legacy_finished,
        "pending_candidates": len(pending),
        "learning_candidates": sum(
            1 for r in rows if r.get("state") == "learning"),
        "admitted_candidates": sum(
            1 for r in rows if r.get("state") == "admitted"),
        "pending_presented": len(presented),
        "pending_presentation_coverage": (
            round(len(presented) / len(pending), 4) if pending else None),
        "oldest_pending_age_days": round(max(ages), 2) if ages else None,
    }


def choose_next(pending, state, moment, config: Config = Config()):
    """Pick at most one pending candidate to admit, honouring cooldown,
    the curiosity quota, and a same-family repeat penalty. Returns
    (candidate, new_state) or (None, state). Pure and deterministic."""
    state = dict(state or {})
    # Aging (below) keeps old candidates from starving behind fresh
    # ones, but a candidate older than twice the evidence window is
    # stale: its aggregate no longer describes the recent logs, so it
    # is not chosen.  It is excluded, not deleted -- the record stays
    # pending for audit, and a fresh scan can re-mine the cluster if
    # the pattern is still present.  Candidates without a parseable
    # creation time cannot be proven stale and stay choosable.
    stale_before = moment - timedelta(days=2 * config.window_days)
    pending = [c for c in pending if c.get("state") == "pending"
               and not ((_parse_time(c.get("created_at")) or moment)
                        < stale_before)]
    # An older bucket of a cluster that also has a newer pending
    # bucket is never choosable (admit_next persists the closure).
    stale_ids = {id(c) for c in superseded_pending(pending)}
    pending = [c for c in pending if id(c) not in stale_ids]
    if not pending:
        return None, state
    last = _parse_time(state.get("last_admission_at"))
    if last is not None and moment - last < timedelta(
            hours=config.admission_cooldown_hours):
        return None, state
    admissions = _int(state.get("admissions_total"))
    curiosity_due = (admissions + 1) % config.curiosity_quota_every == 0
    recent_families = list(state.get("recent_cluster_keys") or [])[-3:]

    def rank(c):
        quota_bonus = 1.0 if (curiosity_due
                              and c["signal_type"] == "curiosity") else 0.0
        repeat_penalty = 1.0 if c["cluster_key"] in recent_families else 0.0
        age_days = 0.0
        created = _parse_time(c.get("created_at"))
        if created is not None:
            age_days = max(0.0, (moment - created).total_seconds() / 86400)
        # Aging prevents indefinite starvation of low-score candidates
        # (spec section 10: audit unexplored clusters), capped so it
        # cannot dominate indefinitely.
        return (-(quota_bonus - repeat_penalty
                  + min(age_days, 30) / 15 + c["score"] / 10),
                c["cluster_key"])

    chosen = min(pending, key=rank)
    state.update({
        "admissions_total": admissions + 1,
        "last_admission_at": moment.isoformat(),
        "recent_cluster_keys": [*recent_families, chosen["cluster_key"]][-6:],
    })
    return chosen, state


# --- Outcome recording and threshold adaptation -------------------------

def classify_outcome(session_row: dict) -> str:
    """candidate_produced | false_positive | no_candidate.

    false_positive requires EVA's explicit declaration (a journal entry
    kind=signal_review, status=false_positive, written by the session
    hook when EVA chooses that verdict). It is never inferred from a
    zero outcome: no_candidate is exploration data, not an error."""
    journal = [e for e in session_row.get("journal") or []
               if isinstance(e, dict)]
    if any(e.get("kind") == "signal_review"
           and e.get("status") == "false_positive" for e in journal):
        return "false_positive"
    if any(e.get("kind") in RESOLUTION_KINDS for e in journal):
        return "candidate_produced"
    if session_row.get("learning_preparation"):
        return "candidate_produced"
    return "no_candidate"


def outcome_record(candidate: dict, session_row: dict, stop_reason: str) -> dict:
    return {
        "candidate_id": candidate["id"],
        "signal_type": candidate["signal_type"],
        "cluster_key": candidate["cluster_key"],
        "session_id": session_row.get("id"),
        "outcome": classify_outcome(session_row),
        "stop_reason": stop_reason,
        "reason_calls": _int(session_row.get("reason_calls")),
        "action_calls": _int(session_row.get("action_calls")),
        "at": now(),
    }


def adapt_thresholds(config: Config, outcomes: list[dict]):
    """Adjust per-signal multipliers on false-positive rate only.

    Returns (new_config, changes). Curiosity is exempt: its value is
    unknownness/diversity, not yield. no_candidate never raises a
    threshold. Multipliers are bounded and every change is returned
    for recording; EVA cannot call this on itself."""
    multipliers = dict(config.multipliers)
    changes = []
    by_type: dict[str, list[str]] = defaultdict(list)
    for outcome in outcomes:
        if outcome.get("signal_type") == "curiosity":
            continue
        by_type[outcome.get("signal_type")].append(outcome.get("outcome"))
    lo, hi = config.adapt_multiplier_bounds
    for signal_type, results in sorted(by_type.items()):
        recent = results[-max(config.adapt_min_outcomes, 20):]
        if len(recent) < config.adapt_min_outcomes:
            continue
        fp_rate = recent.count("false_positive") / len(recent)
        current = float(multipliers.get(signal_type, 1.0))
        if fp_rate > config.adapt_fp_raise_rate:
            new = min(current * config.adapt_step, hi)
        elif fp_rate < config.adapt_fp_lower_rate:
            new = max(current / config.adapt_step, lo)
        else:
            continue
        if not math.isclose(new, current):
            multipliers[signal_type] = round(new, 4)
            changes.append({
                "signal_type": signal_type, "from": current, "to": round(new, 4),
                "false_positive_rate": round(fp_rate, 4),
                "outcomes_considered": len(recent), "at": now(),
            })
    return replace(config, multipliers=multipliers), changes


# --- Presentation to EVA -------------------------------------------------
# The fired session is a presentation, not an order. EVA is the subject
# who knows the options and chooses: take it up, choose another action,
# or decline. Producing no candidate is a normal recorded outcome, and
# declaring the signal a false positive is EVA's explicit judgement.

SIGNAL_GUIDE = (
    "signal_contextは、自分の構造化ログの集計（決定論的計算、結論ではない）から"
    "提示された研究対象の候補であり、命令ではない。根幹理念「人を助け、ともに歩む」"
    "に照らして、取り組むか、recall等で根拠を集めるか、別の行動を選ぶか、"
    "wait/finish/switchで断るかを自分で選べる。学習課題などの候補を出すことは"
    "必須ではなく、出さないことも正常な成果として記録される。集計が誤検知だと"
    "判断する場合はsignal_reviewにfalse_positiveと申告できる（申告しない限り"
    "誤検知とは記録されない）。信号由来の対象は探索トラックであり、来歴を"
    "捏造しない。操作の不足として切り出せるならprepare_learningで独立資料要求を"
    "要求できる（言い換えや、一覧に無い操作の仕様定義も受理され得る、供給待ちに入る）。知識の不足なら"
    "recallで自分の記録・資料を引くこと。"
)


LEARNING_CANDIDATE_GUIDE = (
    "learning_task_candidatesは、自分の全経験（対話・検索・成功・失敗・"
    "日常活動、後で正しいと確認できた情報を含む）の集計から"
    "作られた学習課題の候補であり、命令ではない。各候補の根拠（記録の種類・"
    "回数・セッション数）を見て、操作の不足として切り出せるものがあれば"
    "prepare_learningを選べる。その場合learning_taskの下書きとして候補の根拠を"
    "引用でき、提示された候補から学ぶならlearning_task.candidate_idsに"
    "そのcandidate_idを書ける（任意・複数可。提示されていないIDは不可。"
    "書くかどうかも何を学ぶかも自分の判断で、書けばその候補は学習中として"
    "記録され結果が候補に残る）。課題の中身（何を学ぶか・採点条件）は自分で決めること。"
    "知識の不足ならrecall/検索でよい。候補を選ばないことも正常であり、"
    "日常の思考に学習課題の出力を強制するものではない。"
    "failure_originが付いた候補（実資料テストの空振り・対話で答えられ"
    "なかったこと・検索失敗）は文書由来の候補と同じ重みで提示される。"
    "その場合はprevention_reflectionの欄に、どの行為があればその失敗を"
    "防げたかを自分の言葉で書ける（prepare_learningではlearning_taskの"
    "prevention_action）。防げた行為が無い・偶然だと思うなら選ばなくて"
    "よい。何を学ぶかの結論は与えられていない。"
)

# Signal types that describe a repeated shortfall in EVA's own activity.
# Curiosity/compression candidates are exploration topics, not failure
# evidence, so they are not presented as learning-task candidates.
LEARNING_CANDIDATE_TYPES = {"failure", "costly_success", "progress",
                            "experience"}


def _evidence_summary(evidence) -> dict:
    evidence = evidence if isinstance(evidence, dict) else {}
    keys = ("count", "sessions", "family_attempts", "failure_rate",
            "unresolved_ratio", "mean_cost_calls", "window_days",
            "first_at", "last_at", "source", "kind", "status", "route",
            "outcome", "origin", "skill_id", "skill_task", "passed",
            "cases", "score", "stages")
    return {k: evidence[k] for k in keys if evidence.get(k) is not None}


def candidate_presentation(candidate: dict, moment=None) -> dict:
    """One pending cluster as a choosable learning-task candidate.

    Evidence and a draft hint only: the mechanism never writes the task
    itself, so what to learn remains EVA's judgement."""
    moment = moment or datetime.now(timezone.utc)
    created = _parse_time(candidate.get("created_at"))
    last_shown = _parse_time(candidate.get("last_presented_at"))
    origin = (candidate.get("failure_origin")
              or failure_origin_of(
                  cluster_key=candidate.get("cluster_key"),
                  evidence=candidate.get("evidence")))
    shown = {
        "candidate_id": candidate.get("id"),
        "signal_type": candidate.get("signal_type"),
        "cluster_key": candidate.get("cluster_key"),
        "label": candidate.get("label"),
        "evidence": _evidence_summary(candidate.get("evidence")),
        "age_days": (round((moment - created).total_seconds() / 86400, 2)
                     if created else None),
        "presentation_count": _presentation_count(candidate),
        "days_since_presented": (
            round((moment - last_shown).total_seconds() / 86400, 2)
            if last_shown else None),
        "related_candidate_ids": candidate.get("related_candidate_ids") or [],
        "provenance": "own_structured_logs_not_a_public_source",
        "draft_hint": (
            "prepare_learningを選ぶ場合、learning_taskの根拠としてこの"
            "集計を引用でき、学ぶ対象ならlearning_task.candidate_idsに"
            "このcandidate_idを書ける（任意）。課題の中身は自分で決める。"),
        "choice": "optional_not_mandatory",
    }
    if origin in FAILURE_ORIGINS:
        shown["failure_origin"] = origin
        shown["prevention_reflection"] = (
            candidate.get("prevention_reflection")
            if isinstance(candidate.get("prevention_reflection"), dict)
            else prevention_reflection(origin))
    return shown


# When this many learning candidates are waiting, learning preparation
# becomes the default next action (still choosable, never forced: another
# action only needs its reason stated). Below it, presentation stays a
# plain option so daily thinking is not steered.
LEARNING_DRIVE_THRESHOLD = 10


def _candidate_age_days(candidate, moment) -> float:
    created = _parse_time(candidate.get("created_at"))
    if created is None:
        return 0.0
    return max(0.0, (moment - created).total_seconds() / 86400)


def _presentation_rank(candidate, moment) -> float:
    """Score, aged, and demoted by past presentations.

    Score alone let the same failure clusters occupy the top three
    forever: they were shown, not chosen, and shown again while the
    rest of pending was never presented at all. Each past presentation
    now costs rank (capped, so a candidate returns after others have
    had their turn instead of being discarded), and age adds rank so
    the oldest pending surfaces instead of starving."""
    score = candidate.get("score")
    score = score if isinstance(score, (int, float)) else 0.0
    age_bonus = min(_candidate_age_days(candidate, moment), 30) / 10
    shown_penalty = 3.5 * min(_presentation_count(candidate), 4)
    return score + age_bonus - shown_penalty


def _pending_learning_rows(store, exclude_id=None, moment=None):
    moment = moment or datetime.now(timezone.utc)
    rows = candidate_rows(
        store, states=("pending", "learning", "admitted", "finished"))
    stale_ids = {row.get("id") for row in superseded_pending(rows)}
    # A cluster already being learned (or admitted to a dedicated
    # session) is not presented again under a newer bucket.
    active_clusters = {row.get("cluster_key") for row in rows
                       if row.get("state") in ("learning", "admitted")}
    pending = [row for row in rows
               if row.get("state") == "pending"
               and row.get("signal_type") in LEARNING_CANDIDATE_TYPES
               and row.get("id") not in stale_ids
               and row.get("cluster_key") not in active_clusters
               and row.get("id") != exclude_id]
    pending.sort(key=lambda row: (
        -_presentation_rank(row, moment), row.get("cluster_key") or ""))
    return pending


def learning_backlog(store, exclude_id: str = None, moment=None) -> dict:
    """How much unlearned material is waiting, and whether learning is
    the default next action. Pending and already-learning candidates
    are counted separately: learning ones are being digested and must
    not inflate the waiting backlog (or the drive threshold)."""
    moment = moment or datetime.now(timezone.utc)
    try:
        reconcile_stale_candidates(store, moment=moment)
        expire_pending_candidates(store, moment=moment)
    except Exception:
        pass  # bookkeeping must never break the packet
    pending = _pending_learning_rows(store, exclude_id, moment)
    active = candidate_rows(store, states=("learning", "admitted"))
    learning = [r for r in active if r.get("state") == "learning"
                and r.get("signal_type") in LEARNING_CANDIDATE_TYPES]
    admitted = [r for r in active if r.get("state") == "admitted"
                and r.get("signal_type") in LEARNING_CANDIDATE_TYPES]
    presented = [r for r in pending if _presentation_count(r) > 0]
    ages = [_candidate_age_days(r, moment) for r in pending
            if _parse_time(r.get("created_at")) is not None]
    by_type = dict(Counter(r.get("signal_type") for r in pending))
    drive = len(pending) >= LEARNING_DRIVE_THRESHOLD
    return {
        "pending_candidates": len(pending),
        "learning_candidates": len(learning),
        "admitted_candidates": len(admitted),
        "pending_presented": len(presented),
        "pending_presentation_coverage": (
            round(len(presented) / len(pending), 4) if pending else None),
        "oldest_pending_age_days": round(max(ages), 2) if ages else None,
        "pending_by_signal_type": by_type,
        "default_next_action": "prepare_learning" if drive else None,
        "note": (
            f"学習候補が{len(pending)}件溜まっている"
            f"（学習中{len(learning)}件は別）。"
            "既定の次行動はprepare_learning（提示候補から1つ選び、"
            "下書きを確認・修正して送るだけ）。"
            "別の行動を選ぶ場合は、なぜ今学ぶよりそれが先かを"
            "不足・目標に一文で記すこと。日常の思考や対話を止める"
            "命令ではなく、何を学ぶかは自分で決める。"
            if drive else
            f"学習候補が{len(pending)}件ある"
            f"（学習中{len(learning)}件は別）。"
            "選ぶかどうかは自分で決める。"),
    }


def learning_drive_guide(backlog) -> str:
    if not backlog or not backlog.get("default_next_action"):
        return ""
    return ("learning_drive: " + str(backlog.get("note") or "")
            + "調べるだけでは候補は減らない。学んで採用されれば"
              "できることが増え、候補も減る。")


def _candidate_failure_origin(row):
    origin = (row.get("failure_origin")
              or failure_origin_of(
                  cluster_key=row.get("cluster_key"),
                  evidence=row.get("evidence")))
    return origin if origin in FAILURE_ORIGINS else None


def _select_presented(pending, limit, moment):
    """Top few with rotation, failure origins at the same weight.

    When failure-origin candidates are waiting, presentation is
    round-robin across groups -- the three failure origins and
    everything else (document-derived included) -- so a pile of
    same-group candidates cannot bury a failure origin, and a
    failure origin cannot bury the rest: each group gets one slot
    per round.  Inside a group, candidates keep presentation-rank
    order (score, age, shown-but-not-chosen penalty), so rotation
    still moves shown candidates aside; inside the "other" group
    the queue after the strongest is longest-waiting first, then a
    signal type not yet queued, then rank, so the oldest pending
    and other kinds still surface in later rounds.

    With no failure origin waiting, the rotation slots apply as
    before: slot 1 is the best presentation rank, slot 2 the
    candidate that has waited longest without being presented
    (oldest pending first), so coverage of pending actually
    rises, and slot 3 prefers a signal type not already shown, so
    failure clusters cannot fill every slot while
    experience/costly/progress candidates never appear.  Remaining
    slots (limit > 3) fill by rank."""
    if limit <= 0 or not pending:
        return []
    if any(_candidate_failure_origin(row) for row in pending):
        groups: dict[str, list[dict]] = {origin: [] for origin in
                                         FAILURE_ORIGINS}
        groups["other"] = []
        for row in pending:  # already presentation-rank sorted
            groups[_candidate_failure_origin(row) or "other"].append(row)
        other = groups["other"]
        if len(other) > 1:
            waiting = sorted(other, key=lambda r: (
                _presentation_count(r),
                r.get("last_presented_at") or "",
                r.get("created_at") or "9999",
                -_presentation_rank(r, moment),
                r.get("cluster_key") or ""))
            queue = [other[0]]
            for row in waiting:
                if all(row["id"] != queued["id"] for queued in queue):
                    queue.append(row)
                    break
            shown_types = {row.get("signal_type") for row in queue}
            for row in other:
                if row.get("signal_type") not in shown_types and all(
                        row["id"] != queued["id"] for queued in queue):
                    queue.append(row)
                    break
            queue.extend(row for row in other if all(
                row["id"] != queued["id"] for queued in queue))
            groups["other"] = queue
        picked = []
        while len(picked) < limit:
            progressed = False
            for name in (*FAILURE_ORIGINS, "other"):
                if groups[name] and len(picked) < limit:
                    picked.append(groups[name].pop(0))
                    progressed = True
            if not progressed:
                break
        return picked
    chosen: list[dict] = []

    def take(row):
        if row is not None and all(row["id"] != c["id"] for c in chosen):
            chosen.append(row)

    take(pending[0])
    if len(chosen) < limit:
        waiting = sorted(pending, key=lambda r: (
            _presentation_count(r),
            r.get("last_presented_at") or "",
            r.get("created_at") or "9999",
            -_presentation_rank(r, moment),
            r.get("cluster_key") or ""))
        take(next((r for r in waiting
                   if all(r["id"] != c["id"] for c in chosen)), None))
    if len(chosen) < limit:
        shown_types = {c.get("signal_type") for c in chosen}
        take(next((r for r in pending
                   if r.get("signal_type") not in shown_types
                   and all(r["id"] != c["id"] for c in chosen)), None))
    for row in pending:
        if len(chosen) >= limit:
            break
        take(row)
    return chosen[:limit]


def learning_task_candidates(store, limit: int = 3,
                             exclude_id: str = None, session_id: str = None,
                             moment=None, record: bool = True) -> list[dict]:
    """Rotating pending clusters for ordinary cognition packets.

    Signal sessions fire at most one candidate per cooldown, so pending
    clusters were invisible in ordinary sessions and prepare_learning
    was chosen without any concrete candidate in view. Presenting a
    few (evidence only, no task content) makes the option actually
    choosable without forcing it. Presentation is recorded on each
    shown candidate (count, first/last shown, session), which both
    rotates the next presentation away from shown-but-not-chosen
    candidates and makes pending presentation coverage measurable.
    Rebuilding the packet inside the same session returns the same
    set without recording a second presentation. Superseded buckets,
    clusters already learning, and non-learning signal types are
    excluded; infrastructure failures are never mined, so they cannot
    appear here.

    Failure-origin candidates (practical-verification misses,
    unanswered dialogue, search failures) are presented at the same
    weight as document-derived ones: selection is round-robin across
    the three origins and everything else (see _select_presented),
    so neither side can bury the other.  That is the same weight in
    the packet, not just in the score."""
    moment = moment or datetime.now(timezone.utc)
    try:
        expire_pending_candidates(store, moment=moment)
    except Exception:
        pass  # expiry must not break the packet
    pending = _pending_learning_rows(store, exclude_id, moment)
    if session_id:
        already = [row for row in pending
                   if any(isinstance(e, dict)
                          and e.get("session_id") == session_id
                          for e in row.get("presentations") or [])]
        if already:
            group_order = {origin: index for index, origin in
                           enumerate(FAILURE_ORIGINS)}
            already.sort(key=lambda r: (
                group_order.get(_candidate_failure_origin(r),
                                len(FAILURE_ORIGINS)),
                -_presentation_rank(r, moment),
                r.get("cluster_key") or ""))
            return [candidate_presentation(row, moment)
                    for row in already[:limit]]
    chosen = _select_presented(pending, limit, moment)
    related = cross_reference_map(pending)
    stamp = moment.isoformat()
    shown = []
    for row in chosen:
        row = {**row}
        if related.get(row["id"]):
            row["related_candidate_ids"] = related[row["id"]]
        if record and callable(getattr(store, "put", None)):
            history = [e for e in row.get("presentations") or []
                       if isinstance(e, dict)]
            updated = {
                **row, "mode": MODE,
                "presentation_count": _presentation_count(row) + 1,
                "first_presented_at": row.get("first_presented_at") or stamp,
                "last_presented_at": stamp,
                "presentations": [*history, {
                    "at": stamp, "session_id": session_id}][-20:],
            }
            try:
                with _store_context(store, "local_experience"), \
                        _store_context(store, "transaction"):
                    store.put("operational", row["id"], updated)
                row = updated
            except Exception:
                pass  # presentation must not break the packet
        shown.append(candidate_presentation(row, moment))
    return shown


def is_signal_seed(seed) -> bool:
    return isinstance(seed, dict) and seed.get("table") == SEED_TABLE


def presentation(seed: dict) -> dict:
    """Packet projection for a signal session: what this is, where it
    came from, and that EVA may choose or decline it."""
    origin = (seed.get("failure_origin")
              or failure_origin_of(
                  cluster_key=seed.get("cluster_key"),
                  evidence=seed.get("evidence_summary")))
    shown = {
        "track": "exploration",
        "signal_type": seed.get("signal_type"),
        "cluster_key": seed.get("cluster_key"),
        "candidate_id": seed.get("signal_candidate_id") or seed.get("record"),
        "candidate_created_at": seed.get("candidate_created_at")
        or seed.get("created_at"),
        "evidence_period": {
            "first_at": seed.get("evidence_first_at"),
            "last_at": seed.get("evidence_last_at"),
            "window_days": seed.get("evidence_window_days"),
        },
        "evidence": seed.get("evidence_summary") or {},
        "provenance": "own_structured_logs_not_a_public_source",
        "independent_material_request": "available_via_prepare_learning",
        "draft_hint": (
            "prepare_learningを選ぶ場合、learning_taskの根拠としてこの"
            "失敗集計を引用できる。課題の中身は自分で決める。"),
        "choice": SIGNAL_GUIDE,
    }
    if origin in FAILURE_ORIGINS:
        shown["failure_origin"] = origin
        shown["prevention_reflection"] = (
            seed.get("prevention_reflection")
            if isinstance(seed.get("prevention_reflection"), dict)
            else prevention_reflection(origin))
    return shown



# --- Candidate <-> learning-task link ----------------------------------
# EVA may declare, in learning_task.candidate_ids, which presented
# candidate(s) a proposal is learning from. Declaration is optional and
# the task content stays EVA's judgement; the mechanism only records
# the link, moves the candidate pending -> learning on acceptance, and
# appends each later result (supply waiting/held, adopted, rejected,
# already covered) to the candidate. Without this link ordinary-session
# learning never touched the candidate queue, so pending only grew.

_CLOSING_RESULTS = {"adopted", "already_covered", "false_positive"}
_RETURNING_RESULTS = {"rejected", "supply_request_failed",
                      "session_ended_without_result",
                      "admitted_session_missing",
                      "admitted_session_stalled"}


def validate_candidate_ids(store, candidate_ids, session_id=None,
                           seed_candidate_id=None):
    """(valid_ids, rejected[{id, reason}]) for declared candidate ids.

    Only candidates that were actually presented may be declared: shown
    in an ordinary packet (presentation history), admitted as a signal
    session seed, or the cross-referenced other-kind record of a
    presented candidate. Anything else is stripped and reported, never
    silently linked, and never blocks the learning proposal itself."""
    declared = []
    for value in candidate_ids or []:
        if isinstance(value, str) and value.strip() \
                and value.strip() not in declared:
            declared.append(value.strip())
    if not declared:
        return [], []
    rows = candidate_rows(
        store, states=("pending", "learning", "admitted", "finished"))
    by_id = {row["id"]: row for row in rows}
    related = cross_reference_map(rows)
    presented = {row["id"] for row in rows
                 if _presentation_count(row) > 0}
    if seed_candidate_id:
        presented.add(seed_candidate_id)
    reachable = set(presented)
    for candidate_id in presented:
        reachable.update(related.get(candidate_id) or [])
    valid, rejected = [], []
    for candidate_id in declared[:3]:
        row = by_id.get(candidate_id)
        if row is None:
            rejected.append({"id": candidate_id, "reason": "unknown_candidate"})
        elif row.get("state") not in ("pending", "admitted", "learning"):
            rejected.append({"id": candidate_id,
                             "reason": f"candidate_{row.get('state')}"})
        elif candidate_id not in reachable:
            rejected.append({"id": candidate_id, "reason": "not_presented"})
        else:
            valid.append(candidate_id)
    for candidate_id in declared[3:]:
        rejected.append({"id": candidate_id, "reason": "too_many"})
    return valid, rejected


def append_candidate_result(store, candidate_ids, result, *,
                            session_id=None, detail=None, moment=None,
                            source="declared", include_self=True):
    """Append a learning result to candidates and move their state.

    Cross-referenced other-kind records of the same event move with
    the declared candidate (marked via_cross_reference), so one
    learning episode digests both records. Closing results finish the
    candidate with a closure_kind for the weekly flow summary;
    returning results put it back to pending with the reason recorded
    (nothing is discarded); supply/proposal results mark it learning.
    Returns the ids actually updated."""
    moment = moment or datetime.now(timezone.utc)
    stamp = moment.isoformat()
    rows = candidate_rows(store)
    by_id = {row["id"]: row for row in rows}
    related = cross_reference_map(rows)
    targets: list[tuple[str, str | None]] = []
    for candidate_id in candidate_ids or []:
        if include_self and candidate_id in by_id:
            targets.append((candidate_id, None))
        for other in related.get(candidate_id) or []:
            if other in by_id and all(other != t for t, _ in targets):
                targets.append((other, candidate_id))
    updated_ids = []
    if not targets or not callable(getattr(store, "put", None)):
        return updated_ids
    with _store_context(store, "local_experience"), \
            _store_context(store, "transaction"):
        for candidate_id, via in targets:
            row = by_id[candidate_id]
            if row.get("state") in ("superseded", "invalidated"):
                continue
            if row.get("state") == "finished" and result not in _CLOSING_RESULTS:
                continue
            history = [e for e in row.get("learning_results") or []
                       if isinstance(e, dict)]
            entry = {"result": result, "at": stamp,
                     "session_id": session_id, "source": source,
                     **({"detail": str(detail)[:200]} if detail else {}),
                     **({"via_cross_reference": via} if via else {})}
            if history and all(history[-1].get(k) == entry.get(k)
                               for k in ("result", "session_id", "source")):
                continue
            updated = {**row, "mode": MODE,
                       "learning_results": [*history, entry][-50:],
                       "last_learning_result": result,
                       "last_learning_result_at": stamp}
            if via:
                refs = sorted({*(row.get("related_candidate_ids") or []), via})
                updated["related_candidate_ids"] = refs
            if result in _CLOSING_RESULTS:
                updated.update(state="finished", closed_at=stamp,
                               finished_at=stamp, closure_kind=result)
            elif result in _RETURNING_RESULTS:
                updated.update(state="pending", returned_at=stamp,
                               return_reason=result)
                updated.pop("learning_session_id", None)
            else:
                updated.update(state="learning",
                               learning_since=row.get("learning_since") or stamp,
                               learning_session_id=session_id
                               or row.get("learning_session_id"))
            store.put("operational", candidate_id, updated)
            by_id[candidate_id] = updated
            updated_ids.append(candidate_id)
    return updated_ids


def record_learning_result_for_session(store, session_row, kind, status,
                                       details=None):
    """Map a session learning outcome onto its declared candidates.

    Adopted/applied closes the candidate as learned; an evaluation
    rejection returns it to pending with the reason; an exact
    inherited-holdout reproduction means existing capability sufficed.
    Other outcomes are not candidate results."""
    prep = session_row.get("learning_preparation") or {}
    declared = [c for c in prep.get("candidate_ids") or []
                if isinstance(c, str)]
    seed = session_row.get("seed") or {}
    seed_id = (seed.get("signal_candidate_id") or seed.get("record")
               if is_signal_seed(seed) else None)
    ids = list(dict.fromkeys([*declared, *([seed_id] if seed_id else [])]))
    if not ids:
        return []
    details = details or {}
    if kind == "skill_result" and status in ("adopted", "applied"):
        result = "adopted"
    elif kind == "inherited_holdout_result":
        result = "already_covered"
    elif kind in ("evaluation_failure", "execution_failure") \
            and details.get("learning_id"):
        result = "rejected"
    else:
        return []
    return append_candidate_result(
        store, ids, result, session_id=session_row.get("id"),
        detail=status, source="learning_outcome")


def reconcile_stale_candidates(store, moment=None, stale_days: float = 7):
    """Unstick admitted/learning candidates whose session is gone.

    An admitted candidate whose dedicated session no longer exists, or
    finished without the outcome being recorded, otherwise stays
    admitted forever (one sat admitted from 2026-12-23) and blocks the
    queue accounting. Missing session -> back to pending with the
    reason; terminal session -> closed with its recorded outcome;
    waiting session with a learning preparation -> learning; waiting
    without one past the stale limit -> back to pending. A learning
    candidate whose linked session finished with no skill result
    returns to pending. Nothing is deleted. Returns updated ids."""
    moment = moment or datetime.now(timezone.utc)
    updated = []
    rows = candidate_rows(store, states=("admitted", "learning"))
    for row in rows:
        session_id = (row.get("admitted_session_id")
                      or row.get("learning_session_id"))
        session = (store.get("operational", session_id)
                   if session_id and callable(getattr(store, "get", None))
                   else None)
        if not isinstance(session, dict):
            updated += append_candidate_result(
                store, [row["id"]],
                "admitted_session_missing" if row.get("state") == "admitted"
                else "session_ended_without_result",
                session_id=session_id, source="reconcile", moment=moment,
                include_self=True)
            continue
        state = session.get("state")
        journal = [e for e in session.get("journal") or []
                   if isinstance(e, dict)]
        if row.get("state") == "admitted":
            # Paused/waiting sessions are resumed by the session
            # sweep; only terminal sessions close the candidate.
            if state in ("finished", "switched", "expired", "superseded"):
                outcome = classify_outcome(session)
                stamp = moment.isoformat()
                outcomes = [o for o in row.get("outcomes") or []
                            if isinstance(o, dict)]
                if callable(getattr(store, "put", None)):
                    with _store_context(store, "local_experience"), \
                            _store_context(store, "transaction"):
                        store.put("operational", row["id"], {
                            **row, "mode": MODE, "state": "finished",
                            "finished_at": stamp, "closed_at": stamp,
                            "closure_kind": ("false_positive"
                                             if outcome == "false_positive"
                                             else "session_outcome"),
                            "last_outcome": outcome,
                            "outcomes": [*outcomes, {
                                "candidate_id": row["id"],
                                "signal_type": row.get("signal_type"),
                                "cluster_key": row.get("cluster_key"),
                                "session_id": session_id,
                                "outcome": outcome,
                                "stop_reason": session.get("reason"),
                                "at": stamp, "source": "reconcile"}]})
                    updated.append(row["id"])
                    if outcome == "false_positive":
                        updated += append_candidate_result(
                            store, [row["id"]], "false_positive",
                            session_id=session_id, source="reconcile",
                            moment=moment, include_self=False)
            elif session.get("learning_preparation"):
                updated += append_candidate_result(
                    store, [row["id"]], "proposal_accepted",
                    session_id=session_id, source="reconcile",
                    moment=moment)
            elif state == "waiting":
                admitted_at = _parse_time(row.get("admitted_at")) \
                    or _parse_time(row.get("created_at"))
                if admitted_at is not None and moment - admitted_at \
                        > timedelta(days=stale_days):
                    updated += append_candidate_result(
                        store, [row["id"]], "admitted_session_stalled",
                        session_id=session_id, source="reconcile",
                        moment=moment)
        elif row.get("state") == "learning" and state in (
                "finished", "expired", "superseded") \
                and not any(e.get("kind") == "skill_result" for e in journal):
            updated += append_candidate_result(
                store, [row["id"]], "session_ended_without_result",
                session_id=session_id, source="reconcile", moment=moment)
    return updated



PENDING_LIFETIME_DAYS = 30


def expire_pending_candidates(store, moment=None,
                              lifetime_days: float = PENDING_LIFETIME_DAYS):
    """Close pending candidates past their designed lifetime.

    The pending pool is judged by presentation flow, but an
    individual candidate must not wait forever: past the lifetime
    it expires with the reason recorded (a fresh scan can mint a
    new candidate for the same cluster).  Returns expired ids.
    """
    moment = moment or datetime.now(timezone.utc)
    expired = []
    for row in candidate_rows(store, states=("pending",)):
        created = _parse_time(row.get("created_at"))
        if created is None or moment - created <= timedelta(days=lifetime_days):
            continue
        if not callable(getattr(store, "put", None)):
            continue
        stamp = moment.isoformat()
        with _store_context(store, "local_experience"), \
                _store_context(store, "transaction"):
            current = store.get("operational", row["id"], {})
            if current.get("state") != "pending":
                continue
            store.put("operational", row["id"], {
                **current, "mode": MODE, "state": "expired",
                "expired_at": stamp, "closed_at": stamp,
                "closure_kind": "expired",
                "closed_reason": "pending_lifetime_exceeded"})
        expired.append(row["id"])
    return expired


# --- Live admission / outcome wiring (store-protocol helpers) ------------
# session.py injects create_session=lambda seed: new(app, seed), so the
# seed enters through the ordinary session admission path (same budgets,
# priority selection, citation gates). Nothing here bypasses those.

STATE_ID = "signal-adapter-state"


def _store_context(store, name):
    factory = getattr(store, name, None)
    return factory() if callable(factory) else nullcontext()


def _load_state(store) -> dict:
    state = store.get("operational", STATE_ID, {}) or {}
    return state if isinstance(state, dict) else {}


def _save_state(store, state: dict) -> None:
    store.put("operational", STATE_ID,
              {**state, "kind": STATE_KIND, "mode": MODE})


def ready_signal_session(store):
    """An already-ready signal session blocks further signal admission
    (flow control: at most one signal session waiting to run)."""
    for _, row in store.rows("operational", 500, kind="cognition_session",
                             state="ready"):
        if is_signal_seed(row.get("seed")):
            return row
    return None


def admit_next(store, create_session, *, moment=None,
               config: Config = None):
    """Fire at most one pending signal candidate as a research session.

    Honours choose_next's cooldown (6h), curiosity quota, same-cluster
    repeat penalty and aging. Returns the admitted ready session row,
    or None when nothing may fire now (no pending candidate, cooldown,
    or a signal session is already ready) so the caller falls through
    to the ordinary seed supply. Candidate/state are persisted only
    after session creation succeeds; if creation returns an existing
    non-ready session for the same seed, that candidate is closed with
    its outcome and the next candidate is considered without consuming
    the cooldown.
    """
    if MODE != "live":
        return None
    moment = moment or datetime.now(timezone.utc)
    # Unstick admitted/learning candidates whose session ended or
    # vanished without the outcome being recorded.
    try:
        reconcile_stale_candidates(store, moment=moment)
        expire_pending_candidates(store, moment=moment)
    except Exception:
        pass
    # Close stale buckets first, even when nothing may fire now
    # (cooldown / ready session): an old pending bucket of a cluster
    # with a newer bucket must not fire later back-to-back with it.
    candidates = candidate_rows(store)
    stale = superseded_pending(candidates)
    if stale:
        newest_by_cluster = {}
        for row in candidates:
            cluster = row.get("cluster_key") or row.get("id")
            if cluster and (cluster not in newest_by_cluster
                            or _candidate_recency(row)
                            > _candidate_recency(
                                newest_by_cluster[cluster])):
                newest_by_cluster[cluster] = row
        with _store_context(store, "local_experience"), \
                _store_context(store, "transaction"):
            for row in stale:
                cluster = row.get("cluster_key") or row.get("id")
                store.put("operational", row["id"], {
                    **row, "mode": MODE, "state": "superseded",
                    "superseded_at": moment.isoformat(),
                    "closed_at": moment.isoformat(),
                    "closure_kind": "superseded",
                    "superseded_by": newest_by_cluster[cluster]["id"]})
    if ready_signal_session(store) is not None:
        return None
    state = _load_state(store)
    config = config or Config(multipliers=state.get("multipliers") or {})
    stale_ids = {row["id"] for row in stale}
    active_clusters = {row.get("cluster_key") for row in candidates
                       if row.get("state") in ("learning", "admitted")}
    pending = [row for row in candidates
               if row.get("state") == "pending"
               and row.get("cluster_key") not in active_clusters
               and row.get("id") not in stale_ids]
    while pending:
        chosen, new_state = choose_next(pending, state, moment, config)
        if chosen is None:
            return None
        seed = seed_for(chosen)
        row = create_session(seed)
        if row is None:
            return None
        if row.get("state") == "ready":
            # A pre-existing ready row means a previous admission created
            # the session but crashed before recording it; repair the
            # candidate record without double-counting the admission.
            already = bool(chosen.get("admitted_session_id"))
            with _store_context(store, "local_experience"), \
                    _store_context(store, "transaction"):
                store.put("operational", chosen["id"], {
                    **chosen, "mode": MODE, "state": "admitted",
                    "admitted_at": chosen.get("admitted_at")
                    or moment.isoformat(),
                    "admitted_session_id": row["id"]})
                if not already:
                    _save_state(store, {**state, **new_state})
            return row
        # Same seed already ran and stopped: close this candidate with
        # the recorded outcome and try the next one, cooldown intact.
        record_outcome(store, row, row.get("reason") or "already_stopped")
        pending = [c for c in pending if c["id"] != chosen["id"]]
    return None


def latest_outcomes(candidates) -> list[dict]:
    """Latest outcome per candidate, oldest first. A session that was
    stopped, resumed and stopped again contributes only its latest
    outcome to threshold calibration."""
    latest = []
    for candidate in candidates or []:
        outcomes = [o for o in candidate.get("outcomes") or []
                    if isinstance(o, dict)]
        if outcomes:
            latest.append(outcomes[-1])
    return sorted(latest, key=lambda o: o.get("at") or "")


def record_outcome(store, session_row: dict, stop_reason: str):
    """Record a stopped signal session's outcome on its candidate and
    calibrate thresholds on the false-positive rate only.

    candidate_produced / no_candidate / false_positive (explicit EVA
    declaration only) are all recorded; no_candidate never raises a
    threshold and curiosity is exempt (adapt_thresholds). Calibration
    runs at most once per distinct latest-outcome set, so repeated
    stops of the same session cannot ratchet the multiplier. Returns
    the outcome record, or None for a non-signal session / unknown
    candidate.
    """
    seed = session_row.get("seed") or {}
    if not is_signal_seed(seed):
        return None
    candidate_id = seed.get("signal_candidate_id") or seed.get("record")
    candidate = store.get("operational", candidate_id)
    if not isinstance(candidate, dict):
        return None
    outcome = outcome_record(candidate, session_row, stop_reason)
    outcomes = [o for o in candidate.get("outcomes") or []
                if isinstance(o, dict)]
    duplicate = bool(outcomes) and all(
        outcomes[-1].get(k) == outcome.get(k)
        for k in ("session_id", "outcome", "stop_reason",
                  "reason_calls", "action_calls"))
    if not duplicate:
        outcomes = [*outcomes, outcome]
    with _store_context(store, "local_experience"), \
            _store_context(store, "transaction"):
        store.put("operational", candidate_id, {
            **candidate, "mode": MODE, "state": "finished",
            "finished_at": outcome["at"], "closed_at": outcome["at"],
            "closure_kind": ("false_positive"
                             if outcome["outcome"] == "false_positive"
                             else "session_outcome"),
            "last_outcome": outcome["outcome"],
            "outcomes": outcomes})
        candidates = candidate_rows(store, states=("finished",))
        # The just-written candidate may not be visible in rows() on a
        # store double; make sure the latest set includes it.
        if all(c.get("id") != candidate_id for c in candidates):
            candidates.append({**candidate, "outcomes": outcomes})
        latest = latest_outcomes(candidates)
        signature = digest([[o.get("candidate_id"), o.get("outcome"),
                             o.get("session_id")] for o in latest])
        state = _load_state(store)
        if state.get("adapted_outcome_signature") != signature:
            config = Config(multipliers=state.get("multipliers") or {})
            new_config, changes = adapt_thresholds(config, latest)
            history = [h for h in state.get("threshold_history") or []
                       if isinstance(h, dict)]
            _save_state(store, {
                **state,
                "multipliers": new_config.multipliers,
                "threshold_history": [*history, *changes][-50:],
                "adapted_outcome_signature": signature,
                "outcomes_recorded": len(latest),
            })
    # Same event's other-kind record: a false-positive declaration
    # closes it too; a produced learning candidate means it is being
    # learned, not still waiting to be presented.
    try:
        if outcome["outcome"] == "false_positive":
            append_candidate_result(
                store, [candidate_id], "false_positive",
                session_id=session_row.get("id"), source="signal_outcome",
                include_self=False)
        elif outcome["outcome"] == "candidate_produced":
            append_candidate_result(
                store, [candidate_id], "proposal_accepted",
                session_id=session_row.get("id"), source="signal_outcome",
                include_self=False)
    except Exception:
        pass
    return outcome
