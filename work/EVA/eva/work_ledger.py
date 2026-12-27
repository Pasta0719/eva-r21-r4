"""Common work ledger: every record EVA stores passes through here.

山口さんの条件（2026-12-27）:
- 結論が出ない確認方法はダメ
- 壊れている確認手段では信憑性がない
- 何をどう足掻いてもこうだったと言える結論を出す
- 新しく作られた正常なものを、名前を知らないという理由で異常にしない
- 絶対見落とさない

仕組み:
1. Store.put / Store.delete は、同じトランザクションで work_ledger に
   1行追記する（連番・対象・本文ハッシュ・回路・開閉・期限）。
   台帳を通らない書き込みは、本文ハッシュの不一致として必ず現れる。
2. 監査（audit）は全テーブルの全行を数え、次を照合する。
   - 登録されていないテーブルがないか
   - 各行の本文ハッシュが台帳の最新記録と一致するか
   - 台帳の連番に欠番がないか
   - 開いた仕事（未終了）のうち期限を過ぎたもの
   - 直近60分の技術的失敗の繰り返し
   - 状態ファイル（daily-status.json）の鮮度
   合計が全行数と一致するので、「数えていない所」に異常は隠れない。
3. 名前（kind/status/state）の列挙で異常を決めない。開閉と期限で決める。
   分類表にない新しい状態値は「未知」として数えるが、それだけでは
   異常にしない。期限（既定24時間）を過ぎても同じ未知の状態で
   残っている場合だけ、滞留として異常になる。正常に出口へ進む
   新しい仕事は正常、新しい仕事でも滞留すれば異常。
4. 監査プログラム自体は、実DBを読む前に答えの分かっている合成
   データで自己試験する（self_test）。試験に落ちたら EVA についての
   結論は出さず、「確認手段が壊れている」が結論になる。

結論は必ず次のどれか1つに決まる:
  動いている / 止まっている / 仕事がない / 観測できない /
  記録が壊れている / 確認手段が壊れている
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

LEDGER_TABLE = "work_ledger"
# v2 (2026-12-27): public_intent deadline aligned to its designed
# 7-day lifetime (was 2h, so normally-waiting intents counted as
# stagnation), boundary-parked intents are parked not open, and
# exhausted/orphaned are closed states.
# v3 (2026-12-27): composite candidate presentations are conclusion
# material.  A latest presentation that generated zero candidates
# (or repeated zero presentations with none presented in the last
# hour) means the composite entrance is closed and the conclusion
# is 止まっている, instead of the closure continuing silently.
RULES_VERSION = 3

# Generic (id, body, updated) tables. Mirrors memory.TABLES; kept here so
# the audit can run standalone (watch side) without importing the app.
# A test asserts the two stay identical.
GENERIC_TABLES = frozenset("""
    events episodes concepts relations knowledge_claims embeddings thoughts interests goals skills
    learning_results learning_policies improvement_methods experiments research_sources emotion_states
    personality_states genomes generation_history resource_settings intelligence_backends model_registry
    model_benchmarks devices permissions evolution_candidates archive operational history
    observed_documents document_chunks source_inquiries runtime_receipts dialogue_traces observation_reviews inquiry_threads experience_learning experience_access
""".split())
# Non-generic tables that legitimately exist beside the generic ones.
KNOWN_TABLES = GENERIC_TABLES | {
    "identity", "sync_events", "genome_pointer_epoch", LEDGER_TABLE,
    "sqlite_sequence",
}

# State values that mean "this work is still open" / "this work is done".
# This is a classification of meaning, not a list of work names: a new
# kind of work using an existing state word is classified correctly, and
# a new state word is handled by the unknown rule in classify().
OPEN_STATES = frozenset("""
    pending queued waiting ready paused active candidate proposed running
    in_progress blocked retry_scheduled retry_after_restart
    plan_retry_scheduled parked overflow testing testing_preservation
    provisional undetermined open new scheduled leased
""".split())
CLOSED_STATES = frozenset("""
    finished superseded invalidated judged filled dropped_over_cap switched
    adopted rejected already_covered certified verified measured complete
    completed processed born applied refused expired exhausted orphaned
    failed done closed
    known online offline disabled available ok decoded resumed reproduced
    no_new_sources independent_material_registered positive negative
    unmeasured invalid_proposal ae_arm_constructed
""".split())
# Intentionally parked pools: counted and reported, but age alone is not
# stagnation (hold/review goals, method candidates awaiting evidence).
PARKED_STATES = frozenset({"hold", "review"})

STATE_FIELDS = ("state", "status", "repair_status")

# Hours an open item may sit before it is stagnation, by circuit (kind
# or table). Fixed in advance; change = bump RULES_VERSION and replay.
DEADLINE_HOURS = {
    "signal_candidate": 24.0,        # learning candidate -> presented/learned
    "cognition_session": 2.0,        # session -> next progress
    "public_intent": 24.0 * 7,       # designed lifetime (TTL_SECONDS);
                                     # explicit expires_at wins when set
    "reranker_review": 24.0,         # boundary review TTL is 24h
    "daily-evaluation-request": 24.0,
    "daily-evaluation-ticket": 24.0,  # expiry field wins when present
    "self_rewrite_proposal": 24.0,
    "evolution_candidates": 24.0,
    "goals": 24.0 * 7,               # active goal -> progress change
    "runtime_fault": 24.0,           # repair pending -> analysed
}
DEFAULT_DEADLINE_HOURS = 24.0

# Kinds whose rows are receipts/records even though a state-like field
# holds a non-terminal word. The work they describe lives elsewhere
# (the session row); the receipt itself is finished when written.
RECEIPT_KINDS = frozenset({"cognition_stall_receipt"})
# Pools judged at circuit level, not per row (see audit()).
POOL_KINDS = frozenset({"proposed_learning_method"})


def body_hash(body: str) -> str:
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def parse_time(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        # Epoch seconds (e.g. public_intent first_seen).
        try:
            return datetime.fromtimestamp(value, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def circuit_of(table: str, body: dict) -> str:
    kind = body.get("kind") if isinstance(body, dict) else None
    return kind if isinstance(kind, str) and kind else table


def classify(table: str, body) -> tuple[str, str, float]:
    """Return (circuit, disposition, deadline_hours).

    disposition: open / closed / parked / pool / record / unknown / defect
    - record: no state field; a finished record (episode, concept, ...)
    - unknown: a state word we have not classified; treated as open
      work with the default deadline, abnormal only past it.
    - defect: state field present but not a string (and not a known
      context dict such as runtime_fault.state).
    """
    if not isinstance(body, dict):
        return table, "defect", DEFAULT_DEADLINE_HOURS
    circuit = circuit_of(table, body)
    deadline = DEADLINE_HOURS.get(circuit, DEADLINE_HOURS.get(table, DEFAULT_DEADLINE_HOURS))
    if circuit in RECEIPT_KINDS:
        return circuit, "record", deadline
    if circuit in POOL_KINDS:
        return circuit, "pool", deadline
    values = []
    for field in STATE_FIELDS:
        if field not in body:
            continue
        value = body[field]
        if isinstance(value, str):
            values.append(value)
        elif field == "state" and circuit == "runtime_fault":
            continue  # context dict, not a state word; repair_status decides
        else:
            return circuit, "defect", deadline
    if not values:
        return circuit, "record", deadline
    if circuit == "public_intent" and "parked" in values:
        # Waiting on EVA's boundary judgement, which has its own
        # 24h-expiry circuit; age here is not stagnation.
        return circuit, "parked", deadline
    if any(v in OPEN_STATES for v in values):
        return circuit, "open", deadline
    if any(v in PARKED_STATES for v in values):
        return circuit, "parked", deadline
    if all(v in CLOSED_STATES for v in values):
        return circuit, "closed", deadline
    return circuit, "unknown", deadline


def age_basis(table: str, body: dict, updated: str):
    """When the cumulative age of this item started.

    Creation fields win; row `updated` is the fallback (last transition).
    Active goals are judged by last progress change, i.e. `updated`.
    """
    if table == "goals":
        return parse_time(updated)
    for field in ("created_at", "first_seen", "at", "timestamp"):
        parsed = parse_time(body.get(field)) if isinstance(body, dict) else None
        if parsed is not None:
            return parsed
    return parse_time(updated)


def deadline_at(table: str, body: dict, updated: str, deadline_hours: float):
    """Explicit expiry in the record wins over the circuit deadline."""
    if isinstance(body, dict):
        for field in ("expiry", "expires_at", "deadline_at", "deadline"):
            parsed = parse_time(body.get(field))
            if parsed is not None:
                return parsed
    basis = age_basis(table, body, updated)
    if basis is None:
        return None
    return basis + timedelta(hours=deadline_hours)


LEDGER_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS {LEDGER_TABLE} (
    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
    table_name TEXT NOT NULL,
    row_id TEXT NOT NULL,
    action TEXT NOT NULL,
    body_hash TEXT,
    circuit TEXT NOT NULL,
    disposition TEXT NOT NULL,
    deadline_at TEXT,
    recorded_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS {LEDGER_TABLE}_row
    ON {LEDGER_TABLE}(table_name, row_id, sequence);
"""


def ledger_entry(table: str, row_id: str, action: str, body_text, recorded_at: str):
    """Build one ledger row tuple. body_text None means deletion."""
    if body_text is None:
        return (table, row_id, action, None, table, "closed", None, recorded_at)
    try:
        body = json.loads(body_text)
    except (TypeError, ValueError):
        body = None
    circuit, disposition, hours = classify(table, body)
    # updated is not known here for backfill-free puts; recorded_at is the
    # transition time, which is the correct age basis fallback.
    due = deadline_at(table, body if isinstance(body, dict) else {}, recorded_at, hours)
    return (table, row_id, action, body_hash(body_text), circuit, disposition,
            due.isoformat() if due else None, recorded_at)


def append_ledger(db, table: str, row_id: str, action: str, body_text, recorded_at: str):
    db.execute(
        f"INSERT INTO {LEDGER_TABLE}"
        "(table_name,row_id,action,body_hash,circuit,disposition,deadline_at,recorded_at)"
        " VALUES (?,?,?,?,?,?,?,?)",
        ledger_entry(table, row_id, action, body_text, recorded_at))


def ensure_ledger(db, recorded_at: str) -> int:
    """Create the ledger and backfill every existing row once.

    Returns the number of backfilled rows. Backfill entries carry the
    row's own `updated` as recorded_at so ages survive migration.
    """
    for statement in LEDGER_SCHEMA.split(";"):
        if statement.strip():
            db.execute(statement)
    existing = db.execute(f"SELECT count(*) FROM {LEDGER_TABLE}").fetchone()[0]
    if existing:
        return 0
    tables = {row[0] for row in db.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    count = 0
    for table in sorted(GENERIC_TABLES & tables):
        rows = db.execute(f"SELECT id, body, updated FROM {table}").fetchall()
        entries = []
        for row_id, body_text, updated in rows:
            entry = list(ledger_entry(table, row_id, "backfill", body_text, updated))
            # Age basis must use the row's real updated, not recorded_at
            # games: recompute deadline with updated as fallback basis.
            try:
                body = json.loads(body_text)
            except (TypeError, ValueError):
                body = {}
            _, _, hours = classify(table, body)
            due = deadline_at(table, body if isinstance(body, dict) else {}, updated, hours)
            entry[6] = due.isoformat() if due else None
            entries.append(tuple(entry))
        db.executemany(
            f"INSERT INTO {LEDGER_TABLE}"
            "(table_name,row_id,action,body_hash,circuit,disposition,deadline_at,recorded_at)"
            " VALUES (?,?,?,?,?,?,?,?)", entries)
        count += len(entries)
    return count


def _audit_db(db, now: datetime) -> dict:
    tables = {row[0] for row in db.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    unknown_tables = sorted(tables - KNOWN_TABLES)
    result = {
        "rules_version": RULES_VERSION,
        "at": now.isoformat(),
        "unknown_tables": unknown_tables,
        "ledger_present": LEDGER_TABLE in tables,
    }
    if LEDGER_TABLE not in tables:
        result.update(conclusion="記録が壊れている",
                      reason="work_ledger テーブルがない（台帳を通っていない）")
        return result

    # Ledger integrity: sequence has no gaps.
    seq_count, seq_min, seq_max = db.execute(
        f"SELECT count(*), min(sequence), max(sequence) FROM {LEDGER_TABLE}").fetchone()
    sequence_gaps = 0
    if seq_count:
        sequence_gaps = (seq_max - seq_min + 1) - seq_count
    result["ledger"] = {"entries": seq_count, "sequence_gaps": sequence_gaps}

    # Latest ledger entry per row.
    latest = {}
    for table_name, row_id, action, digest in db.execute(
            f"SELECT table_name,row_id,action,body_hash FROM {LEDGER_TABLE} "
            "WHERE sequence IN (SELECT max(sequence) FROM " + LEDGER_TABLE +
            " GROUP BY table_name,row_id)"):
        latest[(table_name, row_id)] = (action, digest)

    total_rows = 0
    hash_mismatches = []
    missing_ledger = []
    dispositions = Counter()
    circuits = {}
    overdue = []
    unknown_states = Counter()
    defects = []
    recent_failures = Counter()
    failure_window_start = now - timedelta(minutes=60)
    last_progress = None
    presentations = []

    for table in sorted(GENERIC_TABLES & tables):
        for row_id, body_text, updated in db.execute(
                f"SELECT id, body, updated FROM {table}"):
            total_rows += 1
            entry = latest.get((table, row_id))
            if entry is None or entry[0] == "delete":
                missing_ledger.append(f"{table}:{row_id}")
            elif entry[1] != body_hash(body_text):
                hash_mismatches.append(f"{table}:{row_id}")
            try:
                body = json.loads(body_text)
            except (TypeError, ValueError):
                body = None
            circuit, disposition, hours = classify(table, body)
            dispositions[disposition] += 1
            slot = circuits.setdefault(circuit, Counter())
            slot[disposition] += 1
            slot["total"] += 1
            if disposition == "defect":
                defects.append(f"{table}:{row_id}")
            if disposition == "unknown" and isinstance(body, dict):
                for field in STATE_FIELDS:
                    value = body.get(field)
                    if isinstance(value, str) and value not in OPEN_STATES \
                            and value not in CLOSED_STATES and value not in PARKED_STATES:
                        unknown_states[value] += 1
            if disposition in ("open", "unknown"):
                due = deadline_at(table, body if isinstance(body, dict) else {},
                                  updated, hours)
                if due is None:
                    defects.append(f"{table}:{row_id}:no-deadline-basis")
                elif due < now:
                    overdue.append({
                        "circuit": circuit, "table": table, "row_id": row_id,
                        "disposition": disposition,
                        "deadline_at": due.isoformat(),
                        "overdue_hours": round((now - due).total_seconds() / 3600, 1),
                    })
                    slot["overdue"] += 1
            if circuit == "cognition_stall_receipt" and isinstance(body, dict):
                at = parse_time(body.get("at")) or parse_time(updated)
                kind = body.get("failure_kind")
                if at is not None and at >= failure_window_start and isinstance(kind, str):
                    recent_failures[kind] += 1
            if circuit == "composite_candidate_presentation" \
                    and isinstance(body, dict):
                at = parse_time(body.get("at")) or parse_time(updated)
                count = body.get("count")
                if not isinstance(count, int) \
                        or isinstance(count, bool):
                    count = len(body.get("candidates") or [])
                generated = body.get("generated_count")
                if not isinstance(generated, int) \
                        or isinstance(generated, bool):
                    generated = count
                presentations.append({
                    "at": at, "count": count,
                    "generated_count": generated,
                    "zero_reason": body.get("zero_reason"),
                    "stage": body.get("stage"),
                    "row_id": row_id,
                })
            updated_at = parse_time(updated)
            if updated_at is not None and disposition in ("closed", "record"):
                if last_progress is None or updated_at > last_progress:
                    last_progress = updated_at

    # Ledger rows claiming a live row that no longer exists.
    live = set()
    for table in sorted(GENERIC_TABLES & tables):
        live.update((table, row[0]) for row in db.execute(f"SELECT id FROM {table}"))
    phantom = [f"{t}:{r}" for (t, r), (action, _) in latest.items()
               if action != "delete" and (t, r) not in live]

    overdue.sort(key=lambda item: -item["overdue_hours"])
    repeated_failures = {k: v for k, v in recent_failures.items() if v >= 3}
    # Candidate-presentation entrance: the latest presentation is
    # the last known state of the composite entrance.  Generated
    # zero means generation itself produced nothing (structural
    # closure); generated positive but presented zero repeatedly
    # with nothing presented in the last hour means generated
    # candidates are not reaching the model call.  Either is
    # conclusion material, not a silent record.
    presentations.sort(key=lambda item: (
        item["at"] or datetime.min.replace(tzinfo=timezone.utc),
        item["row_id"]))
    latest_presentation = presentations[-1] if presentations else None
    zero_last_60m = sum(
        1 for item in presentations
        if item["count"] == 0 and item["at"] is not None
        and item["at"] >= failure_window_start)
    nonzero_last_60m = sum(
        1 for item in presentations
        if item["count"] > 0 and item["at"] is not None
        and item["at"] >= failure_window_start)
    entrance_closed = bool(
        latest_presentation
        and latest_presentation["count"] == 0
        and (latest_presentation["generated_count"] == 0
             or (zero_last_60m >= 3 and nonzero_last_60m == 0)))
    candidate_presentation = {
        "presentations": len(presentations),
        "zero_presentations": sum(
            1 for item in presentations if item["count"] == 0),
        "zero_last_60m": zero_last_60m,
        "nonzero_last_60m": nonzero_last_60m,
        "latest_at": (latest_presentation["at"].isoformat()
                      if latest_presentation
                      and latest_presentation["at"] else None),
        "latest_count": (latest_presentation["count"]
                         if latest_presentation else None),
        "latest_generated_count": (
            latest_presentation["generated_count"]
            if latest_presentation else None),
        "latest_zero_reason": (
            latest_presentation["zero_reason"]
            if latest_presentation else None),
        "entrance_closed": entrance_closed,
    }
    result.update(
        total_rows=total_rows,
        dispositions=dict(dispositions),
        circuits={name: dict(counts) for name, counts in sorted(circuits.items())},
        hash_mismatches=hash_mismatches[:20], hash_mismatch_count=len(hash_mismatches),
        missing_ledger=missing_ledger[:20], missing_ledger_count=len(missing_ledger),
        phantom_ledger=phantom[:20], phantom_count=len(phantom),
        defects=defects[:20], defect_count=len(defects),
        unknown_states=dict(unknown_states),
        overdue_count=len(overdue),
        overdue_by_circuit=dict(Counter(item["circuit"] for item in overdue)),
        overdue_oldest=overdue[:10],
        recent_failures_60m=dict(recent_failures),
        repeated_failures_60m=repeated_failures,
        candidate_presentation=candidate_presentation,
        last_progress_at=last_progress.isoformat() if last_progress else None,
        open_count=dispositions.get("open", 0) + dispositions.get("unknown", 0),
    )
    # Conservation: every row counted exactly once.
    result["conservation_ok"] = sum(dispositions.values()) == total_rows

    if unknown_tables or sequence_gaps or hash_mismatches or missing_ledger \
            or phantom or defects or not result["conservation_ok"]:
        result["conclusion"] = "記録が壊れている"
        result["reason"] = (
            f"未知テーブル{len(unknown_tables)} 連番欠番{sequence_gaps} "
            f"ハッシュ不一致{len(hash_mismatches)} 台帳なし{len(missing_ledger)} "
            f"台帳だけ残存{len(phantom)} 形式欠陥{len(defects)}")
    elif overdue or repeated_failures or entrance_closed:
        result["conclusion"] = "止まっている"
        result["reason"] = (
            f"期限超過の未終了{len(overdue)}件"
            f"（{result['overdue_by_circuit']}）、"
            f"直近60分の繰り返し失敗{repeated_failures}")
        if entrance_closed:
            result["reason"] += (
                "、複合候補の入口が閉じている"
                f"（最新提示{candidate_presentation['latest_at']}、"
                f"提示{candidate_presentation['latest_count']}件、"
                "生成"
                f"{candidate_presentation['latest_generated_count']}件、"
                f"理由{candidate_presentation['latest_zero_reason']}、"
                f"直近60分の0件提示{zero_last_60m}回）")
    elif result["open_count"] == 0:
        result["conclusion"] = "仕事がない"
        result["reason"] = "未終了の仕事がない"
    else:
        result["conclusion"] = "動いている"
        result["reason"] = f"未終了{result['open_count']}件、期限超過なし"
    return result


def audit(db_path, now: datetime | None = None, status_path=None) -> dict:
    """Audit one profile DB read-only. Always returns a conclusion."""
    now = now or datetime.now(timezone.utc)
    path = Path(db_path)
    if not path.is_file():
        return {"conclusion": "観測できない", "reason": f"DBがない: {path}",
                "at": now.isoformat(), "rules_version": RULES_VERSION}
    try:
        db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10)
        try:
            result = _audit_db(db, now)
        finally:
            db.close()
    except sqlite3.Error as exc:
        return {"conclusion": "観測できない", "reason": f"DBが読めない: {exc}",
                "at": now.isoformat(), "rules_version": RULES_VERSION}
    result["db_path"] = str(path)
    if status_path is not None:
        result["status_file"] = _status_freshness(Path(status_path), now)
        fresh = result["status_file"]
        if result["conclusion"] in ("動いている", "仕事がない") and not fresh["fresh"]:
            result["conclusion"] = "止まっている"
            result["reason"] += f"／状態ファイルが古い（{fresh['reason']}）"
    return result


def _status_freshness(path: Path, now: datetime) -> dict:
    if not path.is_file():
        return {"fresh": False, "reason": "daily-status.json がない"}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"fresh": False, "reason": f"daily-status.json が読めない: {exc}"}
    at = parse_time(data.get("at"))
    if at is None:
        return {"fresh": False, "reason": "daily-status.json に時刻がない"}
    age_minutes = (now - at).total_seconds() / 60
    return {"fresh": age_minutes <= 10, "at": data.get("at"),
            "age_minutes": round(age_minutes, 1),
            "stage": data.get("stage"), "generation": data.get("generation"),
            "skills": data.get("skills"),
            "reason": f"最終更新から{age_minutes:.1f}分"}


def _synthetic_db(path: Path, rows, ledger=True, direct_write=False,
                  drop_ledger_row=False):
    db = sqlite3.connect(path)
    for table in GENERIC_TABLES:
        db.execute(f"CREATE TABLE {table} (id TEXT PRIMARY KEY, body TEXT NOT NULL, updated TEXT NOT NULL)")
    stamp = "2026-12-27T00:00:00+00:00"
    for table, row_id, body, updated in rows:
        db.execute(f"INSERT INTO {table} VALUES (?,?,?)",
                   (row_id, json.dumps(body, ensure_ascii=False), updated))
    if ledger:
        ensure_ledger(db, stamp)
        if drop_ledger_row:
            db.execute(f"DELETE FROM {LEDGER_TABLE} WHERE sequence="
                       f"(SELECT min(sequence) FROM {LEDGER_TABLE})")
    if direct_write:
        table, row_id, body, updated = rows[0]
        db.execute(f"UPDATE {table} SET body=? WHERE id=?",
                   (json.dumps({**body, "tampered": True}), row_id))
    db.commit()
    db.close()


def self_test() -> dict:
    """Canary: known-answer synthetic DBs. Must pass before trusting audit."""
    now = datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)
    fresh = "2026-12-27T11:50:00+00:00"
    old = "2026-12-25T00:00:00+00:00"
    cases = [
        # (name, rows, kwargs, expected conclusion)
        ("known open within deadline",
         [("operational", "a", {"kind": "signal_candidate", "state": "pending",
                                "created_at": fresh}, fresh)], {}, "動いている"),
        ("known open past deadline",
         [("operational", "a", {"kind": "signal_candidate", "state": "pending",
                                "created_at": old}, old)], {}, "止まっている"),
        ("new name, new state, moving",
         [("operational", "a", {"kind": "foo_review", "state": "frobnicking",
                                "created_at": fresh}, fresh)], {}, "動いている"),
        ("new name, new state, stagnant",
         [("operational", "a", {"kind": "foo_review", "state": "frobnicking",
                                "created_at": old}, old)], {}, "止まっている"),
        ("new name closed",
         [("operational", "a", {"kind": "foo_review", "state": "judged",
                                "created_at": old}, old)], {}, "仕事がない"),
        ("direct write bypassing ledger",
         [("operational", "a", {"kind": "signal_candidate", "state": "pending",
                                "created_at": fresh}, fresh)],
         {"direct_write": True}, "記録が壊れている"),
        ("ledger row deleted (sequence gap)",
         [("operational", "a", {"kind": "signal_candidate", "state": "pending",
                                "created_at": fresh}, fresh),
          ("operational", "b", {"kind": "public_intent", "state": "queued",
                                "at": fresh}, fresh)],
         {"drop_ledger_row": True}, "記録が壊れている"),
        ("no ledger at all",
         [("operational", "a", {"kind": "signal_candidate", "state": "pending",
                                "created_at": fresh}, fresh)],
         {"ledger": False}, "記録が壊れている"),
        # public_intent designed lifetime is 7 days: 2.5 days queued
        # is normal waiting, not stagnation.
        ("public intent within designed lifetime",
         [("operational", "public-intent:a",
           {"kind": "public_intent", "state": "queued", "at": old},
           old)], {}, "動いている"),
        ("public intent past designed lifetime",
         [("operational", "public-intent:a",
           {"kind": "public_intent", "state": "queued",
            "at": "2026-12-19T00:00:00+00:00"},
           "2026-12-19T00:00:00+00:00")], {}, "止まっている"),
        ("public intent parked for boundary judgement",
         [("operational", "public-intent:a",
           {"kind": "public_intent", "state": "parked", "at": old},
           old)], {}, "仕事がない"),
        ("public intent exhausted is closed",
         [("operational", "public-intent:a",
           {"kind": "public_intent", "state": "exhausted", "at": old},
           old)], {}, "仕事がない"),
        ("public intent orphaned is closed",
         [("operational", "public-intent:a",
           {"kind": "public_intent", "state": "orphaned", "at": old},
           old)], {}, "仕事がない"),
        # Candidate entrance: latest presentation generated zero
        # is a closed entrance, even with no overdue work.
        ("candidate presentation generated zero",
         [("operational", "composite-presentation:a",
           {"kind": "composite_candidate_presentation",
            "at": fresh, "count": 0, "generated_count": 0,
            "zero": True, "zero_reason": "no_candidates_generated",
            "candidates": []}, fresh)], {}, "止まっている"),
        # A later nonzero presentation reopens the entrance.
        ("candidate presentation reopened",
         [("operational", "composite-presentation:a",
           {"kind": "composite_candidate_presentation",
            "at": old, "count": 0, "generated_count": 0,
            "zero": True, "zero_reason": "no_candidates_generated",
            "candidates": []}, old),
          ("operational", "composite-presentation:b",
           {"kind": "composite_candidate_presentation",
            "at": fresh, "count": 2, "generated_count": 2,
            "zero": False, "zero_reason": None,
            "candidates": [{"form_acts": ["missing", "compare"]},
                           {"form_acts": ["claims", "missing"]}]},
           fresh)], {}, "仕事がない"),
        # One budget omission is recorded but is not by itself a
        # structural closure.
        ("candidate presentation one budget omission",
         [("operational", "composite-presentation:a",
           {"kind": "composite_candidate_presentation",
            "at": fresh, "count": 0, "generated_count": 3,
            "zero": True,
            "zero_reason":
                "candidates_omitted_before_presentation",
            "candidates": []}, fresh)], {}, "仕事がない"),
    ]
    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        for index, (name, rows, kwargs, expected) in enumerate(cases):
            path = Path(tmp) / f"case{index}.db"
            _synthetic_db(path, rows, **kwargs)
            got = audit(path, now=now)["conclusion"]
            if got != expected:
                failures.append({"case": name, "expected": expected, "got": got})
    return {"ok": not failures, "cases": len(cases), "failures": failures}


def audit_with_self_test(db_path, now=None, status_path=None) -> dict:
    """Watch entry point: self-test first; never conclude from a broken ruler."""
    test = self_test()
    if not test["ok"]:
        return {"conclusion": "確認手段が壊れている",
                "reason": f"自己試験に落ちた: {test['failures']}",
                "self_test": test, "rules_version": RULES_VERSION,
                "at": (now or datetime.now(timezone.utc)).isoformat()}
    result = audit(db_path, now=now, status_path=status_path)
    result["self_test"] = test
    return result
