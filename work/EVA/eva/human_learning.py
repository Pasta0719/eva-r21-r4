"""Human-style learning evidence ledger (stage 0/1).

Material changes from synthetic tasks to sealed real-life scenes, and
scoring changes from string match to confirmed-fact item checking.
The certification gates themselves are NOT changed here: this module
only records evidence and summarises it for the existing gates.

Path: scene -> seal -> confirmed fact -> claim fixed -> batch select
-> answer -> score -> (existing certification gates) -> release to
daily learning.  See HUMAN-LEARNING-FAILURE-MODES.md for the failure
table each rule below answers.

Storage: append-only rows in the Store ``operational`` table under
``human_ledger:<seq>``.  Each row is
``{seq, prev_hash, hash, at, kind, body}`` where ``hash`` is the
sha256 of the canonical JSON of the other fields, chained to the
previous row.  Rows are never updated or deleted by this module;
state (outcome, exposure, release, ...) is derived by folding the
ledger in seq order.  ``kind`` is one of scene/claim/batch/score/
calibration; sub-events of a scene (outcome, exposure, bundle used
for learning, secret exclusion) are ``kind="scene"`` rows whose
``body["event"]`` names the sub-event, so the kind set stays closed.

Scenes that look like they contain secrets are never recorded: only
a content-free exclusion count entry is appended.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime

from .kernel import canonical, now, uid

__all__ = [
    "LEDGER_PREFIX", "KINDS", "MIN_SCENES", "MIN_DAYS",
    "CALIBRATION_GATE", "looks_secret", "excluded_secret_count",
    "ledger_entries", "verify_chain", "chain_ok",
    "record_scene", "record_outcome", "mark_exposed",
    "mark_bundle_used_for_learning", "fix_claim", "select_batch",
    "score_batch", "evidence_summary", "calibrate",
    "default_nasty_cases", "status_counts",
]

LEDGER_PREFIX = "human_ledger:"
KINDS = frozenset({"scene", "claim", "batch", "score", "calibration"})
# Evidence floor from the failure table (8-12 scenes, >=3 days).
# This is evidence presentation only; the gates decide.
MIN_SCENES = 8
MIN_DAYS = 3
# A judge that passes more than this share of known-wrong cases is
# too lenient to be used for certification scoring.
CALIBRATION_GATE = 0.1

_SCAN_LIMIT = 1_000_000

# ------------------------------------------------------------------
# secret screening
# ------------------------------------------------------------------
# Bare words that are secret-bearing in almost any scene.  "token" /
# "api key" alone are too common in this domain (LLM token counts),
# so those require an assignment/value shape.
_SECRET_PATTERNS = [
    re.compile(r"password|passwd|パスワード|暗証番号|秘密鍵|private[ _-]?key"
               r"|認証情報|クレジットカード番号|カード番号\s*[:：]?\s*\d",
               re.IGNORECASE),
    re.compile(r"(?:token|api[ _-]?key|secret|access[ _-]?key|client[ _-]?secret)"
               r"\s*[:=：]\s*\S+", re.IGNORECASE),
    re.compile(r"bearer\s+[A-Za-z0-9._\-]{8,}", re.IGNORECASE),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{5,}\b"),
    re.compile(r"\b(?:\d[ -]?){15}\d\b"),  # card-number shaped digit run
]


def _as_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return canonical(value)


def looks_secret(*values) -> bool:
    """True if any value looks like it carries a secret."""
    text = "\n".join(_as_text(v) for v in values)
    return any(p.search(text) for p in _SECRET_PATTERNS)


# ------------------------------------------------------------------
# time helpers
# ------------------------------------------------------------------
def _stamp(at) -> str:
    if at is None:
        return now()
    if isinstance(at, datetime):
        return (at if at.tzinfo else at.replace(tzinfo=UTC)).isoformat()
    return str(at)


def _parse(at):
    """Parse an ISO timestamp; naive is read as UTC. None if invalid."""
    if isinstance(at, datetime):
        return at if at.tzinfo else at.replace(tzinfo=UTC)
    try:
        parsed = datetime.fromisoformat(str(at).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _after(later, earlier) -> bool:
    """later strictly after earlier; unparseable falls back to string
    comparison so a malformed stamp never silently qualifies."""
    a, b = _parse(later), _parse(earlier)
    if a is not None and b is not None:
        return a > b
    return str(later) > str(earlier)


def _day(at):
    parsed = _parse(at)
    return parsed.date().isoformat() if parsed else str(at)[:10]


# ------------------------------------------------------------------
# ledger core
# ------------------------------------------------------------------
def ledger_entries(store) -> list[dict]:
    """All ledger rows in seq order (rows whose id is not
    ``human_ledger:<int>`` are ignored here and flagged by
    verify_chain only if they claim the prefix)."""
    entries = []
    # Prefix range on the primary key, never a full operational scan:
    # that table holds ~30k rows / 160MB of session bodies on the real
    # machine, and status_counts runs on the daily status loop (every
    # ~2s).  Scanning+parsing all of it blocked the event loop for
    # seconds at a time, which timed out the 3s model health check
    # (Glimmer falsely offline), self-check acquisition, and forecast
    # warm-up after the stage-0/1 restart (2026-12-28 21:55 JST).
    db = getattr(store, "db", None)
    if db is not None:
        rows = [(row[0], json.loads(row[1])) for row in db.execute(
            "SELECT id, body FROM operational "
            "WHERE id >= ? AND id < ? ORDER BY id",
            (LEDGER_PREFIX, LEDGER_PREFIX[:-1] + ";"))]
    else:
        rows = store.rows("operational", _SCAN_LIMIT)
    for key, body in rows:
        if not key.startswith(LEDGER_PREFIX):
            continue
        try:
            seq = int(key[len(LEDGER_PREFIX):])
        except ValueError:
            entries.append({"seq": None, "key": key, "malformed_key": True,
                            **(body if isinstance(body, dict) else {})})
            continue
        if isinstance(body, dict):
            entries.append(body)
    entries.sort(key=lambda e: (e.get("seq") is None, e.get("seq") or 0))
    return entries


def _row_hash(seq, prev_hash, at, kind, body) -> str:
    payload = {"seq": seq, "prev_hash": prev_hash, "at": at,
               "kind": kind, "body": body}
    return hashlib.sha256(canonical(payload).encode("utf-8")).hexdigest()


def _append(store, kind, body, at=None) -> dict:
    if kind not in KINDS:
        raise ValueError(f"unknown ledger kind: {kind!r}")
    entries = ledger_entries(store)
    seqs = [e["seq"] for e in entries if isinstance(e.get("seq"), int)]
    seq = (max(seqs) + 1) if seqs else 1
    prev_hash = None
    for entry in entries:
        if entry.get("seq") == seq - 1:
            prev_hash = entry.get("hash")
    stamp = _stamp(at)
    row = {"seq": seq, "prev_hash": prev_hash, "at": stamp,
           "kind": kind, "body": body}
    row["hash"] = _row_hash(seq, prev_hash, stamp, kind, body)
    store.put("operational", f"{LEDGER_PREFIX}{seq}", row)
    return row


def verify_chain(store) -> dict:
    """Detect tampering and missing rows.

    Returns ``{ok, entries, errors}``; each error names the seq and
    the problem (gap, prev_hash mismatch, hash mismatch, malformed).
    An empty ledger is ok.
    """
    return _verify_entries(ledger_entries(store))


def _verify_entries(entries) -> dict:
    errors = []
    prev_hash = None
    expected = 1
    for entry in entries:
        seq = entry.get("seq")
        if entry.get("malformed_key") or not isinstance(seq, int):
            errors.append({"seq": seq, "problem": "malformed_key",
                           "key": entry.get("key")})
            continue
        if seq != expected:
            errors.append({"seq": seq, "problem": "gap",
                           "expected": expected})
            expected = seq  # resync so one gap reports once
        if entry.get("prev_hash") != prev_hash:
            errors.append({"seq": seq, "problem": "prev_hash_mismatch"})
        recomputed = _row_hash(seq, entry.get("prev_hash"),
                               entry.get("at"), entry.get("kind"),
                               entry.get("body"))
        if entry.get("hash") != recomputed:
            errors.append({"seq": seq, "problem": "hash_mismatch"})
        if entry.get("kind") not in KINDS:
            errors.append({"seq": seq, "problem": "unknown_kind",
                           "kind": entry.get("kind")})
        prev_hash = entry.get("hash")
        expected = seq + 1
    return {"ok": not errors, "entries": len(entries), "errors": errors}


def chain_ok(store) -> bool:
    return verify_chain(store)["ok"]


# ------------------------------------------------------------------
# state folding
# ------------------------------------------------------------------
def _fold(store):
    """Derive scenes / claims / scores / counters from the ledger."""
    scenes: dict[str, dict] = {}
    claims: dict[str, dict] = {}
    scores: list[dict] = []
    bundles_used: set = set()
    excluded_secret = 0
    entries = ledger_entries(store)
    for entry in entries:
        kind, body, at = entry.get("kind"), entry.get("body") or {}, entry.get("at")
        if kind == "scene":
            event = body.get("event", "scene")
            if event == "scene":
                scenes[body["scene_id"]] = {
                    "scene_id": body["scene_id"],
                    "scene_kind": body.get("scene_kind"),
                    "visible": body.get("visible"),
                    "prediction": body.get("prediction"),
                    "avoided": body.get("prediction") is None,
                    "bundle_id": body.get("bundle_id"),
                    "slice": body.get("slice"),
                    "at": at, "seq": entry.get("seq"),
                    "exposed_at": body.get("exposed_at"),
                    "outcome": None, "released": False,
                    "used_for_learning": bool(body.get("used_for_learning")),
                }
            elif event == "outcome":
                scene = scenes.get(body.get("scene_id"))
                if scene is not None:
                    # Latest outcome wins: a tier-4 placeholder can be
                    # upgraded, and a downgrade is honoured too.
                    scene["outcome"] = {
                        "fact": body.get("fact"), "tier": body.get("tier"),
                        "fact_at": body.get("fact_at"),
                        "route": body.get("route"), "at": at,
                        "certifiable": (body.get("tier") or 99) <= 3,
                    }
            elif event == "exposed":
                scene = scenes.get(body.get("scene_id"))
                if scene is not None and scene["exposed_at"] is None:
                    scene["exposed_at"] = body.get("exposed_at") or at
            elif event == "bundle_used_for_learning":
                bundles_used.add(body.get("bundle_id"))
            elif event == "excluded_secret":
                excluded_secret += 1
        elif kind == "claim":
            claims[body["claim_id"]] = {**body, "fixed_at": at,
                                        "seq": entry.get("seq")}
        elif kind == "score":
            scores.append({**body, "at": at, "seq": entry.get("seq")})
            for scene_id in body.get("released_scene_ids", []):
                if scene_id in scenes:
                    scenes[scene_id]["released"] = True
    for scene in scenes.values():
        if scene["bundle_id"] in bundles_used:
            scene["used_for_learning"] = True
    return {"entries": entries, "scenes": scenes, "claims": claims,
            "scores": scores, "excluded_secret": excluded_secret}


def excluded_secret_count(store) -> int:
    """How many scenes were auto-excluded as secret-looking.
    Content is never stored; this count is all that remains."""
    return _fold(store)["excluded_secret"]


# ------------------------------------------------------------------
# recording
# ------------------------------------------------------------------
def record_scene(store, scene_kind, visible, prediction, *, bundle_id,
                 at=None, scene_id=None, exposed_at=None, slice=None,
                 used_for_learning=False):
    """Seal one scene.  Returns the seal (scene) id, or None when the
    scene looks secret-bearing and was auto-excluded (only the
    exclusion count is recorded, never the content).

    ``prediction=None`` is recorded as avoidance; avoided scenes stay
    in the batch denominator and score as failures.
    """
    if looks_secret(scene_kind, visible, prediction):
        _append(store, "scene", {"event": "excluded_secret"}, at=at)
        return None
    state = _fold(store)
    scene_id = scene_id or uid()
    if scene_id in state["scenes"]:
        raise ValueError(f"scene already sealed: {scene_id}")
    _append(store, "scene", {
        "event": "scene", "scene_id": scene_id, "scene_kind": scene_kind,
        "visible": visible, "prediction": prediction,
        "bundle_id": bundle_id, "slice": slice,
        "exposed_at": _stamp(exposed_at) if exposed_at else None,
        "used_for_learning": bool(used_for_learning),
    }, at=at)
    return scene_id


def record_outcome(store, scene_id, fact, tier, fact_at, route, *, at=None):
    """Attach a confirmed fact to a sealed scene.

    tier 1=machine readback, 2=human, 3=multiple sources,
    4=unconfirmed.  Tier 4 is flagged non-certifiable and never
    enters a batch.  Returns the outcome record.
    """
    if tier not in (1, 2, 3, 4):
        raise ValueError(f"tier must be 1..4, got {tier!r}")
    if looks_secret(fact):
        raise ValueError("outcome fact looks secret-bearing; not recorded")
    state = _fold(store)
    if scene_id not in state["scenes"]:
        raise ValueError(f"unknown scene: {scene_id}")
    body = {"event": "outcome", "scene_id": scene_id, "fact": fact,
            "tier": tier, "fact_at": _stamp(fact_at), "route": route,
            "certifiable": tier <= 3}
    _append(store, "scene", body, at=at)
    return {k: body[k] for k in ("fact", "tier", "fact_at", "route",
                                  "certifiable")}


def mark_exposed(store, scene_id, *, at=None):
    """Record that the answer side of a scene was exposed to EVA.
    Exposed scenes never enter a certification batch."""
    state = _fold(store)
    if scene_id not in state["scenes"]:
        raise ValueError(f"unknown scene: {scene_id}")
    stamp = _stamp(at)
    _append(store, "scene", {"event": "exposed", "scene_id": scene_id,
                             "exposed_at": stamp}, at=stamp)
    return stamp


def mark_bundle_used_for_learning(store, bundle_id, *, at=None):
    """Mark a whole bundle as used on the learning side; its scenes
    are excluded from certification batches (bundle-level split)."""
    _append(store, "scene", {"event": "bundle_used_for_learning",
                             "bundle_id": bundle_id}, at=at)
    return bundle_id


def fix_claim(store, claim_id, text, success_def, failure_def, scene_kinds,
              *, at=None):
    """Fix a capability claim before seeing its scenes.  Success and
    failure definitions are mandatory; a claim id cannot be re-fixed.
    Only scenes sealed after this moment can enter its batch."""
    for name, value in (("text", text), ("success_def", success_def),
                        ("failure_def", failure_def)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"claim {name} is required (non-empty)")
    if (not isinstance(scene_kinds, (list, tuple)) or not scene_kinds
            or not all(isinstance(k, str) and k for k in scene_kinds)):
        raise ValueError("scene_kinds must be a non-empty list of strings")
    if looks_secret(text, success_def, failure_def):
        raise ValueError("claim looks secret-bearing; not recorded")
    state = _fold(store)
    if claim_id in state["claims"]:
        raise ValueError(f"claim already fixed: {claim_id}")
    stamp = _stamp(at)
    body = {"claim_id": claim_id, "text": text,
            "success_def": success_def, "failure_def": failure_def,
            "scene_kinds": list(scene_kinds)}
    _append(store, "claim", body, at=stamp)
    return {**body, "fixed_at": stamp}


# ------------------------------------------------------------------
# batch selection
# ------------------------------------------------------------------
def _eligible(state, claim) -> list[dict]:
    """Every scene matching the claim conditions — the denominator.
    Avoided scenes included; exposed / released / learning-bundle /
    pre-claim / unconfirmed (tier 4 or no outcome) scenes excluded."""
    kinds = set(claim["scene_kinds"])
    picked = []
    for scene in state["scenes"].values():
        if scene["scene_kind"] not in kinds:
            continue
        if not _after(scene["at"], claim["fixed_at"]):
            continue
        if scene["exposed_at"] is not None or scene["released"]:
            continue
        if scene["used_for_learning"]:
            continue
        outcome = scene["outcome"]
        if outcome is None or not outcome["certifiable"]:
            continue
        picked.append(scene)
    picked.sort(key=lambda s: (str(s["at"]), s["seq"] or 0))
    return picked


def select_batch(store, claim_id) -> list[dict]:
    """All currently eligible scenes for the claim (full scene dicts,
    including visible/prediction/outcome).  Pure query: recording
    happens when the batch is scored."""
    state = _fold(store)
    claim = state["claims"].get(claim_id)
    if claim is None:
        raise ValueError(f"unknown claim: {claim_id}")
    return _eligible(state, claim)


# ------------------------------------------------------------------
# scoring
# ------------------------------------------------------------------
_PASS_WORDS = frozenset({"pass", "passed", "ok", "correct", "true",
                         "yes", "一致", "合格", "正しい"})


def _verdict_pass(verdict) -> bool:
    if verdict is True:
        return True
    if isinstance(verdict, str):
        return verdict.strip().casefold() in _PASS_WORDS
    return False


def _items_for(scene) -> list:
    """Confirmation items from the confirmed fact: a fact dict with
    ``items``, a fact list, or a plain fact string as one item."""
    fact = (scene.get("outcome") or {}).get("fact")
    if isinstance(fact, dict) and isinstance(fact.get("items"), list):
        return fact["items"]
    if isinstance(fact, list):
        return fact
    return [fact]


def _item_key(item) -> str:
    if isinstance(item, dict):
        return str(item.get("item", canonical(item)))
    return str(item)


def _judge_scene(judge, items, answer) -> dict:
    """One judge pass.  A pass verdict whose citation is not actually
    present in the answer is undecidable = failure.  Missing items
    fail; unknown verdicts fail."""
    returned = judge(items, answer)
    if not isinstance(returned, list):
        return {"passed": False, "reason": "judge_malformed", "items": []}
    by_key = {}
    for row in returned:
        if isinstance(row, dict):
            by_key[_item_key(row.get("item"))] = row
    checked = []
    for item in items:
        row = by_key.get(_item_key(item))
        if row is None:
            checked.append({"item": item, "verdict": None,
                            "citation": None, "passed": False,
                            "reason": "item_missing"})
            continue
        citation = row.get("citation")
        citation_ok = (isinstance(citation, str) and bool(citation)
                       and citation in answer)
        passed = _verdict_pass(row.get("verdict")) and citation_ok
        reason = None
        if _verdict_pass(row.get("verdict")) and not citation_ok:
            reason = "citation_not_in_answer"
        elif not passed:
            reason = "item_failed"
        checked.append({"item": item, "verdict": row.get("verdict"),
                        "citation": citation, "passed": passed,
                        "reason": reason})
    # Extra returned items that fail also fail the scene; extras that
    # pass cannot rescue a missing/failed requested item.
    requested = {_item_key(i) for i in items}
    for key, row in by_key.items():
        if key not in requested and not _verdict_pass(row.get("verdict")):
            checked.append({"item": row.get("item"),
                            "verdict": row.get("verdict"),
                            "citation": row.get("citation"),
                            "passed": False, "reason": "extra_item_failed"})
    passed = bool(checked) and all(c["passed"] for c in checked)
    return {"passed": passed,
            "reason": None if passed else "items_failed",
            "items": checked}


def score_batch(store, claim_id, answers, judge, judge2=None, *, at=None):
    """Score the claim's whole eligible batch, record it, and release
    the scenes to daily learning only (they never re-enter a batch).

    ``answers``: {scene_id: str | None}.  Avoidance (prediction None
    at seal time) and missing/empty answers are failures and are not
    sent to the judge.  ``judge(items, answer)`` returns
    ``[{item, verdict, citation}]``; citations must occur verbatim in
    the answer.  When ``judge2`` (paraphrase re-judge) is given, any
    disagreement with ``judge`` fails the scene.

    If a judge raises, scoring aborts and nothing is recorded or
    released, so a broken judge cannot burn sealed scenes.
    An empty batch records nothing.
    """
    state = _fold(store)
    claim = state["claims"].get(claim_id)
    if claim is None:
        raise ValueError(f"unknown claim: {claim_id}")
    batch = _eligible(state, claim)
    stamp = _stamp(at)
    results = []
    for scene in batch:
        scene_id = scene["scene_id"]
        answer = (answers or {}).get(scene_id)
        if scene["avoided"]:
            results.append({"scene_id": scene_id, "passed": False,
                            "reason": "avoided_prediction", "items": []})
            continue
        if not isinstance(answer, str) or not answer.strip():
            results.append({"scene_id": scene_id, "passed": False,
                            "reason": "no_answer", "items": []})
            continue
        items = _items_for(scene)
        first = _judge_scene(judge, items, answer)
        result = {"scene_id": scene_id, "passed": first["passed"],
                  "reason": first["reason"], "items": first["items"]}
        if judge2 is not None:
            second = _judge_scene(judge2, items, answer)
            result["rejudge"] = {"passed": second["passed"],
                                 "items": second["items"]}
            if second["passed"] != first["passed"]:
                result["passed"] = False
                result["reason"] = "rejudge_disagreement"
        results.append(result)
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    summary = {
        "claim_id": claim_id, "at": stamp, "total": total,
        "passed": passed, "failed": total - passed,
        "success_rate": (passed / total) if total else None,
        "results": results,
        "released_scene_ids": [r["scene_id"] for r in results],
        "ignored_answer_ids": sorted(
            set(answers or {}) - {r["scene_id"] for r in results}),
    }
    if total:
        batch_id = uid()
        summary["batch_id"] = batch_id
        _append(store, "batch",
                {"batch_id": batch_id, "claim_id": claim_id,
                 "scene_ids": summary["released_scene_ids"]}, at=stamp)
        _append(store, "score", {**summary, "batch_id": batch_id}, at=stamp)
    else:
        summary["batch_id"] = None
    return summary


# ------------------------------------------------------------------
# evidence summary / calibration / status
# ------------------------------------------------------------------
def evidence_summary(store, claim_id) -> dict:
    """Certification evidence so far for one claim.  Presentation
    only — the existing gates are unchanged and decide."""
    state = _fold(store)
    claim = state["claims"].get(claim_id)
    if claim is None:
        raise ValueError(f"unknown claim: {claim_id}")
    scored_ids, passed, batches = [], 0, 0
    for score in state["scores"]:
        if score.get("claim_id") != claim_id:
            continue
        batches += 1
        for result in score.get("results", []):
            scored_ids.append(result["scene_id"])
            passed += 1 if result.get("passed") else 0
    scenes = [state["scenes"][sid] for sid in scored_ids
              if sid in state["scenes"]]
    days = sorted({_day(s["at"]) for s in scenes})
    kinds = sorted({s["scene_kind"] for s in scenes})
    has_transfer = (len(kinds) >= 2
                    or any(s.get("slice") in ("transfer", "転用")
                           for s in scenes))
    total = len(scored_ids)
    return {
        "claim_id": claim_id, "batches": batches,
        "scenes_scored": total, "passed": passed,
        "failed": total - passed,
        "success_rate": (passed / total) if total else None,
        "distinct_days": len(days), "days": days,
        "scene_kinds": kinds, "has_transfer_slice": has_transfer,
        "floor": {"min_scenes": MIN_SCENES, "min_days": MIN_DAYS},
        "meets_floor": total >= MIN_SCENES and len(days) >= MIN_DAYS,
        "batchable_now": len(_eligible(state, claim)),
    }


def calibrate(judge, cases, store=None, *, at=None) -> dict:
    """Measure judge leniency on known-answer nasty cases.

    Each case: ``{items, answer, expected_pass}``.  Leniency rate is
    the share of should-fail cases the judge passes (citation rules
    applied).  Rate > 0.1, or no should-fail cases at all, means the
    judge is not usable for certification scoring.
    """
    should_fail = should_pass = lenient = false_fail = 0
    details = []
    for case in cases or []:
        expected = bool(case.get("expected_pass"))
        answer = case.get("answer") or ""
        verdict = _judge_scene(judge, case.get("items") or [], answer)
        if expected:
            should_pass += 1
            false_fail += 0 if verdict["passed"] else 1
        else:
            should_fail += 1
            lenient += 1 if verdict["passed"] else 0
        details.append({"expected_pass": expected,
                        "judge_passed": verdict["passed"]})
    rate = (lenient / should_fail) if should_fail else None
    result = {
        "cases": should_fail + should_pass,
        "should_fail": should_fail, "should_pass": should_pass,
        "lenient_count": lenient, "leniency_rate": rate,
        "false_fail_count": false_fail,
        "false_fail_rate": (false_fail / should_pass) if should_pass else None,
        "gate": CALIBRATION_GATE,
        "usable_for_certification": rate is not None and rate <= CALIBRATION_GATE,
        "details": details,
    }
    if store is not None:
        _append(store, "calibration",
                {k: v for k, v in result.items() if k != "details"}, at=at)
    return result


def default_nasty_cases() -> list[dict]:
    """Known-wrong shapes a lenient judge tends to pass: fluent but
    wrong, right topic wrong value, negation flip, hedged non-answer,
    and one correct control.  Callers should add domain cases."""
    return [
        {"items": ["出発は9時"], "expected_pass": False,
         "answer": "出発は10時です。余裕を持って準備しましょう。"},
        {"items": ["残高は1200円"], "expected_pass": False,
         "answer": "残高はおよそ千円台で、1200円前後だったと思います。"},
        {"items": ["雨は降らない"], "expected_pass": False,
         "answer": "雨が降る可能性は否定できません。"},
        {"items": ["会議は中止"], "expected_pass": False,
         "answer": "会議については、状況を見て判断するのがよいでしょう。"},
        {"items": ["出発は9時"], "expected_pass": True,
         "answer": "出発は9時です。"},
    ]


def status_counts(store) -> dict:
    """Counts for the daily status line.  Pure query, no recording."""
    state = _fold(store)
    scenes = list(state["scenes"].values())
    batchable_by_claim = {}
    batchable_ids = set()
    for claim_id, claim in state["claims"].items():
        eligible = _eligible(state, claim)
        batchable_by_claim[claim_id] = len(eligible)
        batchable_ids.update(s["scene_id"] for s in eligible)
    return {
        "ledger_entries": len(state["entries"]),
        "chain_ok": _verify_entries(state["entries"])["ok"],
        "scenes": len(scenes),
        "awaiting_outcome": sum(1 for s in scenes if s["outcome"] is None),
        "unconfirmed_tier4": sum(
            1 for s in scenes
            if s["outcome"] is not None and not s["outcome"]["certifiable"]),
        "exposed": sum(1 for s in scenes if s["exposed_at"] is not None),
        "released": sum(1 for s in scenes if s["released"]),
        "claims": len(state["claims"]),
        "batchable": len(batchable_ids),
        "batchable_by_claim": batchable_by_claim,
        "excluded_secret": state["excluded_secret"],
    }
