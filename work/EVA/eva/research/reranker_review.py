"""EVA's judgement queue for boundary-band material (dedicated lane).

The reranker holds boundary rows (topic close, confidence low)
instead of filling the intent or discarding them.  Only EVA's
verdict, given after reading the material with a citation bound to
it, decides: ``relevant`` fills the intent, ``unrelated`` closes
the review and the intent keeps searching.  The mechanism never
decides the conclusion itself; the score only ranks candidates.

Why a dedicated lane: reviews used to ride the ordinary
research_followup event queue, where they sat behind ~1746 unseen
records (oldest-first admission, a ready-session cap, and policy
dispatch that could pass them over), so none was ever presented.
Review records now ARE the queue.  ``next_batch`` reads them
directly (SQL by kind/state, no recent-N window), admission in
eva.cognition.session takes one batch per intent ahead of the
ordinary supply regardless of the ready backlog, and no
research_followup event is emitted for a review.  Dialogue is a
separate path and is never blocked by this lane; a batch is one
light inference (intent + excerpts + verdict fields only).

Bounds, all visible in ``status``:
* at most MAX_PENDING reviews presented-waiting at once, at most
  MAX_PER_INTENT of them for one intent (its highest scores);
* further candidates wait as overflow (at most
  MAX_OVERFLOW_PER_INTENT per intent) and are promoted in score
  order when a slot frees -- judged, expired, or superseded;
* a pending review expires after TTL_SECONDS (24h) without
  filling; overflow expires on the same clock from arrival, and
  promotion starts a fresh presentation deadline;
* while any review for an intent is pending or overflow, that
  intent is withheld from the public search queue (see
  ``blocked_intent_ids`` / daily.harvest), so searching does not
  pile more boundary rows onto an unjudged intent;
* a verdict form that is missing, malformed, or whose citation
  does not bind to the presented excerpt is returned with a
  reason (``reject_verdict``) and re-presented, up to
  MAX_PRESENTATIONS times, then expires unfilled -- never a
  silent drop and never a fill.
"""
from __future__ import annotations

import json
import time

from ..kernel import CognitiveEvent, digest, now
from . import reranker

PREFIX = "reranker-review:"
SEED_TABLE = "reranker_review"
MAX_PENDING = 8
MAX_PER_INTENT = 2
MAX_OVERFLOW_PER_INTENT = 2
MAX_PER_BATCH = 5
MAX_PRESENTATIONS = 3
TTL_SECONDS = 24 * 3600

_WAITING = ("pending", "overflow")


def review_id(intent_id, source_id):
    return digest(["reranker-review/1", intent_id, source_id])


def _records(store, states=None):
    """Direct search of review records; no recent-N window.

    The old ``store.rows("operational", 400)`` scan lost reviews
    once 400 newer operational rows existed -- exactly the state
    a busy profile is in.  This queries by key prefix and kind.
    """
    query = ("SELECT id, body FROM operational "
             "WHERE id LIKE ? AND json_extract(body,'$.kind')=?")
    params = [PREFIX + "%", "reranker_review"]
    if states:
        query += (" AND json_extract(body,'$.state') IN (%s)"
                  % ",".join("?" * len(states)))
        params += list(states)
    out = []
    for row in store.db.execute(query, params):
        try:
            body = json.loads(row["body"])
        except (TypeError, ValueError):
            continue
        if isinstance(body, dict):
            out.append((row["id"], body))
    return out


def _score(row):
    score = row.get("score")
    return score if isinstance(score, (int, float)) \
        and not isinstance(score, bool) else -1.0


def _ranked(records):
    """Highest score first; arrival order breaks ties."""
    return sorted(records,
                  key=lambda pair: (-_score(pair[1]),
                                    float(pair[1].get("created_at")
                                          or 0), pair[0]))


def pending(store, *, now_ts=None):
    now_ts = time.time() if now_ts is None else now_ts
    return _ranked([(key, row) for key, row in
                    _records(store, ("pending",))
                    if float(row.get("expires_at") or 0) > now_ts])


def blocked_intent_ids(store, *, now_ts=None):
    """Intents with an unjudged boundary candidate.

    While EVA has not judged, re-searching the same intent only
    manufactures more boundary rows; the intent is withheld from
    the search queue until the verdict (or expiry) lands.
    """
    now_ts = time.time() if now_ts is None else now_ts
    return {row["intent_id"] for _key, row in _records(store, _WAITING)
            if row.get("intent_id")
            and float(row.get("expires_at") or 0) > now_ts}


def _intent_filled(store, intent_id):
    record = store.get("operational", "public-intent:" + str(intent_id),
                       {})
    return record.get("state") == "filled"


def expire(store, *, now_ts=None):
    """Close timed-out reviews without filling; return their ids.

    Overflow past its arrival deadline expires too, and waiting
    reviews for an intent that filled by another route close as
    superseded.  Freed slots promote overflow in score order.
    """
    now_ts = time.time() if now_ts is None else now_ts
    closed = []
    for key, row in _records(store, _WAITING):
        if float(row.get("expires_at") or 0) <= now_ts:
            state, reason = "expired", "review_timeout_no_fill"
        elif _intent_filled(store, row.get("intent_id")):
            state, reason = "superseded", "intent_filled_elsewhere"
        else:
            continue
        store.put("operational", key, {
            **row, "state": state, "at": now(), "verdict": None,
            "verdict_reason": reason})
        closed.append(key.removeprefix(PREFIX))
    if closed:
        promote(store, now_ts=now_ts)
    return closed


def promote(store, *, now_ts=None):
    """Move overflow into free pending slots, highest score first.

    Per-intent caps apply on promotion too, so one intent cannot
    occupy the whole lane through its reserve.  Returns promoted
    review ids.
    """
    now_ts = time.time() if now_ts is None else now_ts
    waiting = _records(store, _WAITING)
    live = [(key, row) for key, row in waiting
            if float(row.get("expires_at") or 0) > now_ts
            and not _intent_filled(store, row.get("intent_id"))]
    slots = MAX_PENDING - sum(1 for _k, row in live
                              if row.get("state") == "pending")
    if slots <= 0:
        return []
    per_intent = {}
    for _key, row in live:
        if row.get("state") == "pending":
            per_intent[row.get("intent_id")] = \
                per_intent.get(row.get("intent_id"), 0) + 1
    promoted = []
    for key, row in _ranked([(k, r) for k, r in live
                             if r.get("state") == "overflow"]):
        if slots <= 0:
            break
        if per_intent.get(row.get("intent_id"), 0) >= MAX_PER_INTENT:
            continue
        store.put("operational", key, {
            **row, "state": "pending", "at": now(),
            "promoted_at": now_ts,
            "expires_at": now_ts + TTL_SECONDS})
        per_intent[row.get("intent_id")] = \
            per_intent.get(row.get("intent_id"), 0) + 1
        slots -= 1
        promoted.append(key.removeprefix(PREFIX))
    return promoted


def queue(store, *, intent_id, intent_origin, question, target, gap,
          goal, rows, query="", now_ts=None):
    """Queue boundary rows for EVA; rows are (source_id, row).

    Candidates are taken highest-score first (not arrival order,
    which let low scores occupy the lane).  At most
    MAX_PER_INTENT wait pending for this intent and at most
    MAX_OVERFLOW_PER_INTENT more wait as reserve; anything beyond
    that is not recorded as waiting (the material itself stays
    accumulated detached, and a later search may surface it again
    as the next candidate).  Returns (queued_ids, overflow_ids);
    already-known reviews are neither re-queued nor re-emitted.
    """
    now_ts = time.time() if now_ts is None else now_ts
    expire(store, now_ts=now_ts)
    candidates = []
    for source_id, row in list(rows)[:MAX_PER_BATCH]:
        verdict = reranker.verdict_of(row) or {}
        if verdict.get("band") != reranker.BOUNDARY:
            continue
        candidates.append((source_id, row, verdict))
    candidates.sort(key=lambda item: -(item[2].get("score") or 0))
    waiting = _records(store, _WAITING)
    pending_total = sum(1 for _k, row in waiting
                        if row.get("state") == "pending"
                        and float(row.get("expires_at") or 0) > now_ts)
    mine = {"pending": 0, "overflow": 0}
    for _key, row in waiting:
        if row.get("intent_id") == intent_id \
                and row.get("state") in mine \
                and float(row.get("expires_at") or 0) > now_ts:
            mine[row["state"]] += 1
    queued, overflow = [], []
    for source_id, row, verdict in candidates:
        rid = review_id(intent_id, source_id)
        key = PREFIX + rid
        existing = store.get("operational", key, {})
        if existing and existing.get("state") != "dropped_over_cap":
            continue
        record = {
            "kind": "reranker_review", "state": "pending",
            "intent_id": intent_id, "intent_origin": intent_origin,
            "source_id": source_id, "score": verdict.get("score"),
            "band": reranker.BOUNDARY,
            "question": question, "target": target, "gap": gap,
            "goal": goal, "query": str(query or "")[:160],
            "title": str(row.get("title") or "")[:250],
            "url": str(row.get("url") or ""),
            "near_miss_limit": reranker.NEAR_MISS_NOTE,
            "presentations": 0, "feedback": None,
            "created_at": now_ts, "expires_at": now_ts + TTL_SECONDS,
            "at": now()}
        if pending_total < MAX_PENDING \
                and mine["pending"] < MAX_PER_INTENT:
            store.put("operational", key, record)
            pending_total += 1
            mine["pending"] += 1
            queued.append(rid)
        elif mine["overflow"] < MAX_OVERFLOW_PER_INTENT:
            store.put("operational", key,
                      {**record, "state": "overflow"})
            mine["overflow"] += 1
            overflow.append(rid)
        else:
            # Beyond per-intent caps: recorded as dropped (the
            # count is visible in status), not waiting.  A later
            # search surfacing it again may queue it as the next
            # candidate once the intent's slots have freed.
            store.put("operational", key,
                      {**record, "state": "dropped_over_cap"})
    return queued, overflow


def next_batch(store, *, exclude_intents=(), now_ts=None):
    """The next intent's pending reviews, highest scores first.

    One batch = one intent's candidates (at most MAX_PER_INTENT),
    judged in a single light inference.  Intents already holding
    a ready boundary session are excluded by the caller.
    """
    now_ts = time.time() if now_ts is None else now_ts
    expire(store, now_ts=now_ts)
    rows = [(key, row) for key, row in pending(store, now_ts=now_ts)
            if row.get("intent_id") not in set(exclude_intents)]
    if not rows:
        return []
    intent_id = rows[0][1].get("intent_id")
    return [(key, row) for key, row in rows
            if row.get("intent_id") == intent_id][:MAX_PER_INTENT]


def reject_verdict(store, rid, reason, *, now_ts=None):
    """Return a verdict form with its reason; re-present or expire.

    Missing verdict, unknown review id, duplicate, or a citation
    that does not bind to the presented excerpt lands here.  The
    reason is stored on the record and shown on re-presentation,
    so EVA can see what to fix instead of guessing.  After
    MAX_PRESENTATIONS the review expires unfilled (counted).
    Returns the updated record or None.
    """
    now_ts = time.time() if now_ts is None else now_ts
    key = PREFIX + str(rid)
    record = store.get("operational", key, {})
    if record.get("state") != "pending":
        return None
    presentations = int(record.get("presentations") or 0) + 1
    if presentations >= MAX_PRESENTATIONS:
        updated = {**record, "state": "expired", "at": now(),
                   "presentations": presentations, "verdict": None,
                   "verdict_reason": "verdict_form_unbound_no_fill",
                   "feedback": {"reason": str(reason)[:200],
                                "at": now()}}
        store.put("operational", key, updated)
        promote(store, now_ts=now_ts)
        return updated
    updated = {**record, "at": now(),
               "presentations": presentations,
               "feedback": {"reason": str(reason)[:200], "at": now()}}
    store.put("operational", key, updated)
    return updated


def apply_verdict(store, rid, verdict, *, citation=None, now_ts=None):
    """Record EVA's verdict; relevant fills the intent.

    A verdict without a citation bound to the held material does
    not close the review (the caller routes that through
    ``reject_verdict`` so the reason reaches EVA).  Judging frees
    a slot: overflow promotes in score order, and when the
    verdict is relevant the intent's other waiting candidates
    close as superseded instead of being judged for nothing.
    Returns the updated record or None.
    """
    if verdict not in {reranker.RELEVANT, reranker.UNRELATED}:
        return None
    if not citation:
        return None
    now_ts = time.time() if now_ts is None else now_ts
    key = PREFIX + str(rid)
    record = store.get("operational", key, {})
    if record.get("state") != "pending":
        return None
    if float(record.get("expires_at") or 0) <= now_ts:
        expire(store, now_ts=now_ts)
        return None
    updated = {**record, "state": "judged", "verdict": verdict,
               "citation": citation, "judged_at": now(), "at": now(),
               "feedback": None}
    store.put("operational", key, updated)
    if verdict == reranker.RELEVANT:
        intent_key = "public-intent:" + record["intent_id"]
        intent_record = store.get("operational", intent_key, {})
        if intent_record.get("state") != "filled":
            store.put("operational", intent_key, {
                **intent_record, "kind": "public_intent",
                "state": "filled", "at": now(),
                "filled_by": "eva_boundary_verdict",
                "reranker_review": rid})
        # The material now ingests tied to the intent: EVA gets the
        # original question with this source, as for a
        # reranker-relevant row.
        store.emit(CognitiveEvent(
            "research", "research_followup",
            {"question": record["question"],
             "source_ids": [record["source_id"]], "claim_ids": [],
             "intent_id": record["intent_id"],
             "intent_origin": record["intent_origin"],
             "intent_question": record["question"],
             "intent_target": record["target"],
             "intent_gap": record["gap"],
             "intent_goal": record["goal"],
             "reranker_verdict": {
                 "review_id": rid, "band": reranker.BOUNDARY,
                 "score": record.get("score"),
                 "eva_verdict": verdict,
                 "near_miss_limit": reranker.NEAR_MISS_NOTE}},
            related_memory_ids=[record["source_id"]],
            provenance={"intent_id": record["intent_id"],
                        "reranker_review": rid}))
    # expire() also supersedes this intent's remaining waiting
    # rows after a relevant verdict and promotes overflow.
    expire(store, now_ts=now_ts)
    promote(store, now_ts=now_ts)
    return updated


def status(store, *, now_ts=None):
    now_ts = time.time() if now_ts is None else now_ts
    counts = {"pending": 0, "overflow": 0, "expired": 0,
              "judged": 0, "superseded": 0, "dropped_over_cap": 0,
              "expired_24h": 0}
    for _key, row in _records(store):
        state = row.get("state")
        if state in _WAITING \
                and float(row.get("expires_at") or 0) <= now_ts:
            state = "expired"
        if state in counts:
            counts[state] += 1
        if state == "expired":
            # Recent expiries for the status line; the total
            # above is the ledger count.
            try:
                from datetime import datetime
                at = datetime.fromisoformat(
                    str(row.get("at") or "")).timestamp()
            except (TypeError, ValueError):
                at = float(row.get("expires_at") or 0)
            if now_ts - at <= TTL_SECONDS:
                counts["expired_24h"] += 1
    return {**counts, "max_pending": MAX_PENDING,
            "max_per_intent": MAX_PER_INTENT,
            "ttl_seconds": TTL_SECONDS,
            "near_miss_limit": reranker.NEAR_MISS_NOTE}
