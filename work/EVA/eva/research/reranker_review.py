"""EVA's judgement queue for boundary-band material.

The reranker holds boundary rows (topic close, confidence low)
instead of filling the intent or discarding them.  Each held row
becomes one review record plus a ``research_followup`` event, so it
reaches EVA through the existing session seed path with the source
excerpt attached -- no new cognition channel.  EVA's verdict, given
in her session plan with a citation to the material, is what
decides: ``relevant`` fills the intent (the same filled state
ingestion sets for a reranker-relevant row), ``unrelated`` closes
the review and the intent keeps searching.  The mechanism never
decides the conclusion itself.

Bounds: at most MAX_PENDING reviews wait at once (overflow is
recorded, not queued, and stays visible in status), each review
expires after TTL_SECONDS (expiry closes it without filling), and
the event dispatch deprioritises reviews below dialogue and
learning work (see eva.app priority).
"""
from __future__ import annotations

import time

from ..kernel import CognitiveEvent, digest, now
from . import reranker

PREFIX = "reranker-review:"
MAX_PENDING = 8
MAX_PER_BATCH = 3
TTL_SECONDS = 7 * 24 * 3600


def review_id(intent_id, source_id):
    return digest(["reranker-review/1", intent_id, source_id])


def _records(store):
    return [(key, row) for key, row in store.rows("operational", 400)
            if key.startswith(PREFIX) and isinstance(row, dict)]


def pending(store, *, now_ts=None):
    now_ts = time.time() if now_ts is None else now_ts
    return [(key, row) for key, row in _records(store)
            if row.get("state") == "pending"
            and float(row.get("expires_at") or 0) > now_ts]


def expire(store, *, now_ts=None):
    """Close timed-out reviews without filling; return their ids."""
    now_ts = time.time() if now_ts is None else now_ts
    closed = []
    for key, row in _records(store):
        if row.get("state") == "pending" \
                and float(row.get("expires_at") or 0) <= now_ts:
            store.put("operational", key, {
                **row, "state": "expired", "at": now(),
                "verdict": None,
                "verdict_reason": "review_timeout_no_fill"})
            closed.append(key.removeprefix(PREFIX))
    return closed


def queue(store, *, intent_id, intent_origin, question, target, gap,
          goal, rows, now_ts=None):
    """Queue boundary rows for EVA; rows are (source_id, row).

    Returns (queued_ids, overflow_ids).  Already-known reviews are
    neither re-queued nor re-emitted.
    """
    now_ts = time.time() if now_ts is None else now_ts
    expire(store, now_ts=now_ts)
    waiting = len(pending(store, now_ts=now_ts))
    queued, overflow = [], []
    for source_id, row in list(rows)[:MAX_PER_BATCH]:
        verdict = reranker.verdict_of(row) or {}
        if verdict.get("band") != reranker.BOUNDARY:
            continue
        rid = review_id(intent_id, source_id)
        key = PREFIX + rid
        if store.get("operational", key):
            continue
        record = {
            "kind": "reranker_review", "state": "pending",
            "intent_id": intent_id, "intent_origin": intent_origin,
            "source_id": source_id, "score": verdict.get("score"),
            "band": reranker.BOUNDARY,
            "question": question, "target": target, "gap": gap,
            "goal": goal, "title": str(row.get("title") or "")[:250],
            "url": str(row.get("url") or ""),
            "near_miss_limit": reranker.NEAR_MISS_NOTE,
            "created_at": now_ts, "expires_at": now_ts + TTL_SECONDS,
            "at": now()}
        if waiting >= MAX_PENDING:
            store.put("operational", key,
                      {**record, "state": "overflow"})
            overflow.append(rid)
            continue
        store.put("operational", key, record)
        waiting += 1
        queued.append(rid)
        review_question = (
            f"境界資料の判定: 「{target or question}」の不足"
            f"（{gap or question}）に対して、この資料は関係ありますか。"
            "関係あるならrelevance_verdict=relevant、"
            "関係ないならunrelatedと、資料の原文引用を添えて判定してください。"
            "対象・年が違う近接ミスは関係なしです。")
        store.emit(CognitiveEvent(
            "research", "research_followup",
            {"question": review_question,
             "source_ids": [source_id], "claim_ids": [],
             "intent_id": intent_id, "intent_origin": intent_origin,
             "intent_question": question, "intent_target": target,
             "intent_gap": gap, "intent_goal": goal,
             "reranker_review": {
                 "review_id": rid, "score": verdict.get("score"),
                 "band": reranker.BOUNDARY,
                 "near_miss_limit": reranker.NEAR_MISS_NOTE,
                 "expires_at": record["expires_at"]}},
            related_memory_ids=[source_id],
            provenance={"reranker_review": rid,
                        "intent_id": intent_id}))
    return queued, overflow


def apply_verdict(store, rid, verdict, *, citation=None, now_ts=None):
    """Record EVA's verdict; relevant fills the intent.

    A verdict without a bound citation to the material does not
    close the review: the judgement must be grounded in the row she
    read, not a bare label.  Returns the updated record or None.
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
               "citation": citation, "judged_at": now(), "at": now()}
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
    return updated


def status(store, *, now_ts=None):
    now_ts = time.time() if now_ts is None else now_ts
    counts = {"pending": 0, "overflow": 0, "expired": 0, "judged": 0}
    for _key, row in _records(store):
        state = row.get("state")
        if state == "pending" \
                and float(row.get("expires_at") or 0) <= now_ts:
            state = "expired"
        if state in counts:
            counts[state] += 1
    return {**counts, "max_pending": MAX_PENDING,
            "near_miss_limit": reranker.NEAR_MISS_NOTE}
