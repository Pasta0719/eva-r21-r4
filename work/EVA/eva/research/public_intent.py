"""Purposeful search intents for the public lane (two-layer routing).

EVA decides what to investigate; this module only carries that intent
to the public lane process and back.  The lane process has no DB or
model input, so intents travel through one JSON file in the public
directory (``intents.json``), written solely by the main process
(``eva.daily``) and read by the lane.

Two layers, fail-closed:

* Only intents whose origin is public material may enter the queue:
  ``public_source`` (derived from already-public research material)
  and ``public_learning_gap`` (a learning-material gap whose seed is
  public material).  The producer verifies that provenance against
  the DB before queueing; this module re-checks the origin class so a
  hand-edited or stale queue file cannot smuggle another class in.
* Dialogue / private-context intents never enter the queue (they stay
  on the dialogue search path), and evaluation-vault intents never
  enter it either.  Unknown origins are refused, not defaulted.

Only the derived query string leaves the machine.  The goal, gap and
question travel in the queue file and in the returned batch so the
ingested material can be tied back to EVA's original question instead
of a templated one; they are never sent to a provider.

When the queue is empty (or every queued intent is expired, filled or
exhausted for a provider) the lane falls back to its existing
title-association discovery, unchanged.
"""
from __future__ import annotations

import re
import time

from ..kernel import digest
from .reranker import subject_phrase

QUEUE_FILE = "intents.json"
FORMAT = "eva-public-intents/1"

# Origin classes that may flow to the public lane.  Everything else --
# "dialogue", "private_context", "evaluation_vault", or anything
# unrecognised -- is refused here as well as at the producer.
PUBLIC_ORIGINS = frozenset({"public_source", "public_learning_gap"})
REJECTED_ORIGINS = frozenset({"dialogue", "private_context",
                              "evaluation_vault"})

MAX_QUEUE = 32
# Attempts per provider before an intent is exhausted there: the
# original query plus mechanical reformulations from EVA's own fields
# (see query_variants).  Exhaustion is reported back to EVA through
# the repeated-search feedback path instead of retrying forever.
MAX_ATTEMPTS = 3
# An intent EVA wrote long ago no longer describes a current gap.
TTL_SECONDS = 7 * 24 * 3600
# Registry sweep (daily.harvest_public_intents): an open registry row
# whose origin no longer harvests as a candidate and which is not
# waiting on a boundary judgement is closed as "orphaned" after this
# grace, instead of staying queued forever.  Orphaned is re-receivable:
# if the same intent harvests again it re-enters with a fresh
# first_seen.  Without the sweep, every query rewrite or vanished
# thought left one permanently-queued row behind (2026-12-27:
# 34 -> 112 overdue in 4.5h, never decreasing).
ORPHAN_GRACE_SECONDS = 2 * 3600

_LIMITS = {"query": 160, "target": 120, "gap": 240,
           "question": 400, "goal": 400}
_TERMS = re.compile(r"[a-z][a-z'-]{2,}|[一-龯ぁ-んァ-ヶー]{2,12}", re.I)
_QUESTION_TAIL = re.compile(
    r"(?:は|が|を|に|で|と|の)?(?:どう|なぜ|何|いつ|どこ|誰|どれ|"
    r"ですか|ますか|でしょうか|か|？|\?)+$")


def _text(value, limit):
    if not isinstance(value, str):
        return ""
    value = " ".join(value.split())
    if not value or not value.isprintable():
        return ""
    return value[:limit]


def intent_id(origin, query, target, gap, question):
    """Stable identity: same intent re-harvested after a restart is
    the same queue entry, and EVA rewriting the query or question is
    a new intent (so an exhausted one never blocks its successor)."""
    return digest(["public-intent/1", origin, query.casefold(),
                   target.casefold(), gap.casefold(),
                   question.casefold()])


def make_intent(*, origin, query="", target="", gap="", question="",
                goal="", created_at=None, ttl=TTL_SECONDS):
    """Build a validated intent, or None if it may not flow.

    ``query`` is EVA's own search_query when she wrote one; without it
    the lane derives the query mechanically from target + gap.
    """
    if origin not in PUBLIC_ORIGINS:
        return None
    fields = {name: _text(value, _LIMITS[name]) for name, value in
              (("query", query), ("target", target), ("gap", gap),
               ("question", question), ("goal", goal))}
    if not (fields["query"] or fields["target"] or fields["gap"]):
        return None
    if not (fields["question"] or fields["query"]):
        return None
    created = float(created_at if created_at is not None else time.time())
    return {"id": intent_id(origin, fields["query"], fields["target"],
                            fields["gap"], fields["question"]),
            "origin": origin, **fields,
            "created_at": created, "expires_at": created + float(ttl)}


def validate(raw, *, now_ts=None):
    """Re-validate one queue entry as read by the lane.

    The queue file is not trusted input: origin class, field shapes,
    expiry and the id binding are all re-checked, and anything that
    fails is dropped rather than repaired.
    """
    if not isinstance(raw, dict) or raw.get("origin") not in PUBLIC_ORIGINS:
        return None
    created, expires = raw.get("created_at"), raw.get("expires_at")
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
               for v in (created, expires)):
        return None
    now_ts = time.time() if now_ts is None else now_ts
    if expires <= now_ts or created > now_ts + 3600 or expires - created > TTL_SECONDS + 3600:
        return None
    intent = make_intent(origin=raw["origin"], query=raw.get("query", ""),
                         target=raw.get("target", ""), gap=raw.get("gap", ""),
                         question=raw.get("question", ""),
                         goal=raw.get("goal", ""), created_at=created,
                         ttl=expires - created)
    if intent is None or intent["id"] != raw.get("id"):
        return None
    return intent


def dedupe(intents):
    """Drop duplicate intents (same id, or same effective query and
    question under a different wording of the gap), keeping the
    earliest-queued copy."""
    seen_ids, seen_keys, out = set(), set(), []
    for intent in intents:
        key = ((intent["query"] or f"{intent['target']} {intent['gap']}")
               .casefold(), intent["question"].casefold())
        if intent["id"] in seen_ids or key in seen_keys:
            continue
        seen_ids.add(intent["id"])
        seen_keys.add(key)
        out.append(intent)
    return out[:MAX_QUEUE]


def _gap_terms(intent):
    # Subject phrase first: templated question phrasing and generic
    # gap nouns （対象・期間・指標・原文・不足…) describe the empty
    # slot, not the subject, and sending them to a provider is what
    # returned unrelated material for a well-formed intent.
    target_terms = {t.casefold() for t in _TERMS.findall(intent["target"])}
    terms = []
    for term in _TERMS.findall(subject_phrase(intent["gap"])):
        if term.casefold() not in target_terms and term not in terms:
            terms.append(term)
    return terms


def query_variants(intent):
    """Search strings for successive attempts, EVA's words only.

    Attempt 1 is EVA's search_query verbatim when she wrote one,
    otherwise target + gap terms mechanically.  Later attempts are
    reformulations from the same fields -- the connection to the
    repeated-search feedback: a gap that did not fill is retried with
    a different query, never the identical string, and after
    MAX_ATTEMPTS it is reported back for EVA to rewrite herself.
    No topic is invented here; every term comes from the intent.
    """
    variants = []

    def add(value):
        value = " ".join(str(value).split())[:160].strip(" ?？")
        if value and value.casefold() not in {v.casefold() for v in variants}:
            variants.append(value)

    add(intent["query"])
    gap_terms = _gap_terms(intent)
    target = subject_phrase(intent["target"]) or intent["target"]
    if target and gap_terms:
        add(target + " " + " ".join(gap_terms[:4]))
    if target and intent["gap"]:
        add(target + " " + subject_phrase(intent["gap"], limit=80))
    if gap_terms:
        add(" ".join(gap_terms[:5]))
    add(target)
    add(subject_phrase(intent["question"], limit=120))
    return variants[:MAX_ATTEMPTS]


def select(intents, attempts, *, now_ts=None, attempted_queries=()):
    """Next intent for one provider, or None to fall back to
    title association.

    ``attempts`` is that provider's own record
    ``{intent_id: {"attempts": n, "filled": bool}}`` so providers
    rotate independently and never write each other's state.
    Rotation: fewest attempts first, queue order breaks ties, so a
    gap that returned nothing yields to the next intent and is only
    retried (with the next query variant) after the others.
    """
    now_ts = time.time() if now_ts is None else now_ts
    tried = {str(q).casefold() for q in attempted_queries}
    best = None
    for index, intent in enumerate(intents):
        if intent["expires_at"] <= now_ts:
            continue
        record = attempts.get(intent["id"]) or {}
        count = record.get("attempts", 0)
        if record.get("filled") or not isinstance(count, int) \
                or count >= MAX_ATTEMPTS:
            continue
        variants = query_variants(intent)
        if count >= len(variants):
            continue
        query = variants[count]
        if query.casefold() in tried:
            # Already searched under title association; count it as
            # spent for this variant rather than repeating it.
            later = [v for v in variants[count + 1:]
                     if v.casefold() not in tried]
            if not later:
                continue
            query = later[0]
            count = variants.index(query)
        candidate = (count, index, intent, query)
        if best is None or candidate[:2] < best[:2]:
            best = candidate
    if best is None:
        return None
    count, _, intent, query = best
    return intent, query, count


def exhausted(intents, provider_attempts):
    """Intent ids every given provider has exhausted without filling.

    ``provider_attempts`` is a list of per-provider attempt records.
    An empty provider list proves nothing and exhausts nothing.
    """
    if not provider_attempts:
        return []
    out = []
    for intent in intents:
        records = [(attempts.get(intent["id"]) or {})
                   for attempts in provider_attempts]
        if any(record.get("filled") for record in records):
            continue
        if all(isinstance(record.get("attempts"), int)
               and record["attempts"] >= min(MAX_ATTEMPTS,
                                              len(query_variants(intent)))
               for record in records):
            out.append(intent["id"])
    return out
