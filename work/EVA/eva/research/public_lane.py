"""Public-only discovery. The process has no application DB or model input.

Purposeful intents arrive through ``intents.json`` (see
``public_intent``): EVA's goal/gap/question/search_query for
public-origin gaps only, queued by the main process.  A queued intent
is searched before title association; title association remains the
fallback when the queue is empty, expired, filled or exhausted, and
the bootstrap/reseed supplement it already was.  Only the derived
query string is sent to a provider.
"""
from __future__ import annotations

import asyncio
from collections import Counter
import html
import json
import os
from pathlib import Path
import re
import sys
import time
from urllib.parse import quote
from datetime import datetime, timedelta, timezone
from xml.etree import ElementTree

import httpx
import psutil

from ..kernel import digest, now
from . import browser_web, public_intent, reranker

ENDPOINT = "https://api.crossref.org/works"
WIKIPEDIA = "https://en.wikipedia.org/w/api.php"
# Japanese and English editions side by side: a Japanese (or absent,
# i.e. random-discovery) query goes to the Japanese edition -- the
# owner's language -- and an English query to the English edition,
# with the other edition as fallback when the first returns nothing.
# References carry the edition ("ja:123") because pageids collide
# across editions; a bare legacy pageid still means English.
WIKIPEDIA_ENDPOINTS = {"ja": "https://ja.wikipedia.org/w/api.php",
                       "en": WIKIPEDIA}
JAPANESE = re.compile(r"[一-龯ぁ-んァ-ヶー]")
ARXIV = "https://export.arxiv.org/api/query"
PROVIDERS = {"Crossref": ENDPOINT, "Wikipedia": WIKIPEDIA, "arXiv": ARXIV, "Web": None}
# Normal operation opens every public input channel by default; an explicit
# provider list narrows it. Web discovery uses the default search chain
# (DuckDuckGo HTML, Japanese Wikipedia API, Wiby last; see browser_web)
# unless the owner names another frontend.
# The query side stays public-only either way: this process receives no
# dialogue, model context or private material (MASTER_SPEC section 9).
DEFAULT_PROVIDERS = ("Crossref", "Wikipedia", "arXiv", "Web")
DEFAULT_WEB_FRONTEND = browser_web.DUCKDUCKGO
# Wikimedia blocks API clients whose User-Agent carries no contact
# information (HTTP 403). Identify the client and give the public project
# page as the contact; the owner may override it with EVA_WIKIMEDIA_CONTACT
# (an email address or URL), matching the interactive research path.
DEFAULT_CONTACT = "https://github.com/Pasta0719/eva-r21-r4"


def user_agent(contact=None):
    if contact is None:
        contact = os.environ.get("EVA_WIKIMEDIA_CONTACT", "")
    contact = contact.strip() if isinstance(contact, str) else ""
    if not (contact and contact.isascii() and contact.isprintable()
            and len(contact) <= 200 and not set(contact) & set("()<>\"")):
        contact = DEFAULT_CONTACT
    return f"EVA-Local/1.2 ({contact}; read-only public research)"
# What each channel is, in the words presented to EVA when it chooses.
PROVIDER_MEANINGS = {
    "Crossref": "論文の書誌と要旨",
    "Wikipedia": "百科事典の抜粋",
    "arXiv": "プレプリントの要旨",
    "Web": "一般Web検索で見つけた公開ページの抜粋",
}
INTERVAL = 60
WINDOW = 32
FRONTIER_HISTORY = 2048
QUIET_INTERVAL = 6 * 3600
# Our own waits never exceed one hour: exponential failure backoff is
# capped, and a single Web stop parks briefly instead of silencing the
# channel for six hours.  A server's Retry-After is the exception: it
# is the provider's own instruction and is honoured as given, even
# past one hour.
MAX_BACKOFF = 3600
WEB_PARK_SECONDS = 900
WEB_ROBOTS_PARK_SECONDS = 3600
DOI = re.compile(r"10\.\d{4,9}/[-._;()/:a-z0-9]+", re.I)
ARXIV_ID = re.compile(r"(?:\d{4}\.\d{4,5}|[a-z.-]+/\d{7})(?:v\d{1,3})?")
TERMS = re.compile(r"[a-z][a-z'-]{2,}|[一-龯ぁ-んァ-ヶー]{2,12}", re.I)
COMMON = set("the and with from using study analysis effect effects based results into over through review their these those this".split())


def read(path):
    try:
        with path.open("rb") as stream:
            raw = stream.read(3_200_001)
        value = json.loads(raw) if len(raw) <= 3_200_000 else None
        return value if type(value) is dict else {}
    except (ValueError, OSError):
        return {}


def publish(path, value):
    stage = path.with_suffix(".pending")
    with stage.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False)
        stream.flush()
        os.fsync(stream.fileno())
    stage.replace(path)


def clean(value, limit):
    if not isinstance(value, str):
        return ""
    try:
        value = value[:limit * 4].encode("utf-8", "replace").decode("utf-8")
    except UnicodeError:
        return ""
    return " ".join(html.unescape(re.sub(r"<[^>]*>", " ", value)).split())[:limit]


def source(item):
    if not isinstance(item, dict):
        return None
    names = item.get("title")
    name = clean(names[0], 250) if isinstance(names, list) and names else ""
    doi = item.get("DOI")
    if not name or not isinstance(doi, str) or not DOI.fullmatch(doi) or len(doi) > 200:
        return None
    doi = doi.casefold()
    body = clean(item.get("abstract"), 4600)
    row = {"title": name, "doi": doi, "url": "https://doi.org/" + quote(doi, safe="/._-()"),
            "body": body or name, "provider": "Crossref",
            "coverage": "abstract" if body else "metadata", "retrieved_at": now()}
    score = item.get("score")
    if isinstance(score, (int, float)) and not isinstance(score, bool):
        # Provider relevance, recorded for diagnosis; the fill
        # decision is the local reranker's, not Crossref's score.
        row["provider_score"] = round(float(score), 6)
    return row


def source_url(provider, item):
    if not isinstance(item, str):
        return None
    if provider == "Crossref" and len(item) <= 200 and DOI.fullmatch(item):
        return "https://doi.org/" + quote(item, safe="/._-()")
    if provider == "Wikipedia":
        match = re.fullmatch(r"(?:(ja|en):)?([1-9][0-9]{0,13})", item)
        if match:
            return (f"https://{match[1] or 'en'}.wikipedia.org/?curid="
                    + match[2])
    if provider == "arXiv" and len(item) <= 35 and ARXIV_ID.fullmatch(item):
        return "https://arxiv.org/abs/" + item
    if provider == "Web":
        return browser_web.public_url(item)
    return None


def provider_state(root, provider):
    return root / ("state.json" if provider == "Crossref" else f"state-{provider.casefold()}.json")


def entry(provider, reference, title, body):
    if (url := source_url(provider, reference)) and (title := clean(title, 250)):
        text = clean(body, 4600)
        coverage = "extract" if provider in {"Wikipedia", "Web"} else "abstract"
        return {"reference": reference, "title": title, "body": text or title, "provider": provider,
                "coverage": coverage if text else "metadata", "url": url, "retrieved_at": now()}
    return None


def choose(rows, previous):
    words = [[term for term in TERMS.findall(row["title"].casefold()) if term not in COMMON] for row in rows]
    frequency = Counter(term for terms in words for term in set(terms))
    # Prefer a phrase with recurring terms across sources. Titles, measured
    # novelty and previous public queries are the only inputs.
    names = []
    for terms in words:
        for start in range(len(terms) - 1):
            phrase = " ".join(terms[start:start + 3])
            if phrase not in previous and len(phrase) <= 90:
                names.append((sum(frequency[t] for t in terms[start:start + 3]), phrase))
    return max(names, default=(0, ""))[1]


async def download(http, url, params, permitted, allowed_media, headers=None):
    if not permitted():
        raise PermissionError("public_research_revoked")
    async with http.stream("GET", url, params=params, headers=headers) as response:
        response.raise_for_status()
        if response.headers.get("content-type", "").partition(";")[0] not in allowed_media:
            raise ValueError("public_provider_media_type")
        body = bytearray()
        async for chunk in response.aiter_bytes(32768):
            if not permitted():
                raise PermissionError("public_research_revoked")
            body.extend(chunk)
            if len(body) > 1_000_000:
                raise ValueError("public_provider_response_limit")
    return body


async def catalogue(http, *, query=None, permitted, provider="Crossref"):
    if provider == "Crossref":
        # General query, not query.bibliographic: the intent is a
        # topic/gap, not a citation to match, and bibliographic
        # matching returned unrelated journal articles for it.
        # Crossref's own relevance score is fetched and recorded.
        args = ({"query": query, "rows": 5} if query else {"sample": 8})
        args.update(filter="type:journal-article,has-abstract:true",
                    select="DOI,title,abstract,score")
        data = json.loads(await download(http, ENDPOINT, args, permitted, {"application/json"}))
        return [row for item in data["message"]["items"][:12] if (row := source(item))]
    if provider == "Wikipedia":
        async def edition(lang):
            args = {"action": "query", "format": "json", "formatversion": 2, "prop": "extracts",
                    "exintro": 1, "explaintext": 1, "exlimit": 5, "maxlag": 5}
            args.update({"generator": "search", "gsrnamespace": 0, "gsrsearch": query, "gsrlimit": 5}
                        if query else {"generator": "random", "grnnamespace": 0, "grnlimit": 5})
            agent = user_agent()
            data = json.loads(await download(
                http, WIKIPEDIA_ENDPOINTS[lang], args, permitted,
                {"application/json"},
                headers={"User-Agent": agent, "Api-User-Agent": agent}))
            if "error" in data:
                raise ValueError("public_provider_error")
            return [row for item in data.get("query", {}).get("pages", [])[:12] if
                    (row := entry(provider, f"{lang}:{item.get('pageid')}",
                                  item.get("title"), item.get("extract")))]
        primary = "ja" if not query or JAPANESE.search(query) else "en"
        rows = await edition(primary)
        if not rows and query:
            # The other edition may hold what this one lacks (a
            # Japanese term with only an English article, or the
            # reverse); an empty result is not a provider failure.
            rows = await edition("en" if primary == "ja" else "ja")
        return rows
    if provider != "arXiv":
        raise ValueError("public_provider_not_allowed")
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=7)
    if query:
        # AND of terms, not an exact phrase: a multi-word public query
        # almost never appears verbatim in a title/abstract.
        terms = [term.strip(' "') for term in query.split()
                 if term.strip(' "')]
        expression = " AND ".join(f'all:"{term}"' for term in terms) \
            if terms else f"submittedDate:[{start:%Y%m%d}0000 TO {end:%Y%m%d}2359]"
    else:
        expression = f"submittedDate:[{start:%Y%m%d}0000 TO {end:%Y%m%d}2359]"
    # A query search ranks by relevance; only the no-query recent
    # sweep is date-ordered (date order buried on-topic older work
    # under unrelated new submissions).
    sort = ({"sortBy": "relevance", "sortOrder": "descending"} if query
            else {"sortBy": "submittedDate", "sortOrder": "descending"})
    body = await download(http, ARXIV, {"search_query": expression, "max_results": 5, **sort},
                          permitted, {"application/atom+xml", "application/xml", "text/xml"})
    if b"<!DOCTYPE" in body.upper() or b"<!ENTITY" in body.upper():
        raise ValueError("public_provider_xml_declarations")
    try:
        root = ElementTree.fromstring(body)
    except ElementTree.ParseError as exc:
        raise ValueError("public_provider_invalid_atom") from exc
    atom = {"a": "http://www.w3.org/2005/Atom"}
    rows = []
    for item in root.findall("a:entry", atom)[:12]:
        reference = re.fullmatch(r"https?://arxiv\.org/abs/(.*)", item.findtext("a:id", "", atom))
        if reference and (row := entry(provider, reference[1], item.findtext("a:title", "", atom),
                                       item.findtext("a:summary", "", atom))):
            rows.append(row)
    return rows


def retry_after(response, clock):
    from email.utils import parsedate_to_datetime

    value = response.headers.get("Retry-After", "").strip()
    try:
        seconds = int(value) if value.isascii() and value.isdecimal() \
            else parsedate_to_datetime(value).timestamp() - clock()
    except (OverflowError, TypeError, ValueError):
        return 300
    # Honour the provider's wait as given; only a floor applies, so a
    # Retry-After past one hour is not silently shortened.
    return max(30, int(seconds))


def material_id(row):
    return digest([row["url"].casefold(), row["body"]])


def _valid_batch(batch, provider):
    """A batch daily.ingest can actually take.  Malformed batches are
    pruned here so they are not re-scanned every two seconds forever."""
    if not isinstance(batch, dict) or not isinstance(batch.get("sources"), list) \
            or not batch["sources"]:
        return False
    for row in batch["sources"][:5]:
        if not isinstance(row, dict):
            return False
        reference = row.get("doi") if provider == "Crossref" \
            else row.get("reference")
        if row.get("provider") != provider \
                or not source_url(provider, reference) \
                or row.get("url") != source_url(provider, reference) \
                or not isinstance(row.get("title"), str) \
                or not isinstance(row.get("body"), str):
            return False
    return True


def _carry_batches(state, epoch, provider):
    """Re-stamp batches fetched under a previous epoch to the current
    grant (same provider still permitted) so a restart does not orphan
    already-fetched material; prune batches ingestion can never take.
    Re-ingesting an already-taken batch is harmless: daily dedupes by
    source identity."""
    carried = []
    for batch in state.get("batches", []) or []:
        if not _valid_batch(batch, provider):
            continue
        if batch.get("epoch") != epoch:
            group = {k: v for k, v in batch.items() if k != "id"}
            group["epoch"] = epoch
            batch = {**group, "id": digest(group)}
        carried.append(batch)
    return carried[-WINDOW:]


def _seeded_frontier(root, epoch, frontier):
    """Borrow hint titles from the channels that are still fetching.

    Bootstrap/reseed material comes only from already-public worker
    titles, never from dialogue, model context, private training
    corpora or the evaluation vault.
    """
    allowed = read(root / "permission.json").get("providers", [])
    seeded = list(frontier)
    seen = {(row.get("title"), row.get("url")) for row in seeded
            if isinstance(row, dict)}
    for name in ("Crossref", "Wikipedia", "arXiv"):
        if name not in allowed:
            continue
        state = read(provider_state(root, name))
        for batch in state.get("batches", [])[-3:]:
            if not isinstance(batch, dict) or batch.get("epoch") != epoch:
                continue
            for row in batch.get("sources", []):
                if not isinstance(row, dict) \
                        or not isinstance(row.get("title"), str):
                    continue
                # Unrelated/boundary rows are not association seeds
                # on any channel, borrowed or own.
                if (reranker.verdict_of(row) or {}).get("band") \
                        in {reranker.UNRELATED, reranker.BOUNDARY}:
                    continue
                key = (row.get("title"), row.get("url"))
                if key not in seen:
                    seen.add(key)
                    seeded.append(row)
    return seeded


def queued_intents(root, epoch, *, clock=time.time):
    """Validated intents for the current grant, or [].

    A queue written under another epoch (previous grant, revoked
    permission) is ignored whole, and every entry is re-validated --
    origin class included -- so the file alone cannot widen what
    flows to providers.
    """
    queue = read(root / public_intent.QUEUE_FILE)
    if queue.get("format") != public_intent.FORMAT \
            or queue.get("epoch") != epoch \
            or not isinstance(queue.get("intents"), list):
        return []
    valid = [intent for raw in queue["intents"][:public_intent.MAX_QUEUE]
             if (intent := public_intent.validate(raw, now_ts=clock()))]
    return public_intent.dedupe(valid)


def _intent_attempts(state, intents):
    """This provider's attempt records, pruned to live intents plus a
    bounded tail so a filled intent is not retried if it is briefly
    re-queued before the main process drops it."""
    raw = state.get("intent_attempts")
    records = {}
    if isinstance(raw, dict):
        for key, record in raw.items():
            if isinstance(key, str) and isinstance(record, dict) \
                    and isinstance(record.get("attempts"), int):
                records[key] = {"attempts": min(
                                    public_intent.MAX_ATTEMPTS,
                                    max(0, record["attempts"])),
                                "filled": bool(record.get("filled"))}
    live = {intent["id"] for intent in intents}
    kept = {key: record for key, record in records.items() if key in live}
    tail = [(key, record) for key, record in records.items()
            if key not in live][-32:]
    return {**dict(tail), **kept}


async def step(root, http, epoch, *, clock=time.time, interval=INTERVAL, provider="Crossref",
               web_frontend=None, edge_profile_dir=None, judge_scorer=None):
    def permitted():
        grant = read(root / "permission.json")
        return grant.get("epoch") == epoch and provider in grant.get("providers", ["Crossref"])

    saved = provider_state(root, provider)
    stored = read(saved)
    state = stored
    if state.get("epoch") not in (None, epoch):
        # New grant after a restart: old backoff/park must not silence
        # the channel, and fetched batches carry over (below).
        state = {**state, "next": 0, "parked_until": 0,
                 "parked_epoch": None, "failures": 0}
    state = {**state, "epoch": epoch,
             "batches": _carry_batches(state, epoch, provider)}
    parked_until = min(state.get("parked_until", 0) or 0,
                       clock() + MAX_BACKOFF)
    if state.get("parked_epoch") == epoch and not parked_until:
        parked_until = min(state.get("next", 0) or 0,
                           clock() + MAX_BACKOFF)
    next_at = min(state.get("next", 0) or 0, clock() + MAX_BACKOFF)
    # A provider-specified Retry-After is not capped by MAX_BACKOFF and
    # must not be rewritten shorter on a later step.
    retry_until = state.get("retry_after_until") or 0
    if not isinstance(retry_until, (int, float)):
        retry_until = 0
    next_at = max(next_at, retry_until)
    if not permitted():
        return
    intents = queued_intents(root, epoch, clock=clock)
    intent_attempts = _intent_attempts(state, intents)
    selected = public_intent.select(
        intents, intent_attempts, now_ts=clock(),
        attempted_queries=state.get("attempted_queries",
                                    state.get("queries", [])))
    if selected and state.get("status") == "no_new_evidence" \
            and parked_until > clock() and retry_until <= clock():
        # Parked only because title association ran dry; a queued
        # intent is new work, not a reason to keep waiting.  Provider
        # parks (waiting_provider / Retry-After) still hold.
        parked_until = 0
        next_at = min(next_at, clock())
    if next_at > clock() or parked_until > clock():
        # Persist the carried/pruned batches even while waiting, so
        # ingestion can take them without another fetch cycle -- but
        # only when something actually changed.  Rewriting the same
        # state every two seconds for the whole wait is pure churn.
        waiting = {**state, "next": next_at,
                   "parked_until": parked_until}
        if waiting != stored:
            publish(saved, waiting)
        return
    state = {**state, "next": clock() + interval, "status": "requesting", "at": now(), "error": None,
             "retry_after_until": 0}
    publish(saved, state)
    try:
        frontier = state.get("frontier", [])
        intent = selected[0] if selected else None
        # A queued intent is the purposeful search; title association
        # only runs when no intent is selectable for this provider.
        query = selected[1] if selected else choose(
            frontier, state.get("attempted_queries", state.get("queries", [])))
        if provider == "Web":
            if not intent and not query:
                # Reseed whenever the material at hand cannot form a new
                # query, not only when it is empty: leftover titles whose
                # terms never pair up (or whose phrases were all tried)
                # otherwise park the channel in waiting_public_query
                # forever while the other channels keep fetching hints.
                # Like a person stuck for words, borrow a fresh hint from
                # what was just read elsewhere and choose again.
                frontier = _seeded_frontier(root, epoch, frontier)
                query = choose(frontier, state.get("attempted_queries", []))
            if not query:
                publish(saved, {**state, "status": "waiting_public_query",
                                "intent_attempts": intent_attempts})
                return
            candidate_failures = []
            # Learning/public-lane search takes the same form as
            # conversation search since 2026-12-27: the dedicated
            # Edge profile (a sibling of the conversation profile,
            # so the two processes never lock each other out; never
            # the owner's everyday browser) opens as a visible
            # window, minimized immediately, because the engines
            # restrict or mis-answer the hidden automated browser.
            # Without a profile (tests, older spawn) the guarded
            # hidden chain runs as before.
            rows = [row for url, title, body in await browser_web.discover(
                        web_frontend, query, permitted,
                        edge_profile_dir=edge_profile_dir,
                        edge_visible=bool(edge_profile_dir),
                        on_failure=lambda host, code:
                            candidate_failures.append(
                                {"host": host, "reason": code}))
                    if (row := entry("Web", url, title, body))]
            # Excluded hosts (robots pacing, cross-host redirect, ...)
            # stay in the provider state instead of vanishing.
            state["candidate_failures"] = candidate_failures[:12]
        else:
            rows = await catalogue(http, query=query, permitted=permitted, provider=provider)
        if not permitted():
            return
        # Relevance judging, before anything counts as filling or
        # seeding: an intent's rows are judged against EVA's
        # target+gap, association rows against the query's subject
        # phrase.  The no-query bootstrap sweep has no intent to
        # judge against and stays unjudged discovery.  Judging runs
        # off the event loop; unavailable/timeout annotates every
        # row unavailable (never a silent pass).
        judge_summary = None
        if rows and (intent or query):
            # Judged against EVA's own target naming + her
            # search_query (intent_text drops generic gap nouns);
            # the mechanical query variant actually sent is not
            # her wording and dragged scores into the boundary.
            judged_text = reranker.intent_text(
                target=intent["target"], gap=intent["gap"],
                question=intent["question"],
                query=intent["query"] or query) if intent \
                else reranker.subject_phrase(query) or query
            judge_summary = await asyncio.to_thread(
                reranker.judge_rows, judged_text, rows,
                scorer=judge_scorer)
            if not permitted():
                return
        seen = dict.fromkeys(state.get("seen_material", []))
        if not seen:
            for batch in state.get("batches", []):
                seen.update(dict.fromkeys(material_id(row) for row in batch["sources"]))
        fresh = []
        for row in rows:
            key = material_id(row)
            if key not in seen:
                if len(fresh) == 5:
                    break
                fresh.append(row)
                seen[key] = None
        receipts = state.get("batches", [])
        # A relevant/boundary row this lane has seen before still has
        # to reach ingestion (fill / EVA review); fresh-only batches
        # would leave the intent queued until exhaustion even though
        # the material is already held.
        batch_rows = fresh or ([row for row in rows
                                if (reranker.verdict_of(row) or {})
                                .get("band") in {reranker.RELEVANT,
                                                 reranker.BOUNDARY}][:5]
                               if intent else [])
        if batch_rows:
            if intent:
                # Material carries its intent back: ingestion asks
                # EVA's original question, not a templated one.
                group = {"epoch": epoch, "query": query, "at": now(),
                         "sources": batch_rows, "question_scope": "intent_gap",
                         "query_evidence": [],
                         "intent_id": intent["id"],
                         "intent_origin": intent["origin"],
                         "intent_question": intent["question"],
                         "intent_goal": intent["goal"],
                         "intent_target": intent["target"],
                         "intent_gap": intent["gap"],
                         "reranker": judge_summary}
            else:
                roots = [material_id(row) for row in frontier if
                         set(TERMS.findall(query)) & set(TERMS.findall(row["title"].casefold()))]
                gap = "compare_scope" if len(roots) > 1 else "seek_independent_context"
                group = {"epoch": epoch, "query": query, "at": now(), "sources": batch_rows,
                         "question_scope": gap, "query_evidence": roots,
                         "reranker": judge_summary}
            receipts = [*receipts, {**group, "id": digest(group)}][-WINDOW:]
        if intent:
            # Count the attempt only once the provider answered: a
            # parked/errored fetch (except path) must not spend one
            # of the intent's reformulations.
            record = intent_attempts.get(intent["id"], {"attempts": 0})
            # The shared filled condition (reranker.filled): only a
            # relevant row fills.  Boundary holds for EVA's verdict,
            # unrelated/unavailable leave the intent queued for the
            # next reformulation or another provider.  Ingestion
            # applies the identical predicate to the batch rows.
            intent_attempts[intent["id"]] = {
                "attempts": min(public_intent.MAX_ATTEMPTS,
                                max(record["attempts"], selected[2] + 1)),
                "filled": reranker.filled(rows)
                or bool(record.get("filled"))}
        misses = 0 if fresh else min(12, state.get("empty_streak", 0) + 1)
        seen_queries = [*state.get("attempted_queries", state.get("queries", [])), *([query] if query else [])]
        # Association seeds: relevant rows only.  Unrelated rows
        # never seed, boundary rows wait for EVA's verdict, and
        # unavailable/unjudged rows keep discovery moving (judging
        # being down must not stop association search).
        seed_rows = [row for row in fresh
                     if (reranker.verdict_of(row) or {}).get("band")
                     in {reranker.RELEVANT, reranker.UNAVAILABLE}
                     or reranker.verdict_of(row) is None]
        next_frontier = seed_rows if seed_rows else frontier
        # An intent that returned nothing rotates to the next intent
        # at the normal interval; exponential empty backoff is for
        # title association running dry, not for a queue with work.
        delay = interval if fresh or intent else min(MAX_BACKOFF, interval * (2 ** misses))
        exhausted = not intent and not fresh and not choose(next_frontier, seen_queries)
        if exhausted:
            delay = MAX_BACKOFF
            next_frontier = []
        publish(saved, {**state, "frontier": next_frontier, "empty_streak": misses, "failures": 0,
                        "next": clock() + delay, "attempted_queries": seen_queries[-WINDOW:],
                        "seen_material": list(seen)[-FRONTIER_HISTORY:],
                        "intent_attempts": intent_attempts,
                        "parked_epoch": epoch if exhausted and misses >= 3 else None,
                        "parked_until": clock() + MAX_BACKOFF if exhausted and misses >= 3 else 0,
                        "queries": [*state.get("queries", []), *([query] if query else [])][-WINDOW:],
                        "reranker": judge_summary or reranker.status(),
                        "batches": receipts, "status": "read" if fresh else "no_new_evidence"})
    except (PermissionError, httpx.HTTPError, ValueError, KeyError, TypeError, OSError) as exc:
        if permitted():
            error = type(exc).__name__
            if provider == "Web" and isinstance(exc, browser_web.WebStopped):
                # One stopped fetch (challenge/pacing/restricted) parks
                # briefly; repeated stops back off up to the cap.  It
                # no longer silences Web for six hours.
                failures = min(10, state.get("failures", 0) + 1)
                base = WEB_ROBOTS_PARK_SECONDS \
                    if str(exc) == "web_robots_disallowed" \
                    else WEB_PARK_SECONDS
                park = min(MAX_BACKOFF, base * (2 ** (failures - 1)))
                publish(saved, {**state, "status": "waiting_provider",
                                "failures": failures,
                                "parked_epoch": epoch,
                                "parked_until": clock() + park,
                                "next": clock() + park,
                                "error": str(exc)})
                return
            if provider == "Web" and str(exc) in {"web_browser_dependency_missing",
                    "web_browser_start_failed", "web_browser_render_failed",
                    "web_search_frontend_or_query_invalid"}:
                error = str(exc)
            state["failures"] = min(10, state.get("failures", 0) + 1)
            if isinstance(exc, httpx.HTTPStatusError):
                status = exc.response.status_code
                error = f"HTTP {status}"
                if status in (429, 503):
                    # The server's Retry-After wins over our exponential
                    # guess and is honoured as given, past one hour too.
                    state["next"] = clock() + retry_after(exc.response, clock)
                    state["retry_after_until"] = state["next"]
                    publish(saved, {**state, "status": "waiting_provider",
                                    "error": error})
                    return
            state["next"] = clock() + min(
                MAX_BACKOFF, interval * (2 ** state["failures"]))
            publish(saved, {**state, "status": "waiting_provider", "error": error})


async def run(root, parent, born, web_frontend=None,
              edge_profile_dir=None):
    # Empty argv placeholders from the spawner mean "not given".
    web_frontend = web_frontend or None
    edge_profile_dir = edge_profile_dir or None
    async with httpx.AsyncClient(trust_env=False, follow_redirects=False,
            timeout=httpx.Timeout(12), headers={"User-Agent": user_agent()}) as http:
        async def one(provider, epoch):
            saved = provider_state(root, provider)
            # Web discovery renders pages and legitimately takes longer
            # than an API call; providers run concurrently so a slow
            # channel no longer serialises the others behind it.
            timeout = 120 if provider == "Web" else 45
            try:
                async with asyncio.timeout(timeout):
                    await step(root, http, epoch, provider=provider,
                               interval=INTERVAL if provider == "Crossref" else 180,
                               web_frontend=web_frontend,
                               edge_profile_dir=edge_profile_dir)
            except TimeoutError:
                state = read(saved)
                if read(root / "permission.json").get("epoch") == epoch:
                    publish(saved, {**state, "status": "waiting_provider",
                                    "error": "TimeoutError",
                                    "next": time.time() + 300})
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # Unexpected errors used to vanish into gather(
                # return_exceptions=True), leaving state at
                # "requesting" with no reason recorded.
                state = read(saved)
                if read(root / "permission.json").get("epoch") == epoch:
                    publish(saved, {**state, "status": "waiting_provider",
                                    "error": type(exc).__name__,
                                    "next": time.time() + 300})
        while parent_is_running(parent, born):
            grant = read(root / "permission.json")
            if epoch := grant.get("epoch"):
                providers = [provider for provider
                             in grant.get("providers", ["Crossref"])
                             if provider in PROVIDERS]
                await asyncio.gather(
                    *(one(provider, epoch) for provider in providers),
                    return_exceptions=True)
            await asyncio.sleep(2)

def parent_is_running(parent, born):
    try:
        return psutil.Process(parent).create_time() == born
    except psutil.Error:
        return False


if __name__ == "__main__":
    asyncio.run(run(Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), *sys.argv[4:]))
