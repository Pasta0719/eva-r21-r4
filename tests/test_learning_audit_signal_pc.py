"""Learning-path audit fixes: signal classification/family/expiry,
PC-operation format absorption and search-block detection, Japanese
Wikipedia edition, and daily ingest receipts for no-new-source batches.
"""
import asyncio
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
import threading

import httpx

from eva import pc_operation as pc
from eva.cognition import signal_adapter as sa
from eva.daily import Daily
from eva.kernel import digest
from eva.research import public_lane as lane

NOW = datetime(2026, 12, 24, tzinfo=timezone.utc)


# --- 1. citation outcomes -------------------------------------------------

def test_citation_success_and_abstention_are_not_failures():
    for code in ("exact", "span_selected", "wrapper_removed",
                 "not_provided", None):
        entry = {"kind": "interpretation",
                 "status": "provisional_grounded", "citation": code}
        assert sa.classify_entry(entry) != "failure", code


def test_citation_error_codes_are_failures():
    for code in ("invalid_quote_mismatch",
                 "invalid_unknown_citation_span_id",
                 "source_changed", "unbound_proposal"):
        entry = {"kind": "interpretation", "citation": code}
        assert sa.classify_entry(entry) == "failure", code


# --- 2. family priority ----------------------------------------------------

def _session_with_learning():
    return {"learning_preparation": {"input_type": "text",
                                     "output_type": "bool"}}


def test_pc_and_self_rewrite_families_beat_learning_type():
    session = _session_with_learning()
    assert sa._family(session, {"kind": "pc_operation",
                                "capability": "pc.search_web"}) \
        == "pc:pc.search_web"
    assert sa._family(session, {"kind": "pc_operation"}) == "pc:unknown"
    assert sa._family(session, {"kind": "self_rewrite_proposal"}) \
        == "self_rewrite"
    # Ordinary entries still take the learning family.
    assert sa._family(session, {"kind": "method_failure",
                                "status": "no_local_match"}) \
        == "learn:text->bool"


def test_pc_operation_not_offered_maps_to_pc_family():
    session = _session_with_learning()
    entry = {"kind": "method_failure",
             "status": "pc_operation_not_offered",
             "capability": "pc.fetch_url"}
    assert sa._family(session, entry) == "pc:pc.fetch_url"
    entry = {"kind": "method_failure",
             "status": "pc_operation_not_offered"}
    assert sa._family(session, entry) == "pc:unknown"


# --- 3. presentation dates + expiry ---------------------------------------

def _candidate(key="c1", days_old=0, score=3.0):
    return {"id": "signal-candidate:" + key, "kind": "signal_candidate",
            "signal_type": "failure", "cluster_key": key, "score": score,
            "threshold": 1.0,
            "evidence": {"first_at": "2026-12-10T00:00:00+00:00",
                         "last_at": "2026-12-20T00:00:00+00:00",
                         "window_days": 14, "evidence_bucket": 1},
            "label": key, "experience": "", "state": "pending",
            "created_at": (NOW - timedelta(days=days_old)).isoformat()}


def test_seed_and_presentation_carry_created_and_evidence_period():
    seed = sa.seed_for(_candidate())
    assert seed["candidate_created_at"] == NOW.isoformat()
    view = sa.presentation(seed)
    assert view["candidate_created_at"] == NOW.isoformat()
    assert view["evidence_period"] == {
        "first_at": "2026-12-10T00:00:00+00:00",
        "last_at": "2026-12-20T00:00:00+00:00", "window_days": 14}


def test_choose_next_excludes_candidates_older_than_twice_window():
    stale = _candidate("stale", days_old=29, score=9.0)
    fresh = _candidate("fresh", days_old=1, score=1.0)
    chosen, _ = sa.choose_next([stale, fresh], {}, NOW)
    assert chosen["cluster_key"] == "fresh"
    # Exactly twice the 14-day window is not yet expired.
    edge = _candidate("edge", days_old=28)
    chosen, _ = sa.choose_next([edge], {}, NOW)
    assert chosen["cluster_key"] == "edge"
    # Only stale pending: nothing chosen, record left untouched.
    chosen, _ = sa.choose_next([stale], {}, NOW)
    assert chosen is None and stale["state"] == "pending"


# --- 4. pc_operation format absorption ------------------------------------

def _broker(**kwargs):
    launched = []
    broker = pc.Broker(launcher=lambda argv: launched.append(tuple(argv)),
                       **kwargs)
    return broker, launched


def test_method_lowercase_is_accepted():
    seen = []
    broker, _ = _broker(
        external_writer=lambda req: seen.append(req) or "http_200")
    receipt = broker.external_write(pc.ExternalWriteRequest(
        url="example.com/hook", method=" post ", body="{}"))
    assert receipt.status == "done"
    assert seen[0].method == "POST"
    assert seen[0].url == "https://example.com/hook"
    bad = broker.external_write(pc.ExternalWriteRequest(
        url="https://example.com/hook", method="get"))
    assert bad.status == "refused" and "POST" in bad.detail


def test_max_chars_over_cap_is_clamped_not_refused(tmp_path):
    target = tmp_path / "note.txt"
    target.write_text("x" * 9000, encoding="utf-8")
    broker, _ = _broker()
    receipt = broker.read_file(pc.ReadFileRequest(
        path=str(target), max_chars=100000))
    assert receipt.status == "done"
    assert len(receipt.content) == pc.MAX_READ_CHARS


def test_provider_case_and_schemeless_template():
    assert pc.build_search_url("BING", "q").startswith(
        "https://www.bing.com/search?")
    assert pc.build_search_url("example.com/find", "a b") == \
        "https://example.com/find?q=a+b"
    broker, launched = _broker()
    receipt = broker.present_search(
        pc.PresentSearchRequest(query="q", provider="Bing"))
    assert receipt.status == "presented" and launched


def test_provider_refusal_detail_lists_usable_values():
    broker, _ = _broker()
    receipt = broker.search_web(pc.SearchWebRequest(
        query="q", provider="not a provider"))
    assert receipt.status == "refused"
    assert "bing" in receipt.detail and "{query}" in receipt.detail
    receipt = broker.present_search(pc.PresentSearchRequest(
        query="q", provider="not a provider"))
    assert receipt.status == "refused" and "bing" in receipt.detail


def test_schemeless_urls_completed_and_credentials_still_refused():
    broker, launched = _broker(
        public_fetcher=lambda url: (200, url, "text/plain", b"hello"))
    receipt = broker.open_url(pc.OpenUrlRequest(url="example.com/page"))
    assert receipt.status == "presented"
    assert launched[-1][-1] == "https://example.com/page"
    receipt = broker.fetch_url(pc.FetchUrlRequest(url="//example.com/x"))
    assert receipt.status == "done"
    assert receipt.url == "https://example.com/x"
    receipt = broker.open_url(
        pc.OpenUrlRequest(url="user:pass@example.com/"))
    assert receipt.status == "refused"
    assert receipt.reason == "credential_url_refused"
    receipt = broker.open_url(pc.OpenUrlRequest(url="just-a-word"))
    assert receipt.status == "refused" and receipt.reason == "url_invalid"


# --- 5. search_web block detection -----------------------------------------

def _search_broker(body):
    return _broker(public_fetcher=lambda url: (
        200, url, "text/html", body.encode()))[0]


def test_search_web_challenge_page_is_failure_not_done():
    broker = _search_broker(
        "<html><body>Please verify you are human to continue."
        "</body></html>")
    receipt = broker.search_web(pc.SearchWebRequest(query="練馬 図書館"))
    assert receipt.status == "launch_failed"
    assert receipt.reason == "search_challenge_or_blocked"
    assert receipt.content == ""


def test_search_web_japanese_block_page_is_failure():
    broker = _search_broker(
        "<html><body>人間であることを確認してください。</body></html>")
    receipt = broker.search_web(pc.SearchWebRequest(query="q"))
    assert receipt.status == "launch_failed"


def test_search_web_results_about_captcha_stay_done():
    broker = _search_broker(
        "<html><body>CAPTCHA の歴史と仕組み (https://example.com/a)"
        " 画像認証の研究</body></html>")
    receipt = broker.search_web(pc.SearchWebRequest(query="captcha 歴史"))
    assert receipt.status == "done" and "CAPTCHA" in receipt.content


# --- 6. Wikipedia Japanese edition -----------------------------------------

def _wiki_rows(query, pages_by_host):
    seen = []

    def handle(request):
        seen.append(request.url.host)
        pages = pages_by_host.get(request.url.host, [])
        return httpx.Response(200, json={"query": {"pages": pages}})

    async def run():
        async with httpx.AsyncClient(
                transport=httpx.MockTransport(handle)) as http:
            return await lane.catalogue(
                http, query=query, permitted=lambda: True,
                provider="Wikipedia")

    return asyncio.run(run()), seen


_PAGE = [{"pageid": 123, "title": "練馬区",
          "extract": "練馬区は東京都の特別区の一つである。"}]


def test_wikipedia_japanese_query_uses_japanese_edition():
    rows, seen = _wiki_rows("練馬区 図書館", {"ja.wikipedia.org": _PAGE})
    assert seen == ["ja.wikipedia.org"]
    assert rows[0]["reference"] == "ja:123"
    assert rows[0]["url"] == "https://ja.wikipedia.org/?curid=123"
    assert lane.source_url("Wikipedia", "ja:123") == rows[0]["url"]
    # Legacy bare pageids still resolve to the English edition.
    assert lane.source_url("Wikipedia", "123") == \
        "https://en.wikipedia.org/?curid=123"


def test_wikipedia_random_discovery_uses_japanese_edition():
    rows, seen = _wiki_rows(None, {"ja.wikipedia.org": _PAGE})
    assert seen == ["ja.wikipedia.org"] and rows


def test_wikipedia_english_query_falls_back_when_empty():
    rows, seen = _wiki_rows("nerima library",
                            {"ja.wikipedia.org": _PAGE})
    assert seen == ["en.wikipedia.org", "ja.wikipedia.org"]
    assert rows and rows[0]["reference"] == "ja:123"


# --- 7. daily ingest receipts ----------------------------------------------

class _Store:
    def __init__(self):
        self.rows = {}
        self.puts = []

    def get(self, table, key, default=None):
        return self.rows.get((table, key), default)

    def put(self, table, key, value):
        self.rows[(table, key)] = value
        self.puts.append((table, key))

    def local_experience(self):
        return nullcontext()

    def transaction(self):
        return nullcontext()

    def episode(self, *args, **kwargs):
        pass

    def emit(self, *args, **kwargs):
        pass


def _daily(store):
    daily = Daily.__new__(Daily)
    daily.epoch = "epoch-1"
    daily.public_providers = ("Wikipedia",)
    daily.loop_errors = {}
    app = SimpleNamespace(store=store, activity_sleep=threading.Event(),
                          research=SimpleNamespace(knowledge=SimpleNamespace(
                              claim=lambda *a, **k: "claim-1")))
    return daily, app


def _batch(sources, query="練馬"):
    group = {"epoch": "epoch-1", "query": query, "sources": sources}
    return {**group, "id": digest(group)}


def _wiki_source(**overrides):
    row = {"provider": "Wikipedia", "reference": "ja:123",
           "title": "練馬区", "body": "練馬区は東京都の特別区の一つである。" * 3,
           "url": "https://ja.wikipedia.org/?curid=123",
           "coverage": "extract", "retrieved_at": "2026-12-24T00:00:00Z"}
    return {**row, **overrides}


def test_ingest_all_invalid_batch_gets_receipt_and_is_not_rescanned():
    store = _Store()
    daily, app = _daily(store)
    batch = _batch([_wiki_source(url="https://example.com/wrong"),
                    {"provider": "Wikipedia"}])
    daily.ingest(app, {"batches": [batch]})
    receipt = store.get("operational", "daily-research:" + batch["id"])
    assert receipt and receipt["status"] == "no_new_sources"
    puts = len(store.puts)
    daily.ingest(app, {"batches": [batch]})
    assert len(store.puts) == puts  # receipt short-circuits rescan


def test_ingest_all_existing_batch_gets_receipt():
    store = _Store()
    daily, app = _daily(store)
    batch = _batch([_wiki_source()])
    daily.ingest(app, {"batches": [batch]})
    first = store.get("operational", "daily-research:" + batch["id"])
    assert first["sources"]
    # Same material under a new batch id: no new sources, but receipted.
    again = _batch([_wiki_source()], query="別の検索語")
    daily.ingest(app, {"batches": [again]})
    receipt = store.get("operational", "daily-research:" + again["id"])
    assert receipt and receipt["status"] == "no_new_sources"


def test_ingest_batch_exception_does_not_block_next_batch():
    store = _Store()
    daily, app = _daily(store)
    broken = _batch([_wiki_source()])
    # Claim creation explodes for the first batch only.
    calls = []

    def claim(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return "claim-1"

    app.research.knowledge.claim = claim
    good = _batch([_wiki_source(reference="ja:456",
                                 url="https://ja.wikipedia.org/?curid=456",
                                 title="杉並区")], query="杉並")
    daily.ingest(app, {"batches": [broken, good]})
    assert "ingest_batch" in daily.loop_errors
    assert store.get("operational", "daily-research:" + good["id"])
    # The broken batch stays unreceipted so it can retry later.
    assert not store.get("operational", "daily-research:" + broken["id"])
