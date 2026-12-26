"""Reranker relevance judging: three bands, boundary queue for EVA,
unavailable never fills, lane/ingest filled condition identical."""
import asyncio
import time

import httpx
import pytest

from eva.app import EVA
from eva.daily import Daily, reranker_status_messages
from eva.kernel import digest
from eva.research import public_intent as intent_mod
from eva.research import public_lane as lane
from eva.research import reranker, reranker_review
from test_daily_desktop import SAMPLE, response, workspace

EPOCH = "e"
NOW = 1_700_000_000.0


def make_intent(**overrides):
    fields = {"origin": "public_source",
              "query": "world cup knockout format",
              "target": "world cup knockout",
              "gap": "資料の対象 期間 出場条件 進行方式",
              "question": "world cup knockout の資料どうしは、"
                          "条件や結論がどこで一致するか？",
              "goal": "大会の進行方式を理解する", "created_at": NOW}
    fields.update(overrides)
    return intent_mod.make_intent(**fields)


def scorer_from(scores):
    def scorer(_text, documents):
        assert len(documents) == len(scores)
        return list(scores)
    return scorer


# -- bands / thresholds / subject extraction ---------------------------

@pytest.mark.parametrize("score,band", [
    (0.99, "relevant"), (0.50, "relevant"), (0.49, "boundary"),
    (0.02, "boundary"), (0.019, "unrelated"), (0.0, "unrelated"),
    (None, "unavailable"), (float("nan"), "unavailable"),
])
def test_classify_three_bands(score, band):
    assert reranker.classify(score) == band


def test_threshold_env_override_and_invalid():
    assert reranker.thresholds({}) == (0.50, 0.02)
    assert reranker.thresholds(
        {"EVA_RERANKER_THRESHOLD_HIGH": "0.7",
         "EVA_RERANKER_THRESHOLD_LOW": "0.1"}) == (0.7, 0.1)
    # Inverted / nonsense thresholds fall back to calibrated values.
    assert reranker.thresholds(
        {"EVA_RERANKER_THRESHOLD_HIGH": "0.1",
         "EVA_RERANKER_THRESHOLD_LOW": "0.9"}) == (0.50, 0.02)
    assert reranker.thresholds(
        {"EVA_RERANKER_THRESHOLD_HIGH": "x"}) == (0.50, 0.02)


def test_subject_phrase_strips_template_and_generic_gap_words():
    phrase = reranker.subject_phrase(
        "world cup knockout の資料どうしは、条件や結論がどこで一致するか？"
        " 資料の対象 期間 出場条件 進行方式")
    assert phrase == "world cup knockout 出場条件 進行方式"
    assert reranker.subject_phrase(
        "terhadap akuntabilitas keuangan 対象 期間 指標 被説明変数") \
        == "terhadap akuntabilitas keuangan"
    # Unlisted templated wording still loses generic nouns/tail.
    assert "不足" not in reranker.subject_phrase(
        "量子ドット 発光効率の原文が不足している")
    # A compound merely containing a generic word stays whole.
    assert "期間限定" in reranker.subject_phrase("期間限定 出場条件")


def test_intent_text_is_target_plus_gap_subject():
    assert reranker.intent_text(
        target="world cup knockout",
        gap="資料の対象 期間 出場条件 進行方式",
        question="world cup knockout の資料どうしは、"
                 "条件や結論がどこで一致するか？") \
        == "world cup knockout 出場条件 進行方式"
    # EVA's own search_query + target naming win; generic gap
    # nouns never enter the judged text.
    assert reranker.intent_text(
        target="world cup knockout",
        gap="資料の対象 期間 指標 原文 不足",
        question="world cup knockout の資料どうしは、"
                 "条件や結論がどこで一致するか？",
        query="world cup knockout format qualification") \
        == "world cup knockout format qualification"


def test_query_variants_drop_generic_gap_words():
    variants = intent_mod.query_variants(make_intent(query=""))
    assert variants[0].startswith("world cup knockout")
    for variant in variants:
        for generic in ("対象", "期間", "指標", "原文", "不足"):
            assert generic not in variant.split()


def test_judge_rows_mock_paraphrase_and_translation():
    # Mock judgement: paraphrase/translation rows the model scores
    # high fill; a same-words-different-topic row scored low does
    # not -- judgement is the score, not string overlap.
    rows = [{"title": "Men's T20 World Cup", "body": "knockout format"},
            {"title": "ワールドカップ決勝トーナメント", "body": "進行方式"},
            {"title": "鳥類はどのように進化したのか？", "body": "進化"}]
    summary = reranker.judge_rows(
        "world cup knockout 出場条件 進行方式", rows,
        scorer=scorer_from([0.91, 0.67, 0.0001]))
    assert [row["reranker"]["band"] for row in rows] == [
        "relevant", "relevant", "unrelated"]
    assert summary["counts"]["relevant"] == 2
    assert "近接ミス" in summary["near_miss_limit"]
    assert reranker.filled(rows)


def test_judge_rows_unavailable_and_timeout_never_fill():
    rows = [{"title": "x", "body": "y"}]
    summary = reranker.judge_rows("intent", rows,
                                  scorer=lambda *_: None)
    assert rows[0]["reranker"]["band"] == "unavailable"
    assert summary["state"] == "unavailable"
    assert not reranker.filled(rows)
    # No model configured at all.
    rows = [{"title": "x", "body": "y"}]
    summary = reranker.judge_rows("intent", rows, env={})
    assert rows[0]["reranker"] == {
        "band": "unavailable", "score": None,
        "reason": "model_path_not_set"}
    assert summary["state"] == "unavailable"
    # Timeout: a scorer path that overruns is unavailable.
    rows = [{"title": "x", "body": "y"}]
    summary = reranker.judge_rows(
        "intent", rows, env={"EVA_RERANKER_MODEL_PATH": "/none.onnx",
                             "EVA_RERANKER_TOKENIZER_PATH": "/none.json"},
        timeout=0.01)
    assert rows[0]["reranker"]["band"] == "unavailable"
    assert not reranker.filled(rows)


def test_filled_condition_is_shared_predicate():
    def row(band, score=0.9):
        return {"reranker": {"band": band, "score": score}}
    assert reranker.filled([row("unrelated", 0.0), row("relevant")])
    assert not reranker.filled([row("boundary", 0.2)])
    assert not reranker.filled([row("unrelated", 0.0)])
    assert not reranker.filled([{"reranker": {"band": "unavailable",
                                              "score": None}}])
    assert not reranker.filled([{}])          # unjudged never fills
    assert not reranker.filled([row("relevant", 9.9)])  # malformed


# -- lane: parameters, filled, frontier --------------------------------

def _lane_setup(root, intents):
    lane.publish(root / "permission.json",
                 {"epoch": EPOCH, "providers": ["Crossref", "arXiv"]})
    lane.publish(root / intent_mod.QUEUE_FILE,
                 {"format": intent_mod.FORMAT, "epoch": EPOCH,
                  "intents": intents})


def _step(root, rows, clock, scorer, provider="Crossref"):
    calls = []

    def handle(request):
        calls.append(request)
        if provider == "arXiv":
            return httpx.Response(
                200, headers={"content-type": "application/atom+xml"},
                content=b"""<?xml version="1.0"?>
<feed xmlns="http://www.w3.org/2005/Atom">
<entry><id>http://arxiv.org/abs/2401.00001</id>
<title>Quantum dot emission</title>
<summary>Emission efficiency across temperatures.</summary></entry>
</feed>""")
        return response(rows)

    async def go():
        async with httpx.AsyncClient(
                transport=httpx.MockTransport(handle)) as http:
            await lane.step(root, http, EPOCH, clock=lambda: clock,
                            provider=provider, judge_scorer=scorer)

    asyncio.run(go())
    return calls


def test_lane_crossref_general_query_and_score_recorded(tmp_path):
    _lane_setup(tmp_path, [make_intent(created_at=time.time())])
    rows = [{**SAMPLE[0], "score": 12.5}, {**SAMPLE[1], "score": 3.25}]
    calls = _step(tmp_path, rows, time.time(),
                  scorer_from([0.9, 0.8]))
    params = calls[0].url.params
    assert params.get("query") == "world cup knockout format"
    assert "query.bibliographic" not in params
    assert "score" in params.get("select", "")
    state = lane.read(lane.provider_state(tmp_path, "Crossref"))
    batch = state["batches"][-1]
    assert [row["provider_score"] for row in batch["sources"]] == [
        12.5, 3.25]
    assert batch["reranker"]["counts"]["relevant"] == 2
    assert state["intent_attempts"][make_intent()["id"]]["filled"]


def test_lane_arxiv_relevance_order(tmp_path):
    _lane_setup(tmp_path, [make_intent(created_at=time.time())])
    calls = _step(tmp_path, [], time.time(), scorer_from([0.9]),
                  provider="arXiv")
    params = calls[0].url.params
    assert params.get("sortBy") == "relevance"
    assert params.get("sortOrder") == "descending"
    assert 'all:"world"' in params.get("search_query", "")


def test_lane_unrelated_only_intent_stays_queued(tmp_path):
    intent = make_intent(created_at=time.time())
    _lane_setup(tmp_path, [intent])
    _step(tmp_path, SAMPLE, time.time(), scorer_from([0.001, 0.0]))
    state = lane.read(lane.provider_state(tmp_path, "Crossref"))
    record = state["intent_attempts"][intent["id"]]
    assert record["filled"] is False
    assert record["attempts"] == 1
    # Still selectable: next attempt reformulates instead of the
    # intent being dropped as filled.
    picked = intent_mod.select([intent], state["intent_attempts"],
                               now_ts=time.time())
    assert picked and picked[0]["id"] == intent["id"]
    assert picked[1] != intent["query"]
    # Unrelated rows do not seed association.
    assert state["frontier"] == []


def test_lane_boundary_holds_and_unavailable_holds(tmp_path):
    intent = make_intent(created_at=time.time())
    _lane_setup(tmp_path, [intent])
    _step(tmp_path, SAMPLE, time.time(), scorer_from([0.2, 0.01]))
    state = lane.read(lane.provider_state(tmp_path, "Crossref"))
    assert state["intent_attempts"][intent["id"]]["filled"] is False
    assert [row["reranker"]["band"]
            for row in state["batches"][-1]["sources"]] == [
                "boundary", "unrelated"]
    # Unavailable: same hold, reason visible in lane state.
    _step(tmp_path, [{**SAMPLE[0], "DOI": "10.1234/c"}],
          time.time() + 61, lambda *_: None)
    state = lane.read(lane.provider_state(tmp_path, "Crossref"))
    assert state["intent_attempts"][intent["id"]]["filled"] is False
    assert state["reranker"]["state"] == "unavailable"


# -- ingestion: bands, boundary queue, filled identity ------------------

def _app(tmp_path):
    path = workspace(tmp_path)
    daily = Daily(path, public_providers=["Crossref"])
    app = EVA(path / "eva.db", path / "experiments", daily=daily)
    daily.configure(app)
    daily.permit(True)
    return path, daily, app


def _batch(daily, intent, rows):
    group = {"epoch": daily.epoch, "query": intent["query"],
             "at": "2026-01-01", "sources": rows,
             "question_scope": "intent_gap", "query_evidence": [],
             "intent_id": intent["id"],
             "intent_origin": intent["origin"],
             "intent_question": intent["question"],
             "intent_goal": intent["goal"],
             "intent_target": intent["target"],
             "intent_gap": intent["gap"]}
    return {**group, "id": digest(group)}


def _judged_row(sample, band, score):
    row = lane.source(sample)
    row["reranker"] = {"band": band, "score": score, "reason": ""}
    return row


def _seed_intent(app, daily):
    body = "Knockout format and qualification conditions."
    key = digest(["https://doi.org/10.1234/q", body])
    app.store.put("research_sources", key, {
        "title": "World cup knockout", "body": body,
        "provider": "Crossref", "doi": "10.1234/q",
        "url": "https://doi.org/10.1234/q", "daily_public": True,
        "claim_ids": [], "query": "world cup"})
    app.store.put("thoughts", "public", {
        "id": "public", "origin_module": "Curiosity",
        "triggering_event_ids": [], "concept_ids": [],
        "hypothesis": "進行方式を確認する",
        "proposed_activity": "research", "status": "candidate",
        "question": "world cup knockout の資料どうしは、"
                    "条件や結論がどこで一致するか？",
        "search_query": "world cup knockout format",
        "target": "world cup knockout",
        "missing": "資料の対象 期間 出場条件 進行方式",
        "goal_ids": [], "evidence_ids": [key], "contributions": [],
        "private": False, "priority": .5})
    return daily.publish_public_intents(app, force=True)[0]


def test_ingest_unrelated_only_detached_and_not_filled(tmp_path):
    _path, daily, app = _app(tmp_path)
    try:
        intent = _seed_intent(app, daily)
        rows = [_judged_row(SAMPLE[0], "unrelated", 0.001),
                _judged_row(SAMPLE[1], "unrelated", 0.0)]
        daily.ingest(app, {"batches": [_batch(daily, intent, rows)]})
        # No intent-tied event, intent still queued.
        events = app.store.rows("events", event_type="research_followup")
        assert [row for _k, row in events
                if row["content"].get("intent_id")] == []
        assert daily.publish_public_intents(app, force=True)
        # Detached accumulation happened, without claims/intent tie.
        stored = [row for _k, row in app.store.rows("research_sources")
                  if row.get("reranker_band") == "unrelated"]
        assert len(stored) == 2
        assert all(not row["claim_ids"] and "intent_id" not in row
                   for row in stored)
    finally:
        asyncio.run(app.close())


def test_ingest_boundary_queues_eva_review_then_verdict_fills(tmp_path):
    _path, daily, app = _app(tmp_path)
    try:
        intent = _seed_intent(app, daily)
        rows = [_judged_row(SAMPLE[0], "boundary", 0.21)]
        daily.ingest(app, {"batches": [_batch(daily, intent, rows)]})
        # Held: not filled, review pending in the dedicated
        # lane (no research_followup event), and the intent is
        # withheld from re-search while unjudged.
        assert daily.publish_public_intents(app, force=True) == []
        pending = reranker_review.pending(app.store)
        assert len(pending) == 1
        record = pending[0][1]
        assert record["score"] == 0.21
        assert "近接ミス" in record["near_miss_limit"]
        events = app.store.rows("events", event_type="research_followup")
        review_events = [row for _k, row in events
                         if row["content"].get("reranker_review")]
        assert review_events == []
        # A bare verdict without citation does not close it.
        rid = pending[0][0].removeprefix(reranker_review.PREFIX)
        assert reranker_review.apply_verdict(
            app.store, rid, "relevant") is None
        assert reranker_review.pending(app.store)
        # EVA's grounded relevant verdict fills the intent.
        applied = reranker_review.apply_verdict(
            app.store, rid, "relevant",
            citation={"bound_id": "S1", "quote": "samples",
                      "source_id": record["source_id"]})
        assert applied["verdict"] == "relevant"
        assert daily.publish_public_intents(app, force=True) == []
        registry = app.store.get(
            "operational", "public-intent:" + intent["id"])
        assert registry["filled_by"] == "eva_boundary_verdict"
    finally:
        asyncio.run(app.close())


def test_ingest_boundary_unrelated_verdict_keeps_searching(tmp_path):
    _path, daily, app = _app(tmp_path)
    try:
        intent = _seed_intent(app, daily)
        rows = [_judged_row(SAMPLE[0], "boundary", 0.3)]
        daily.ingest(app, {"batches": [_batch(daily, intent, rows)]})
        pending = reranker_review.pending(app.store)
        rid = pending[0][0].removeprefix(reranker_review.PREFIX)
        reranker_review.apply_verdict(
            app.store, rid, "unrelated",
            citation={"bound_id": "S1", "quote": "samples",
                      "source_id": pending[0][1]["source_id"]})
        assert daily.publish_public_intents(app, force=True)
        assert not reranker_review.pending(app.store)
    finally:
        asyncio.run(app.close())


def test_ingest_unavailable_and_unjudged_never_fill(tmp_path):
    _path, daily, app = _app(tmp_path)
    try:
        intent = _seed_intent(app, daily)
        rows = [_judged_row(SAMPLE[0], "unavailable", None)]
        rows[0]["reranker"]["reason"] = "load_failed:OSError"
        daily.ingest(app, {"batches": [_batch(daily, intent, rows)]})
        assert daily.publish_public_intents(app, force=True)
        registry = app.store.get(
            "operational", "public-intent:" + intent["id"])
        assert registry["reranker_unavailable"]["reason"] == \
            "load_failed:OSError"
        # Legacy unjudged intent batch: also held.
        rows = [lane.source(SAMPLE[1])]
        daily.ingest(app, {"batches": [_batch(daily, intent, rows)]})
        assert daily.publish_public_intents(app, force=True)
        # Status surface says filling is held and why.
        messages = reranker_status_messages({
            "reranker": {"state": "unavailable",
                         "reason": "load_failed:OSError"},
            "reranker_review": {"pending": 2, "overflow": 1}})
        assert any("充足は" in m and "保留" in m for m in messages)
        assert any("判定待ち" in m for m in messages)
    finally:
        asyncio.run(app.close())


def test_ingest_relevant_fills_same_predicate_as_lane(tmp_path):
    _path, daily, app = _app(tmp_path)
    try:
        intent = _seed_intent(app, daily)
        rows = [_judged_row(SAMPLE[0], "unrelated", 0.0),
                _judged_row(SAMPLE[1], "relevant", 0.87)]
        assert reranker.filled(rows)
        daily.ingest(app, {"batches": [_batch(daily, intent, rows)]})
        assert daily.publish_public_intents(app, force=True) == []
        events = app.store.rows("events", event_type="research_followup")
        tied = [row for _k, row in events
                if row["content"].get("intent_id") == intent["id"]]
        assert len(tied) == 1
        # Only the relevant row is tied to the intent event.
        assert len(tied[0]["content"]["source_ids"]) == 1
        assert tied[0]["content"]["reranker"]["counts"] == {
            "boundary": 0, "relevant": 1, "unavailable": 0,
            "unjudged": 0, "unrelated": 1}
    finally:
        asyncio.run(app.close())


def test_boundary_review_cap_and_expiry(tmp_path):
    _path, daily, app = _app(tmp_path)
    try:
        intent = _seed_intent(app, daily)
        rows = []
        for index in range(reranker_review.MAX_PENDING + 2):
            sample = {"DOI": f"10.1234/x{index}",
                      "title": [f"Boundary {index}"],
                      "abstract": "Boundary material body text here."}
            rows.append((digest([f"https://doi.org/10.1234/x{index}",
                                 sample["abstract"]]),
                         _judged_row(sample, "boundary", 0.2)))
        queued, overflow = [], []
        for start in range(0, len(rows), reranker_review.MAX_PER_BATCH):
            q, o = reranker_review.queue(
                app.store, intent_id=intent["id"],
                intent_origin=intent["origin"],
                question=intent["question"], target=intent["target"],
                gap=intent["gap"], goal=intent["goal"],
                rows=rows[start:start + reranker_review.MAX_PER_BATCH],
                now_ts=NOW)
            queued += q
            overflow += o
        # One intent: at most MAX_PER_INTENT pending plus
        # MAX_OVERFLOW_PER_INTENT reserve, however many arrive.
        assert len(queued) == reranker_review.MAX_PER_INTENT
        assert len(overflow) == reranker_review.MAX_OVERFLOW_PER_INTENT
        status = reranker_review.status(app.store, now_ts=NOW)
        assert status["pending"] == reranker_review.MAX_PER_INTENT
        assert status["overflow"] == \
            reranker_review.MAX_OVERFLOW_PER_INTENT
        assert status["dropped_over_cap"] == 6
        # Expiry (24h) closes pending and overflow, no filling,
        # and the expired count is visible in status.
        assert reranker_review.TTL_SECONDS == 24 * 3600
        closed = reranker_review.expire(
            app.store, now_ts=NOW + reranker_review.TTL_SECONDS + 1)
        assert len(closed) == (reranker_review.MAX_PER_INTENT
                               + reranker_review.MAX_OVERFLOW_PER_INTENT)
        status = reranker_review.status(
            app.store, now_ts=NOW + reranker_review.TTL_SECONDS + 1)
        assert status["expired"] == len(closed)
        assert status["pending"] == 0
        assert daily.publish_public_intents(app, force=True)
    finally:
        asyncio.run(app.close())


def test_learning_gap_harvest_uses_eva_search_query_and_target(tmp_path):
    _path, daily, app = _app(tmp_path)
    try:
        body = "Knockout format and qualification conditions."
        key = digest(["https://doi.org/10.1234/q", body])
        app.store.put("research_sources", key, {
            "title": "World cup knockout", "body": body,
            "provider": "Crossref", "doi": "10.1234/q",
            "url": "https://doi.org/10.1234/q", "daily_public": True,
            "claim_ids": [], "query": "world cup"})
        app.store.put("operational", "session1", {
            "kind": "cognition_session", "state": "waiting",
            "seed": {"table": "research_followup", "record": "ev1",
                     "label": "seed label",
                     "origin_source_ids": [key]},
            "reasoning": {
                "question": "進行方式は？", "goal": "理解する",
                "missing": "出場条件と進行方式の原文",
                "search_query": "world cup knockout qualification",
                "target": "world cup knockout"}})
        intents = daily.publish_public_intents(app, force=True)
        assert len(intents) == 1
        assert intents[0]["origin"] == "public_learning_gap"
        assert intents[0]["query"] == \
            "world cup knockout qualification"
        assert intents[0]["target"] == "world cup knockout"
        assert intent_mod.query_variants(intents[0])[0] == \
            "world cup knockout qualification"
    finally:
        asyncio.run(app.close())
