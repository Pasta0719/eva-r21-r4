"""Boundary review dedicated lane: admission bypasses the ordinary
queue, verdicts are required and citation-bound with reasoned
returns, overflow promotes in score order, inflow is capped per
intent, and an unjudged intent is not re-searched."""
import asyncio
import time

from eva.cognition import session
from eva.kernel import digest
from eva.research import reranker_review
from test_reranker import NOW, _app, _batch, _judged_row, _seed_intent
from test_daily_desktop import SAMPLE


def _queue(app, intent, scores, start=0, now_ts=NOW):
    rows = []
    for offset, score in enumerate(scores):
        index = start + offset
        sample = {"DOI": f"10.1234/b{index}",
                  "title": [f"Boundary {index}"],
                  "abstract": f"Boundary material body {index} text."}
        row = _judged_row(sample, "boundary", score)
        source_id = digest([row["url"], row["body"]])
        app.store.put("research_sources", source_id, {
            **row, "daily_public": True, "claim_ids": []})
        rows.append((source_id, row))
    return reranker_review.queue(
        app.store, intent_id=intent["id"],
        intent_origin=intent["origin"], question=intent["question"],
        target=intent["target"], gap=intent["gap"],
        goal=intent["goal"], query=intent["query"], rows=rows,
        now_ts=now_ts)


def test_queue_score_order_per_intent_cap_and_next_candidate(tmp_path):
    _path, daily, app = _app(tmp_path)
    try:
        intent = _seed_intent(app, daily)
        # Arrival order is low-first; the lane must take the
        # highest scores, at most 2 pending + 2 reserve.
        queued, overflow = _queue(app, intent, [0.03, 0.45, 0.10, 0.30])
        pending = reranker_review.pending(app.store, now_ts=NOW)
        assert [row["score"] for _k, row in pending] == [0.45, 0.30]
        assert len(queued) == 2 and len(overflow) == 2
        # Judging the top unrelated promotes the next candidate
        # (highest overflow score) into the freed slot.
        top_id = pending[0][0].removeprefix(reranker_review.PREFIX)
        reranker_review.apply_verdict(
            app.store, top_id, "unrelated",
            citation={"quote": "Boundary material body",
                      "source_id": pending[0][1]["source_id"]},
            now_ts=NOW)
        scores = [row["score"] for _k, row in
                  reranker_review.pending(app.store, now_ts=NOW)]
        assert scores == [0.30, 0.10]
        # A relevant verdict fills and supersedes the rest.
        nxt = reranker_review.pending(app.store, now_ts=NOW)[0]
        reranker_review.apply_verdict(
            app.store, nxt[0].removeprefix(reranker_review.PREFIX),
            "relevant",
            citation={"quote": "Boundary material body",
                      "source_id": nxt[1]["source_id"]}, now_ts=NOW)
        status = reranker_review.status(app.store, now_ts=NOW)
        assert status["pending"] == 0 and status["overflow"] == 0
        assert status["judged"] == 2 and status["superseded"] == 2
    finally:
        asyncio.run(app.close())


def test_global_cap_promotes_highest_overflow_first(tmp_path):
    _path, daily, app = _app(tmp_path)
    try:
        intent = _seed_intent(app, daily)
        # Fill the lane with other intents' low scores.
        for n in range(4):
            other = {**intent, "id": digest(["other", n])}
            _queue(app, other, [0.05, 0.06], start=100 + n * 10)
        assert reranker_review.status(app.store, now_ts=NOW)[
            "pending"] == reranker_review.MAX_PENDING
        queued, overflow = _queue(app, intent, [0.49, 0.48], start=200)
        assert queued == [] and len(overflow) == 2
        # Free one slot: the highest overflow score promotes,
        # not the earliest arrival.
        victim = reranker_review.pending(app.store, now_ts=NOW)[-1]
        reranker_review.apply_verdict(
            app.store, victim[0].removeprefix(reranker_review.PREFIX),
            "unrelated",
            citation={"quote": "Boundary material body",
                      "source_id": victim[1]["source_id"]}, now_ts=NOW)
        scores = [row["score"] for _k, row in
                  reranker_review.pending(app.store, now_ts=NOW)]
        assert 0.49 in scores and 0.48 not in scores
    finally:
        asyncio.run(app.close())


def test_direct_search_beyond_400_operational_rows(tmp_path):
    _path, daily, app = _app(tmp_path)
    try:
        intent = _seed_intent(app, daily)
        _queue(app, intent, [0.2])
        for n in range(600):
            app.store.put("operational", f"dummy:{n}",
                          {"kind": "dummy", "n": n})
        assert len(reranker_review.pending(app.store, now_ts=NOW)) == 1
        assert reranker_review.status(app.store, now_ts=NOW)[
            "pending"] == 1
        assert reranker_review.next_batch(app.store, now_ts=NOW)
        assert intent["id"] in reranker_review.blocked_intent_ids(
            app.store, now_ts=NOW)
    finally:
        asyncio.run(app.close())


def test_reject_verdict_reason_feedback_and_cap(tmp_path):
    _path, daily, app = _app(tmp_path)
    try:
        intent = _seed_intent(app, daily)
        _queue(app, intent, [0.2])
        rid = reranker_review.pending(
            app.store, now_ts=NOW)[0][0].removeprefix(
                reranker_review.PREFIX)
        for attempt in range(reranker_review.MAX_PRESENTATIONS):
            updated = reranker_review.reject_verdict(
                app.store, rid, "引用が照合できません", now_ts=NOW)
            assert updated["feedback"]["reason"] == "引用が照合できません"
        assert updated["state"] == "expired"
        status = reranker_review.status(app.store, now_ts=NOW)
        assert status["expired"] == 1 and status["pending"] == 0
        # Expired reviews unblock re-search.
        assert intent["id"] not in reranker_review.blocked_intent_ids(
            app.store, now_ts=NOW)
    finally:
        asyncio.run(app.close())


class FakeDeliberation:
    def __init__(self, replies):
        self.replies = list(replies)
        self.packets = []
        self.schemas = []

    async def infer(self, name, instructions, packet, schema, **kw):
        self.packets.append(packet)
        self.schemas.append(schema)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply, "fake-model"


def _boundary_session(app, daily, intent, scores=(0.4, 0.3)):
    _queue(app, intent, list(scores), now_ts=time.time())
    row = session._admit_boundary_review(app)
    assert row is not None and row["seed"]["table"] == "reranker_review"
    return row


def test_light_batch_one_inference_required_verdicts(tmp_path):
    _path, daily, app = _app(tmp_path)
    try:
        intent = _seed_intent(app, daily)
        row = _boundary_session(app, daily, intent)
        review_ids = row["seed"]["review_ids"]
        assert len(review_ids) == 2
        fake = FakeDeliberation([{"relevance_verdicts": [
            {"review_id": review_ids[0],
             "relevance_verdict": "relevant",
             "quote": "Boundary material body"},
            {"review_id": review_ids[1],
             "relevance_verdict": "unrelated",
             "quote": "Boundary material body"}]}])
        app.deliberation = fake
        done = asyncio.run(session.step(app, row))
        assert done["state"] == "finished"
        assert len(fake.packets) == 1          # one light inference
        packet = fake.packets[0]
        assert set(packet) == {"boundary_review", "cognition_stage"}
        assert len(packet["boundary_review"]["candidates"]) == 2
        schema = fake.schemas[0]
        assert schema["required"] == ["relevance_verdicts"]
        verdicts = schema["properties"]["relevance_verdicts"]
        assert verdicts["minItems"] == 2
        assert verdicts["items"]["required"] == [
            "review_id", "relevance_verdict", "quote"]
        status = reranker_review.status(app.store)
        assert status["judged"] == 2 and status["pending"] == 0
        registry = app.store.get(
            "operational", "public-intent:" + intent["id"])
        assert registry["state"] == "filled"
    finally:
        asyncio.run(app.close())


def test_unbound_citation_returned_with_reason_then_represented(
        tmp_path):
    _path, daily, app = _app(tmp_path)
    try:
        intent = _seed_intent(app, daily)
        row = _boundary_session(app, daily, intent, scores=(0.4,))
        rid = row["seed"]["review_ids"][0]
        fake = FakeDeliberation([
            {"relevance_verdicts": [
                {"review_id": rid, "relevance_verdict": "relevant",
                 "quote": "this quote is not in the excerpt"}]},
            {"relevance_verdicts": [
                {"review_id": rid, "relevance_verdict": "unrelated",
                 "quote": "Boundary material body"}]}])
        app.deliberation = fake
        asyncio.run(session.step(app, row))
        record = app.store.get(
            "operational", reranker_review.PREFIX + rid)
        assert record["state"] == "pending"     # not filled, not lost
        assert "照合できません" in record["feedback"]["reason"]
        # Re-presented through the dedicated lane, feedback shown.
        row2 = session._admit_boundary_review(app)
        assert row2 is not None and row2["id"] != row["id"]
        asyncio.run(session.step(app, row2))
        assert "照合できません" in str(
            fake.packets[1]["boundary_review"]["candidates"][0]
            .get("feedback"))
        record = app.store.get(
            "operational", reranker_review.PREFIX + rid)
        assert record["state"] == "judged"
        assert record["verdict"] == "unrelated"
    finally:
        asyncio.run(app.close())


def test_dedicated_admission_bypasses_ready_backlog(tmp_path):
    _path, daily, app = _app(tmp_path)
    try:
        intent = _seed_intent(app, daily)
        _queue(app, intent, [0.4], now_ts=time.time())
        # A ready backlog far past the ordinary admission cap.
        for n in range(15):
            app.store.put("operational", f"cognition-session:dummy{n}", {
                "id": f"cognition-session:dummy{n}",
                "kind": session.KIND, "state": "ready",
                "seed": {"table": "research_followup",
                         "record": f"ev{n}", "content": f"c{n}",
                         "label": "dummy"},
                "refs": [], "journal": [], "reason_calls": 0,
                "action_calls": 0, "stage": "reason",
                "failures": 0, "failed_intents": [],
                "completed_intents": [], "at": "2026-01-01T00:00:00+00:00"})
        row = session.next_session(app)
        assert row is not None
        assert row["seed"]["table"] == "reranker_review"
        # Pending chat yields: the lane does not stop dialogue.
        app.chat_pending = True
        row2 = session.next_session(app)
        assert row2 is None or \
            row2["seed"]["table"] != "reranker_review"
    finally:
        asyncio.run(app.close())
