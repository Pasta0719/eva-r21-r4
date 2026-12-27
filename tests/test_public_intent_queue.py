"""Purposeful public intents: EVA's goal/gap/question/search_query
reach the public lane through a queue, public-origin only; title
association is the empty-queue fallback."""
import asyncio
import time

import httpx
import pytest

from eva.app import EVA
from eva.daily import Daily, profile
from eva.kernel import digest
from eva.research import public_intent as intent_mod
from eva.research import public_lane as lane
from test_daily_desktop import SAMPLE, response, workspace

EPOCH = "e"
NOW = 1_700_000_000.0


def make_intent(**overrides):
    fields = {"origin": "public_source",
              "query": "quantum dot emission efficiency temperature",
              "target": "量子ドット", "gap": "発光効率の温度依存",
              "question": "量子ドットの発光効率は温度でどう変わるか？",
              "goal": "発光素子の条件を理解する", "created_at": NOW}
    fields.update(overrides)
    return intent_mod.make_intent(**fields)


# -- origin classification (two layers, fail-closed) -------------------

@pytest.mark.parametrize("origin", ["dialogue", "private_context",
                                    "evaluation_vault", "unknown", "",
                                    None])
def test_non_public_origins_never_enter_queue(origin):
    assert make_intent(origin=origin) is None


def test_validate_rejects_tampered_expired_and_relabelled():
    intent = make_intent()
    assert intent_mod.validate(intent, now_ts=NOW + 60)["id"] == intent["id"]
    # Relabelling a private intent as public breaks the id binding.
    assert intent_mod.validate({**intent, "origin": "dialogue"},
                               now_ts=NOW) is None
    assert intent_mod.validate({**intent, "query": "owner private topic"},
                               now_ts=NOW) is None
    assert intent_mod.validate(intent,
                               now_ts=NOW + intent_mod.TTL_SECONDS + 1) is None


def test_query_variants_use_eva_words_and_reformulate():
    variants = intent_mod.query_variants(make_intent())
    assert variants[0] == "quantum dot emission efficiency temperature"
    assert len(variants) == intent_mod.MAX_ATTEMPTS
    assert len({v.casefold() for v in variants}) == len(variants)
    # No search_query: mechanical target + gap.
    mechanical = intent_mod.query_variants(make_intent(query=""))
    assert mechanical[0].startswith("量子ドット")
    assert "発光効率" in mechanical[0]


def test_select_rotates_dedupes_and_expires():
    first, second = make_intent(), make_intent(
        query="river sediment transport", target="河川",
        gap="土砂輸送量", question="河川の土砂輸送量は何で決まるか？")
    queue = intent_mod.dedupe([first, first, second])
    assert [item["id"] for item in queue] == [first["id"], second["id"]]
    picked, query, _ = intent_mod.select(queue, {}, now_ts=NOW)
    assert picked["id"] == first["id"]
    # After one empty attempt the next intent goes first (rotation),
    # then the first returns with a different query (reformulation).
    attempts = {first["id"]: {"attempts": 1, "filled": False}}
    picked, _, _ = intent_mod.select(queue, attempts, now_ts=NOW)
    assert picked["id"] == second["id"]
    attempts[second["id"]] = {"attempts": 1, "filled": False}
    picked, query, _ = intent_mod.select(queue, attempts, now_ts=NOW)
    assert picked["id"] == first["id"]
    assert query != first["query"]
    # Filled / exhausted / expired intents are not selectable.
    attempts = {first["id"]: {"attempts": 1, "filled": True},
                second["id"]: {"attempts": intent_mod.MAX_ATTEMPTS,
                               "filled": False}}
    assert intent_mod.select(queue, attempts, now_ts=NOW) is None
    assert intent_mod.select(queue, {},
                             now_ts=NOW + intent_mod.TTL_SECONDS + 1) is None


# -- lane execution ------------------------------------------------------

def _lane_setup(root, intents, frontier=None):
    lane.publish(root / "permission.json",
                 {"epoch": EPOCH, "providers": ["Crossref", "Web"]})
    lane.publish(root / intent_mod.QUEUE_FILE,
                 {"format": intent_mod.FORMAT, "epoch": EPOCH,
                  "intents": intents})
    if frontier is not None:
        lane.publish(lane.provider_state(root, "Crossref"),
                     {"epoch": EPOCH, "frontier": frontier,
                      "attempted_queries": [], "batches": []})


def _step(root, rows, clock):
    calls = []

    def handle(request):
        calls.append(str(request.url))
        return response(rows)

    async def go():
        async with httpx.AsyncClient(
                transport=httpx.MockTransport(handle)) as http:
            await lane.step(root, http, EPOCH, clock=lambda: clock,
                            judge_scorer=lambda _t, docs: [0.9] * len(docs))

    asyncio.run(go())
    return calls


def test_lane_searches_intent_before_title_association(tmp_path):
    frontier = [{"title": "ocean circulation patterns",
                 "url": "https://example.org/a", "body": "x",
                 "provider": "Crossref", "reference": "10.1234/z"}]
    assert lane.choose(frontier, [])
    _lane_setup(tmp_path, [make_intent(created_at=time.time())], frontier)
    calls = _step(tmp_path, SAMPLE, time.time())
    assert calls and "quantum+dot+emission" in calls[0]
    state = lane.read(lane.provider_state(tmp_path, "Crossref"))
    batch = state["batches"][-1]
    assert batch["intent_id"] == make_intent()["id"]
    assert batch["intent_question"].startswith("量子ドットの発光効率")
    assert batch["question_scope"] == "intent_gap"
    assert state["intent_attempts"][batch["intent_id"]]["filled"] is True


def test_lane_empty_queue_keeps_title_association(tmp_path):
    frontier = [{"title": "ocean circulation patterns",
                 "url": "https://example.org/a", "body": "x",
                 "provider": "Crossref", "reference": "10.1234/z"}]
    _lane_setup(tmp_path, [], frontier)
    calls = _step(tmp_path, SAMPLE, time.time())
    assert calls and "ocean+circulation" in calls[0]
    state = lane.read(lane.provider_state(tmp_path, "Crossref"))
    assert "intent_id" not in state["batches"][-1]


def test_lane_ignores_stale_epoch_and_private_origin_queue(tmp_path):
    private = {**make_intent(created_at=time.time()),
               "origin": "private_context"}
    _lane_setup(tmp_path, [private])
    queue = lane.read(tmp_path / intent_mod.QUEUE_FILE)
    lane.publish(tmp_path / intent_mod.QUEUE_FILE,
                 {**queue, "epoch": "previous-grant"})
    calls = _step(tmp_path, SAMPLE, time.time())
    # Bootstrap sample fetch, never the queued private query.
    assert calls and "quantum" not in calls[0]
    _lane_setup(tmp_path, [private])
    calls = _step(tmp_path, SAMPLE, time.time() + 3600)
    assert all("quantum" not in call for call in calls)


def test_lane_empty_result_rotates_and_reformulates(tmp_path):
    first = make_intent(created_at=time.time())
    second = make_intent(query="river sediment transport",
                         target="河川", gap="土砂輸送量",
                         question="河川の土砂輸送量は何で決まるか？",
                         created_at=time.time())
    _lane_setup(tmp_path, [first, second])
    clock = time.time()
    calls = _step(tmp_path, [], clock)
    assert "quantum+dot" in calls[0]
    calls = _step(tmp_path, [], clock + 61)
    assert "river+sediment" in calls[0]  # rotated, not stuck retrying
    calls = _step(tmp_path, [], clock + 122)
    assert "quantum" not in calls[0] or "emission+efficiency+temperature" \
        not in calls[0]  # reformulated, not the identical string


# -- producer: harvest classification + ingest + feedback ---------------

def _app(tmp_path):
    path = workspace(tmp_path)
    daily = Daily(path, public_providers=["Crossref"])
    app = EVA(path / "eva.db", path / "experiments", daily=daily)
    daily.configure(app)
    daily.permit(True)
    return path, daily, app


def _public_source(app, title="Quantum dot emission study"):
    body = "Emission efficiency was measured across temperatures."
    key = digest(["https://doi.org/10.1234/q", body])
    app.store.put("research_sources", key, {
        "title": title, "body": body, "provider": "Crossref",
        "doi": "10.1234/q", "url": "https://doi.org/10.1234/q",
        "daily_public": True, "claim_ids": [], "query": "quantum dot"})
    return key


def _thought(app, key, **overrides):
    row = {"id": key, "origin_module": "Curiosity",
           "triggering_event_ids": [], "concept_ids": [],
           "hypothesis": "発光効率の条件を確認する",
           "proposed_activity": "research", "status": "candidate",
           "question": "量子ドットの発光効率は温度でどう変わるか？",
           "search_query": "quantum dot emission efficiency temperature",
           "goal_ids": [], "evidence_ids": [], "contributions": [],
           "private": False, "priority": .5}
    row.update(overrides)
    app.store.put("thoughts", key, row)
    return row


def test_harvest_only_public_origin_intents(tmp_path):
    _path, daily, app = _app(tmp_path)
    try:
        source = _public_source(app)
        _thought(app, "public", evidence_ids=[source])
        _thought(app, "private", evidence_ids=[source], private=True,
                 search_query="owner private topic")
        # Dialogue-derived: non-private flag but no public evidence.
        _thought(app, "dialogue", search_query="dialogue derived topic")
        # Private goal linked: the intent may derive from it.
        app.store.put("goals", "g1", {"description": "私的な目標",
                                      "private": True, "status": "active"})
        _thought(app, "private-goal", evidence_ids=[source],
                 goal_ids=["g1"], search_query="private goal topic")
        intents = daily.publish_public_intents(app, force=True)
        assert [item["query"] for item in intents] == [
            "quantum dot emission efficiency temperature"]
        assert intents[0]["origin"] == "public_source"
        queue = lane.read(daily.public / intent_mod.QUEUE_FILE)
        assert queue["epoch"] == daily.epoch
        assert queue["intents"][0]["question"].startswith("量子ドット")
    finally:
        asyncio.run(app.close())


def test_harvest_learning_gap_session_and_template_exclusion(tmp_path):
    _path, daily, app = _app(tmp_path)
    try:
        source = _public_source(app)
        app.store.put("operational", "session1", {
            "kind": "cognition_session", "state": "waiting",
            "seed": {"table": "research_followup", "record": "ev1",
                     "label": "量子ドット発光",
                     "origin_source_ids": [source]},
            "reasoning": {"question": "発光効率の温度依存は？",
                          "goal": "条件を理解する",
                          "missing": "発光効率の温度依存の実測"}})
        # Same shape seeded by dialogue material: never flows.
        app.store.put("operational", "session2", {
            "kind": "cognition_session", "state": "waiting",
            "seed": {"table": "dialogue", "record": "ev2",
                     "label": "私的な相談",
                     "origin_source_ids": [source]},
            "reasoning": {"question": "私的な問い", "missing": "私的な不足"}})
        intents = daily.publish_public_intents(app, force=True)
        assert len(intents) == 1
        assert intents[0]["origin"] == "public_learning_gap"
        assert intent_mod.query_variants(intents[0])[0].startswith(
            "量子ドット発光")
    finally:
        asyncio.run(app.close())


def test_ingest_uses_original_question_and_fills_intent(tmp_path):
    _path, daily, app = _app(tmp_path)
    try:
        source = _public_source(app)
        _thought(app, "public", evidence_ids=[source])
        intent = daily.publish_public_intents(app, force=True)[0]
        judged = lane.source(SAMPLE[0])
        judged["reranker"] = {"band": "relevant", "score": 0.9,
                              "reason": ""}
        group = {"epoch": daily.epoch, "query": intent["query"],
                 "at": "2026-01-01",
                 "sources": [judged],
                 "question_scope": "intent_gap", "query_evidence": [],
                 "intent_id": intent["id"],
                 "intent_origin": intent["origin"],
                 "intent_question": intent["question"],
                 "intent_goal": intent["goal"],
                 "intent_gap": intent["gap"]}
        daily.ingest(app, {"batches": [{**group, "id": digest(group)}]})
        events = app.store.rows("events", event_type="research_followup")
        assert len(events) == 1
        content = events[0][1]["content"]
        assert content["question"] == intent["question"]
        assert content["intent_id"] == intent["id"]
        # Filled: not re-queued.
        assert daily.publish_public_intents(app, force=True) == []
    finally:
        asyncio.run(app.close())


def test_exhausted_intent_feedback_and_expiry(tmp_path):
    _path, daily, app = _app(tmp_path)
    try:
        source = _public_source(app)
        _thought(app, "public", evidence_ids=[source])
        intent = daily.publish_public_intents(app, force=True)[0]
        lane.publish(lane.provider_state(daily.public, "Crossref"), {
            "epoch": daily.epoch,
            "intent_attempts": {intent["id"]: {
                "attempts": intent_mod.MAX_ATTEMPTS, "filled": False}}})
        assert daily.publish_public_intents(app, force=True) == []
        events = app.store.rows("events", event_type="research_followup")
        feedback = [row for _key, row in events
                    if row["content"].get("intent_feedback")]
        assert len(feedback) == 1
        assert "前にも調べた" in feedback[0]["content"]["repeat_feedback"]
        assert "prepare_learning" in feedback[0]["content"]["repeat_feedback"]
        # Feedback fires once, and the intent stays out of the queue.
        assert daily.publish_public_intents(app, force=True) == []
        events = app.store.rows("events", event_type="research_followup")
        assert len([row for _key, row in events
                    if row["content"].get("intent_feedback")]) == 1
    finally:
        asyncio.run(app.close())


def test_web_lane_intent_keeps_visible_minimized_form(tmp_path, monkeypatch):
    from eva.research import browser_web as web
    _lane_setup(tmp_path, [make_intent(created_at=time.time())])
    calls = []

    async def discover(frontend, query, permitted, **kwargs):
        calls.append((query, kwargs))
        return [("https://www.iana.org/help/example-domains",
                 "Example domains", "Public text about example domains.")]

    monkeypatch.setattr(web, "discover", discover)

    async def go():
        async with httpx.AsyncClient(
                transport=httpx.MockTransport(
                    lambda req: response(SAMPLE))) as http:
            await lane.step(tmp_path, http, EPOCH, provider="Web",
                            clock=time.time,
                            edge_profile_dir=str(tmp_path / "profile"),
                            judge_scorer=lambda _t, docs: [0.9] * len(docs))

    asyncio.run(go())
    assert calls[0][0] == "quantum dot emission efficiency temperature"
    # Existing form preserved: dedicated profile, visible then minimized
    # inside discover; the intent changes only the query.
    assert calls[0][1]["edge_visible"] is True
    state = lane.read(lane.provider_state(tmp_path, "Web"))
    assert state["batches"][-1]["intent_id"] == make_intent()["id"]


def test_intent_expires_from_registry(tmp_path):
    _path, daily, app = _app(tmp_path)
    try:
        source = _public_source(app)
        _thought(app, "public", evidence_ids=[source])
        intent = daily.publish_public_intents(app, force=True)[0]
        key = "public-intent:" + intent["id"]
        record = app.store.get("operational", key)
        app.store.put("operational", key, {
            **record,
            "first_seen": time.time() - intent_mod.TTL_SECONDS - 60})
        assert daily.publish_public_intents(app, force=True) == []
        assert app.store.get("operational", key)["state"] == "expired"
    finally:
        asyncio.run(app.close())


def test_revocation_empties_queue(tmp_path):
    _path, daily, app = _app(tmp_path)
    try:
        source = _public_source(app)
        _thought(app, "public", evidence_ids=[source])
        assert daily.publish_public_intents(app, force=True)
        daily.permit(False)
        queue = lane.read(daily.public / intent_mod.QUEUE_FILE)
        assert queue["epoch"] is None and queue["intents"] == []
    finally:
        asyncio.run(app.close())


# -- registry sweep: orphan / parked / expiry (2026-12-27滞留) ---------

def _registry_row(app, intent_id, **overrides):
    row = {"kind": "public_intent", "state": "queued",
           "first_seen": time.time(), "origin": "public_source",
           "question": "q", "source_ids": [], "at": "2026-12-27T00:00:00+00:00"}
    row.update(overrides)
    app.store.put("operational", "public-intent:" + intent_id, row)
    return row


def test_sweep_closes_orphan_after_grace_and_counts(tmp_path):
    _path, daily, app = _app(tmp_path)
    try:
        now_ts = time.time()
        # Origin gone long ago: closed as orphaned by the sweep even
        # though it never harvests as a candidate again.
        _registry_row(app, "gone-old",
                      first_seen=now_ts - intent_mod.ORPHAN_GRACE_SECONDS - 60)
        # Origin gone just now: still inside the grace period.
        _registry_row(app, "gone-new", first_seen=now_ts - 60)
        # Past the designed lifetime, origin also gone: expired.
        _registry_row(app, "too-old",
                      first_seen=now_ts - intent_mod.TTL_SECONDS - 60)
        daily.publish_public_intents(app, force=True)
        states = {key: app.store.get("operational", "public-intent:" + key)
                  ["state"]
                  for key in ("gone-old", "gone-new", "too-old")}
        assert states == {"gone-old": "orphaned", "gone-new": "queued",
                          "too-old": "expired"}
        counts = daily._intent_sweep_counts
        assert counts["orphaned"] == 1 and counts["expired"] == 1
        assert counts["orphan_grace"] == 1
        # Second sweep does not re-close or resurrect anything.
        daily.publish_public_intents(app, force=True)
        assert daily._intent_sweep_counts["orphaned"] == 0
        assert app.store.get(
            "operational", "public-intent:gone-old")["state"] == "orphaned"
    finally:
        asyncio.run(app.close())


def test_sweep_parks_boundary_blocked_intent(tmp_path):
    _path, daily, app = _app(tmp_path)
    try:
        source = _public_source(app)
        _thought(app, "public", evidence_ids=[source])
        intent = daily.publish_public_intents(app, force=True)[0]
        # Boundary candidate waiting for EVA's judgement.
        app.store.put("operational", "reranker-review:r1", {
            "kind": "reranker_review", "state": "pending",
            "intent_id": intent["id"],
            "expires_at": time.time() + 3600})
        assert daily.publish_public_intents(app, force=True) == []
        record = app.store.get("operational",
                               "public-intent:" + intent["id"])
        assert record["state"] == "parked"
        assert daily._intent_sweep_counts["parked"] == 1
        assert record["expires_at"]  # designed lifetime is explicit
        # Judgement done (review closed): intent returns to the queue.
        app.store.put("operational", "reranker-review:r1", {
            "kind": "reranker_review", "state": "judged",
            "intent_id": intent["id"],
            "expires_at": time.time() + 3600})
        assert [item["id"] for item in
                daily.publish_public_intents(app, force=True)] == [intent["id"]]
        assert app.store.get("operational",
                             "public-intent:" + intent["id"])["state"] == "queued"
    finally:
        asyncio.run(app.close())


def test_orphaned_intent_is_re_received_when_origin_returns(tmp_path):
    _path, daily, app = _app(tmp_path)
    try:
        source = _public_source(app)
        _thought(app, "public", evidence_ids=[source])
        intent = daily.publish_public_intents(app, force=True)[0]
        key = "public-intent:" + intent["id"]
        record = app.store.get("operational", key)
        # Simulate the sweep having closed it while the origin was gone.
        app.store.put("operational", key, {
            **record, "state": "orphaned",
            "first_seen": time.time() - intent_mod.TTL_SECONDS - 60,
            "closed_reason": "origin_gone"})
        # Origin is back: re-received with a fresh lifetime, not
        # stuck behind the old first_seen expiry.
        intents = daily.publish_public_intents(app, force=True)
        assert [item["id"] for item in intents] == [intent["id"]]
        record = app.store.get("operational", key)
        assert record["state"] == "queued"
        assert time.time() - record["first_seen"] < 60
    finally:
        asyncio.run(app.close())
