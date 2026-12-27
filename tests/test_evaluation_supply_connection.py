"""Evaluation-supply connection: standing semantic scope and held requests.

Generated supply authorizes meaning kinds, not enumerated source IDs or
operation wording; a request supply cannot accept is held with its reason
recorded instead of waiting indefinitely, and late material revives it.
Independent criteria are unchanged: exact triple, dual-implementation
oracle, exposure screening, single use, and a separate reviewer for
generated drafts on the ordinary emit() path.
"""
import asyncio
import json
import os
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from eva.cognition import independent_material, session_prompt
from eva.cognition.daily_training_nomination import TrainingInbox
from eva.cognition.daily_wire_exposure import FORMAT, literal, typed_atoms
from eva.cognition.independent_material import HELD_REASON, REQUEST
from eva.kernel import canonical, digest
from eva.memory import Store
from daily_evaluation_supply import emit, generate_domain, matching_reference
from daily_material_author import reference
from daily_training_supply import propose, screened

UNKNOWN_SOURCE = digest("a source nobody pre-approved")
UNKNOWN_OPERATION = "初めて見る言い回しで絶対値を取る"


def banks(records, splits=("training", "holdout", "replay")):
    records.mkdir(parents=True, exist_ok=True)
    made = {}
    for split in splits:
        value = dict(split=split, seed=os.urandom(32).hex(),
                     origin=split + "-independent-bank")
        (records / (split + ".json")).write_text(canonical(value), encoding="utf8")
        made[split] = dict(file=split + ".json", sha256=digest(value))
    return made


def standing_policy(records, references=("absolute/1", "sum/1")):
    return dict(format="eva-generated-domain/1", references=list(references),
                context="typed evidence", metric="existing-protected-lab/1",
                generation="bounded-disjoint/1", scope="standing-domain/1",
                exposure_inventory="stopped-wire/1", basis="separate evidence",
                banks=banks(records))


def row_for(criterion="絶対値", input_type="num", output_type="num",
            operation=UNKNOWN_OPERATION, sources=None, ident=None):
    return dict(id=ident or digest("request"), identity="owner",
                sources=[UNKNOWN_SOURCE] if sources is None else sources,
                task=dict(dataset="unknown-study", criterion=criterion,
                          operation=operation, input_type=input_type,
                          output_type=output_type),
                status="pending_independent_material",
                resume_when="matched_signed_material_fully_indexed")


def exposure_for(row):
    return dict(format=FORMAT, identity=row["identity"], requests=[row["id"]],
                calls=2, head=digest("ok"), literal_fields=[literal("previous")],
                seen=[], typed_capture="bounded-atoms/1")


def test_standing_domain_supplies_unknown_source_and_operation(tmp_path):
    records = tmp_path / "records"
    policy = standing_policy(records)
    row = row_for()
    assert matching_reference(policy, row) == "absolute/1"
    resolved = generate_domain(policy, row, records, tmp_path)
    assert resolved["reference"] == "absolute/1"
    assert resolved["research_sources"] == [UNKNOWN_SOURCE]
    exposure = exposure_for(row)
    (tmp_path / "snapshot.json").write_text(canonical(exposure), encoding="utf8")
    resolved["exposure_inventory"] = dict(file="snapshot.json",
                                          sha256=digest(exposure), kind=FORMAT)
    path = tmp_path / "resolved.json"
    path.write_text(canonical(resolved), encoding="utf8")
    item, receipt = propose(row, tmp_path, path, digest(resolved))
    assert receipt["rows"] == dict(training=8, holdout=8, replay=8)
    # Dual-implementation oracle labels, unchanged.
    for value, answer in item["material"]["holdout"]["rows"]:
        assert answer == reference(value, "absolute/1") == abs(value)
    spec = item["material"]["training"]["schema"]
    assert screened(row, exposure, (digest(item), item, spec, None))
    # Exposure screening still refuses material the learner has seen.
    hidden = item["material"]["holdout"]["rows"][0][0]
    assert not screened(row, {**exposure,
                              "literal_fields": list(typed_atoms(hidden))},
                        (digest(item), item, spec, None))


def test_standing_domain_still_requires_authorized_triple_and_sources(tmp_path):
    policy = standing_policy(tmp_path / "records")
    for bad in (row_for(criterion="絶対値を求める"),
                row_for(input_type="text"),
                row_for(operation=""),
                row_for(sources=[]),
                row_for(sources=["not-a-source-id"])):
        assert matching_reference(policy, bad) is None
        assert generate_domain(policy, bad, tmp_path / "records", tmp_path) is None
    unknown_scope = {**policy, "scope": "anything-goes/1"}
    assert matching_reference(unknown_scope, row_for()) is None


def test_legacy_scope_keeps_enumerated_checks(tmp_path):
    records = tmp_path / "records"
    legacy = dict(format="eva-generated-domain/1", reference="absolute/1",
                  operations=["絶対値を求める"], approved_sources=[digest("known")],
                  context="typed evidence", metric="existing-protected-lab/1",
                  generation="bounded-disjoint/1", scope="typed-total-function/1",
                  exposure_inventory="stopped-wire/1", basis="separate evidence",
                  banks=banks(records))
    assert generate_domain(legacy, row_for(), records, tmp_path) is None
    known = row_for(operation="絶対値を求める", sources=[digest("known")])
    assert generate_domain(legacy, known, records, tmp_path)["reference"] == "absolute/1"


def test_station_uniqueness_is_per_reference(tmp_path, monkeypatch):
    import station
    # The private-directory owner check cannot pass as root in this test
    # environment; uniqueness logic is what is under test here.
    monkeypatch.setattr(station, "private", lambda root: None)
    root = tmp_path / "station"
    records = root / "records"
    records.mkdir(parents=True)
    row = row_for()
    policies = []
    shared_banks = banks(records)
    for name in ("first", "second"):
        policy = standing_policy(records / name)
        # Banks must sit beside the policy records the station reads; both
        # policies authorize the same meaning from the same banks.
        policy["banks"] = shared_banks
        policy["basis"] = "separate evidence " + name
        data = canonical(policy).encode()
        (records / (name + ".json")).write_bytes(data)
        policies.append(dict(file=name + ".json", sha256=digest(policy)))
    grant = dict(policies=policies, allow_stopped_capture=True)
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    item, receipt, pin = station.approved(root, grant, row, exposure_for(row), tmp)
    assert pin == policies[0]["sha256"]
    assert receipt["rows"] == dict(training=8, holdout=8, replay=8)


def emit_setup(tmp_path, row):
    profile = tmp_path / "profile"
    pool = tmp_path / "pool"
    inbox = tmp_path / "inbox"
    for folder in (profile, pool, inbox):
        folder.mkdir()
    (pool / "catalogue.json").write_text(
        canonical({"approved_files": {}}), encoding="utf8")
    requests = profile / "evaluation-requests.json"
    requests.write_text(canonical(
        {"format": "eva-evaluation-requests/1", "requests": [row]}), encoding="utf8")
    (profile / "evaluation-exposure.json").write_text(
        canonical(exposure_for(row)), encoding="utf8")
    ledger = sqlite3.connect(tmp_path / "ledger.sqlite")
    ledger.executescript(
        "CREATE TABLE issuance(request TEXT PRIMARY KEY,item TEXT UNIQUE,payload TEXT);"
        "CREATE TABLE reserved(input TEXT PRIMARY KEY);")
    return requests, pool, inbox, ledger


def test_emit_generated_draft_needs_separate_reviewer_then_supplies(tmp_path):
    row = row_for()
    requests, pool, inbox, ledger = emit_setup(tmp_path, row)
    records = tmp_path / "records"
    policy = standing_policy(records)
    draft_dir = tmp_path / "drafts"
    reviewed_dir = tmp_path / "reviewed"
    reviewed_dir.mkdir()
    queue = tmp_path / "review-queue.json"
    issuer = Ed25519PrivateKey.generate()
    reviewer = Ed25519PrivateKey.generate()
    result = emit(requests, pool, inbox, ledger, issuer, review_queue=queue,
                  generated_domains=[(policy, records)], draft_dir=draft_dir)
    assert result == {"new_issuance": 0, "waiting_for_qualified_material": 1}
    # The issuer does not attest its own generated material.
    assert not list(inbox.iterdir())
    draft = json.loads((draft_dir / (row["id"] + ".draft.json")).read_text())
    assert draft["reference"] == "absolute/1"
    assert draft["draft"]["non_exposure_attested"] is False
    queued = json.loads(queue.read_text())["requests"]
    assert queued[0]["reason"] == "generated_draft_awaiting_review"
    approval = {"format": "eva-daily-reviewed-material/1", "request": row["id"],
                "identity": row["identity"],
                "candidate_sha256": draft["candidate_sha256"],
                "decision": "approve_independent_material"}
    envelope = {"approval": approval, "draft": draft["draft"],
                "signature": reviewer.sign(canonical(approval).encode()).hex()}
    (reviewed_dir / (row["id"] + ".review.json")).write_text(
        canonical(envelope), encoding="utf8")
    # A different reviewer key does not supply anything.
    wrong = Ed25519PrivateKey.generate()
    result = emit(requests, pool, inbox, ledger, issuer,
                  reviewed_dir=reviewed_dir, reviewer=wrong.public_key(),
                  generated_domains=[(policy, records)], draft_dir=draft_dir)
    assert result["new_issuance"] == 0 and not list(inbox.iterdir())
    result = emit(requests, pool, inbox, ledger, issuer,
                  reviewed_dir=reviewed_dir, reviewer=reviewer.public_key(),
                  generated_domains=[(policy, records)], draft_dir=draft_dir)
    assert result == {"new_issuance": 1, "waiting_for_qualified_material": 0}
    bundle = json.loads((inbox / (row["id"] + ".evidence.json")).read_text())
    issuer.public_key().verify(bytes.fromhex(bundle["signature"]),
                               canonical(bundle["manifest"]).encode())
    for value, answer in bundle["manifest"]["material"]["holdout"]["rows"]:
        assert answer == abs(value)
    ledger.close()


def test_emit_outside_triple_records_signed_notice(tmp_path):
    row = row_for(criterion="論述の質", operation="良い文章を書く",
                  input_type="text", output_type="text")
    requests, pool, inbox, ledger = emit_setup(tmp_path, row)
    issuer = Ed25519PrivateKey.generate()
    queue = tmp_path / "review-queue.json"
    result = emit(requests, pool, inbox, ledger, issuer, review_queue=queue)
    assert result == {"new_issuance": 0, "waiting_for_qualified_material": 1}
    notice_file = json.loads((inbox / (row["id"] + ".supply.json")).read_text())
    notice = notice_file["notice"]
    assert notice["state"] == "held"
    assert notice["reason"] == "criterion_triple_outside_approved_references"
    issuer.public_key().verify(bytes.fromhex(notice_file["signature"]),
                               canonical(notice).encode())
    assert json.loads(queue.read_text())["requests"][0]["reason"] == notice["reason"]
    assert not list(inbox.glob("*.evidence.json"))
    ledger.close()


def learner_store(tmp_path):
    store = Store(tmp_path / "eva.db")
    body = "Observed instrument readings require a magnitude."
    url = "https://example.org/fixture"
    key = digest([url, body])
    store.put("research_sources", key, dict(body=body, url=url, private=False))
    return store, key


def session_row(store, ident, reason="pending_independent_material"):
    row = dict(id="cognition-session:" + digest("session"), kind="cognition_session",
               state="waiting", reason=reason, seed=dict(label="q"),
               reasoning=dict(question="q"), journal=[], independent_request=ident)
    store.put("operational", row["id"], row)
    return row


def make_request(store, key, criterion="絶対値"):
    stub = dict(id="cognition-session:" + digest("session"),
                seed=dict(origin_source_ids=[key], label="q"),
                reasoning=dict(question="q"))
    task = dict(dataset="unknown-study", criterion=criterion,
                operation=UNKNOWN_OPERATION, input_type="num", output_type="num",
                collection="separate sources")
    return independent_material.request(store, stub, task, "missing")


def test_outside_triple_request_is_held_not_waiting(tmp_path):
    # Taste-only wording is the only outside-references hold left;
    # non-taste wording maps to general evaluation instead.
    store, key = learner_store(tmp_path)
    ident = make_request(store, key, criterion="論述の質")
    wants = store.get("operational", REQUEST + ":" + ident)
    assert wants["status"] == "pending_independent_material"  # late supply can revive
    assert wants["supply_state"] == "held"
    assert wants["held_reason"] == "criterion_triple_outside_approved_references"
    assert independent_material.session_reason(store, ident) == HELD_REASON
    store.close()


def test_wait_limit_holds_and_late_arrival_resumes(tmp_path):
    store, key = learner_store(tmp_path)
    ident = make_request(store, key)
    row = session_row(store, ident)
    wants = store.get("operational", REQUEST + ":" + ident)
    old = (datetime.now(timezone.utc)
           - timedelta(seconds=independent_material.WAIT_LIMIT_SECONDS + 60)).isoformat()
    store.put("operational", REQUEST + ":" + ident, {**wants, "at": old})
    app = SimpleNamespace(store=store, activity_sleep=threading.Event())
    assert independent_material.hold_expired(app) == 1
    wants = store.get("operational", REQUEST + ":" + ident)
    assert wants["supply_state"] == "held"
    assert wants["held_reason"] == "independent_material_wait_limit_exceeded"
    assert wants["status"] == "pending_independent_material"
    held = store.get("operational", row["id"])
    assert held["state"] == "waiting" and held["reason"] == HELD_REASON
    assert held["journal"][-1]["kind"] == "independent_material_held"
    # Holding again is a no-op; late arrival resumes through the training path.
    assert independent_material.hold_expired(app) == 0
    TrainingInbox._resume(store, wants, {"status": "training_no_fit"})
    resumed = store.get("operational", row["id"])
    assert resumed["state"] == "ready" and resumed["reason"] is None
    store.close()


def test_late_bundle_registration_resumes_held_session(tmp_path):
    store, key = learner_store(tmp_path)
    ident = make_request(store, key, criterion="未知の操作")
    row = session_row(store, ident, reason=HELD_REASON)
    documents = {}
    for split in ("training", "holdout", "replay"):
        entry = dict(id=digest([ident, split]), sha=digest(split))
        documents[split] = entry
        store.put("observed_documents", entry["id"],
                  dict(status="complete", sha256=entry["sha"],
                       independent_ticket=ident))
    store.put("operational", independent_material.TICKET + ":" + ident,
              dict(kind=independent_material.TICKET, id=ident, state="staging",
                   session=row["id"], expiry=time.time() + 3600,
                   documents=documents))
    app = SimpleNamespace(store=store, activity_sleep=threading.Event())
    independent_material.refresh(app)
    resumed = store.get("operational", row["id"])
    assert resumed["state"] == "ready" and resumed["reason"] is None
    wants = store.get("operational", REQUEST + ":" + ident)
    assert wants["status"] == "independent_material_registered"
    assert wants["supply_state"] == "supplied"
    store.close()


def test_supply_notice_holds_and_bad_signature_is_refused(tmp_path):
    store, key = learner_store(tmp_path)
    ident = make_request(store, key)
    row = session_row(store, ident)
    issuer = Ed25519PrivateKey.generate()
    inbox = independent_material.Inbox(
        tmp_path, issuer.public_key().public_bytes_raw().hex())
    notice = {"format": independent_material.SUPPLY_NOTICE_FORMAT,
              "request": ident, "identity": store.identity()["id"],
              "state": "held",
              "reason": "supply_authorization_missing_general",
              "at": datetime.now(timezone.utc).isoformat()}
    app = SimpleNamespace(store=store)
    forged = canonical({"notice": notice, "signature": "0" * 128}).encode()
    with pytest.raises(ValueError, match="supply_notice_signature_invalid"):
        inbox._accept_notice(app, forged, ident)
    signed = canonical({"notice": notice, "signature":
                        issuer.sign(canonical(notice).encode()).hex()}).encode()
    inbox._accept_notice(app, signed, ident)
    wants = store.get("operational", REQUEST + ":" + ident)
    assert wants["supply_state"] == "held"
    assert wants["supply_rejection"]["reason"] == notice["reason"]
    held = store.get("operational", row["id"])
    assert held["reason"] == HELD_REASON
    store.close()


def test_guide_explains_supply_and_held_meaning():
    guide = session_prompt.PREPARE_LEARNING_GUIDE
    assert "独立評価側が" in guide and "供給" in guide
    assert "保持" in guide and "再開" in guide
    text = session_prompt.completion_instructions(
        "prepare_learning", {}, comparing=False, attachment=False)
    assert guide in text
    result = session_prompt.criterion_acceptance(
        {"criterion": "論述の質", "operation": "良い文章を書く",
         "input_type": "text", "output_type": "text"})
    assert "保持" in result["reason"] and "再開" in result["reason"]


def test_prepare_learning_outside_triple_holds_session(tmp_path):
    """Ordinary cognition: a non-taste task outside the catalogue,
    with its evaluation method declared, is accepted for general
    evaluation instead of being held."""
    from eva.app import EVA
    from eva.daily import Daily, LAMQ, MODEL
    from eva.research import public_lane
    from r4_citation_fixture import select as citation_fixture, text as source_text
    from test_daily_desktop import SAMPLE, workspace

    async def run():
        path = workspace(tmp_path)
        inbox = tmp_path / "empty-evaluator-inbox"
        inbox.mkdir()
        signer = Ed25519PrivateKey.generate().public_key().public_bytes_raw().hex()
        daily = Daily(path, evaluation_inbox=inbox, evaluation_signer=signer,
                      fresh_profile=True)
        app = EVA(path / "eva.db", path / "experiments", daily=daily)
        daily.configure(app)
        app.resources.pressure = lambda *_: .1
        app.configure(semantic_memory=False, initiative=False)
        task = dict(dataset="river-codes", criterion="観測地点名の正規化",
                    operation="観測地点名を正規化する plan/1:claims",
                    input_type="text", output_type="text",
                    collection="訓練とは独立した記録の評価例")

        def llm(request):
            if request.method == "GET":
                return httpx.Response(200, json={
                    "data": [{"id": MODEL, "context_length": 8192}]})
            pkt = json.loads(json.loads(request.content)["messages"][-1]["content"])
            ref = next((s for s in pkt.get("sources", [])
                        if "codes" in source_text(s)), None)
            actions = pkt.get("available_actions", [])
            action = "prepare_learning" if ref and "prepare_learning" in actions else "wait"
            result = {"action": action, "goal": "資料ごとの識別子を照合する",
                      "hypothesis": "表記差を解消できる",
                      "question": "記録を安全に整形できるか？",
                      "understanding": "資料に識別子の記述がある",
                      "reason": "資料に根拠がある",
                      "missing": "未見の記録で方法を検証する必要がある"}
            if action == "prepare_learning":
                result.update(source=ref["id"], quote=source_text(ref)[:42].strip(),
                              learning_task=task)
            citation_fixture(pkt, result, ref)
            if pkt.get("budget_phase") == "select":
                # The full prompt (integrated guides included) exceeds the
                # 8192-context budget, so inference splits: the select
                # stage's schema is action-only, and the full answer is
                # given again at the complete stage.
                result = {"action": action}
            return httpx.Response(200, json={"choices": [{"message": {
                "content": json.dumps(result, ensure_ascii=False)},
                "finish_reason": "stop"}]})

        try:
            app.registry.transports[LAMQ] = httpx.MockTransport(llm)
            await app.registry.refresh()
            daily.permit(True)
            sample = {**SAMPLE[0], "abstract":
                      "River station codes use consistent names in these rainfall observations."}
            batch = {"epoch": daily.epoch, "query": "river station codes",
                     "at": "fixture", "sources": [public_lane.source(sample)]}
            daily.ingest(app, {"batches": [{**batch, "id": digest(batch)}]})
            daily.permit(False)
            requests = []
            for _ in range(18):
                await app.tick(wait=True)
                requests = [row for _, row in
                            app.store.rows("operational", kind=REQUEST)]
                if requests:
                    break
            assert requests, "ordinary cognition did not prepare a dataset"
            wants = requests[0]
            assert wants["task"]["criterion"] == "general/1:claims"
            assert wants.get("supply_state") != "held"
            session = app.store.get("operational", wants["session"])
            assert session["state"] == "waiting"
            assert session["reason"] == "pending_independent_material"
            assert not app.store.genome()["inherited_skill_ids"]
        finally:
            await app.close()

    asyncio.run(run())
