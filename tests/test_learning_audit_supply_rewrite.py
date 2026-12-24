"""Learning-path audit fixes: formal-triple binding, held revival,
experience briefs, supply reason return, and self-rewrite retry.

Independent criteria are unchanged throughout: material is still
re-derived independent-side from the original wording, policy
authorization still gates paraphrase/spec/research/general kinds,
holdout stays secret and single-use, and exposure screening still
refuses seen material.  What changed is that valid work is no longer
discarded for wording/type form, and every silent stop now carries a
reason code back to whoever can act on it.
"""
import json
import os
import sqlite3
from types import SimpleNamespace

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey)

from eva import self_rewrite
from eva.cognition import independent_material
from eva.cognition.daily_wire_exposure import FORMAT, literal
from eva.cognition.independent_material import (
    HELD_REASON, PENDING_REASON, REQUEST, accept_supply_notice,
    formal_protected_task, normalize_experience_brief)
from eva.kernel import canonical, digest
from eva.memory import Store
from daily_evaluation_supply import (
    FULL_GENERAL, FULL_PARAPHRASE, FULL_RESEARCH, FULL_SPEC)
from daily_training_supply import formal_triple, screened, supply


def _source(store, body="public research body", url="https://example.org/x"):
    key = digest([url, body])
    store.put("research_sources", key,
              dict(body=body, url=url, private=False))
    return key


def _session(store, ident, reason=PENDING_REASON):
    session_id = "cognition-session:" + digest(["session", ident])
    store.put("operational", session_id, dict(
        id=session_id, kind="cognition_session", state="waiting",
        reason=reason, seed=dict(label="q"), reasoning=dict(question="q"),
        journal=[], independent_request=ident))
    return session_id


# -- 1. formal triple binding -------------------------------------------

def test_formal_protected_task_paraphrase_spec_general_research():
    task, _ = formal_protected_task(dict(
        dataset="d", criterion="絶対値を求める", operation="絶対値を取る",
        input_type="num", output_type="num"))
    assert (task["criterion"], task["input_type"], task["output_type"]) == \
        ("絶対値", "num", "num")
    assert task["criterion_original"] == "絶対値を求める"

    task, _ = formal_protected_task(dict(
        dataset="d", criterion="偶数かどうか", operation="偶数判定",
        input_type="num", output_type="bool"))
    assert task["criterion"].startswith("spec/1:")
    assert (task["input_type"], task["output_type"]) == ("num", "bool")
    assert task["criterion_original"] == "偶数かどうか"

    # Declared types are form: the general family's types win.
    task, _ = formal_protected_task(dict(
        dataset="d", criterion="規則から結論を導く推論",
        operation="条件から結論を導く",
        input_type="num", output_type="num"))
    assert (task["criterion"], task["input_type"], task["output_type"]) == \
        ("規則と事実からの推論", "texts", "texts")
    assert task["canonical_reference"] == "general/1:infer"
    assert task["criterion_original"] == "規則から結論を導く推論"

    task, _ = formal_protected_task(dict(
        dataset="d", criterion="資料間の条件を比べる",
        operation="各資料の条件を抽出して比較する",
        input_type="num", output_type="num"))
    assert task["input_type"] in ("text", "texts")
    assert task["output_type"] in ("text", "texts")
    assert task["canonical_reference"].startswith("research/1:")

    # Taste-only wording maps to nothing and is returned as-is.
    taste = dict(dataset="d", criterion="論述の質", operation="良い文章を書く",
                 input_type="text", output_type="text")
    task, acceptance = formal_protected_task(taste)
    assert task == taste
    assert acceptance["status"] != "criterion_triple_authorized"


def test_protected_request_stores_formal_triple(tmp_path):
    store = Store(tmp_path / "eva.db")
    key = _source(store)
    session_id = "cognition-session:" + digest("s1")
    row = {"id": session_id, "seed": {"origin_source_ids": [key]},
           "reasoning": {"question": "q"}}
    task = dict(dataset="study", criterion="規則から結論を導く推論",
                operation="条件から結論を導く", collection="資料",
                input_type="num", output_type="num")
    ident = independent_material.request(
        store, row, task, "missing", protected=True)
    wants = store.get("operational", REQUEST + ":" + ident)
    assert wants["task"]["criterion"] == "規則と事実からの推論"
    assert (wants["task"]["input_type"],
            wants["task"]["output_type"]) == ("texts", "texts")
    assert wants["task"]["criterion_original"] == "規則から結論を導く推論"
    # The id digests the formal task, so window/station/decode binding
    # by exact triple now matches the material schema.
    assert ident == digest([session_id, wants["task"], [key],
                            "protected_training/1"])
    store.close()


def test_legacy_held_protected_request_migrates_to_formal(tmp_path):
    store = Store(tmp_path / "eva.db")
    key = _source(store)
    task = dict(dataset="study", criterion="絶対値を求める",
                operation="絶対値を取る", collection="資料",
                input_type="num", output_type="num")
    session_id = "cognition-session:" + digest("legacy")
    ident = digest([session_id, task, [key], "protected_training/1"])
    _session(store, ident, reason=HELD_REASON)
    # _session made its own id; point it at the legacy session id used
    # in the digest by rewriting both records consistently.
    store.put("operational", session_id, dict(
        id=session_id, kind="cognition_session", state="waiting",
        reason=HELD_REASON, seed=dict(label="q"),
        reasoning=dict(question="q"), journal=[],
        independent_request=ident))
    store.put("operational", REQUEST + ":" + ident, dict(
        kind=REQUEST, id=ident, session=session_id,
        identity=store.identity()["id"], task=task, sources=[key],
        question="q", missing="m", required=["training"],
        status="pending_independent_material",
        resume_when="protected_assessment",
        at="2026-12-20T00:00:00+00:00", supply_state="held",
        held_reason="independent_material_wait_limit_exceeded"))
    assert independent_material.rejudge_held(store) == 1
    old = store.get("operational", REQUEST + ":" + ident)
    assert old["status"] == "superseded_by_canonical_triple"
    new_id = old["superseded_by"]
    wants = store.get("operational", REQUEST + ":" + new_id)
    assert wants["task"]["criterion"] == "絶対値"
    assert wants["task"]["criterion_original"] == "絶対値を求める"
    assert "supply_state" not in wants
    session = store.get("operational", session_id)
    assert session["independent_request"] == new_id
    assert session["reason"] == PENDING_REASON
    # Idempotent.
    assert independent_material.rejudge_held(store) == 0
    store.close()


def _banks(records):
    records.mkdir(parents=True, exist_ok=True)
    banks = {}
    for split in ("training", "holdout", "replay"):
        value = dict(split=split, seed=os.urandom(32).hex(),
                     origin=split + "-independent-bank")
        (records / (split + ".json")).write_text(
            canonical(value), encoding="utf8")
        banks[split] = dict(file=split + ".json", sha256=digest(value))
    return banks


def _exposure(row):
    return dict(format=FORMAT, identity=row["identity"],
                requests=[row["id"]], calls=2, head=digest("ok"),
                literal_fields=[literal("previous")], seen=[],
                typed_capture="bounded-atoms/1")


def test_station_approved_binds_paraphrase_and_general_by_formal_triple(
        tmp_path, monkeypatch):
    import station
    monkeypatch.setattr(station, "private", lambda root: None)
    root = tmp_path / "station"
    records = root / "records"
    records.mkdir(parents=True)
    policy = dict(format="eva-generated-domain/1",
                  references=["absolute/1", "sum/1"],
                  paraphrase=dict(FULL_PARAPHRASE),
                  spec_authoring=dict(FULL_SPEC),
                  research_authoring=dict(FULL_RESEARCH),
                  general_authoring=dict(FULL_GENERAL),
                  context="typed evidence",
                  metric="existing-protected-lab/1",
                  generation="bounded-disjoint/1",
                  scope="standing-domain/1",
                  exposure_inventory="stopped-wire/1",
                  basis="separate evidence", banks=_banks(records))
    (records / "policy.json").write_bytes(canonical(policy).encode())
    grant = dict(policies=[dict(file="policy.json",
                                sha256=digest(policy))],
                 allow_stopped_capture=True)
    source = digest("unknown source")
    rows = [
        # Legacy free wording: paraphrase of an authorized kind.
        dict(id=digest("req-paraphrase"), identity="owner",
             sources=[source],
             task=dict(dataset="study", criterion="絶対値を求める",
                       operation="絶対値を取る",
                       input_type="num", output_type="num"),
             status="pending_independent_material",
             resume_when="protected_assessment"),
        # Formal general task: formal criterion + family types,
        # original wording preserved for re-derivation.
        dict(id=digest("req-general"), identity="owner",
             sources=[source],
             task=dict(dataset="study", criterion="規則と事実からの推論",
                       criterion_original="規則から結論を導く推論",
                       operation="条件から結論を導く",
                       input_type="texts", output_type="texts"),
             status="pending_independent_material",
             resume_when="protected_assessment"),
    ]
    for index, row in enumerate(rows):
        tmp = tmp_path / f"tmp{index}"
        tmp.mkdir()
        item, receipt, _pin = station.approved(
            root, grant, row, _exposure(row), tmp)
        schema = item["material"]["training"]["schema"]
        triple, _reference = formal_triple(row)
        assert (schema["criterion"], schema["input_type"],
                schema["output_type"]) == triple
        assert screened(row, _exposure(row),
                        (None, item, schema, None))


def test_formal_triple_refuses_mismatched_stated_kind():
    # Original wording re-derives to absolute value; a stated formal
    # criterion of a different kind does not bind.
    row = dict(id=digest("r"), identity="owner", sources=[digest("s")],
               task=dict(dataset="d", criterion="数列の合計",
                         criterion_original="絶対値を求める",
                         operation="絶対値を取る",
                         input_type="num", output_type="num"))
    assert formal_triple(row) is None
    taste = dict(row, task=dict(dataset="d", criterion="論述の質",
                                operation="良い文章を書く",
                                input_type="text", output_type="text"))
    assert formal_triple(taste) is None


# -- 2. held requests are picked up --------------------------------------

def test_window_snapshot_picks_up_held_session(tmp_path):
    import window
    from eva.cognition.daily_wire_exposure import WireExposure
    db = tmp_path / "eva.db"
    store = Store(db)
    owner = store.identity()["id"]
    issuer = Ed25519PrivateKey.generate().public_key(
    ).public_bytes_raw().hex()
    store.put("operational", "daily-protected-training-profile",
              {"format": "eva-daily-protected-training-profile/1",
               "training_signer": issuer})
    key = _source(store)
    task = dict(dataset="study", criterion="絶対値", operation="絶対値を取る",
                input_type="num", output_type="num")
    session_id = "cognition-session:" + digest("held-session")
    ident = digest([session_id, task, [key], "protected_training/1"])
    store.put("operational", session_id, dict(
        id=session_id, kind="cognition_session", state="waiting",
        reason=HELD_REASON, seed=dict(label="q"),
        reasoning=dict(question="q"), journal=[],
        independent_request=ident))
    store.put("operational", REQUEST + ":" + ident, dict(
        kind=REQUEST, id=ident, session=session_id, identity=owner,
        task=task, sources=[key], required=["training"],
        status="pending_independent_material",
        resume_when="protected_assessment", supply_state="held",
        held_reason="independent_material_wait_limit_exceeded"))
    store.close()
    wire_path = tmp_path / "evaluation-wire.sqlite"
    wire = WireExposure(wire_path, owner, fresh=True)
    import asyncio
    import httpx
    asyncio.run(wire.before_request(httpx.Request(
        "POST", "http://local", json={"messages": [{"content": "seed"}]})))
    wire.close()
    rows, exposure, _parent, _adoption = window.snapshot(
        db, wire_path, owner, issuer, 0)
    assert [row["id"] for row, _candidate, _trace in rows] == [ident]
    assert exposure is not None


# -- 3. experience brief --------------------------------------------------

def test_experience_brief_method_extra_and_limits():
    brief = dict(dataset="d", criterion="絶対値を求める",
                 operation="絶対値を取る", input_type="num",
                 output_type="num", collection="あ" * 1000,
                 method="段階を分けて学ぶ", notes="extra", anything=1)
    task, errors = normalize_experience_brief(brief)
    assert errors == {}
    assert task["collection"] == "あ" * 1000  # guide limit, not 220
    assert task["method"] == "段階を分けて学ぶ"
    assert task["brief_extra_fields"] == ["anything", "notes"]

    # Omitted optional fields are filled, not refused.
    task, errors = normalize_experience_brief(
        dict(criterion="絶対値", input_type="num", output_type="num"))
    assert errors == {}
    assert task["operation"] == "絶対値" and task["dataset"]
    assert task["collection"]

    # Unrepairable fields are reported per field.
    task, errors = normalize_experience_brief(dict(
        criterion="あ" * 161, input_type="bogus", output_type="num",
        dataset=3))
    assert task is None
    assert errors["criterion"].startswith("too_long")
    assert errors["input_type"] == "unknown_type"
    assert errors["dataset"] == "not_a_string"

    errors = {}
    app = SimpleNamespace(store=SimpleNamespace(
        get=lambda *a: None), daily=None)
    assert independent_material.experience_request(
        app, {}, {}, brief, "missing", errors=errors) is None
    assert errors == {"protected_training": "unavailable"}


# -- 4/5. supply reason codes return to EVA state -------------------------

def test_supply_notice_holds_request_with_reason_only(tmp_path):
    store = Store(tmp_path / "eva.db")
    ident = digest("notice-request")
    session_id = _session(store, ident)
    store.put("operational", REQUEST + ":" + ident, dict(
        kind=REQUEST, id=ident, session=session_id,
        identity=store.identity()["id"],
        task=dict(dataset="d", criterion="絶対値", operation="絶対値を取る",
                  input_type="num", output_type="num"),
        sources=[digest("s")], required=["training"],
        status="pending_independent_material",
        resume_when="protected_assessment"))
    issuer = Ed25519PrivateKey.generate()
    notice = {"format": independent_material.SUPPLY_NOTICE_FORMAT,
              "request": ident, "identity": store.identity()["id"],
              "state": "held", "reason": "no_unique_authorized_method",
              "at": "2026-12-24T00:00:00+00:00"}
    raw = canonical({"notice": notice, "signature": issuer.sign(
        canonical(notice).encode()).hex()}).encode()
    reason = accept_supply_notice(
        store, raw, issuer.public_key().public_bytes_raw().hex(), ident)
    assert reason == "no_unique_authorized_method"
    wants = store.get("operational", REQUEST + ":" + ident)
    assert wants["supply_state"] == "held"
    assert wants["held_reason"] == "no_unique_authorized_method"
    assert wants["supply_rejection"]["reason"] == \
        "no_unique_authorized_method"
    assert wants["status"] == "pending_independent_material"
    session = store.get("operational", session_id)
    assert session["reason"] == HELD_REASON
    # No material/answers in the notice itself.
    assert set(notice) == {"format", "request", "identity", "state",
                           "reason", "at"}
    store.close()


def test_training_supply_failure_publishes_signed_notice(tmp_path):
    task = dict(dataset="study", criterion="論述の質",
                operation="良い文章を書く",
                input_type="text", output_type="text")
    sources = [digest("source")]
    ident = digest(["session-1", task, sources, "protected_training/1"])
    row = dict(id=ident, identity="owner-1", session="session-1",
               task=task, sources=sources,
               status="pending_independent_material",
               resume_when="protected_assessment", required=["training"])
    requests = tmp_path / "evaluation-requests.json"
    requests.write_text(canonical(
        {"format": "eva-evaluation-requests/1", "requests": [row]}),
        encoding="utf8")
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    reviewed = tmp_path / "reviewed"
    reviewed.mkdir()
    issuer = Ed25519PrivateKey.generate()
    reviewer = Ed25519PrivateKey.generate().public_key()
    db = sqlite3.connect(":memory:")
    result = supply(requests, reviewed, inbox, db, issuer, reviewer)
    assert result == {ident: "criterion_triple_outside_approved_references"}
    envelope = json.loads((inbox / (ident + ".supply.json")).read_text())
    notice = envelope["notice"]
    assert notice["reason"] == \
        "criterion_triple_outside_approved_references"
    assert set(notice) == {"format", "request", "identity", "state",
                           "reason", "at"}
    issuer.public_key().verify(bytes.fromhex(envelope["signature"]),
                               canonical(notice).encode())


def test_window_reason_code_and_writeback(tmp_path):
    import window
    assert window._reason_code(
        ValueError("training_binding_changed")) == \
        "training_binding_changed"
    assert window._reason_code(RuntimeError("secret material")) == \
        "RuntimeError"
    db = tmp_path / "eva.db"
    store = Store(db)
    ident = digest("writeback")
    session_id = _session(store, ident)
    task = dict(dataset="d", criterion="絶対値", operation="絶対値を取る",
                input_type="num", output_type="num")
    row = dict(id=ident, session=session_id,
               identity=store.identity()["id"], task=task,
               sources=[digest("s")])
    store.put("operational", REQUEST + ":" + ident, dict(
        kind=REQUEST, **row, required=["training"],
        status="pending_independent_material",
        resume_when="protected_assessment"))
    store.close()
    failures = window._writeback_supply_reasons(
        db, [(row, "no_unique_authorized_method",
              "2026-12-24T00:00:00+00:00")])
    assert failures == []
    store = Store(db)
    wants = store.get("operational", REQUEST + ":" + ident)
    assert wants["held_reason"] == "no_unique_authorized_method"
    assert store.get("operational", session_id)["reason"] == HELD_REASON
    store.close()


# -- 6. self-rewrite -------------------------------------------------------

def _gate(tmp_path):
    root = tmp_path / "eva"
    root.mkdir(parents=True)
    (root / "mod.py").write_text("def f(x):\n    return x + 1\n",
                                 encoding="utf8")
    return self_rewrite.SelfRewriteGate(
        root, generations_dir=tmp_path / "generations"), root


def _propose(gate):
    return gate.propose(
        target="mod.py", problem="p", expected_improvement="e",
        old_snippet="return x + 1", new_snippet="return x + 2")


def test_environmental_failure_is_inconclusive_and_reproposable(tmp_path):
    gate, _root = _gate(tmp_path)
    record = _propose(gate)
    for result in ({"passed": False, "reason": "timeout"},
                   {"passed": False, "reason": "baseline_failed"},
                   {"passed": False, "error": "OSError"}):
        gate2, _ = _gate(tmp_path / result.get("reason", "runner"))
        record = _propose(gate2)
        outcome = gate2.evaluate(
            record["id"], test_runner=lambda root, target, r=result: r)
        assert outcome["status"] == "evaluation_inconclusive", outcome
        assert outcome["feedback"]["retryable"] is True
        # The same change re-proposed evaluates afresh.
        again = _propose(gate2)
        assert again["status"] == "proposed"
        outcome = gate2.evaluate(
            again["id"],
            test_runner=lambda root, target: {"passed": True})
        assert outcome["status"] == "pending_external_review"
    # A genuine regression is still a rejection.
    gate3, _ = _gate(tmp_path / "genuine")
    record = _propose(gate3)
    outcome = gate3.evaluate(
        record["id"],
        test_runner=lambda root, target: {
            "passed": False, "reason": "capability_regression",
            "probe": "mod.f", "error": "mismatch"})
    assert outcome["status"] == "rejected"


def test_archive_proposal_feedback_and_revival(tmp_path):
    _gate_obj, root = _gate(tmp_path)
    store = Store(tmp_path / "eva.db")
    row = {"id": "cognition-session:" + digest("s")}
    for proposed, reason in (
            ("not-a-dict", "proposal_not_object"),
            (dict(target="mod.py", problem="p", expected_improvement="e",
                  old_snippet="a", new_snippet="b", bogus=1),
             "unknown_fields"),
            (dict(target="mod.py"), "missing_fields"),
            (dict(target=1, problem="p", expected_improvement="e",
                  old_snippet="a", new_snippet="b"), "field_not_string"),
            (dict(target="mod.py", problem="p", expected_improvement="e",
                  old_snippet="a", new_snippet="b",
                  declared_symbols="f"), "declared_field_invalid"),
            (dict(source_read={"start_line": 1}), "source_read_invalid")):
        key = self_rewrite.archive_proposal(store, row, proposed, root=root)
        assert key is not None
        record = store.get("operational", key)
        assert record["status"] == "invalid_proposal"
        assert record["feedback"]["reason"] == reason

    payload = dict(target="mod.py", problem="p",
                   expected_improvement="e",
                   old_snippet="return x + 1",
                   new_snippet="return x + 2")
    key = self_rewrite.archive_proposal(store, row, payload, root=root)
    record = store.get("operational", key)
    assert record["status"] == "proposed"
    assert record["proposed_at"]
    # Environmental rejection, then the same change re-proposed revives.
    store.put("operational", key, {
        **record, "status": "rejected", "reason": "isolated_test_failed",
        "test_result": {"passed": False, "reason": "timeout"}})
    assert self_rewrite.archive_proposal(
        store, row, payload, root=root) == key
    revived = store.get("operational", key)
    assert revived["status"] == "proposed"
    assert revived["history"][-1]["event"] == "reproposed"
    # A genuine rejection is not revived by re-proposal.
    store.put("operational", key, {
        **revived, "status": "rejected",
        "reason": "independent_evaluation_not_passed",
        "test_result": {"passed": True}})
    self_rewrite.archive_proposal(store, row, payload, root=root)
    assert store.get("operational", key)["status"] == "rejected"
    store.close()


def test_recent_results_probe_error_rejected_at_and_source_root(tmp_path):
    _gate_obj, root = _gate(tmp_path)
    store = Store(tmp_path / "eva.db")
    ident = "a" * 32
    store.put("operational", self_rewrite.PREFIX + ident, dict(
        kind=self_rewrite.KIND, id=ident, target="mod.py",
        status="rejected", reason="isolated_test_failed",
        feedback={"hint": "h"}, proposed_at=100.0,
        history=[{"event": "proposed", "at": 100.0},
                 {"event": "rejected", "at": 200.0}],
        test_result={"passed": False, "reason": "probe_failed",
                     "probe": "mod.f", "error": "ValueError: boom",
                     "expected": "secret", "got": "secret2"},
        verdict={}))
    context = self_rewrite.recent_results(store, root=root)
    assert context["source_root"] == str(root.resolve())
    assert context["catalogue"]["source_root"] == str(root.resolve())
    result = context["recent_proposals"][0]
    assert result["test_probe"] == "mod.f"
    assert result["test_error"] == "ValueError: boom"
    assert result["rejected_at"] == 200.0
    assert result["proposed_at"] == 100.0
    assert "secret" not in canonical(context)
    store.close()


def test_health_check_imports_real_modules(tmp_path):
    # Broken eva.app import is not healthy, even though every file
    # compiles and the package itself imports.
    root = tmp_path / "eva"
    (root / "cognition").mkdir(parents=True)
    (root / "__init__.py").write_text("", encoding="utf8")
    (root / "cognition" / "__init__.py").write_text("", encoding="utf8")
    for name in ("kernel", "memory", "learning", "evolution", "daily"):
        (root / f"{name}.py").write_text("", encoding="utf8")
    (root / "cognition" / "session.py").write_text("", encoding="utf8")
    (root / "app.py").write_text("raise RuntimeError('boom')\n",
                                 encoding="utf8")
    detail = self_rewrite.health_check_detail(root, timeout=30)
    assert detail["passed"] is False
    assert "boom" in detail["error"]
    (root / "app.py").write_text("", encoding="utf8")
    detail = self_rewrite.health_check_detail(root, timeout=30)
    assert detail["passed"] is True
    assert "app" in detail["imported_modules"]
    assert "cognition.session" in detail["imported_modules"]


def _operator_profile(tmp_path, records):
    profile = tmp_path / "profile"
    profile.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(profile / "eva.db")
    db.execute("CREATE TABLE operational (id TEXT PRIMARY KEY, "
               "body TEXT, updated TEXT)")
    for record in records:
        db.execute("INSERT INTO operational VALUES (?,?,?)",
                   (self_rewrite.PREFIX + record["id"],
                    canonical(record), "2026-12-24"))
    db.commit()
    db.close()
    return profile


def test_operator_order_exception_isolation_and_held_exhaustion(
        tmp_path, monkeypatch):
    import self_rewrite_operator as operator
    root = tmp_path / "root"
    (root / "state").mkdir(parents=True)
    source = tmp_path / "source"
    source.mkdir()
    older, newer = "a" * 32, "b" * 32
    profile = _operator_profile(tmp_path, [
        dict(kind=self_rewrite.KIND, id=newer, target="mod.py",
             status="proposed", proposed_at=200.0),
        dict(kind=self_rewrite.KIND, id=older, target="mod.py",
             status="proposed", proposed_at=100.0),
    ])
    # Adoption/processing order is proposal-time order.
    assert [r["id"] for r in operator.archived_proposals(profile)] == \
        [older, newer]

    monkeypatch.setattr(operator, "_provision_if_needed",
                        lambda *a: None)
    monkeypatch.setattr(operator, "MAX_HELD_CYCLES", 2)

    def evaluate(root_, profile_, source_, proposal_id, timeout=60):
        if proposal_id == older:
            raise RuntimeError("boom")
        return {"id": proposal_id, "target": "mod.py",
                "status": "rejected", "reason": "probe_failed"}

    monkeypatch.setattr(operator, "evaluate_proposal", evaluate)
    result = operator.auto_cycle(root, profile, source)
    # The older proposal's exception does not stop the newer one.
    assert [(r["id"], r["status"]) for r in result["results"]] == \
        [(older, "error"), (newer, "rejected")]
    state = operator._load_state(root, older)
    assert state["error_count"] == 1
    assert state["last_error"] == "RuntimeError"

    # Held exhaustion: one more held cycle ends the proposal with a
    # recorded reason, written back to the profile.
    operator._save_state(root, {"proposal_id": older, "target": "mod.py",
                                "status": "held", "held_count": 1})

    def held_evaluate(root_, profile_, source_, proposal_id, timeout=60):
        raise SystemExit("base tree has moved")

    monkeypatch.setattr(operator, "evaluate_proposal", held_evaluate)
    result = operator.auto_cycle(root, profile, source)
    exhausted = [r for r in result["results"] if r["id"] == older]
    assert exhausted and exhausted[0]["status"] == "held_exhausted"
    assert "held_exhausted after 2" in exhausted[0]["reason"]
    archived = {r["id"]: r for r in operator.archived_proposals(profile)}
    assert archived[older]["status"] == "held_exhausted"
    assert archived[older]["feedback"]["retryable"] is True
    # Terminal now: a later cycle skips it.
    result = operator.auto_cycle(root, profile, source)
    assert all(r["id"] != older for r in result["results"])
