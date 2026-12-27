"""Dialogue correction, declared-form guide, held reason, adopted
methods, self-rewrite judgement and growth hypotheses: each circuit
must reach EVA's next input, not end in a record nobody reads."""
import contextlib

from eva import self_rewrite
from eva.cognition import design_findings, grounded_state, session_prompt
from eva.cognition.experience_learning import ExperienceLearning
from eva.learning.method_evidence import register_proposed_method
from eva.memory import (Knowledge, Store, correction_from_dialogue,
                        recent_owner_corrections)


def _store(tmp_path):
    return Store(tmp_path / "eva.db")


def test_correction_forms_and_questions():
    assert correction_from_dialogue("訂正：好きなのは赤7") == "好きなのは赤7"
    assert correction_from_dialogue("覚えて：明日は休み") == "明日は休み"
    assert correction_from_dialogue("AではなくBだよ") == "AではなくBだよ"
    assert correction_from_dialogue("正しくは3時です") == "正しくは3時です"
    assert correction_from_dialogue("訂正って何？") is None
    assert correction_from_dialogue("今日は暑いね") is None


def test_correction_confirmed_idempotent_and_returns(tmp_path):
    store = _store(tmp_path)
    knowledge = Knowledge(store)
    key = knowledge.record_owner_correction(
        "好きなのは赤7", provenance={"source": "dialogue", "turn_id": "t1"})
    again = knowledge.record_owner_correction(
        "好きなのは赤7", provenance={"source": "dialogue", "turn_id": "t1"})
    assert key == again
    rows = store.rows("operational", 10, kind="owner_correction")
    assert len(rows) == 1
    assert rows[0][1]["status"] == "confirmed"
    assert recent_owner_corrections(store) == ["好きなのは赤7"]
    growth = grounded_state._growth_state(store, [])
    assert growth["owner_corrections"] == ["好きなのは赤7"]


def test_declared_form_guide_reaches_every_proposal_entrance():
    assert "plan/1:claims|" in session_prompt.SUPPLY_GUIDE
    assert session_prompt.SUPPLY_GUIDE in session_prompt.PREPARE_LEARNING_GUIDE
    # The experience-diagnosis entrance carries the same guide.
    import inspect
    source = inspect.getsource(ExperienceLearning.run)
    assert "SUPPLY_GUIDE" in source


def test_held_reason_survives_outcome_window(tmp_path):
    # packet_for is exercised through its held-reason derivation by
    # constructing the journal/request state it reads; the full
    # packet path is covered by the session suite.  Here the two
    # sources (held request row, held journal entry) must both yield
    # a plain-language summary via supply_reason_text.
    from eva.cognition.independent_material import supply_reason_text
    text = supply_reason_text(
        "criterion_triple_outside_approved_references",
        {"reason": "plan/1:<family>で評価方法を宣言する"})
    assert "plan/1:<family>" in text
    import inspect
    from eva.cognition import session
    source = inspect.getsource(session.packet_for)
    assert '"held_reason"' in source
    assert "independent_material_held" in source


def test_adopted_method_named_with_evidence(tmp_path):
    store = _store(tmp_path)
    method_id = register_proposed_method(
        store, "前段で事実を列挙し後段で不足を特定する", "texts>texts")
    key = "proposed_learning_method:" + method_id
    row = store.get("operational", key)
    store.put("operational", key, {
        **row, "status": "adopted", "evidence_trials": 5.0,
        "evidence_shapes": 2, "evidence_successes": 4.0,
        "evidence_quality": 0.8, "evidence_preserved_successes": 4,
        "evidence_degraded_successes": 0})
    growth = grounded_state._growth_state(store, [])
    adopted = growth["learning_methods"]["adopted_methods"]
    assert len(adopted) == 1
    assert adopted[0]["id"] == method_id
    assert adopted[0]["evidence_trials"] == 5.0
    assert adopted[0]["evidence_quality"] == 0.8
    assert "事実を列挙" in adopted[0]["declaration"]


def _tree(tmp_path):
    root = tmp_path / "eva"
    (root / "cognition").mkdir(parents=True)
    (root / "__init__.py").write_text("", encoding="utf8")
    (root / "cognition/__init__.py").write_text("", encoding="utf8")
    (root / "cognition/worker.py").write_text(
        "def speed():\n    return 1\n", encoding="utf8")
    return root


PAYLOAD = {
    "target": "cognition/worker.py", "problem": "遅い",
    "expected_improvement": "速くなる",
    "old_snippet": "    return 1\n", "new_snippet": "    return 2\n",
    "declared_symbols": ["speed"], "declared_effects": [],
    "verification": {"kind": "behavior", "function": "speed",
                     "args": [], "expected": 2},
}


def test_self_rewrite_pending_actually_judged(tmp_path):
    store = _store(tmp_path)
    root = _tree(tmp_path)
    key = self_rewrite.archive_proposal(
        store, {"id": "cognition-session:" + "a" * 64},
        dict(PAYLOAD), root=root)
    assert store.get("operational", key)["status"] == "proposed"
    judged = self_rewrite.evaluate_pending(store, root=root)
    assert len(judged) == 1
    record = store.get("operational", key)
    assert record["status"] != "proposed"
    assert record["proposal_payload"] == PAYLOAD
    # The judged result returns to the next packet.
    context = self_rewrite.recent_results(store, root=root)
    assert context["recent_proposals"][0]["status"] == record["status"]


def test_growth_hypothesis_declared_in_any_session(tmp_path):
    store = _store(tmp_path)
    row = {"id": "cognition-session:" + "b" * 64}
    key = design_findings.archive_declared(store, row, {
        "target": "learning", "contrast": "候補提示を増やす",
        "prediction": "improves",
        "hypothesis": "候補が多いほど複合が増える",
        "next_action": "提示数を比べる"})
    assert key
    record = store.get("operational", key)
    assert record["evidence"] == "declared"
    assert record["apply_allowed"] is False
    recent = design_findings.recent(store)
    assert recent and recent[0]["hypothesis"] == "候補が多いほど複合が増える"
    # A bare target with no hypothesis is not archived.
    assert design_findings.archive_declared(store, row, {
        "target": "learning", "contrast": "x",
        "prediction": "improves"}) is None
    growth = grounded_state._growth_state(store, [])
    assert growth["growth_hypotheses"][0]["target"] == "learning"


def test_dialogue_context_and_packet_carry_correction_and_held(tmp_path):
    store = _store(tmp_path)
    Knowledge(store).record_owner_correction(
        "好きなのは赤7", provenance={"turn_id": "t1"})
    from eva.app import EVA
    app = object.__new__(EVA)
    app.store = store
    messages, context = app._dialogue_context("好きなのは何？")
    assert context["owner_corrections"] == ["好きなのは赤7"]
    assert "owner_corrections" in messages[0]["content"]

    from eva.cognition import session

    class FakeApp:
        pass

    fake = FakeApp()
    fake.store = store
    fake.daily = None
    row = {
        "id": "cognition-session:" + "c" * 64,
        "seed": {"table": "episodes", "record": "r1",
                 "label": "課題", "experience": ""},
        "reasoning": {"question": "課題"}, "experience_ids": [],
        "refs": {}, "stage": "reason",
        "journal": [{
            "kind": "independent_material_held",
            "status": "criterion_triple_outside_approved_references",
            "summary": "宣言が無いため保持。plan/1で宣言すれば再開できる。",
            "at": "2026-12-28"}]
        + [{"kind": "interpretation", "at": "2026-12-28"}] * 3
        + [{"kind": "no_progress", "status": "x",
            "at": "2026-12-28"}] * 4,
        "failed_intents": [], "completed_intents": []}
    packet, _cards = session.packet_for(fake, row, {})
    # The held entry itself has fallen out of recent_outcomes, but
    # the reason still returns.
    assert all(o.get("kind") != "independent_material_held"
               for o in packet["recent_outcomes"])
    assert "plan/1" in packet["held_reason"]["summary"]
