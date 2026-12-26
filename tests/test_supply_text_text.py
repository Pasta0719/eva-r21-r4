"""text>text research compare/extract: supply, learning, safety net.

Five real requests (research/1:text>text:compare, 2026-12-25) waited
three days in silence: the grammar admitted text>text but no DSL
mechanism op existed for it, the material author picked the
text->texts op by input type alone, the DSL type check failed every
cycle, and the failure collapsed to generated_domain_unavailable
with no notice to the learner.  These tests pin all three layers:
the 2 acts x 4 type pairs all generate/learn/measure, the five
requests travel draft -> review sign -> issuance unchanged, and a
deterministic generation failure is reported back signed in the
same cycle (held with reason + forms that would pass) while a
transient failure is not held.  Independence conditions (dual
oracle, holdout/replay exposure screening, single use, separate
reviewer signature) are unchanged throughout.
"""
import json

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey)

import daily_evaluation_supply
from daily_evaluation_supply import (
    deterministic_generation_notice, stable_failure_code)
from daily_material_author import reference
from eva.cognition import independent_material
from eva.cognition.criterion_research import (
    RESEARCH_OPS, research_forms, research_op)
from eva.cognition.independent_material import (
    HELD_REASON, PENDING_REASON, REQUEST, accept_supply_notice)
from eva.dsl import SIGNATURES, execute, node
from eva.kernel import canonical, digest
from eva.learning import Task, synthesize
from eva.learning.practical_verification import verify_skill
from eva.memory import Store
from test_fullpath_supply import Harness, make_row

DOCS = ["場強=A1 温度=B2 散乱=C3", "温度=B2 場強=A9 散乱=C3"]
EXPECTED = {
    "compare": ["場強=分岐", "温度=一致", "散乱=一致"],
    "extract": ["1:場強=A1", "1:温度=B2", "1:散乱=C3",
                "2:温度=B2", "2:場強=A9", "2:散乱=C3"],
}
FORMS = [(kind, source, target)
         for kind in ("compare", "extract")
         for source in ("text", "texts")
         for target in ("text", "texts")]


def _value(source):
    return " | ".join(DOCS) if source == "text" else list(DOCS)


def _expected(kind, target):
    rows = EXPECTED[kind]
    return " ".join(rows) if target == "text" else rows


def test_all_eight_research_forms_dual_oracle_agree():
    assert len(research_forms()) == 8
    assert set(research_forms()) == {
        f"research/1:{source}>{target}:{kind}"
        for kind, source, target in FORMS}
    for kind, source, target in FORMS:
        op = research_op(kind, source, target)
        assert op == RESEARCH_OPS[(kind, source, target)]
        # The DSL signature is exactly this form (no drift).
        assert SIGNATURES[op] == ((source,), target), op
        program = {"input_type": source, "output_type": target,
                   "ast": node(op, target, node("input", source))}
        learner_answer, _ = execute(program, _value(source))
        # Independent oracle (material author) and learner op agree,
        # and both equal the hand-computed answer.
        assert learner_answer == _expected(kind, target), op
        assert reference(_value(source),
                         f"research/1:{source}>{target}:{kind}") == \
            _expected(kind, target), op


def test_text_text_learner_search_finds_candidate():
    # Material arriving is not enough: candidate generation scans
    # the signature table, so the text>text op must be reachable.
    training = []
    for docs in (
            ["場強=A1 温度=B2"],
            ["場強=A1 温度=B2", "場強=A1 温度=B9"],
            ["温度=B2 散乱=C3", "散乱=C3 温度=B2"],
            ["場強=A1", "場強=A2", "場強=A1"]):
        value = " | ".join(docs)
        training.append(
            (value, reference(value, "research/1:text>text:compare")))
    task = Task("research-text-text", "資料間の条件一致・分岐の列挙",
                "text", "text", training, training)
    finalists, _attempts = synthesize(task, {})
    assert finalists and finalists[0]["train_score"] >= 0.999999
    assert finalists[0]["program"]["ast"]["op"] == \
        "research_compare_text_join"


def test_all_eight_forms_practical_verification_measured():
    # Adoption-time real-data test must measure (not leave
    # unmeasured) every form, text>text included.
    for kind, source, target in FORMS:
        op = research_op(kind, source, target)
        program = {"input_type": source, "output_type": target,
                   "ast": node(op, target, node("input", source))}
        skill = {"id": f"s-{op}", "task": kind,
                 "input_type": source, "output_type": target,
                 "executable_representation": program}
        record = verify_skill(skill, {})
        assert record["status"] == "verified", (op, record)
        assert record["cases"] == record["passed"] > 0
        assert record["kind"] is not None


# Five compare proposals declared text>text, the stranded shape.
FIVE = [
    ("O2とO3の場強・散乱・温度を原文から抽出し一致・衝突を判定",
     "条件文抽出と照合"),
    ("資料ごとに4条件を埋め、一致条件と分岐点を列挙できること",
     "各資料から対象者・評価尺度・用量・継続期間を抽出し、"
     "条件を対比表にまとめる"),
    ("2資料の結論節を抽出し、駆動要因の共通軸で一致点と分岐を並べる",
     "各資料の条件を抽出して比較する"),
    ("論文間の温度・圧力条件の一致と分岐を判定できること",
     "各資料から温度と圧力を抽出し照合する"),
    ("記事ごとの所在地・所属条件を比べ、共通点と相違を列挙する",
     "各資料の所在地と所属を抽出して対比する"),
]


def test_five_text_text_requests_supplied_unchanged(tmp_path):
    rows = [make_row(criterion, operation, "text", "text",
                     dataset=f"study-{index}")
            for index, (criterion, operation) in enumerate(FIVE)]
    assert [row["task"]["criterion"] for row in rows] == \
        ["research/1:text>text:compare"] * 5
    before = [(row["id"], row["sources"]) for row in rows]
    harness = Harness(tmp_path, rows)
    # One supply cycle: every request drafts (no silent failure).
    result = harness.emit()
    assert result == {"new_issuance": 0,
                      "waiting_for_qualified_material": 5}
    assert [entry["reason"] for entry in harness.queue()] == \
        ["generated_draft_awaiting_review"] * 5
    for row in rows:
        envelope = json.loads(harness.draft_path(row).read_text(encoding="utf-8"))
        schema = envelope["draft"]["material"]["training"]["schema"]
        assert (schema["input_type"], schema["output_type"]) == \
            ("text", "text")
        for split in ("training", "holdout"):
            material_rows = envelope["draft"]["material"][split]["rows"]
            assert len(material_rows) == 8
            assert all(
                answer == reference(value,
                                    "research/1:text>text:compare")
                for value, answer in material_rows)
        # No held notice: supply is proceeding.
        assert not (harness.root / "inbox"
                    / (row["id"] + ".supply.json")).exists()
    # Reviewer signs (separate key, as before); next cycle issues.
    for row in rows:
        harness.sign(row)
    result = harness.emit()
    assert result == {"new_issuance": 5,
                      "waiting_for_qualified_material": 0}
    assert harness.queue() == []
    # Request ids and source bindings are exactly as proposed.
    assert [(row["id"], row["sources"]) for row in rows] == before
    for row in rows:
        evidence = json.loads(
            (harness.root / "inbox"
             / (row["id"] + ".evidence.json")).read_text(encoding="utf-8"))
        assert evidence["manifest"]["request"] == row["id"]
        assert evidence["manifest"]["research_sources"] == row["sources"]
    harness.close()


def test_deterministic_failure_notice_same_cycle(tmp_path, monkeypatch):
    row = make_row(FIVE[0][0], FIVE[0][1], "text", "text",
                   dataset="study-det")
    harness = Harness(tmp_path, [row])

    def broken_generate(*args, **kwargs):
        # The pre-fix failure mode: a prose DSL type-check error.
        raise ValueError(
            "許可されないDSL構文または型不一致: research_compare_text")

    monkeypatch.setattr(daily_evaluation_supply, "generate_domain",
                        broken_generate)
    result = harness.emit()
    assert result["waiting_for_qualified_material"] == 1
    entry = harness.queue()[0]
    # Stable code in the queue, not generated_domain_unavailable.
    assert entry["reason"] == "reference_program_type_mismatch"
    assert entry["supply_notice"] == "reference_program_type_mismatch"
    # Signed notice in the same cycle, with the forms that pass.
    envelope = json.loads(
        (harness.root / "inbox" / (row["id"] + ".supply.json"))
        .read_text(encoding="utf-8"))
    notice = envelope["notice"]
    assert notice["reason"] == "reference_program_type_mismatch"
    assert notice["state"] == "held"
    assert "research/1:text>text:compare" in notice["detail"]
    assert set(notice["accepted_forms"]) == set(research_forms())
    harness.issuer.public_key().verify(
        bytes.fromhex(envelope["signature"]),
        canonical(notice).encode())
    harness.close()


def test_transient_failure_is_not_held(tmp_path, monkeypatch):
    row = make_row(FIVE[0][0], FIVE[0][1], "text", "text",
                   dataset="study-transient")
    harness = Harness(tmp_path, [row])

    def io_generate(*args, **kwargs):
        raise OSError("disk temporarily unavailable")

    monkeypatch.setattr(daily_evaluation_supply, "generate_domain",
                        io_generate)
    harness.emit()
    entry = harness.queue()[0]
    assert entry["reason"] == "generated_domain_unavailable:OSError"
    assert "supply_notice" not in entry
    assert not (harness.root / "inbox"
                / (row["id"] + ".supply.json")).exists()
    harness.close()


def test_failure_classification_split():
    # Deterministic: same shape reproduces it every cycle.
    for drafted, reason in (
            ("unsupported_reference_form:compare:text>text",
             "unsupported_reference_form"),
            ("inconsistent_reference_calculation",
             "inconsistent_reference_calculation"),
            ("input_generation_exhausted", "input_generation_exhausted"),
            ("matching_reference_unavailable",
             "matching_reference_unavailable"),
            ("auto_review_refused:diversity", "auto_review_refused"),
            ("generated_domain_unavailable:ValueError",
             "generated_domain_unavailable")):
        assert deterministic_generation_notice(drafted) == reason
    # Transient / waiting: never held.
    for drafted in (
            None, "", "generated_draft_awaiting_review",
            "generated_draft_replaced:draft_unreadable_awaiting_review",
            "evaluation_wire_unavailable:incomplete",
            "generated_domain_unavailable:OSError",
            "generated_domain_unavailable:PermissionError",
            # One domain transient, one deterministic: keep waiting.
            "unsupported_reference|generated_domain_unavailable:OSError"):
        assert deterministic_generation_notice(drafted) is None, drafted
    assert stable_failure_code(
        ValueError("許可されないDSL構文または型不一致: x")) == \
        "reference_program_type_mismatch"
    assert stable_failure_code(
        ValueError("unsupported_reference_form:extract:text>text")) == \
        "unsupported_reference_form:extract:text>text"
    assert stable_failure_code(OSError("io")) == \
        "generated_domain_unavailable:OSError"


def test_notice_holds_session_with_detail_and_forms(tmp_path):
    store = Store(tmp_path / "eva.db")
    ident = digest("text-text-notice")
    session_id = "cognition-session:" + digest(["session", ident])
    store.put("operational", session_id, dict(
        id=session_id, kind="cognition_session", state="waiting",
        reason=PENDING_REASON, seed=dict(label="q"),
        reasoning=dict(question="q"), journal=[],
        independent_request=ident))
    store.put("operational", REQUEST + ":" + ident, dict(
        kind=REQUEST, id=ident, session=session_id,
        identity=store.identity()["id"],
        task=dict(dataset="d",
                  criterion="research/1:text>text:compare",
                  criterion_original=FIVE[0][0],
                  operation=FIVE[0][1],
                  input_type="text", output_type="text"),
        sources=[digest("s")], required=["training", "holdout",
                                          "replay"],
        status="pending_independent_material",
        resume_when="matched_signed_material_fully_indexed"))
    issuer = Ed25519PrivateKey.generate()
    notice = {"format": independent_material.SUPPLY_NOTICE_FORMAT,
              "request": ident, "identity": store.identity()["id"],
              "state": "held",
              "reason": "unsupported_reference_form",
              "detail": "要求の形: research/1:text>text:compare",
              "accepted_forms": research_forms(),
              "at": "2026-12-27T00:00:00+00:00"}
    raw = canonical({"notice": notice, "signature": issuer.sign(
        canonical(notice).encode()).hex()}).encode()
    reason = accept_supply_notice(
        store, raw, issuer.public_key().public_bytes_raw().hex(), ident)
    assert reason == "unsupported_reference_form"
    wants = store.get("operational", REQUEST + ":" + ident)
    assert wants["supply_state"] == "held"
    assert wants["held_reason"] == "unsupported_reference_form"
    assert wants["supply_rejection"]["accepted_forms"] == \
        research_forms()
    # Request stays pending: late material still revives it.
    assert wants["status"] == "pending_independent_material"
    session = store.get("operational", session_id)
    assert session["reason"] == HELD_REASON
    held_events = [event for event in session["journal"]
                   if event.get("kind") == "independent_material_held"]
    assert held_events and held_events[-1]["accepted_forms"] == \
        research_forms()
    assert "research/1:text>text:compare" in held_events[-1]["detail"]
    store.close()
