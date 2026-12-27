"""Real-machine held requests must pass in their actual form.

The five requests held on the real machine (2026-12-23) are research
extraction/comparison wording.  Free wording alone no longer maps
silently to a research family: without a declaration both sides
hold it with a reason.  With ``plan/1:compare`` declared in the
operation, the original wording is kept and both sides map it the
same way; re-judgment then releases held requests without an
identical re-proposal, stale supply notices do not re-hold them,
and form details (declared types, wording length) do not seal
similar declared proposals.
"""
from types import SimpleNamespace

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from eva.cognition import independent_material, session_prompt
from eva.cognition.independent_material import HELD_REASON, REQUEST
from eva.kernel import canonical, digest
from eva.memory import Store
from daily_evaluation_supply import row_canonical_criterion, supply_reason

REAL_TASKS = [
    dict(criterion="O2とO3の場強・散乱・温度・伝導定義を原文から抽出し一致・衝突を判定",
         operation="条件文抽出と照合", input_type="texts", output_type="texts"),
    dict(criterion="条件と結論の一致点の列挙（既存受理表に一致なし、本来の課題）",
         operation="各資料から条件（所在地・所属）と結論（属性）を抜き出し、同名固有名の一致点と相違を列挙する",
         input_type="texts", output_type="texts"),
    dict(criterion="資料ごとに4条件を埋め、一致条件と分岐点を列挙できること",
         operation="各資料から対象者・評価尺度・薬の種類と用量・継続期間を抽出し、条件を対比表にまとめる",
         input_type="texts", output_type="texts"),
    dict(criterion="T>T:要素小文字化",
         operation="各資料の冒頭行・本文上行から条件語を抽出し、条件→結論の対応表を作る",
         input_type="texts", output_type="texts"),
    dict(criterion="t>T",
         operation="2資料の結論節を抽出し、駆動要因の共通軸で一致点と分岐を根拠ID付きで並べる",
         input_type="text", output_type="texts"),
]


def _declared(task):
    return {**task, "operation": task["operation"] + " plan/1:compare"}


def test_real_five_map_on_both_sides():
    for task in REAL_TASKS:
        # The original free wording is not silently converted.
        result = session_prompt.criterion_acceptance(task)
        assert result["status"] == \
            "criterion_triple_outside_approved_references", task
        assert result["research_mapping"] == "undeclared"
        assert "plan/1:<family>" in result["reason"]
        assert row_canonical_criterion({"task": task}) == (None, False)
        assert supply_reason({"task": task}) == \
            "criterion_triple_outside_approved_references"
        # Declaring the evaluation method keeps the original
        # criterion and maps identically on both sides.
        declared = _declared(task)
        result = session_prompt.criterion_acceptance(declared)
        assert result["status"] == "criterion_triple_authorized", declared
        assert result["research_mapping"] == "compare"
        canonical_criterion, _ = row_canonical_criterion(
            {"task": declared})
        assert canonical_criterion == result["canonical_criterion"]
        assert supply_reason({"task": declared}) == "no_approved_match"


def test_form_details_do_not_seal_similar_proposals():
    # Declared types and wording length are form, not meaning,
    # once the evaluation method itself is declared.
    for task in REAL_TASKS:
        declared = _declared(task)
        for variant in (
                {**declared, "input_type": "num", "output_type": "num"},
                {**declared, "input_type": "", "output_type": ""},
                {**declared,
                 "operation": declared["operation"] + "。" * 900}):
            result = session_prompt.criterion_acceptance(variant)
            assert result["status"] == "criterion_triple_authorized", variant
    # A non-taste task with no declaration is held with the
    # declaration route named, not converted to claims.
    result = session_prompt.criterion_acceptance(
        {"criterion": "未知の操作", "operation": "初めて見る言い回しで処理する",
         "input_type": "num", "output_type": "num"})
    assert result["status"] == \
        "criterion_triple_outside_approved_references"
    assert result["general_mapping"] == "undeclared"
    assert "plan/1:<family>" in result["reason"]
    # Taste-only wording is still the only refusal.
    result = session_prompt.criterion_acceptance(
        {"criterion": "論述の質", "operation": "良い文章を書く",
         "input_type": "text", "output_type": "text"})
    assert result["status"] == "criterion_triple_outside_approved_references"


def _held_store(tmp_path):
    store = Store(tmp_path / "eva.db")
    body = "Observed instrument readings require a magnitude."
    url = "https://example.org/fixture"
    key = digest([url, body])
    store.put("research_sources", key, dict(body=body, url=url, private=False))
    idents = []
    for index, task in enumerate(map(_declared, REAL_TASKS)):
        ident = digest(["real-held", index])
        session_id = "cognition-session:" + digest(["real-session", index])
        store.put("operational", session_id, dict(
            id=session_id, kind="cognition_session", state="waiting",
            reason=HELD_REASON, seed=dict(label="q"),
            reasoning=dict(question="q"), journal=[],
            independent_request=ident))
        store.put("operational", REQUEST + ":" + ident, dict(
            kind=REQUEST, id=ident, session=session_id,
            identity=store.identity()["id"],
            task={**task, "dataset": "real-study", "collection": "資料"},
            sources=[key], question="q", missing="missing",
            required=["training", "holdout", "replay"],
            status="pending_independent_material",
            resume_when="matched_signed_material_fully_indexed",
            at="2026-12-23T07:01:28+00:00", supply_state="held",
            held_reason="criterion_triple_outside_approved_references",
            held_at="2026-12-23T07:12:14+00:00",
            supply_rejection={"reason":
                              "criterion_triple_outside_approved_references"}))
        idents.append((ident, session_id))
    return store, idents


def test_held_real_requests_are_rejudged_without_reproposal(tmp_path):
    store, idents = _held_store(tmp_path)
    assert independent_material.rejudge_held(store) == 5
    for ident, session_id in idents:
        wants = store.get("operational", REQUEST + ":" + ident)
        assert "supply_state" not in wants
        assert "held_reason" not in wants
        assert wants["task"]["criterion"].startswith("research/1:")
        assert wants["task"]["criterion_original"]
        row = store.get("operational", session_id)
        assert row["state"] == "waiting"
        assert row["reason"] == "pending_independent_material"
        acceptance = [e for e in row["journal"]
                      if e["kind"] == "learning_task_acceptance"]
        assert acceptance[-1]["acceptance"]["research_mapping"] == "compare"
    # Idempotent: a second cycle changes nothing.
    assert independent_material.rejudge_held(store) == 0
    store.close()


def test_stale_outside_notice_does_not_rehold(tmp_path):
    store, idents = _held_store(tmp_path)
    independent_material.rejudge_held(store)
    ident, _session_id = idents[0]
    issuer = Ed25519PrivateKey.generate()
    inbox = independent_material.Inbox(
        tmp_path, issuer.public_key().public_bytes_raw().hex())
    notice = {"format": independent_material.SUPPLY_NOTICE_FORMAT,
              "request": ident, "identity": store.identity()["id"],
              "state": "held",
              "reason": "criterion_triple_outside_approved_references",
              "at": "2026-12-23T07:01:33+00:00"}
    signed = canonical({"notice": notice, "signature":
                        issuer.sign(canonical(notice).encode()).hex()}).encode()
    inbox._accept_notice(SimpleNamespace(store=store), signed, ident)
    wants = store.get("operational", REQUEST + ":" + ident)
    assert "supply_state" not in wants
    store.close()
