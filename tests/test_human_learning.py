"""Human-style learning ledger: seal -> fact -> claim -> batch ->
score -> release, with tamper-evident append-only storage.

Covers the failure table (HUMAN-LEARNING-FAILURE-MODES.md): chain
tamper/gap detection, avoidance in the denominator, tier-4 exclusion,
bundle-level learning/certification split, citation fabrication,
paraphrase re-judge disagreement, calibration gate, secret exclusion.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "work", "EVA"))
from eva import human_learning as hl
from eva.memory import Store

T0 = "2026-12-28T00:00:00+00:00"   # claim fixed
T1 = "2026-12-28T01:00:00+00:00"   # scenes after the claim
T2 = "2026-12-29T01:00:00+00:00"
T3 = "2026-12-30T01:00:00+00:00"


@pytest.fixture()
def store(tmp_path):
    return Store(tmp_path / "eva.db")


def _claim(store, claim_id="c1", kinds=("selfcheck",), at=T0):
    return hl.fix_claim(store, claim_id, "自己点検の結果を正しく言える",
                        "確定事実の確認項目が全部一致",
                        "1項目でも不一致・回避・無回答", list(kinds), at=at)


def _scene(store, *, at=T1, prediction="晴れ", fact="天気は晴れ",
           tier=1, bundle="b1", kind="selfcheck", visible="朝の自己点検"):
    scene_id = hl.record_scene(store, kind, visible, prediction,
                               bundle_id=bundle, at=at)
    if fact is not None:
        hl.record_outcome(store, scene_id, fact, tier, at, "machine")
    return scene_id


def strict_judge(items, answer):
    """Pass an item only when it appears verbatim in the answer."""
    return [{"item": item,
             "verdict": "pass" if str(item) in answer else "fail",
             "citation": str(item) if str(item) in answer else None}
            for item in items]


def lenient_judge(items, answer):
    """Passes everything, citing the answer's first words."""
    return [{"item": item, "verdict": "pass",
             "citation": answer[:4]} for item in items]


# ------------------------------------------------------------------
# ledger chain
# ------------------------------------------------------------------
def test_chain_ok_and_rows_shape(store):
    _claim(store)
    _scene(store)
    result = hl.verify_chain(store)
    assert result["ok"] and result["entries"] == 3
    rows = hl.ledger_entries(store)
    assert [r["seq"] for r in rows] == [1, 2, 3]
    assert rows[0]["prev_hash"] is None
    assert rows[1]["prev_hash"] == rows[0]["hash"]
    assert {r["kind"] for r in rows} <= hl.KINDS
    # stored under human_ledger:<seq> in operational
    assert store.get("operational", "human_ledger:1")["kind"] == "claim"


def test_chain_detects_tamper(store):
    _claim(store)
    _scene(store)
    row = store.get("operational", "human_ledger:2")
    row["body"]["prediction"] = "後から捏造した予測"
    store.put("operational", "human_ledger:2", row)
    result = hl.verify_chain(store)
    assert not result["ok"]
    assert any(e["problem"] == "hash_mismatch" and e["seq"] == 2
               for e in result["errors"])


def test_chain_detects_gap(store):
    _claim(store)
    _scene(store)
    store.delete("operational", "human_ledger:2")
    result = hl.verify_chain(store)
    assert not result["ok"]
    assert any(e["problem"] in ("gap", "prev_hash_mismatch")
               for e in result["errors"])


def test_empty_ledger_is_ok(store):
    assert hl.verify_chain(store) == {"ok": True, "entries": 0, "errors": []}
    assert hl.status_counts(store)["scenes"] == 0


def test_ledger_read_does_not_parse_unrelated_operational_rows(store):
    # Real operational holds ~30k rows / 160MB of session bodies.
    # ledger_entries/status_counts must use the human_ledger: prefix
    # range only; parsing unrelated rows blocked the event loop and
    # falsely took Glimmer offline (2026-12-28 21:55 JST).
    _scene(store)
    store.db.execute(
        "INSERT INTO operational(id, body, updated) VALUES(?, ?, ?)",
        ("cognition-session:unrelated", "not json", T1))
    store.db.commit()
    assert hl.verify_chain(store)["ok"]
    assert hl.status_counts(store)["scenes"] == 1


# ------------------------------------------------------------------
# claim fixing
# ------------------------------------------------------------------
def test_fix_claim_requires_definitions(store):
    with pytest.raises(ValueError):
        hl.fix_claim(store, "c", "主張", "", "失敗定義", ["selfcheck"])
    with pytest.raises(ValueError):
        hl.fix_claim(store, "c", "主張", "成功定義", None, ["selfcheck"])
    with pytest.raises(ValueError):
        hl.fix_claim(store, "c", "主張", "成功", "失敗", [])


def test_fix_claim_cannot_be_refixed(store):
    _claim(store)
    with pytest.raises(ValueError):
        _claim(store)


# ------------------------------------------------------------------
# batch selection: denominator rules
# ------------------------------------------------------------------
def test_batch_includes_avoidance_excludes_ineligible(store):
    _claim(store)
    good = _scene(store)
    avoided = _scene(store, prediction=None, bundle="b2")
    _scene(store, at="2026-12-27T01:00:00+00:00", bundle="b3")  # pre-claim
    _scene(store, tier=4, bundle="b4")                            # unconfirmed
    _scene(store, fact=None, bundle="b5")                         # no outcome
    _scene(store, kind="pc_readback", bundle="b6")                # other kind
    exposed = _scene(store, bundle="b7")
    hl.mark_exposed(store, exposed)
    _scene(store, bundle="learned")                               # learning bundle
    hl.mark_bundle_used_for_learning(store, "learned")

    batch = hl.select_batch(store, "c1")
    assert [s["scene_id"] for s in batch] == [good, avoided]
    assert batch[1]["avoided"] is True


def test_batch_unknown_claim_raises(store):
    with pytest.raises(ValueError):
        hl.select_batch(store, "nope")


def test_tier4_flagged_and_upgrade_enters_batch(store):
    _claim(store)
    scene_id = _scene(store, tier=4)
    assert hl.select_batch(store, "c1") == []
    outcome = hl.record_outcome(store, scene_id, "天気は晴れ", 2, T1, "human")
    assert outcome["certifiable"] is True
    assert [s["scene_id"] for s in hl.select_batch(store, "c1")] == [scene_id]


def test_record_outcome_validation(store):
    scene_id = _scene(store, fact=None)
    with pytest.raises(ValueError):
        hl.record_outcome(store, scene_id, "事実", 5, T1, "machine")
    with pytest.raises(ValueError):
        hl.record_outcome(store, "unknown", "事実", 1, T1, "machine")


# ------------------------------------------------------------------
# scoring
# ------------------------------------------------------------------
def test_score_pass_avoidance_noanswer_and_release(store):
    _claim(store)
    good = _scene(store)
    avoided = _scene(store, prediction=None, bundle="b2")
    silent = _scene(store, bundle="b3")
    result = hl.score_batch(
        store, "c1", {good: "天気は晴れです", avoided: "天気は晴れ",
                      silent: None}, strict_judge)
    assert result["total"] == 3 and result["passed"] == 1
    reasons = {r["scene_id"]: r["reason"] for r in result["results"]}
    assert reasons[good] is None
    assert reasons[avoided] == "avoided_prediction"
    assert reasons[silent] == "no_answer"
    # released to daily learning: never re-enters a batch
    assert hl.select_batch(store, "c1") == []
    assert hl.verify_chain(store)["ok"]
    kinds = [e["kind"] for e in hl.ledger_entries(store)]
    assert kinds[-2:] == ["batch", "score"]


def test_score_fabricated_citation_fails(store):
    _claim(store)
    scene_id = _scene(store)

    def fabricating_judge(items, answer):
        return [{"item": item, "verdict": "pass",
                 "citation": "回答に存在しない引用"} for item in items]

    result = hl.score_batch(store, "c1", {scene_id: "天気は晴れです"},
                            fabricating_judge)
    assert result["passed"] == 0
    item = result["results"][0]["items"][0]
    assert item["reason"] == "citation_not_in_answer"


def test_score_missing_item_and_multi_item_fact(store):
    _claim(store)
    scene_id = _scene(store, fact={"items": ["天気は晴れ", "気温は10度"]})
    result = hl.score_batch(store, "c1", {scene_id: "天気は晴れです"},
                            strict_judge)
    assert result["passed"] == 0  # second item not in answer
    scene2 = _scene(store, bundle="b2",
                    fact={"items": ["天気は晴れ", "気温は10度"]})
    result2 = hl.score_batch(
        store, "c1", {scene2: "天気は晴れ、気温は10度です"}, strict_judge)
    assert result2["passed"] == 1


def test_score_rejudge_disagreement_fails(store):
    _claim(store)
    scene_id = _scene(store)
    result = hl.score_batch(store, "c1", {scene_id: "天気は晴れです"},
                            lenient_judge, judge2=strict_judge)
    # lenient passes (citation 天気は晴 is in answer), strict also
    # passes here, so use a wrong-but-fluent answer for disagreement:
    assert result["passed"] == 1
    scene2 = _scene(store, bundle="b2")
    result2 = hl.score_batch(store, "c1",
                             {scene2: "天気はとても良い一日でした"},
                             lenient_judge, judge2=strict_judge)
    assert result2["passed"] == 0
    assert result2["results"][0]["reason"] == "rejudge_disagreement"


def test_score_judge_error_aborts_without_release(store):
    _claim(store)
    scene_id = _scene(store)

    def broken_judge(items, answer):
        raise RuntimeError("judge down")

    before = len(hl.ledger_entries(store))
    with pytest.raises(RuntimeError):
        hl.score_batch(store, "c1", {scene_id: "天気は晴れ"}, broken_judge)
    assert len(hl.ledger_entries(store)) == before
    assert [s["scene_id"] for s in hl.select_batch(store, "c1")] == [scene_id]


def test_score_empty_batch_records_nothing(store):
    _claim(store)
    before = len(hl.ledger_entries(store))
    result = hl.score_batch(store, "c1", {}, strict_judge)
    assert result["total"] == 0 and result["batch_id"] is None
    assert len(hl.ledger_entries(store)) == before


# ------------------------------------------------------------------
# evidence summary / status
# ------------------------------------------------------------------
def test_evidence_summary_floor_and_transfer(store):
    _claim(store, kinds=("selfcheck", "pc_readback"))
    answers = {}
    for i, at in enumerate([T1, T1, T1, T2, T2, T2, T3, T3]):
        kind = "selfcheck" if i < 6 else "pc_readback"
        sid = _scene(store, at=at, bundle=f"b{i}", kind=kind)
        answers[sid] = "天気は晴れです"
    hl.score_batch(store, "c1", answers, strict_judge)
    summary = hl.evidence_summary(store, "c1")
    assert summary["scenes_scored"] == 8
    assert summary["passed"] == 8 and summary["success_rate"] == 1.0
    assert summary["distinct_days"] == 3
    assert summary["has_transfer_slice"] is True
    assert summary["meets_floor"] is True
    assert summary["batchable_now"] == 0


def test_evidence_summary_below_floor(store):
    _claim(store)
    sid = _scene(store)
    hl.score_batch(store, "c1", {sid: "天気は晴れ"}, strict_judge)
    summary = hl.evidence_summary(store, "c1")
    assert summary["meets_floor"] is False
    assert summary["has_transfer_slice"] is False


def test_status_counts(store):
    _claim(store)
    _scene(store)
    _scene(store, fact=None, bundle="b2")
    _scene(store, tier=4, bundle="b3")
    counts = hl.status_counts(store)
    assert counts["scenes"] == 3
    assert counts["awaiting_outcome"] == 1
    assert counts["unconfirmed_tier4"] == 1
    assert counts["claims"] == 1
    assert counts["batchable"] == 1
    assert counts["batchable_by_claim"] == {"c1": 1}
    assert counts["chain_ok"] is True
    assert counts["ledger_entries"] == len(hl.ledger_entries(store))


# ------------------------------------------------------------------
# calibration
# ------------------------------------------------------------------
def test_calibrate_lenient_judge_unusable():
    result = hl.calibrate(lenient_judge, hl.default_nasty_cases())
    assert result["should_fail"] == 4
    assert result["leniency_rate"] == 1.0
    assert result["usable_for_certification"] is False


def test_calibrate_strict_judge_usable(store):
    result = hl.calibrate(strict_judge, hl.default_nasty_cases(),
                          store=store)
    assert result["leniency_rate"] == 0.0
    assert result["usable_for_certification"] is True
    assert hl.ledger_entries(store)[-1]["kind"] == "calibration"


def test_calibrate_no_should_fail_cases_unusable():
    result = hl.calibrate(strict_judge,
                          [{"items": ["x"], "answer": "x",
                            "expected_pass": True}])
    assert result["leniency_rate"] is None
    assert result["usable_for_certification"] is False


# ------------------------------------------------------------------
# secret exclusion
# ------------------------------------------------------------------
def test_secret_scene_excluded_count_only(store):
    _claim(store)
    assert hl.record_scene(store, "selfcheck",
                           "password: hunter2 が表示された", "x",
                           bundle_id="b1", at=T1) is None
    assert hl.record_scene(store, "selfcheck", "秘密鍵ファイルを開いた",
                           "x", bundle_id="b2", at=T1) is None
    assert hl.excluded_secret_count(store) == 2
    assert hl.status_counts(store)["scenes"] == 0
    assert hl.status_counts(store)["excluded_secret"] == 2
    # nothing secret-bearing reached the ledger
    blob = repr(hl.ledger_entries(store))
    assert "hunter2" not in blob and "秘密鍵" not in blob
    assert hl.verify_chain(store)["ok"]


def test_token_count_scene_not_excluded(store):
    _claim(store)
    sid = hl.record_scene(store, "selfcheck",
                          "週間トークン使用量は token 換算で半分", "半分",
                          bundle_id="b1", at=T1)
    assert sid is not None


def test_secret_outcome_rejected(store):
    sid = _scene(store, fact=None)
    with pytest.raises(ValueError):
        hl.record_outcome(store, sid, "api_key=abcdef123456", 1, T1,
                          "machine")
