"""Automatic reviewer signing: no human phrase, no convenient tests.

The six real-form requests travel provision (standing grant) -> emit ->
draft -> auto sign -> emit -> inbox with no manual step.  Without the
grant, with a tampered/diversity-free draft, or with protected inputs
already exposed to the learner, the auto reviewer refuses with named
reasons and signs nothing.  Issuer and reviewer keys stay separate;
the supply process never holds the reviewer key.
"""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from eva.kernel import canonical, digest
from eva.learning import input_signature
from daily_evaluation_supply import code_stamp, holder_path
from daily_supply_auto_review import main as auto_review_main, reviewer_stamp
from daily_supply_check import check_supply
from daily_supply_provision import provision
from daily_supply_review import (
    auto_review_once, auto_review_problems, list_drafts)

from test_fullpath_supply import Harness, SIX, make_row

ROOT = Path(__file__).resolve().parents[1]


def grant(harness):
    report = provision(harness.root, profile=harness.profile,
                       authorize_auto_review=True)
    assert report["auto_review_authorized"] is True
    # Idempotent: granting again changes nothing.
    again = provision(harness.root, profile=harness.profile,
                      authorize_auto_review=True)
    assert again["auto_review_authorized"] is True


def test_six_requests_auto_sign_full_path(tmp_path):
    rows = [make_row(*case, dataset=f"study-{index}")
            for index, case in enumerate(SIX)]
    harness = Harness(tmp_path, rows)
    grant(harness)
    assert harness.emit()["waiting_for_qualified_material"] == 6
    result = auto_review_once(harness.root, harness.profile)
    assert result == {"auto_review_signed": 6,
                      "auto_review_already_signed": 0,
                      "auto_review_refused": {}}
    assert [state for _id, state, _ref, _p in
            list_drafts(harness.root)] == ["signed"] * 6
    # Second pass is idempotent.
    result = auto_review_once(harness.root, harness.profile)
    assert result["auto_review_signed"] == 0
    assert result["auto_review_already_signed"] == 6
    assert harness.emit() == {"new_issuance": 6,
                              "waiting_for_qualified_material": 0}
    assert harness.queue() == []
    harness.close()


def test_no_standing_grant_refuses(tmp_path):
    row = make_row(*SIX[0], dataset="a")
    harness = Harness(tmp_path, [row])
    harness.emit()
    result = auto_review_once(harness.root, harness.profile)
    assert result["auto_review_signed"] == 0
    assert "auto_review_not_authorized" in \
        result["auto_review_refused"][row["id"]]
    assert not list((harness.root / "reviewer/reviewed").glob("*.json"))
    harness.close()


def test_tampered_draft_refused_others_signed(tmp_path):
    rows = [make_row(*SIX[0], dataset="a"), make_row(*SIX[4], dataset="b")]
    harness = Harness(tmp_path, rows)
    grant(harness)
    harness.emit()
    envelope = json.loads(harness.draft_path(rows[0]).read_text(encoding="utf8"))
    envelope["draft"]["material"]["holdout"]["rows"][0][1] = ["tampered"]
    harness.draft_path(rows[0]).write_text(
        canonical(envelope), encoding="utf8")
    result = auto_review_once(harness.root, harness.profile)
    assert result["auto_review_signed"] == 1
    assert result["auto_review_refused"][rows[0]["id"]]
    harness.close()


def test_constant_answers_refused(tmp_path):
    row = make_row(*SIX[0], dataset="a")
    harness = Harness(tmp_path, [row])
    grant(harness)
    harness.emit()
    envelope = json.loads(harness.draft_path(row).read_text(encoding="utf8"))
    for split in ("training", "holdout"):
        for entry in envelope["draft"]["material"][split]["rows"]:
            entry[1] = ["same"]
    problems = auto_review_problems(
        harness.root, envelope, row["id"], harness.profile)
    assert any("answers_not_diverse" in problem for problem in problems)
    harness.close()


def test_exposed_protected_input_refused(tmp_path):
    row = make_row(*SIX[0], dataset="a")
    harness = Harness(tmp_path, [row])
    grant(harness)
    harness.emit()
    envelope = json.loads(harness.draft_path(row).read_text(encoding="utf8"))
    protected = envelope["draft"]["material"]["holdout"]["rows"][0][0]
    harness.write_exposure(
        [row], seen=[digest(input_signature(protected))])
    result = auto_review_once(harness.root, harness.profile)
    assert result["auto_review_signed"] == 0
    assert "exposure_not_clear" in result["auto_review_refused"][row["id"]]
    harness.close()


def test_expired_bundle_auto_resigns_fresh_draft(tmp_path):
    row = make_row(*SIX[0], dataset="a")
    harness = Harness(tmp_path, [row])
    grant(harness)
    harness.emit()
    assert auto_review_once(harness.root, harness.profile)[
        "auto_review_signed"] == 1
    assert harness.emit()["new_issuance"] == 1
    evidence_path = harness.root / "inbox" / (row["id"] + ".evidence.json")
    expired = json.loads(evidence_path.read_text(encoding="utf8"))
    expired["manifest"]["expires"] = (
        datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    harness.ledger.execute(
        "UPDATE issuance SET payload=? WHERE request=?",
        (canonical(expired), row["id"]))
    harness.ledger.commit()
    evidence_path.write_text(canonical(expired), encoding="utf8")
    assert harness.emit()["waiting_for_qualified_material"] == 1
    assert list_drafts(harness.root)[0][1] == "signed_stale"
    result = auto_review_once(harness.root, harness.profile)
    assert result["auto_review_signed"] == 1
    assert harness.emit()["new_issuance"] == 1
    harness.close()


def test_check_fails_unsigned_draft_without_auto_reviewer(tmp_path):
    row = make_row(*SIX[0], dataset="a")
    harness = Harness(tmp_path, [row])
    grant(harness)
    harness.emit()
    holder_path(harness.root / "issuer/ledger.lock").write_text(canonical(
        {"pid": 4242, "stamp": code_stamp(),
         "started_at": datetime.now(timezone.utc).isoformat()}),
        encoding="utf8")
    ok, lines = check_supply(harness.root, harness.profile)
    assert not ok
    assert any("auto reviewer holder" in line and "absent" in line
               for line in lines)
    holder_path(harness.root / "reviewer/review.lock").write_text(canonical(
        {"pid": 4243, "stamp": reviewer_stamp(),
         "started_at": datetime.now(timezone.utc).isoformat()}),
        encoding="utf8")
    ok, lines = check_supply(harness.root, harness.profile)
    assert ok, lines
    assert any("auto reviewer holder" in line for line in lines)
    assert any("auto review standing grant" in line
               and "authorized" in line for line in lines)
    harness.close()


def test_powershell_wrappers_cover_auto_reviewer():
    operator = ROOT / "work/operator"
    start = (operator / "Start-Reviewer.ps1").read_text(encoding="utf8")
    assert "daily_supply_auto_review.py" in start
    assert "auto-review-standing.json" in start
    assert "issuer.pem" not in start
    for name in ("Register-Supply.ps1", "Status-Supply.ps1",
                 "Stop-Supply.ps1"):
        text = (operator / name).read_text(encoding="utf8")
        assert "EVA-Evaluation-Reviewer" in text, name
        assert "daily_supply_auto_review" in text, name


def test_every_general_family_auto_signs(tmp_path):
    from eva.cognition.criterion_general import FAMILIES
    rows = [make_row(criterion, f"plan/1:{family}", source, target,
                     dataset=f"family-{family}")
            for family, (criterion, source, target) in FAMILIES.items()]
    harness = Harness(tmp_path, rows)
    grant(harness)
    harness.emit()
    result = auto_review_once(harness.root, harness.profile)
    assert result["auto_review_refused"] == {}, result
    assert result["auto_review_signed"] == len(rows)
    assert harness.emit()["new_issuance"] == len(rows)
    harness.close()


def test_enumerated_spec_and_research_auto_sign(tmp_path):
    cases = [
        ("絶対値を求める", "絶対値を取る", "num", "num"),
        ("偶数かどうか", "偶数かどうか判定する", "num", "bool"),
        ("数列の合計", "全部足す", "nums", "num"),
        SIX[1],
    ]
    rows = [make_row(*case, dataset=f"kind-{index}")
            for index, case in enumerate(cases)]
    harness = Harness(tmp_path, rows)
    grant(harness)
    harness.emit()
    result = auto_review_once(harness.root, harness.profile)
    assert result["auto_review_refused"] == {}, result
    assert result["auto_review_signed"] == len(rows)
    assert harness.emit()["new_issuance"] == len(rows)
    harness.close()


def test_auto_reviewer_entry_point_once(tmp_path, capsys):
    row = make_row(*SIX[0], dataset="a")
    harness = Harness(tmp_path, [row])
    grant(harness)
    harness.emit()
    assert auto_review_main(
        ["--root", str(harness.root),
         "--profile", str(harness.profile)]) == 0
    assert json.loads(capsys.readouterr().out)["auto_review_signed"] == 1
    assert harness.emit()["new_issuance"] == 1
    harness.close()


def test_refused_draft_quarantined_and_regenerated(tmp_path):
    # A content-refused draft must not wait forever: it is quarantined
    # with its reasons, supply authors a fresh seed-varied candidate,
    # and that candidate signs and issues with no human step.
    row = make_row(*SIX[0], dataset="a")
    harness = Harness(tmp_path, [row])
    grant(harness)
    harness.emit()
    envelope = json.loads(harness.draft_path(row).read_text(encoding="utf8"))
    refused_candidate = envelope["candidate_sha256"]
    envelope["draft"]["material"]["holdout"]["rows"][0][1] = ["tampered"]
    harness.draft_path(row).write_text(
        canonical(envelope), encoding="utf8")
    result = auto_review_once(harness.root, harness.profile)
    assert result["auto_review_signed"] == 0
    assert result["auto_review_refused"][row["id"]]
    assert not harness.draft_path(row).exists()
    refused_dir = harness.root / "reviewer/refused"
    ledger = json.loads((refused_dir / (row["id"] + ".json")).read_text(encoding="utf8"))
    assert ledger["count"] == 1
    assert ledger["last_candidate"] == refused_candidate
    assert ledger["last_problems"]
    assert list(refused_dir.glob("*.draft.json"))
    # Supply regenerates a different candidate; it signs and issues.
    harness.emit()
    assert harness.draft_path(row).exists()
    fresh = json.loads(harness.draft_path(row).read_text(encoding="utf8"))
    assert fresh["candidate_sha256"] != refused_candidate
    result = auto_review_once(harness.root, harness.profile)
    assert result["auto_review_signed"] == 1, result
    assert harness.emit()["new_issuance"] == 1
    harness.close()


def test_config_refusal_does_not_quarantine(tmp_path):
    # No standing grant is configuration, not draft content: granting
    # afterwards must let the same draft sign.
    row = make_row(*SIX[0], dataset="a")
    harness = Harness(tmp_path, [row])
    harness.emit()
    result = auto_review_once(harness.root, harness.profile)
    assert "auto_review_not_authorized" in \
        result["auto_review_refused"][row["id"]]
    assert harness.draft_path(row).exists()
    assert not (harness.root / "reviewer/refused").exists()
    grant(harness)
    result = auto_review_once(harness.root, harness.profile)
    assert result["auto_review_signed"] == 1, result
    harness.close()


def test_repeated_refusals_stop_with_named_reason(tmp_path):
    # After the refusal cap, supply stops regenerating and the queue
    # (and check) name the reason instead of stalling silently.
    from daily_evaluation_supply import (
        AUTO_REVIEW_REFUSAL_FORMAT, MAX_AUTO_REVIEW_REFUSALS)
    row = make_row(*SIX[0], dataset="a")
    harness = Harness(tmp_path, [row])
    grant(harness)
    harness.emit()
    refused_dir = harness.root / "reviewer/refused"
    refused_dir.mkdir(parents=True, exist_ok=True)
    (refused_dir / (row["id"] + ".json")).write_text(canonical({
        "format": AUTO_REVIEW_REFUSAL_FORMAT, "request": row["id"],
        "count": MAX_AUTO_REVIEW_REFUSALS,
        "last_candidate": "0" * 64,
        "last_problems": ["exposure_not_clear"],
        "at": datetime.now(timezone.utc).isoformat()}), encoding="utf8")
    harness.draft_path(row).unlink()
    harness.emit()
    assert not harness.draft_path(row).exists()
    reasons = [entry["reason"] for entry in harness.queue()]
    assert "auto_review_refused:exposure_not_clear" in reasons, reasons
    ok, lines = check_supply(harness.root, harness.profile)
    assert not ok
    assert any("auto_review_refused:exposure_not_clear" in line
               for line in lines)
    harness.close()


def test_saturating_kinds_auto_sign_full_path(tmp_path):
    # clip01 (and amplification into it) used to draft forever for
    # manual review: integer magnitudes only ever answer 0.0/1.0, so
    # the three-distinct-answers diversity check could not pass.
    # Bounded-fraction inputs inside the exposure atom scope make the
    # same check pass with the standard unchanged.
    cases = [
        ("0-1制限", "0から1の範囲に収める", "num", "num"),
        ("12倍→0-1制限", "12倍してから0から1に収める", "num", "num"),
        ("数列の合計→0-1制限", "合計を0から1に収める", "nums", "num"),
    ]
    rows = [make_row(*case, dataset=f"saturating-{index}")
            for index, case in enumerate(cases)]
    harness = Harness(tmp_path, rows)
    grant(harness)
    assert harness.emit()["waiting_for_qualified_material"] == len(rows)
    result = auto_review_once(harness.root, harness.profile)
    assert result["auto_review_refused"] == {}, result
    assert result["auto_review_signed"] == len(rows)
    assert harness.emit()["new_issuance"] == len(rows)
    harness.close()
