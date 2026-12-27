"""Full-path supply: the six real-form requests and the stall fixes.

Research compare (x3) and general claims/summarize/select requests in
the exact shape the learner side publishes (canonical criterion +
criterion_original + family types) must travel provision -> emit ->
draft -> reviewer sign -> emit -> inbox evidence without manual repair.
Around that path: per-request exception isolation in emit, reason-coded
reviewed-material failures, expired-bundle reissue with fresh inputs
(single use preserved), valid drafts kept instead of overwritten,
acceptance/supply mapping priority alignment, operation-empty and
legacy-type condition alignment, deployment-check failures, the review
screen, and already_current exiting 0.  Independent criteria are
unchanged throughout; nothing here auto-signs.
"""
import json
import os
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import load_pem_private_key

from eva.cognition import session_prompt
from eva.cognition.daily_wire_exposure import FORMAT, literal
from eva.kernel import canonical, digest
from daily_evaluation_supply import (
    InstanceLock, code_stamp, emit, holder_path, matching_reference,
    row_canonical_criterion)
from daily_material_author import reference_triple
from daily_supply_check import check_supply
from daily_supply_provision import provision
from daily_supply_review import list_drafts, sign_draft

ROOT = Path(__file__).resolve().parents[1]

# The real-machine shape: three research comparisons and the general
# claims / summarize / select families.  Each operation declares its
# evaluation method (plan/1:<family>); the free wording alone is
# held undeclared rather than silently converted.
SIX = [
    ("O2とO3の場強・散乱・温度を原文から抽出し一致・衝突を判定",
     "条件文抽出と照合 plan/1:compare", "texts", "texts"),
    ("資料ごとに4条件を埋め、一致条件と分岐点を列挙できること",
     "各資料から対象者・評価尺度・用量・継続期間を抽出し、"
     "条件を対比表にまとめる plan/1:compare", "texts", "texts"),
    ("t>T",
     "2資料の結論節を抽出し、駆動要因の共通軸で一致点と分岐を"
     "根拠ID付きで並べる plan/1:compare", "text", "texts"),
    ("未知の現象の調査報告", "資料を調べて報告する plan/1:claims",
     "texts", "texts"),
    ("論文の要約", "要点をまとめて報告する plan/1:summarize",
     "texts", "texts"),
    ("条件を満たす対象の分類", "該当する対象を絞り込む plan/1:select",
     "texts", "texts"),
]


def make_row(criterion, operation, source, target, dataset="study"):
    """A request row exactly as independent_material.request publishes."""
    acceptance = session_prompt.criterion_acceptance(
        {"criterion": criterion, "operation": operation,
         "input_type": source, "output_type": target})
    assert acceptance["status"] == "criterion_triple_authorized", acceptance
    task = {"dataset": dataset, "criterion": criterion,
            "operation": operation, "input_type": source,
            "output_type": target}
    canonical_criterion = acceptance.get("canonical_criterion")
    if canonical_criterion:
        task = {**task, "criterion": canonical_criterion,
                "criterion_original": criterion,
                "paraphrase_mapped_from": acceptance.get("mapped_from")}
        triple = reference_triple(canonical_criterion)
        if canonical_criterion.startswith(("research/1:", "general/1:")):
            task = {**task, "input_type": triple[1],
                    "output_type": triple[2]}
    return {"id": digest(["fullpath", criterion, operation, dataset]),
            "identity": "owner",
            "sources": [digest(["source", criterion, operation])],
            "task": task,
            "status": "pending_independent_material",
            "resume_when": "matched_signed_material_fully_indexed"}


class Harness:
    def __init__(self, tmp_path, rows):
        self.root = tmp_path / "EVA-Eval"
        self.profile = tmp_path / "profile"
        self.profile.mkdir(parents=True, exist_ok=True)
        provision(self.root, profile=self.profile)
        self.policy = json.loads(
            (self.root / "issuer/policy-standing.json").read_text(encoding="utf-8"))
        self.rows = rows
        self.requests = self.profile / "evaluation-requests.json"
        self.write_requests(rows)
        self.write_exposure(rows)
        self.ledger = sqlite3.connect(self.root / "issuer/ledger.sqlite")
        self.issuer = load_pem_private_key(
            (self.root / "issuer/issuer.pem").read_bytes(), password=None)
        reviewer_pub = (self.root / "public/reviewer.pub.hex").read_text(encoding="utf-8").strip()
        self.reviewer = Ed25519PublicKey.from_public_bytes(
            bytes.fromhex(reviewer_pub))

    def write_requests(self, rows):
        self.requests.write_text(canonical(
            {"format": "eva-evaluation-requests/1", "requests": rows}),
            encoding="utf8")

    def write_exposure(self, rows, **overrides):
        exposure = {"format": FORMAT, "identity": "owner",
                    "requests": [row["id"] for row in rows], "calls": 2,
                    "head": digest("ok"),
                    "literal_fields": [literal("previous")], "seen": [],
                    "typed_capture": "bounded-atoms/1", **overrides}
        (self.profile / "evaluation-exposure.json").write_text(
            canonical(exposure), encoding="utf8")

    def emit(self):
        return emit(
            self.requests, self.root / "issuer/pool", self.root / "inbox",
            self.ledger, self.issuer,
            review_queue=self.root / "issuer/review-queue.json",
            reviewed_dir=self.root / "reviewer/reviewed",
            reviewer=self.reviewer,
            generated_domains=[(self.policy, self.root / "issuer/records")],
            draft_dir=self.root / "reviewer/drafts")

    def queue(self):
        return json.loads(
            (self.root / "issuer/review-queue.json").read_text(encoding="utf-8"))["requests"]

    def draft_path(self, row):
        return self.root / "reviewer/drafts" / (row["id"] + ".draft.json")

    def sign(self, row, phrases=None, out=None):
        answers = iter(phrases or [f"APPROVE {row['id'][:8]}"])
        return sign_draft(self.root, row["id"],
                          input_fn=lambda prompt: next(answers),
                          out=out or (lambda line: None))

    def close(self):
        self.ledger.close()


def test_six_real_form_requests_full_path(tmp_path):
    rows = [make_row(*case, dataset=f"study-{index}")
            for index, case in enumerate(SIX)]
    assert [row["task"]["criterion"] for row in rows] == [
        "research/1:texts>texts:compare",
        "research/1:texts>texts:compare",
        "research/1:text>texts:compare",
        "general/1:claims", "general/1:summarize", "general/1:select"]
    harness = Harness(tmp_path, rows)
    result = harness.emit()
    assert result == {"new_issuance": 0, "waiting_for_qualified_material": 6}
    assert [entry["reason"] for entry in harness.queue()] == \
        ["generated_draft_awaiting_review"] * 6
    listed = list_drafts(harness.root)
    assert [state for _id, state, _ref, _p in listed] == ["pending"] * 6
    assert all(problems == [] for *_rest, problems in listed)
    # A second emit keeps every valid draft byte for byte.
    before = {row["id"]: harness.draft_path(row).read_bytes() for row in rows}
    assert harness.emit()["waiting_for_qualified_material"] == 6
    assert {row["id"]: harness.draft_path(row).read_bytes()
            for row in rows} == before
    # Review screen: original wording, operation, dataset, training
    # sample, research/general block; phrase can be re-typed; the
    # remaining drafts are listed after signing.
    lines = []
    harness.sign(rows[0], phrases=["wrong", f"APPROVE {rows[0]['id'][:8]}"],
                 out=lines.append)
    screen = "\n".join(lines)
    assert SIX[0][0] in screen and SIX[0][1] in screen
    assert '"dataset": "study-0"' in screen
    assert "training_sample" in screen and '"research"' in screen
    assert "remaining drafts awaiting review" in screen
    assert rows[1]["id"] in screen
    for row in rows[1:]:
        harness.sign(row)
    assert [state for _id, state, _ref, _p in
            list_drafts(harness.root)] == ["signed"] * 6
    result = harness.emit()
    assert result == {"new_issuance": 6, "waiting_for_qualified_material": 0}
    assert harness.queue() == []
    for row in rows:
        evidence = json.loads(
            (harness.root / "inbox" / (row["id"] + ".evidence.json"))
            .read_text(encoding="utf-8"))
        assert evidence["manifest"]["request"] == row["id"]
        assert evidence["manifest"]["research_sources"] == row["sources"]
    # Deployment check passes with a current resident holder present.
    holder = holder_path(harness.root / "issuer/ledger.lock")
    holder.write_text(canonical(
        {"pid": 4242, "stamp": code_stamp(),
         "started_at": datetime.now(timezone.utc).isoformat()}),
        encoding="utf8")
    ok, lines = check_supply(harness.root, harness.profile)
    assert ok, lines
    assert any("supply resident holder" in line and "pid=4242" in line
               for line in lines)
    assert any("evaluator root" in line for line in lines)
    assert any(line.startswith("INFO profile") for line in lines)
    harness.close()


def test_emit_isolates_pool_damage_and_bad_row(tmp_path):
    good_a = make_row(*SIX[0], dataset="a")
    good_b = make_row(*SIX[4], dataset="b")
    bad = {"id": digest("bad-row"), "identity": "owner",
           "sources": [digest("s")], "task": {},
           "status": "pending_independent_material",
           "resume_when": "matched_signed_material_fully_indexed"}
    harness = Harness(tmp_path, [good_a, bad, good_b])
    # Pool catalogue damaged mid-deployment: drafts still happen.
    (harness.root / "issuer/pool/catalogue.json").write_text(
        "{broken", encoding="utf8")
    result = harness.emit()
    assert result == {"new_issuance": 0, "waiting_for_qualified_material": 3}
    reasons = {entry["request"]: entry["reason"]
               for entry in harness.queue()}
    assert reasons[good_a["id"]] == "generated_draft_awaiting_review"
    assert reasons[good_b["id"]] == "generated_draft_awaiting_review"
    assert reasons[bad["id"]].startswith("supply_error:")
    assert harness.draft_path(good_a).is_file()
    assert harness.draft_path(good_b).is_file()
    harness.close()


def test_emit_isolates_replaced_evidence(tmp_path):
    row = make_row(*SIX[1], dataset="a")
    harness = Harness(tmp_path, [row])
    harness.emit()
    harness.sign(row)
    assert harness.emit()["new_issuance"] == 1
    # A different unexpired bundle appears in the inbox; a second
    # request must still be supplied and the first named in the queue.
    evidence_path = harness.root / "inbox" / (row["id"] + ".evidence.json")
    bundle = json.loads(evidence_path.read_text(encoding="utf-8"))
    bundle["manifest"] = {**bundle["manifest"], "identity": "someone-else"}
    evidence_path.write_text(canonical(bundle), encoding="utf8")
    other = make_row(*SIX[5], dataset="b")
    harness.write_requests([row, other])
    harness.write_exposure([row, other])
    result = harness.emit()
    assert result["waiting_for_qualified_material"] == 2
    reasons = {entry["request"]: entry["reason"]
               for entry in harness.queue()}
    assert reasons[row["id"]] == "issued_bundle_replaced"
    assert reasons[other["id"]] == "generated_draft_awaiting_review"
    # The replaced bundle was not silently overwritten.
    assert json.loads(evidence_path.read_text(encoding="utf-8"))["manifest"]["identity"] \
        == "someone-else"
    harness.close()


def test_reviewed_invalid_reason_codes(tmp_path):
    row = make_row(*SIX[3], dataset="a")
    harness = Harness(tmp_path, [row])
    harness.emit()
    harness.sign(row)
    reviewed = harness.root / "reviewer/reviewed" / (row["id"] + ".review.json")
    envelope = json.loads(reviewed.read_text(encoding="utf-8"))
    # Tampered signature: named, not silent.
    envelope["signature"] = "0" * 128
    reviewed.write_text(canonical(envelope), encoding="utf8")
    assert harness.emit()["waiting_for_qualified_material"] == 1
    assert harness.queue()[0]["reason"] == \
        "reviewed_invalid:signature_invalid"
    ok, lines = check_supply(harness.root, harness.profile)
    assert not ok
    assert any("reviewed_invalid:signature_invalid" in line for line in lines)
    # Candidate hash mismatch: named, and the draft list is not "signed".
    envelope = json.loads(reviewed.read_text(encoding="utf-8"))
    envelope["draft"]["material"]["training"]["rows"][0][1] = ["tampered"]
    reviewed.write_text(canonical(envelope), encoding="utf8")
    harness.emit()
    assert harness.queue()[0]["reason"] == \
        "reviewed_invalid:candidate_sha256_mismatch"
    assert list_drafts(harness.root)[0][1] == "signed_stale"
    harness.close()


def test_expired_bundle_reissue_with_fresh_inputs(tmp_path):
    row = make_row(*SIX[0], dataset="a")
    harness = Harness(tmp_path, [row])
    harness.emit()
    harness.sign(row)
    assert harness.emit()["new_issuance"] == 1
    evidence_path = harness.root / "inbox" / (row["id"] + ".evidence.json")
    first_bundle = json.loads(evidence_path.read_text(encoding="utf-8"))
    first_inputs = {canonical(entry[0]) for split in
                    ("training", "holdout", "replay")
                    for entry in
                    first_bundle["manifest"]["material"][split]["rows"]}
    reserved_before = harness.ledger.execute(
        "SELECT count(*) FROM reserved").fetchone()[0]
    # Expire the issued bundle in both the ledger and the inbox.
    expired = json.loads(canonical(first_bundle))
    expired["manifest"]["expires"] = (
        datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    harness.ledger.execute(
        "UPDATE issuance SET payload=? WHERE request=?",
        (canonical(expired), row["id"]))
    harness.ledger.commit()
    evidence_path.write_text(canonical(expired), encoding="utf8")
    # Reissue: a fresh draft candidate is authored instead of waiting on
    # consumed material or raising issued_bundle_replaced.
    result = harness.emit()
    assert result == {"new_issuance": 0, "waiting_for_qualified_material": 1}
    assert harness.queue()[0]["reason"] == (
        "generated_draft_replaced:draft_candidate_consumed_awaiting_review")
    assert list_drafts(harness.root)[0][1] == "signed_stale"
    # Re-signing is announced before the phrase and replaces the stale
    # review; it does not stop at "a different review already exists".
    lines = []
    harness.sign(row, out=lines.append)
    assert any("previous review exists" in line for line in lines)
    # Signing again for the same candidate needs no phrase.
    lines = []
    sign_draft(harness.root, row["id"],
               input_fn=lambda prompt: (_ for _ in ()).throw(
                   AssertionError("phrase must not be asked")),
               out=lines.append)
    assert any("already signed for this candidate" in line for line in lines)
    assert any("no drafts remaining" in line for line in lines)
    result = harness.emit()
    assert result == {"new_issuance": 1, "waiting_for_qualified_material": 0}
    second_bundle = json.loads(evidence_path.read_text(encoding="utf-8"))
    assert second_bundle != expired
    assert datetime.fromisoformat(second_bundle["manifest"]["expires"]) \
        > datetime.now(timezone.utc)
    second_inputs = {canonical(entry[0]) for split in
                     ("training", "holdout", "replay")
                     for entry in
                     second_bundle["manifest"]["material"][split]["rows"]}
    # Single use preserved: new inputs, old reservations still held.
    assert not first_inputs & second_inputs
    assert harness.ledger.execute(
        "SELECT count(*) FROM reserved").fetchone()[0] > reserved_before
    harness.close()


def test_draft_replaced_only_with_reason(tmp_path):
    row = make_row(*SIX[4], dataset="a")
    harness = Harness(tmp_path, [row])
    harness.emit()
    original = harness.draft_path(row).read_bytes()
    harness.emit()
    assert harness.draft_path(row).read_bytes() == original
    envelope = json.loads(original)
    envelope["draft"]["material"]["holdout"]["rows"][0][1] = ["tampered"]
    harness.draft_path(row).write_text(canonical(envelope), encoding="utf8")
    harness.emit()
    assert harness.queue()[0]["reason"] == (
        "generated_draft_replaced:draft_candidate_mismatch_awaiting_review")
    # Deterministic regeneration restores the original candidate.
    restored = json.loads(harness.draft_path(row).read_text(encoding="utf-8"))
    assert restored["candidate_sha256"] == \
        json.loads(original)["candidate_sha256"]
    harness.close()


@pytest.mark.parametrize("criterion,operation,source,target", [
    ("絶対値を求める", "絶対値を取る", "num", "num"),
    # Paraphrase maps but the triple is unauthorized: the declared
    # general claims family is used; supply must derive the same.
    ("絶対値", "絶対値を取る plan/1:claims", "text", "text"),
    ("偶数かどうか", "偶数かどうか判定する", "num", "bool"),
    ("論述の質", "良い文章を書く", "texts", "texts"),
    # A declared general act wins over research wording.
    ("資料の条件から結論を推論する",
     "各資料の条件を照合して推論する plan/1:infer",
     "texts", "texts"),
    # A declared research act is used for comparison wording.
    ("条件と結論の一致点の列挙",
     "各資料から条件と結論を抜き出し、一致点と相違を列挙する "
     "plan/1:compare",
     "texts", "texts"),
    # Undeclared free wording is held identically on both sides.
    ("論文の要約", "要点をまとめて報告する", "texts", "texts"),
    ("論文の要約", "要点をまとめて報告する plan/1:summarize",
     "texts", "texts"),
])
def test_mapping_priority_matches_acceptance(criterion, operation,
                                             source, target):
    acceptance = session_prompt.criterion_acceptance(
        {"criterion": criterion, "operation": operation,
         "input_type": source, "output_type": target})
    legacy = {"task": {"criterion": criterion, "operation": operation,
                       "input_type": source, "output_type": target}}
    derived, _paraphrased = row_canonical_criterion(legacy)
    assert derived == acceptance.get("canonical_criterion")


def test_operation_declaration_only_and_legacy_types_still_supply(tmp_path):
    # Operation carries only the method declaration, original wording
    # present, proposal types carried instead of the family types:
    # acceptance authorized this shape, so supply must not refuse it
    # on form.  (An operation emptied of its declaration is held
    # undeclared on both sides instead of cue-mapped.)
    research = make_row(*SIX[1], dataset="a")
    research["task"] = {**research["task"],
                        "operation": "plan/1:compare",
                        "input_type": "num", "output_type": "num"}
    general = make_row(*SIX[5], dataset="b")
    general["task"] = {**general["task"], "operation": "plan/1:select"}
    rows = [research, general]
    harness = Harness(tmp_path, rows)
    assert matching_reference(harness.policy, research) == \
        "research/1:texts>texts:compare"
    assert matching_reference(harness.policy, general) == "general/1:select"
    assert harness.emit()["waiting_for_qualified_material"] == 2
    for row in rows:
        harness.sign(row)
    assert harness.emit()["new_issuance"] == 2
    harness.close()


def test_check_fails_on_pending_blockers(tmp_path):
    row = make_row(*SIX[0], dataset="a")
    harness = Harness(tmp_path, [row])
    harness.emit()
    # No resident holder while a request is pending.
    ok, lines = check_supply(harness.root, harness.profile)
    assert not ok
    assert any(line.startswith("FAIL supply resident holder")
               for line in lines)
    # Holder running different code.
    holder = holder_path(harness.root / "issuer/ledger.lock")
    holder.write_text(canonical({"pid": 111, "stamp": "0" * 64,
                                 "started_at": "x"}), encoding="utf8")
    ok, lines = check_supply(harness.root, harness.profile)
    assert not ok
    assert any(line.startswith("FAIL supply resident code stamp")
               and "pid=111" in line for line in lines)
    holder.write_text(canonical({"pid": 111, "stamp": code_stamp(),
                                 "started_at": "x"}), encoding="utf8")
    # Exposure not covering the pending request.
    harness.write_exposure([], requests=[])
    ok, lines = check_supply(harness.root, harness.profile)
    assert not ok
    assert any(line.startswith("FAIL exposure matches pending requests")
               for line in lines)
    harness.write_exposure([row])
    # Ingress failure recorded by EVA.
    (harness.profile / "daily-status.json").write_text(canonical({
        "stage": "running",
        "evaluation": {"inbox_enabled": True, "ingress": {
            "status": "rejected_or_unavailable",
            "reason": "evaluation_task_unbound",
            "file": row["id"] + ".evidence.json", "at": "t"}}}),
        encoding="utf8")
    ok, lines = check_supply(harness.root, harness.profile)
    assert not ok
    assert any(line.startswith("FAIL evaluation ingress")
               and "evaluation_task_unbound" in line for line in lines)
    (harness.profile / "daily-status.json").unlink()
    # Authorization drift that blocks this pending request.
    policy_path = harness.root / "issuer/policy-standing.json"
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    del policy["research_authoring"]
    policy_path.write_text(canonical(policy), encoding="utf8")
    ok, lines = check_supply(harness.root, harness.profile)
    assert not ok
    assert any(line.startswith("FAIL pending request authorized")
               and "supply_authorization_missing_research" in line
               for line in lines)
    harness.close()


def test_already_current_exits_zero(tmp_path):
    row = make_row(*SIX[0], dataset="a")
    harness = Harness(tmp_path, [row])
    lock = InstanceLock(harness.root / "issuer/ledger.lock",
                        stamp=code_stamp()).acquire()
    try:
        reviewer_pub = (harness.root / "public/reviewer.pub.hex") \
            .read_text(encoding="utf-8").strip()
        argv = [sys.executable,
                str(ROOT / "work/operator/daily_evaluation_supply.py"),
                "--requests", str(harness.requests),
                "--pool", str(harness.root / "issuer/pool"),
                "--inbox", str(harness.root / "inbox"),
                "--ledger", str(harness.root / "issuer/ledger.sqlite"),
                "--private-key", str(harness.root / "issuer/issuer.pem"),
                "--review-queue",
                str(harness.root / "issuer/review-queue.json"),
                "--reviewed-dir", str(harness.root / "reviewer/reviewed"),
                "--reviewer-public-key", reviewer_pub,
                "--generated-domain",
                str(harness.root / "issuer/policy-standing.json"),
                "--domain-records", str(harness.root / "issuer/records"),
                "--draft-dir", str(harness.root / "reviewer/drafts"),
                "--watch"]
        env = {**os.environ,
               "PYTHONPATH": os.pathsep.join(
                   [str(ROOT / "work/EVA"), str(ROOT / "work/operator")])}
        completed = subprocess.run(argv, capture_output=True, text=True,
                                   timeout=60, env=env)
        assert completed.returncode == 0, completed.stderr
        assert "already holds" in completed.stdout
    finally:
        lock.release()
        harness.close()


def test_every_general_family_drafts_within_entry_limit(tmp_path):
    # Every family must actually draft: labelled entries are bounded to
    # 1024 canonical bytes, which the earlier prose world exceeded for
    # the fact-list families (material_schema_invalid before review).
    from eva.cognition.criterion_general import FAMILIES
    rows = []
    for family, (criterion, source, target) in FAMILIES.items():
        row = make_row(criterion, f"plan/1:{family}", source, target,
                       dataset=f"family-{family}")
        assert row["task"]["criterion"] == f"general/1:{family}"
        rows.append(row)
    harness = Harness(tmp_path, rows)
    result = harness.emit()
    assert result == {"new_issuance": 0,
                      "waiting_for_qualified_material": len(rows)}
    assert [entry["reason"] for entry in harness.queue()] == \
        ["generated_draft_awaiting_review"] * len(rows)
    listed = list_drafts(harness.root)
    assert all(state == "pending" and problems == []
               for _id, state, _ref, problems in listed)
    harness.close()
