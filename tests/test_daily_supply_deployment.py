"""Evaluation-supply deployment: provision / review / check / resident supply.

Criteria are unchanged (exact triple, dual oracle, exposure, single use,
separate reviewer); these tests cover the deployment code around them:
idempotent provisioning, explicit reference sync with bank preservation,
human-phrase review signing, drift display, policy-aware held reasons,
single-instance locking, policy reload, and log suppression.
"""
import json
import os
import sqlite3
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from eva.cognition.daily_wire_exposure import FORMAT, literal
from eva.kernel import canonical, digest
from daily_evaluation_supply import (
    ChangeLogger, InstanceLock, OUTSIDE_TRIPLE, PolicyWatcher, emit, main,
    supply_reason, validate_standing_policy)
from daily_material_author import REFERENCES
from daily_supply_check import check_supply
from daily_supply_provision import provision
from daily_supply_review import check_draft, list_drafts, sign_draft

ROOT = Path(__file__).resolve().parents[1]


def test_provision_creates_layout_and_is_idempotent(tmp_path):
    root = tmp_path / "EVA-Eval"
    profile = tmp_path / "profile"
    report = provision(root, profile=profile)
    assert report["issuer_public_key"] != report["reviewer_public_key"]
    assert report["authorized_references"] == sorted(REFERENCES)
    assert report["missing_references"] == []
    assert report["policy_created"] is True
    policy_bytes = (root / "issuer/policy-standing.json").read_bytes()
    issuer_bytes = (root / "issuer/issuer.pem").read_bytes()
    again = provision(root, profile=profile)
    assert again["issuer_key_created"] is False
    assert again["reviewer_key_created"] is False
    assert again["policy_created"] is False
    assert again["policy_synced"] is False
    assert (root / "issuer/policy-standing.json").read_bytes() == policy_bytes
    assert (root / "issuer/issuer.pem").read_bytes() == issuer_bytes
    ok, lines = check_supply(root, profile)
    assert ok, lines
    assert any("references in sync" in line for line in lines)


def test_provision_subset_drift_and_sync_preserves_banks(tmp_path):
    root = tmp_path / "EVA-Eval"
    report = provision(root, references=["absolute/1", "sum/1"])
    assert report["authorized_references"] == ["absolute/1", "sum/1"]
    assert len(report["missing_references"]) == len(REFERENCES) - 2
    ok, lines = check_supply(root)
    assert ok  # drift is displayed, not a failure by default
    assert any(line.startswith("DRIFT references_missing=") for line in lines)
    ok, _ = check_supply(root, strict_references=True)
    assert not ok
    banks_before = {
        split: (root / f"issuer/records/{split}.json").read_bytes()
        for split in ("training", "holdout", "replay")}
    policy_before = json.loads(
        (root / "issuer/policy-standing.json").read_text(encoding="utf-8"))
    synced = provision(root, sync_references=True)
    assert synced["policy_synced"] is True
    assert synced["authorized_references"] == sorted(REFERENCES)
    assert synced["missing_references"] == []
    backup = Path(synced["policy_backup"])
    assert json.loads(backup.read_text(encoding="utf-8"))["references"] == [
        "absolute/1", "sum/1"]
    policy_after = json.loads(
        (root / "issuer/policy-standing.json").read_text(encoding="utf-8"))
    assert policy_after["banks"] == policy_before["banks"]
    for split, data in banks_before.items():
        assert (root / f"issuer/records/{split}.json").read_bytes() == data
    # Idempotent: a second sync changes nothing and makes no new backup.
    backups = sorted((root / "issuer").glob("policy-standing.json.bak-*"))
    again = provision(root, sync_references=True)
    assert again["policy_synced"] is False
    assert again["policy_backup"] is None
    assert sorted((root / "issuer").glob(
        "policy-standing.json.bak-*")) == backups
    ok, lines = check_supply(root, strict_references=True)
    assert ok, lines


def test_provision_refuses_root_inside_repo_or_profile(tmp_path):
    with pytest.raises(SystemExit, match="outside the repository"):
        provision(ROOT / "eva-eval-inside-repo")
    profile = tmp_path / "profile"
    profile.mkdir()
    with pytest.raises(SystemExit, match="outside the EVA profile"):
        provision(profile / "EVA-Eval", profile=profile)
    with pytest.raises(SystemExit, match="outside the EVA profile"):
        provision(tmp_path, profile=tmp_path / "profile")


def test_provision_leaves_invalid_existing_policy_unchanged(tmp_path):
    root = tmp_path / "EVA-Eval"
    provision(root, references=["absolute/1"])
    policy_path = root / "issuer/policy-standing.json"
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    policy["references"] = ["no-such-kind/1"]
    policy_path.write_text(canonical(policy), encoding="utf8")
    with pytest.raises(SystemExit, match="existing policy invalid"):
        provision(root, sync_references=True)
    assert json.loads(policy_path.read_text(encoding="utf-8"))["references"] == [
        "no-such-kind/1"]


def test_validate_standing_policy_shared_criteria(tmp_path):
    root = tmp_path / "EVA-Eval"
    provision(root, references=["absolute/1"])
    policy = json.loads((root / "issuer/policy-standing.json").read_text(encoding="utf-8"))
    records = root / "issuer/records"
    assert validate_standing_policy(policy, records) == []
    assert "policy_references_unknown" in validate_standing_policy(
        {**policy, "references": ["bogus/1"]}, records)
    assert "policy_metric" in validate_standing_policy(
        {**policy, "metric": "anything/1"}, records)
    tampered = json.loads(canonical(policy))
    tampered["banks"]["training"]["sha256"] = "0" * 64
    assert any("bank" in problem for problem in
               validate_standing_policy(tampered, records))
    legacy = {**policy, "scope": "typed-total-function/1",
              "reference": "absolute/1", "operations": ["絶対値を求める"],
              "approved_sources": [digest("known")]}
    del legacy["references"]
    assert "policy_scope" in validate_standing_policy(legacy, records)
    assert validate_standing_policy(legacy, records, allow_legacy=True) == []


def row_for(criterion="絶対値", input_type="num", output_type="num"):
    return {"id": digest("request"), "identity": "owner",
            "sources": [digest("source")],
            "task": {"dataset": "study", "criterion": criterion,
                     "operation": "絶対値を取る", "input_type": input_type,
                     "output_type": output_type},
            "status": "pending_independent_material",
            "resume_when": "matched_signed_material_fully_indexed"}


def test_supply_reason_is_policy_aware(tmp_path):
    root = tmp_path / "EVA-Eval"
    provision(root, references=["sum/1"])
    policy = json.loads((root / "issuer/policy-standing.json").read_text(encoding="utf-8"))
    row = row_for()
    # Implemented but not authorized by the deployed policy: held, not an
    # indefinite no_approved_match wait.
    assert supply_reason(row, policies=[policy]) == "supply_authorization_missing_references"
    # Without configured policies the pool-only behaviour is unchanged.
    assert supply_reason(row) == "no_approved_match"
    # An approved-pool path takes precedence over the policy gap.
    assert supply_reason(row, compatible=True, policies=[policy]) == \
        "approved_material_consumed"
    assert supply_reason(row, unavailable_exposure=True,
                         policies=[policy]) == \
        "evaluation_wire_unavailable_or_overlap"
    # Authorized kind: ordinary shortage reason.
    provision(root, sync_references=True)
    policy = json.loads((root / "issuer/policy-standing.json").read_text(encoding="utf-8"))
    assert supply_reason(row, policies=[policy]) == "no_approved_match"
    # Unimplemented triple: outside regardless of policy.
    unknown = row_for(criterion="論述の質")
    unknown["task"]["operation"] = "良い文章を書く"
    assert supply_reason(unknown, policies=[policy]) == OUTSIDE_TRIPLE


def emit_setup(tmp_path, root, row):
    profile = tmp_path / "profile"
    profile.mkdir(exist_ok=True)
    requests = profile / "evaluation-requests.json"
    requests.write_text(canonical(
        {"format": "eva-evaluation-requests/1", "requests": [row]}),
        encoding="utf8")
    exposure = {"format": FORMAT, "identity": row["identity"],
                "requests": [row["id"]], "calls": 2, "head": digest("ok"),
                "literal_fields": [literal("previous")], "seen": [],
                "typed_capture": "bounded-atoms/1"}
    (profile / "evaluation-exposure.json").write_text(
        canonical(exposure), encoding="utf8")
    ledger = sqlite3.connect(root / "issuer/ledger.sqlite")
    ledger.executescript(
        "CREATE TABLE issuance(request TEXT PRIMARY KEY,item TEXT UNIQUE,payload TEXT);"
        "CREATE TABLE reserved(input TEXT PRIMARY KEY);")
    return requests, ledger


def test_review_signing_requires_phrase_then_supply_issues(tmp_path):
    root = tmp_path / "EVA-Eval"
    provision(root, references=["absolute/1"])
    policy = json.loads((root / "issuer/policy-standing.json").read_text(encoding="utf-8"))
    row = row_for()
    requests, ledger = emit_setup(tmp_path, root, row)
    from cryptography.hazmat.primitives.serialization import load_pem_private_key
    issuer = load_pem_private_key(
        (root / "issuer/issuer.pem").read_bytes(), password=None)
    result = emit(requests, root / "issuer/pool", root / "inbox", ledger,
                  issuer, review_queue=root / "issuer/review-queue.json",
                  generated_domains=[(policy, root / "issuer/records")],
                  draft_dir=root / "reviewer/drafts")
    assert result == {"new_issuance": 0, "waiting_for_qualified_material": 1}
    listed = list_drafts(root)
    assert listed == [(row["id"], "pending", "absolute/1", [])]
    # Wrong phrase: nothing is signed (no automatic signing path).
    with pytest.raises(SystemExit, match="not signed"):
        sign_draft(root, row["id"], input_fn=lambda prompt: "yes",
                   out=lambda line: None)
    assert not list((root / "reviewer/reviewed").iterdir())
    signed = sign_draft(
        root, row["id"],
        input_fn=lambda prompt: f"APPROVE {row['id'][:8]}",
        out=lambda line: None)
    assert signed.is_file()
    reviewer_pub = (root / "public/reviewer.pub.hex").read_text().strip()
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PublicKey)
    result = emit(requests, root / "issuer/pool", root / "inbox", ledger,
                  issuer, reviewed_dir=root / "reviewer/reviewed",
                  reviewer=Ed25519PublicKey.from_public_bytes(
                      bytes.fromhex(reviewer_pub)),
                  generated_domains=[(policy, root / "issuer/records")],
                  draft_dir=root / "reviewer/drafts")
    assert result == {"new_issuance": 1, "waiting_for_qualified_material": 0}
    assert (root / "inbox" / (row["id"] + ".evidence.json")).is_file()
    ledger.close()


def test_check_draft_detects_tampered_answer(tmp_path):
    root = tmp_path / "EVA-Eval"
    provision(root, references=["absolute/1"])
    policy = json.loads((root / "issuer/policy-standing.json").read_text(encoding="utf-8"))
    row = row_for()
    requests, ledger = emit_setup(tmp_path, root, row)
    emit(requests, root / "issuer/pool", root / "inbox", ledger,
         Ed25519PrivateKey.generate(),
         generated_domains=[(policy, root / "issuer/records")],
         draft_dir=root / "reviewer/drafts")
    ledger.close()
    envelope = json.loads(
        (root / "reviewer/drafts" / (row["id"] + ".draft.json")).read_text(encoding="utf-8"))
    assert check_draft(envelope, row["id"]) == []
    envelope["draft"]["material"]["holdout"]["rows"][0][1] += 1
    problems = check_draft(envelope, row["id"])
    assert "holdout_answer_mismatch" in problems
    assert "candidate_sha256" in problems


def test_instance_lock_excludes_second_supply(tmp_path):
    path = tmp_path / "ledger.lock"
    first = InstanceLock(path).acquire()
    with pytest.raises(RuntimeError, match="supply_already_running"):
        InstanceLock(path).acquire()
    first.release()
    second = InstanceLock(path).acquire()
    second.release()


def test_change_logger_suppresses_repeats_with_heartbeat():
    lines = []
    logger = ChangeLogger(emit=lines.append, heartbeat=3)
    payload = {"new_issuance": 0, "waiting_for_qualified_material": 1}
    assert [logger.log(payload) for _ in range(4)] == [
        True, False, True, False]
    assert logger.log({"new_issuance": 1,
                       "waiting_for_qualified_material": 0}) is True
    assert len(lines) == 3


def test_policy_watcher_reloads_sync_and_keeps_old_on_error(tmp_path):
    root = tmp_path / "EVA-Eval"
    provision(root, references=["absolute/1"])
    policy_path = root / "issuer/policy-standing.json"
    watcher = PolicyWatcher([policy_path], root / "issuer/records")
    assert watcher.poll()[1] is None
    assert len(watcher.domains[0][0]["references"]) == 1
    provision(root, sync_references=True)
    domains, error = watcher.poll()
    assert error is None
    assert domains[0][0]["references"] == sorted(REFERENCES)
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    policy["references"] = ["bogus/1"]
    policy_path.write_text(canonical(policy), encoding="utf8")
    domains, error = watcher.poll()
    assert error and "policy_references_unknown" in error
    # The working policy keeps serving.
    assert domains[0][0]["references"] == sorted(REFERENCES)


def supply_argv(root, profile):
    reviewer = (root / "public/reviewer.pub.hex").read_text().strip()
    return ["--requests", str(profile / "evaluation-requests.json"),
            "--pool", str(root / "issuer/pool"),
            "--inbox", str(root / "inbox"),
            "--ledger", str(root / "issuer/ledger.sqlite"),
            "--private-key", str(root / "issuer/issuer.pem"),
            "--review-queue", str(root / "issuer/review-queue.json"),
            "--reviewed-dir", str(root / "reviewer/reviewed"),
            "--reviewer-public-key", reviewer,
            "--generated-domain", str(root / "issuer/policy-standing.json"),
            "--domain-records", str(root / "issuer/records"),
            "--draft-dir", str(root / "reviewer/drafts")]


def test_supply_main_once_and_preflight_failure(tmp_path, capsys):
    root = tmp_path / "EVA-Eval"
    profile = tmp_path / "profile"
    profile.mkdir()
    provision(root, profile=profile)
    (profile / "evaluation-requests.json").write_text(canonical(
        {"format": "eva-evaluation-requests/1", "requests": []}),
        encoding="utf8")
    main(supply_argv(root, profile))
    assert json.loads(capsys.readouterr().out) == {
        "new_issuance": 0, "waiting_for_qualified_material": 0}
    # Broken catalogue fails fast at preflight instead of crash-looping.
    (root / "issuer/pool/catalogue.json").write_text("{broken",
                                                    encoding="utf8")
    with pytest.raises(SystemExit, match="preflight failed"):
        main(supply_argv(root, profile))


def test_powershell_wrappers_present_with_expected_parameters():
    operator = ROOT / "work/operator"
    for name in ("Start-Supply.ps1", "Stop-Supply.ps1",
                 "Status-Supply.ps1", "Register-Supply.ps1"):
        text = (operator / name).read_text(encoding="utf8")
        assert "EVA-Evaluation-Supply" in text or name == "Start-Supply.ps1"
    start = (operator / "Start-Supply.ps1").read_text(encoding="utf8")
    assert "daily_evaluation_supply.py" in start and "--watch" in start
    register = (operator / "Register-Supply.ps1").read_text(encoding="utf8")
    assert "Register-ScheduledTask" in register
    # Wrapper loops restart forever; the task count is only a backstop
    # and must not give up after ~40 minutes of crash-looping.
    assert "RestartCount 999" in register
    daily = (ROOT / "work/EVA/Start-Daily.ps1").read_text(encoding="utf8")
    assert "$EvaluationRoot" in daily and "issuer.pub.hex" in daily
    assert "$SelfRewriteRoot" in daily and "verify-startup" in daily
    assert os.name  # platform marker; PS syntax checked on the host
