"""Prior-skill contribution: with vs without, same blind cases."""
import asyncio
import json
from dataclasses import replace

from eva.dsl import node
from eva.kernel import canonical, digest
from eva.learning import Task, synthesize
from eva.learning.daily_growth import paired, schedule_for
from daily_supply_provision import provision


def _acquired():
    prior = {"input_type": "num", "output_type": "num",
             "ast": node("abs", "num",
                         node("sub", "num", node("input", "num"),
                              node("const", "num", value=2)))}
    training = [[x, 3 * abs(x - 2) + 14] for x in (-18, -7, 0, 5, 19, 26)]
    holdout = [[x, 3 * abs(x - 2) + 14] for x in (-21, -6, 3, 24)]
    blind = [[x, 3 * abs(x - 2) + 14] for x in (-30, -11, 8, 31)]
    task = Task("contribution-fixture", "fixture", "num", "num",
                training, holdout)
    found, attempts = synthesize(replace(task, holdout=[]),
                                 {"a": prior}, "compose", 40)
    best = max(found, key=lambda proposal: proposal["train_score"])
    assert best["train_score"] >= .999
    trace = {"stages": [{"strategy": "compose", "attempts": attempts,
                         "budget": 40,
                         "best_train_score": best["train_score"],
                         "frontier": [digest(p["program"]) for p in found]}],
             "training": digest(training)}
    return task, prior, best["program"], trace, blind


def test_paired_records_contribution_rates(tmp_path):
    task, prior, program, trace, blind = _acquired()
    report = asyncio.run(paired(
        task, trace, program, "a", {"a": prior}, {},
        schedule_for(trace), blind, digest(blind), tmp_path,
        lambda: None,
        lambda **entry: {"status": "unmeasured", **entry}))
    assert report["status"] in ("positive", "tie", "negative")
    assert report["with_skill_exact_rate"] == 1.0
    assert 0.0 <= report["without_skill_exact_rate"] <= 1.0
    assert report["contribution"] == round(
        report["with_skill_exact_rate"]
        - report["without_skill_exact_rate"], 4)
    assert report["cases"] == len(blind)


def test_provision_creates_comparison_bank(tmp_path):
    root = tmp_path / "EVA-Eval"
    report = provision(root, references=["absolute/1"])
    assert report["comparison_bank"] is True
    policy = json.loads(
        (root / "issuer/policy-standing.json").read_text(encoding="utf-8"))
    assert "comparison" in policy["banks"]
    bank = json.loads(
        (root / "issuer/records/comparison.json").read_text(encoding="utf-8"))
    assert bank["split"] == "comparison"
    assert len(bytes.fromhex(bank["seed"])) == 32


def test_authorize_comparison_adds_bank_to_legacy_policy(tmp_path):
    root = tmp_path / "EVA-Eval"
    provision(root, references=["absolute/1"])
    policy_path = root / "issuer/policy-standing.json"
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    # Simulate a policy provisioned before the comparison bank.
    del policy["banks"]["comparison"]
    (root / "issuer/records/comparison.json").unlink()
    policy_path.write_text(canonical(policy), encoding="utf8")
    banks_before = dict(policy["banks"])
    report = provision(root, authorize_comparison=True)
    assert report["comparison_bank"] is True
    assert report["policy_synced"] is True
    after = json.loads(policy_path.read_text(encoding="utf-8"))
    assert "comparison" in after["banks"]
    for split, spec in banks_before.items():
        assert after["banks"][split] == spec
    # Idempotent.
    again = provision(root, authorize_comparison=True)
    assert again["policy_synced"] is False


def test_generated_draft_carries_comparison_split(tmp_path):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PrivateKey)
    from daily_evaluation_supply import emit
    from daily_supply_review import check_draft
    from test_daily_supply_deployment import emit_setup, row_for

    root = tmp_path / "EVA-Eval"
    provision(root, references=["absolute/1"])
    policy = json.loads(
        (root / "issuer/policy-standing.json").read_text(encoding="utf-8"))
    row = row_for()
    requests, ledger = emit_setup(tmp_path, root, row)
    emit(requests, root / "issuer/pool", root / "inbox", ledger,
         Ed25519PrivateKey.generate(),
         generated_domains=[(policy, root / "issuer/records")],
         draft_dir=root / "reviewer/drafts")
    ledger.close()
    envelope = json.loads(
        (root / "reviewer/drafts" / (row["id"] + ".draft.json"))
        .read_text(encoding="utf-8"))
    comparison = envelope["draft"]["comparison"]
    assert len(comparison["data"]["rows"]) == 8
    assert comparison["data"]["split"] == "holdout"
    assert check_draft(envelope, row["id"]) == []
    # Tampering with a comparison answer is caught by review.
    envelope["draft"]["comparison"]["data"]["rows"][0][1] += 1
    assert "comparison_answer_mismatch" in check_draft(
        envelope, row["id"])
