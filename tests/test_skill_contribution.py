"""Prior-skill contribution: with vs without, same blind cases."""
import asyncio
import hashlib
import json
from types import SimpleNamespace
from dataclasses import replace

from eva.dsl import node
from eva.kernel import canonical, digest
from eva.learning import Task, synthesize
from eva.evolution import dependencies
from eva.learning.daily_growth import (
    ablation, ablation_conditions, assess, paired, schedule_for,
    transitive_dependencies)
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


def _acquired_two_parts():
    def part(offset, op):
        return {"input_type": "num", "output_type": "num",
                "ast": node("abs", "num",
                            node(op, "num", node("input", "num"),
                                 node("const", "num", value=offset)))}
    priors = {"a": part(2, "sub"), "b": part(5, "add")}
    formula = lambda x: abs(x - 2) + abs(x + 5)
    training = [[x, formula(x)] for x in (-18, -7, 0, 5, 19, 26)]
    holdout = [[x, formula(x)] for x in (-21, -6, 3, 24)]
    blind = [[x, formula(x)] for x in (-30, -11, 8, 31)]
    task = Task("contribution-two-parts", "fixture", "num", "num",
                training, holdout)
    found, attempts = synthesize(replace(task, holdout=[]), priors,
                                 "compose", 40)
    best = max(found, key=lambda proposal: proposal["train_score"])
    assert best["train_score"] >= .999
    assert dependencies(best["program"]["ast"]) == ["a", "b"]
    trace = {"stages": [{"strategy": "compose", "attempts": attempts,
                         "budget": 40,
                         "best_train_score": best["train_score"],
                         "frontier": [digest(p["program"])
                                      for p in found]}],
             "training": digest(training)}
    return task, priors, best["program"], trace, blind


def test_two_certified_parts_measured_one_at_a_time(tmp_path):
    task, priors, program, trace, blind = _acquired_two_parts()
    conditions = ablation_conditions(priors, ["a", "b"], ["a", "b"])
    report = asyncio.run(ablation(
        task, trace, program, conditions, schedule_for(trace), blind,
        digest(blind), tmp_path, lambda: None,
        lambda **entry: {"status": "unmeasured", **entry},
        direct_dependencies=["a", "b"], transitive=["a", "b"],
        certified=["a", "b"]))
    assert report["status"] in ("positive", "tie", "negative")
    assert report["dependencies"] == ["a", "b"]
    assert report["certified_dependencies"] == ["a", "b"]
    by_name = {entry["name"]: entry for entry in report["conditions"]}
    assert list(by_name) == [
        "all_in", "without_certified_part:a",
        "without_certified_part:b", "without_all_certified_parts",
        "without_all_dependencies"]
    # Every separated condition was actually run and recorded under
    # the same schedule; identical removal sets share one arm and
    # say so instead of running twice.
    assert all(entry["status"] == "measured"
               for entry in by_name.values())
    assert by_name["without_certified_part:a"]["removed_skills"] == ["a"]
    assert by_name["without_certified_part:a"][
        "remaining_skill_ids"] == ["b"]
    assert by_name["without_certified_part:b"]["removed_skills"] == ["b"]
    assert by_name["without_certified_part:b"][
        "remaining_skill_ids"] == ["a"]
    assert by_name["without_all_certified_parts"][
        "shared_arm_with"] == ["without_all_dependencies"]
    assert report["measurement_cost"]["arms_run"] == 4
    assert report["measurement_cost"]["arms_run"] <= \
        report["measurement_cost"]["arms_cap"]
    # Per-part statements are separable: each certified part has its
    # own verdict, necessity flag, and removal record.
    parts = {entry["skill"]: entry
             for entry in report["certified_contributions"]}
    assert list(parts) == ["a", "b"]
    for ident, entry in parts.items():
        assert entry["verdict"] in ("positive", "tie", "negative")
        assert isinstance(entry["necessary_for_acquisition"], bool)
        assert entry["statement"].endswith("under_same_conditions") or \
            "higher_cost" in entry["statement"]
        assert entry["removed_skills"] == [ident]
        assert entry["cases_using"] == len(blind)
        assert entry["exercised_on_comparison_cases"] is True
    assert report["collective_contributions"][
        "all_certified_parts"]["status"] == "measured"
    assert report["collective_contributions"][
        "all_dependencies"]["status"] == "measured"
    assert report["cases_using_by_skill"] == {"a": len(blind),
                                              "b": len(blind)}


def test_removal_takes_dependency_closure_and_records_it():
    def skill(ast):
        return {"input_type": "num", "output_type": "num", "ast": ast}
    inventory = {
        "a": skill(node("abs", "num", node("input", "num"))),
        "b": skill(node("abs", "num",
                        node("add", "num", node("input", "num"),
                             node("const", "num", value=1)))),
        # c calls a internally; d calls c.  Removing a must remove
        # both containers, and the record must name them.
        "c": skill(node("add", "num",
                        node("call", "num", node("input", "num"),
                             skill="a"),
                        node("const", "num", value=1))),
        "d": skill(node("call", "num", node("input", "num"),
                        skill="c")),
    }
    assert transitive_dependencies(inventory, ["d", "b"]) == \
        ["d", "b", "c", "a"]
    conditions = ablation_conditions(inventory, ["a", "b"], ["a"])
    by_name = {entry["name"]: entry for entry in conditions}
    without_a = by_name["without_certified_part:a"]
    assert without_a["removed_skills"] == ["a", "c", "d"]
    assert without_a["removed_via_closure"] == ["c", "d"]
    assert without_a["removal_reasons"] == {"a": [], "c": ["a"],
                                            "d": ["c"]}
    assert without_a["remaining_skill_ids"] == ["b"]
    # No certified parts: that condition is explicitly not
    # applicable, with the reason, not a silent verdict.
    none_certified = ablation_conditions(inventory, ["a", "b"], [])
    collective = {entry["name"]: entry
                  for entry in none_certified}[
                      "without_all_certified_parts"]
    assert collective["applicable"] is False
    assert collective["unmeasured_reason"] == \
        "no_certified_dependencies"


def test_measurement_cost_cap_records_unmeasured_reason(tmp_path):
    task, priors, program, trace, blind = _acquired_two_parts()
    many = {f"s{index}": priors["a"] for index in range(13)}
    conditions = ablation_conditions(many, list(many), list(many))
    report = asyncio.run(ablation(
        task, trace, program, conditions, schedule_for(trace), blind,
        digest(blind), tmp_path, lambda: None,
        lambda **entry: {"status": "unmeasured", **entry},
        direct_dependencies=list(many), transitive=list(many),
        certified=list(many)))
    assert report["status"] == "unmeasured"
    assert report["reason"] == "contribution_cost_cap_exceeded"
    assert report["measurement_cost"]["arms_run"] > \
        report["measurement_cost"]["arms_cap"]
    assert len(report["conditions"]) == len(conditions)


def test_assess_measures_two_certified_parts_end_to_end(tmp_path,
                                                        monkeypatch):
    task, priors, program, trace, blind = _acquired_two_parts()
    trace = {**trace, "holdout": digest(task.holdout),
             "available_in_order": ["a", "b"],
             "available_sha256": digest(priors)}
    material = {"format": "eva-observed-examples/1", "split": "holdout",
                "schema": {"dataset": "fixture", "context": "fixture",
                           "criterion": "exact", "input_type": "num",
                           "output_type": "num"},
                "rows": blind}
    staging = tmp_path / "evaluation-material"
    staging.mkdir()
    raw = json.dumps(material).encode()
    (staging / "wit.json").write_bytes(raw)

    class Store:
        path = tmp_path / "store.db"

        def __init__(self):
            self.data = {
                ("skills", "a"): {"certification":
                                  {"status": "certified"}},
                ("skills", "b"): {"certification":
                                  {"status": "certified"}},
                ("evolution_candidates", "cand"): {
                    "ordinary_search": trace},
            }

        def get(self, table, key, default=None):
            return self.data.get((table, key), default)

        def put(self, table, key, value):
            self.data[(table, key)] = value

        def rows(self, table, limit, **filters):
            return []

    # The guarded local read refuses root/elevated processes by
    # design; isolate it so this test proves the assess wiring
    # (certification lookup, conditions, recording) anywhere.
    from eva.learning import daily_growth
    monkeypatch.setattr(
        daily_growth.file_access, "read",
        lambda path, policy, mode, root, limit:
        (path.read_bytes(), None))
    store = Store()
    owner = SimpleNamespace(
        store=store,
        evolution=SimpleNamespace(
            lab=SimpleNamespace(scratch=tmp_path)))
    skill = {"id": "new", "executable_representation": program,
             "source_candidate": "cand"}
    receipt = {"id": "req", "comparison": {
        "id": "wit", "sha": hashlib.sha256(raw).hexdigest()}}
    report = asyncio.run(assess(owner, task, receipt, priors, skill,
                                lambda: None))
    # Recorded, not just returned.
    assert store.data[("operational",
                       "daily-growth-attribution:req")] == report
    assert report["status"] == "positive"
    assert report["certified_dependencies"] == ["a", "b"]
    assert [entry["skill"]
            for entry in report["certified_contributions"]] == \
        ["a", "b"]
    assert all(entry["necessary_for_acquisition"]
               for entry in report["certified_contributions"])
