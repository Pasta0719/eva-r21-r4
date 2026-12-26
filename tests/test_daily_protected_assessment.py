"""Exercise real bounded DSL workers; no approved production material or OS role launch."""
import asyncio
from dataclasses import replace
import os
import json

import pytest

from daily_protected_assessment import AssessmentBinding, assess, retention_commitment
from eva.dsl import node
from eva.evolution import Evolution
from eva.kernel import canonical, digest
from eva.laboratory import EvaluationAdmissionChanged
from eva.learning import Task, program
from eva.memory import Store


@pytest.fixture
def private_lab(tmp_path):
    root = tmp_path / "private"
    root.mkdir(mode=0o700)
    scratch = root / "scratch"
    scratch.mkdir(mode=0o700)
    store = Store(root / "evaluator.sqlite")
    store.path.chmod(0o600)
    try:
        yield Evolution(store, scratch)
    finally:
        store.close()


def task(name="experience:test-protected-ordinary", transform=str.lower):
    training = ["T4-A", "T5-A", "T6-A", "T7-A"]
    held = ["PRIVATE-81Q", "PRIVATE-82Q", "PRIVATE-83Q", "PRIVATE-84Q"]
    return Task(name, "fixture task", "text", "text",
                [[x, transform(x)] for x in training], [[x, transform(x)] for x in held])


def candidate(t, op):
    source = node("input", "text")
    return program(t, source if op is None else node(op, "text", source))


def frozen(lab, t, value, *, trial="new-test-trial"):
    owner = lab.store.identity()["id"]
    parent = lab.store.genome()["genome_id"]
    nonce = digest(trial)
    from daily_protected_adoption import Nomination
    scope = Nomination(t.key, t.description, t.input_type, t.output_type, t.training, value).commitment
    spec = AssessmentBinding(nonce, owner, parent, lab.store.genome_pointer_epoch(owner, parent),
                             scope, digest(value), None, digest(lab.inherited()),
                             retention_commitment(lab.store, lab.store.genome()))
    return spec


def invoke(lab, binding, t, value, **override):
    return asyncio.run(assess(lab, binding, t, value, **{
        "evaluator_uid": os.getuid(), "learner_uid": os.getuid() + 1,
        "live": lambda b, owned: b == binding and owned == t, **override
    }))


def test_real_worker_pass_and_fail_reveal_no_labels_and_consume_each_trial(private_lab):
    lab = private_lab
    t = task()
    value = candidate(t, "lower")
    binding = frozen(lab, t, value)
    good = invoke(lab, binding, t, value)
    assert good["decision"] == "passed"
    assert good["holdout_passed"] is good["prior_capabilities_preserved"] is True
    assert lab.store.get("experiments", good["experiment"])["expected"] == [x[1] for x in t.holdout]
    assert not any(s in canonical(good) for pair in t.holdout for s in pair)
    assert lab.store.genome()["genome_id"] == binding.parent
    with pytest.raises(PermissionError, match="trial_consumed"):
        invoke(lab, binding, t, value)
    bad = candidate(t, None)
    fail = invoke(lab, frozen(lab, t, bad, trial="negative"), t, bad)
    assert fail["decision"] == "rejected" and fail["holdout_passed"] is False
    assert not any(s in canonical(fail) for pair in t.holdout for s in pair)


def test_wrong_candidate_parent_privacy_or_lease_refused_before_evaluation(private_lab):
    lab = private_lab
    t = task()
    good = candidate(t, "lower")
    binding = frozen(lab, t, good)
    with pytest.raises(PermissionError, match="candidate_changed"):
        invoke(lab, binding, t, candidate(t, None))
    with pytest.raises(EvaluationAdmissionChanged, match="scope_changed"):
        invoke(lab, replace(binding, parent=digest("wrong-parent")), t, good)
    with pytest.raises(EvaluationAdmissionChanged, match="scope_changed"):
        invoke(lab, binding, t, good, live=lambda *_: False)
    with pytest.raises(PermissionError, match="role_required"):
        invoke(lab, binding, t, good, learner_uid=os.getuid())
    lab.store.path.chmod(0o644)
    with pytest.raises(PermissionError, match="storage_permissions"):
        invoke(lab, binding, t, good)
    assert not lab.store.rows("experiments", 1)


def test_protected_assessment_keeps_existing_capability_regression_gate(private_lab):
    lab = private_lab
    t = task()
    prior = task("experience:test-existing-protected")
    value = candidate(t, "lower")

    async def seed():
        experiment, result = await lab.lab.evaluate(value, prior.holdout, {}, local_examples=True,
                                                   independent_replay=True)
        assert result["passed"]
        lab._adopt(lab.store.genome(), prior, {"id": "synthetic-prior",
            "proposed_structure": value, "experiment_ids": [experiment], "compatibility": True},
            "synthetic-fixture-method")
    asyncio.run(seed())
    preserved = invoke(lab, frozen(lab, t, value), t, value)
    assert preserved["decision"] == "passed"
    skill, = lab.store.genome()["inherited_skill_ids"]
    row = lab.store.get("skills", skill)
    prior_binding = frozen(lab, t, value, trial="frozen-before-private-change")
    row["regression_outputs"] = [x.upper() for x in row["regression_outputs"]]
    lab.store.put("skills", skill, row)
    with pytest.raises(EvaluationAdmissionChanged, match="scope_changed"):
        invoke(lab, prior_binding, t, value)
    not_preserved = invoke(lab, frozen(lab, t, value, trial="bad-regression"), t, value)
    assert not_preserved["holdout_passed"] is True
    assert not_preserved["prior_capabilities_preserved"] is False
    assert not_preserved["decision"] == "rejected"


def test_interrupted_assessment_does_not_release_a_retry_or_verdict(private_lab):
    lab = private_lab
    t = task()
    value = candidate(t, "lower")
    binding = frozen(lab, t, value)
    key = "daily-protected-assessment:" + binding.trial
    # Revoke immediately after real measurement is recorded. The caller sees
    # a technical failure; neither that experiment nor the labels become an
    # adoption receipt, even on a subsequent attempt under a good lease.
    with pytest.raises(EvaluationAdmissionChanged, match="scope_changed"):
        invoke(lab, binding, t, value, live=lambda *_: not lab.store.rows("experiments", 1))
    assert lab.store.get("operational", key) == {"state": "started", "_local_experience": True}
    with pytest.raises(PermissionError, match="trial_consumed"):
        invoke(lab, binding, t, value)


def test_completed_assessment_can_be_authenticated_without_forwarding_private_cases(private_lab):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from daily_protected_assessment import committed_signable
    from eva.learning.daily_protected_receipt import COORDS, DOMAIN, verify

    lab = private_lab
    t = task()
    value = candidate(t, "lower")
    binding = frozen(lab, t, value)
    signable = dict(evaluator_uid=os.getuid(), learner_uid=os.getuid() + 1,
                    live=lambda b: b == binding, issued=1000, expires=1150)
    with pytest.raises(PermissionError, match="publication_incomplete"):
        committed_signable(lab, binding, **signable)
    assessed = invoke(lab, binding, t, value)
    raw = committed_signable(lab, binding, **signable)
    for pair in t.holdout:
        assert all(item.encode() not in raw for item in pair)
    operator = Ed25519PrivateKey.generate()
    alternate = Ed25519PrivateKey.generate()
    pin = operator.public_key().public_bytes_raw()
    signature = operator.sign(DOMAIN + raw)
    expected = {k: getattr(binding, k) for k in COORDS}
    opts = dict(expected=expected, pinned_public_key=pin, now=1050)
    proof = verify(raw, signature, **opts)
    assert all(proof[k] == value for k, value in assessed.items())
    for override in ({"now": 1150}, {"now": 999},
                     {"expected": {**expected, "epoch": expected["epoch"] + 1}},
                     {"expected": {**expected, "scope": digest("different-scope")}},
                     {"expected": {**expected, "candidate": digest("different-candidate")}}):
        with pytest.raises(PermissionError, match="receipt_refused"):
            verify(raw, signature, **{**opts, **override})
    for wrong_sig in (alternate.sign(DOMAIN + raw), operator.sign(raw)):
        with pytest.raises(PermissionError, match="receipt_refused"):
            verify(raw, wrong_sig, **opts)
    with pytest.raises(PermissionError, match="receipt_refused"):
        verify(raw+b" ", signature, **opts)
    for field, received in (("private_cases", t.holdout), ("prior_capabilities_preserved", False)):
        bad = json.loads(raw)
        bad["outcome"][field] = received
        wire = canonical(bad).encode()
        with pytest.raises(PermissionError, match="receipt_refused"):
            verify(wire, operator.sign(DOMAIN + wire), **opts)
    with pytest.raises(PermissionError, match="publication_refused"):
        committed_signable(lab, binding, **{**signable, "live": lambda *_: False})
    assert lab.store.genome()["genome_id"] == binding.parent


def test_spent_evaluation_stays_spent_across_protected_store_reopen(private_lab):
    lab = private_lab
    t = task()
    value = candidate(t, "lower")
    binding = frozen(lab, t, value)
    assert invoke(lab, binding, t, value)["decision"] == "passed"
    # Reopening exercises the persisted ledger rather than a Python sentinel.
    reopened = Store(lab.store.path)
    try:
        with pytest.raises(PermissionError, match="trial_consumed"):
            invoke(Evolution(reopened, lab.lab.scratch), binding, t, value)
        assert len(reopened.rows("experiments", 2)) == 1
    finally:
        reopened.close()


def test_signed_real_worker_verdict_commits_same_candidate_atomically_and_survives_cold_open(private_lab, tmp_path):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from daily_protected_adoption import Nomination, apply
    from daily_protected_assessment import committed_signable
    from eva.learning.daily_protected_receipt import COORDS, DOMAIN
    from eva.laboratory import evaluate_worker

    evaluator = private_lab
    path = tmp_path / "learner.sqlite"
    learner = Store(path)
    try:
        # Clone only the fixture birth, before the evaluator sees any case.
        evaluator.store.db.backup(learner.db)
        evolution = Evolution(learner, tmp_path / "learner-scratch")
        signer = Ed25519PrivateKey.generate()
        pin = signer.public_key().public_bytes_raw()

        def witness(t, value, name):
            frozen_binding = frozen(evaluator, t, value, trial=name)
            assert invoke(evaluator, frozen_binding, t, value)["decision"] in {"passed", "rejected"}
            wire = committed_signable(evaluator, frozen_binding, evaluator_uid=os.getuid(),
                learner_uid=os.getuid()+1, live=lambda b: b == frozen_binding, issued=1000, expires=1150)
            return (Nomination(t.key, t.description, t.input_type, t.output_type, t.training, value),
                {k: getattr(frozen_binding, k) for k in COORDS}, wire, signer.sign(DOMAIN + wire))

        opts = dict(pinned_public_key=pin, clock=lambda: 1025, live=lambda *_: True)
        t = task()
        no = witness(t, candidate(t, None), "rejected-for-commit")
        yes = witness(t, candidate(t, "lower"), "passed-for-commit")
        before = learner.genome()
        assert apply(evolution, *no, **opts)["status"] == "rejected"
        assert learner.genome() == before
        with pytest.raises(PermissionError, match="adoption_stale"):
            apply(evolution, *no, **opts)
        with pytest.raises(PermissionError, match="nomination_mismatch"):
            apply(evolution, replace(yes[0], description="Another task"), *yes[1:], **opts)
        with pytest.raises(PermissionError, match="receipt_refused"):
            apply(evolution, *yes, **{**opts, "pinned_public_key": Ed25519PrivateKey.generate().public_key().public_bytes_raw()})
        with pytest.raises(PermissionError, match="adoption_interrupted"):
            apply(evolution, *yes, **{**opts, "live": lambda _, head, epoch: epoch == yes[1]["epoch"]})
        assert learner.genome() == before and not learner.rows("skills", 2)
        result = apply(evolution, *yes, **opts)
        assert result["status"] == "adopted"
        assert learner.genome()["learning_policy"] == before["learning_policy"]
        with pytest.raises(PermissionError, match="adoption_stale"):
            apply(evolution, *yes, **opts)
    finally:
        learner.close()

    cold = Store(path)
    try:
        assert cold.identity()["id"] == yes[1]["owner"]
        # Provisional adoption does not raise the generation;
        # certification does.
        assert cold.genome()["generation"] == before["generation"]
        assert not cold.rows("experiments", 10)
        skill_id, = cold.genome()["inherited_skill_ids"]
        skill = cold.get("skills", skill_id)
        assert skill["protected_regression_ref"] == result["receipt_sha256"]
        assert "regression_inputs" not in skill and "regression_outputs" not in skill
        assert not any(x in canonical(skill) for row in t.holdout for x in row)
        scratch = tmp_path / "cold-scratch"
        scratch.mkdir()
        cold_lab = Evolution(cold, scratch)
        known = cold_lab.inherited()
        measured, = asyncio.run(evaluate_worker([known[skill_id]], ["AFTER-RESTART"], known, scratch))
        assert measured["outputs"] == ["after-restart"]
        # Legacy evaluation cannot silently skip the missing private regression.
        assert asyncio.run(cold_lab._regression(cold.genome(), known)) is False
    finally:
        cold.close()


def test_second_cold_adoption_retests_first_only_from_evaluator_vault(tmp_path, monkeypatch):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from daily_protected_adoption import Nomination, apply
    from daily_protected_assessment import assess_and_seal
    from daily_retention_vault import Vault
    from eva.learning.daily_protected_receipt import COORDS, DOMAIN

    reader_path = tmp_path / "learner.sqlite"
    reader = Store(reader_path)
    learner_id = reader.identity()["id"]
    genesis = reader.genome()["generation"]
    reader.close()
    authority = Ed25519PrivateKey.generate()
    pin = authority.public_key().public_bytes_raw()

    def private_directory(name):
        directory = tmp_path / name
        directory.mkdir(mode=0o700)
        return directory

    vault_root = private_directory("vault")
    Vault(vault_root, create=True)
    roles = {"evaluator_uid": os.getuid(), "learner_uid": os.getuid() + 1}
    refs = []
    from eva import evolution as evolution_module
    regression_worker = evolution_module.evaluate_worker
    retests = []

    async def record_regression(programs, inputs, skills, scratch, **kwargs):
        retests.append((programs, inputs))
        return await regression_worker(programs, inputs, skills, scratch, **kwargs)

    monkeypatch.setattr(evolution_module, "evaluate_worker", record_regression)
    for stage in (1, 2):
        learner = Store(reader_path)
        root = private_directory("worker-" + str(stage))
        scratch = root / "scratch"
        scratch.mkdir(mode=0o700)
        scoped = Store(root / "score.sqlite")
        scoped.path.chmod(0o600)
        vault = Vault(vault_root)
        try:
            learner.db.backup(scoped.db)
            judge = Evolution(scoped, scratch)
            assert not scoped.rows("experiments", 5)
            t = task("experience:second-adoption-" + str(stage))
            prog = candidate(t, "lower")
            if stage == 2:
                # New task consumes A and adds trimming; no holdout reuse.
                first, = judge.inherited()
                t = replace(t, training=[[f" NEW-{i} ", f"new-{i}"] for i in range(4)],
                            holdout=[[f" OTHER-{i} ", f"other-{i}"] for i in range(4)])
                prog = program(t, node("strip", "text",
                    node("call", "text", node("input", "text"), skill=first)))
            nomination = Nomination(t.key, t.description, t.input_type, t.output_type, t.training, prog)
            if stage == 2:
                with pytest.raises(PermissionError, match="retention_unavailable"):
                    frozen(judge, t, prog)
                assert vault.get(refs[0])["candidate"] == digest(candidate(task(), "lower"))
                wrong = Vault(private_directory("empty-vault"), create=True)
                with pytest.raises(PermissionError, match="retention_mismatch"):
                    retention_commitment(scoped, scoped.genome(), wrong)
            binding = AssessmentBinding(digest(["sealed", stage]), learner_id, scoped.genome()["genome_id"],
                scoped.genome_pointer_epoch(learner_id, scoped.genome()["genome_id"]),
                nomination.commitment, digest(prog), None, digest(judge.inherited()),
                retention_commitment(scoped, scoped.genome(), vault))
            raw, signature = asyncio.run(assess_and_seal(judge, binding, t, prog, **roles, vault=vault,
                pinned_public_key=pin, clock=lambda: 1030, sign=authority.sign,
                closed=lambda b: b == binding, admissible=lambda b, material: b == binding and material == t))
            assert json.loads(raw)["outcome"]["prior_capabilities_preserved"]
            from hashlib import sha256
            ref = sha256(raw + signature).hexdigest()
            assert vault.get(ref)["candidate"] == digest(prog)
            refs.append(ref)
            expected = {k: getattr(binding, k) for k in COORDS}
            result = apply(Evolution(learner, tmp_path), nomination, expected, raw, signature,
                           pinned_public_key=pin, clock=lambda: 1030, live=lambda *_: True)
            assert result["status"] == "adopted"
            assert result["receipt_sha256"] == ref
            assert not learner.rows("experiments", 5)
            if stage == 2:
                assert retests == [([candidate(task(), "lower")], vault.get(refs[0])["inputs"])]
        finally:
            scoped.close()
            learner.close()
    cold = Store(reader_path)
    try:
        assert cold.identity()["id"] == learner_id
        assert cold.genome()["generation"] == genesis
        skills = [cold.get("skills", key) for key in cold.genome()["inherited_skill_ids"]]
        assert [item["protected_regression_ref"] for item in skills] == refs
        assert skills[1]["dependencies"] == [skills[0]["id"]]
        from eva.dsl import execute
        registry = Evolution(cold, tmp_path).inherited()
        assert execute(registry[skills[1]["id"]], " NEW-INPUT ", registry)[0] == "new-input"
        assert all("regression_inputs" not in item and "regression_outputs" not in item for item in skills)
    finally:
        cold.close()
