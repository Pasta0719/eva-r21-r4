"""Capability certification: provisional -> certified, five gates.

Adoption alone is not a capability.  A provisional skill does not
count as a part, does not raise the generation, and is certified
only when claim / non-equivalence / beyond-prior / unseen-stable /
practical-transfer all pass on evidence.  Missing evidence is
undetermined (never pass, never content rejection); evidence of
equivalence or already-capable content rejects the claim.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "work", "EVA"))
from eva.cognition import learning_flow as lf
from eva.learning.certification import (
    assess, certification_counts, certification_status,
    certify_sweep, is_certified)
from eva.memory import Store


def _skill(**extra):
    skill = {
        "id": "s1", "description": "不足情報の特定→資料間の条件一致・分岐の列挙",
        "task": "experience:docs", "input_type": "texts",
        "output_type": "texts",
        "executable_representation": {
            "input_type": "texts", "output_type": "texts",
            "ast": {"op": "general_compare"}},
        "practical_verification": {
            "status": "verified",
            "stages": ["missing", "compare"]},
        "certification": {"status": "provisional",
                          "generation_counted": False},
        "certification_evidence": {
            "capability_claim": {"claim": "new_capability"},
            "holdout_score": 1.0,
            "skill_precheck": {"status": "not_covered",
                               "covered_by": []}},
        "evaluation_results": [],
    }
    skill.update(extra)
    return skill


def test_all_five_gates_pass_certifies():
    verdict = assess(_skill(), _skill()["certification_evidence"])
    assert verdict["status"] == "certified"
    assert all(gate["status"] == "pass"
               for gate in verdict["gates"].values())


def test_single_builtin_equivalent_is_rejected_not_undetermined():
    skill = _skill(practical_verification={
        "status": "verified", "stages": ["compare"]})
    verdict = assess(skill, skill["certification_evidence"])
    assert verdict["status"] == "rejected"
    assert verdict["gates"]["non_equivalent"]["status"] == "fail"


def test_missing_baseline_is_undetermined_not_rejected():
    skill = _skill(certification_evidence={"holdout_score": 1.0})
    verdict = assess(skill, skill["certification_evidence"])
    assert verdict["status"] == "undetermined"
    assert verdict["gates"]["beyond_prior"]["status"] == \
        "undetermined"


def test_already_within_model_is_rejected():
    skill = _skill(certification_evidence={
        "capability_claim": {"claim": "already_within_model"},
        "holdout_score": 1.0})
    assert assess(skill,
                  skill["certification_evidence"])["status"] == \
        "rejected"


def test_practical_unverified_is_undetermined_missed_rejected():
    evidence = _skill()["certification_evidence"]
    unverified = _skill(practical_verification={
        "status": "unverified", "stages": ["missing", "compare"]})
    assert assess(unverified, evidence)["status"] == "undetermined"
    missed = _skill(practical_verification={
        "status": "missed", "stages": ["missing", "compare"]})
    assert assess(missed, evidence)["status"] == "rejected"


def test_missing_record_reads_provisional_never_certified():
    assert certification_status({}) == "provisional"
    assert not is_certified({})
    assert not is_certified(_skill())


def _store_with(skill, tmp_path):
    store = Store(tmp_path / 'eva.db')
    genome = store.genome()
    store.put("skills", skill["id"], skill)
    child = {**genome,
             "inherited_skill_ids": [skill["id"]]}
    child.pop("genome_id", None)
    from eva.kernel import digest
    target = digest(child)
    store.put("genomes", target, {"genome_id": target, **child})
    assert store.move_genome(genome["genome_id"], target)
    return store


def test_certification_raises_generation_once(tmp_path):
    store = _store_with(_skill(), tmp_path)
    before = store.genome()["generation"]
    judged = certify_sweep(store)
    assert judged["s1"]["status"] == "certified"
    assert store.genome()["generation"] == before + 1
    assert is_certified(store.get("skills", "s1"))
    # Second sweep does not count it again.
    certify_sweep(store)
    assert store.genome()["generation"] == before + 1
    assert certification_counts(store)["certified"] == 1


def test_legacy_skill_certification_does_not_double_count(tmp_path):
    skill = _skill()
    del skill["certification"]  # adopted before the gate existed
    store = _store_with(skill, tmp_path)
    before = store.genome()["generation"]
    judged = certify_sweep(store)
    assert judged["s1"]["status"] == "certified"
    assert store.genome()["generation"] == before


def test_uncertified_part_does_not_bind_as_composite(tmp_path):
    skill = _skill(
        description="不足情報の特定",
        generation_acquired=9)
    store = _store_with(skill, tmp_path)
    task = {"operation": "既存スキル「不足情報の特定」の後に"
                         "資料間の矛盾の特定を組み合わせる",
            "criterion": "不足情報の特定→資料ごとの条件値の抽出",
            "input_type": "texts", "output_type": "texts",
            "part_skill_ids": ["s1"]}
    parts = lf.proposal_parts(store, task)
    assert parts["bound"] is False
    assert parts["uncertified_part_skill_ids"] == ["s1"]
    # Reasonless single is returned; reasoned single passes.
    covered = lf.noncumulative_task(store, task)
    assert covered is not None
    assert covered["uncertified_part_skill_ids"] == ["s1"]
    assert not lf.single_reason_check(task, 1, store, {})
    reasoned = {**task, "single_reason":
                "未認定の部品では複合として数えられず、"
                "この課題は単体で学ぶ必要があるため"}
    assert lf.single_reason_check(reasoned, 1, store, {})


def test_certified_part_binds_and_is_presented(tmp_path):
    skill = _skill(generation_acquired=9)
    store = _store_with(skill, tmp_path)
    certify_sweep(store)
    assert is_certified(store.get("skills", "s1"))
    task = {"operation": "既存スキルを部品として使う",
            "criterion": "不足情報の特定→資料間の条件一致・分岐の列挙"
                         "→資料ごとの条件値の抽出",
            "input_type": "texts", "output_type": "texts",
            "part_skill_ids": ["s1"]}
    parts = lf.proposal_parts(store, task)
    assert parts["bound"] is True
    assert parts["part_skill_ids"] == ["s1"]
