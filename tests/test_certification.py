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
                               "covered_by": []},
            "part_claim": {"part_skill_ids": ["p1", "p2"],
                           "called_part_skill_ids": ["p1", "p2"],
                           "missing_part_skill_ids": []},
            "contribution": {
                "status": "positive",
                "necessary_for_acquisition": True,
                "reproducibility": {
                    "verdict": "pass", "trials": 5,
                    "with_success_rate": 1.0,
                    "without_success_rate": 0.2,
                    "reason":
                        "reproducibility_gained_with_parts"}}},
        "evaluation_results": [],
    }
    skill.update(extra)
    return skill


def test_all_six_gates_pass_certifies():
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
    evidence = {k: v for k, v in _skill()["certification_evidence"].items()
                if k != "capability_claim"}
    skill = _skill(certification_evidence=evidence)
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


def test_no_named_parts_stops_at_provisional_not_rejected():
    evidence = {k: v for k, v in _skill()["certification_evidence"].items()
                if k not in ("part_claim", "contribution")}
    verdict = assess(_skill(), evidence)
    assert verdict["status"] == "provisional"
    assert verdict["gates"]["part_contribution"]["status"] == "blocked"
    assert verdict["gates"]["part_contribution"]["reason"] == \
        "no_named_certified_parts"


def test_first_capability_exception():
    evidence = {k: v for k, v in _skill()["certification_evidence"].items()
                if k not in ("part_claim", "contribution")}
    verdict = assess(_skill(), {**evidence, "first_capability": True})
    assert verdict["status"] == "certified"
    assert verdict["gates"]["part_contribution"]["reason"] == \
        "first_capability_exception"


def test_named_parts_not_all_called_stops_at_provisional():
    evidence = dict(_skill()["certification_evidence"])
    evidence["part_claim"] = {
        "part_skill_ids": ["p1", "p2"],
        "called_part_skill_ids": ["p1"],
        "missing_part_skill_ids": ["p2"]}
    verdict = assess(_skill(), evidence)
    assert verdict["status"] == "provisional"
    assert verdict["gates"]["part_contribution"]["reason"] == \
        "named_parts_not_all_called"


def test_contribution_unmeasured_is_undetermined():
    evidence = dict(_skill()["certification_evidence"])
    del evidence["contribution"]
    verdict = assess(_skill(), evidence)
    assert verdict["status"] == "undetermined"
    assert verdict["gates"]["part_contribution"]["status"] == \
        "undetermined"


def test_acquired_without_parts_stops_at_provisional():
    evidence = dict(_skill()["certification_evidence"])
    evidence["contribution"] = {
        "status": "tie", "necessary_for_acquisition": False,
        "reproducibility": {
            "verdict": "blocked", "trials": 5,
            "with_success_rate": 1.0, "without_success_rate": 0.8,
            "reason": "reproducible_without_parts"}}
    verdict = assess(_skill(), evidence)
    assert verdict["status"] == "provisional"
    assert verdict["gates"]["part_contribution"]["reason"] == \
        "reproducible_without_parts"


def test_old_one_trial_record_is_undetermined_not_pass():
    # A pre-reproducibility record (one removal trial, necessity
    # only) must not certify under the new ruler.
    evidence = dict(_skill()["certification_evidence"])
    evidence["contribution"] = {
        "status": "positive", "necessary_for_acquisition": True}
    verdict = assess(_skill(), evidence)
    assert verdict["status"] == "undetermined"
    assert verdict["gates"]["part_contribution"]["reason"] == \
        "reproducibility_unmeasured"


def test_borderline_reproducibility_is_undetermined():
    evidence = dict(_skill()["certification_evidence"])
    evidence["contribution"] = {
        "status": "positive", "necessary_for_acquisition": True,
        "reproducibility": {
            "verdict": "undetermined", "trials": 5,
            "with_success_rate": 0.8, "without_success_rate": 0.6,
            "reason": "reproducibility_borderline"}}
    verdict = assess(_skill(), evidence)
    assert verdict["status"] == "undetermined"
    assert verdict["gates"]["part_contribution"]["status"] == \
        "undetermined"


def test_reaudit_demotes_and_reconciles_generation(tmp_path):
    # Two skills certified under version 1; under version 2 only
    # the first-capability exception survives, the single second
    # skill returns to provisional, history is kept, and the
    # generation is recomputed as 1 + certified count.
    store = Store(tmp_path / 'eva.db')
    genome = store.genome()
    first = _skill(id="first")
    second = _skill(id="second")
    for skill in (first, second):
        skill["certification"] = {
            "status": "certified", "version": 1,
            "generation_counted": True, "generation_certified": 2,
            "at": "2026-12-27T00:00:00Z",
            "gates": {}}
        # No part evidence: both were single acquisitions.
        skill["certification_evidence"] = {
            k: v for k, v in skill["certification_evidence"].items()
            if k not in ("part_claim", "contribution")}
        store.put("skills", skill["id"], skill)
    child = {**genome, "generation": 22,
             "inherited_skill_ids": ["first", "second"]}
    child.pop("genome_id", None)
    from eva.kernel import digest
    target = digest(child)
    store.put("genomes", target, {"genome_id": target, **child})
    assert store.move_genome(genome["genome_id"], target)
    judged = certify_sweep(store)
    assert judged["first"]["status"] == "certified"
    assert judged["second"]["status"] == "provisional"
    assert judged["second"]["history"][0]["status"] == "certified"
    assert judged["second"]["history"][0]["version"] == 1
    assert certification_counts(store)["certified"] == 1
    assert store.genome()["generation"] == 2
    # History row preserved operationally too.
    rows = store.rows("operational", 10,
                      kind="certification_history")
    assert {row["skill_id"] for _k, row in rows} == {"first", "second"}


def test_recertification_after_demotion_raises_generation(tmp_path):
    # Certified, demoted to undetermined by a ruler change, then
    # recertified when the missing measurement arrives: the
    # generation must end at 1 + certified count, not stay where
    # the demotion left it.
    skill = _skill()
    skill["certification"] = {
        "status": "undetermined", "version": 3,
        "generation_counted": True,
        "gates": {"part_contribution": {
            "status": "undetermined",
            "reason": "reproducibility_unmeasured"}}}
    store = _store_with(skill, tmp_path)
    genome = store.genome()
    child = {**genome, "generation": 2}
    child.pop("genome_id", None)
    from eva.kernel import digest
    target = digest(child)
    store.put("genomes", target, {"genome_id": target, **child})
    assert store.move_genome(genome["genome_id"], target)
    judged = certify_sweep(store)
    assert judged["s1"]["status"] == "certified"
    assert certification_counts(store)["certified"] == 1
    assert store.genome()["generation"] == 2
