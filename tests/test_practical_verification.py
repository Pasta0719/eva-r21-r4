"""Practical (real-data) verification of adopted skills.

Adoption proof stays the unseen symbol test.  These tests pin the
second gate: an adopted skill is only 実用確認済み after solving
real-data table cases, adopted-but-unchecked skills are swept
immediately, a miss returns to the learning candidates, and a shape
with no real-data builder is unmeasured rather than missed.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "work", "EVA"))
from eva.dsl import node
from eva.learning.practical_verification import (
    DATASETS, build_cases, practical_counts, practical_status,
    tabulate_prose, verify_skill, verify_unverified)


def _program(op, source, target):
    return {"input_type": source, "output_type": target,
            "ast": node(op, target, node("input", source))}


def _skill(skill_id, task, program, **extra):
    return {"id": skill_id, "task": task,
            "input_type": program["input_type"],
            "output_type": program["output_type"],
            "executable_representation": program, **extra}


COMPARE = _skill("s-compare", "資料間の条件一致・分岐の列挙 [docs]",
                 _program("research_compare", "texts", "texts"))
MISSING = _skill("s-missing", "不足情報の特定 [docs]",
                 _program("general_missing", "texts", "texts"))
PROCEDURE = _skill("s-procedure", "手順の順序と不足の点検 [docs]",
                   _program("general_procedure", "text", "texts"))


class FakeStore:
    def __init__(self, skills, seen=()):
        self.tables = {"skills": {s["id"]: dict(s) for s in skills},
                       "operational": {},
                       "observed_documents": {
                           f"doc{i}": {"url": url}
                           for i, url in enumerate(seen)},
                       "research_sources": {}}
        self._genome = {"generation": 7,
                        "inherited_skill_ids": [s["id"] for s in skills]}

    def genome(self):
        return self._genome

    def get(self, table, key, default=None):
        return self.tables.get(table, {}).get(key, default)

    def put(self, table, key, row):
        self.tables.setdefault(table, {})[key] = row

    def rows(self, table, limit=100, **filters):
        out = []
        for key, row in self.tables.get(table, {}).items():
            if all(row.get(name) == value
                   for name, value in filters.items()):
                out.append((key, row))
        return out[:limit]


def test_compare_skill_verified_on_real_tables():
    record = verify_skill(COMPARE, {})
    assert record["status"] == "verified"
    assert record["passed"] == record["cases"] == 4
    assert record["datasets"]


def test_missing_and_procedure_skills_verified():
    assert verify_skill(MISSING, {})["status"] == "verified"
    assert verify_skill(PROCEDURE, {})["status"] == "verified"


def test_chain_missing_compare_verified_with_part_skill():
    chain = _skill(
        "s-chain", "不足情報の特定→資料間の条件一致・分岐の列挙 [docs]",
        {"input_type": "texts", "output_type": "texts",
         "ast": node("call", "texts",
                     node("general_missing", "texts",
                          node("input", "texts")),
                     skill="s-compare")})
    programs = {"s-compare": COMPARE["executable_representation"]}
    record = verify_skill(chain, programs)
    assert record["kind"] == "chain_missing_compare"
    assert record["status"] == "verified", record


def test_call_only_skill_takes_called_shape():
    # Generation-4 shape: a skill that only calls the earlier
    # compare skill is a compare skill for practical purposes.
    wrapper = _skill(
        "s-wrapper", "資料間の条件一致・分岐の列挙 [combination]",
        {"input_type": "texts", "output_type": "texts",
         "ast": node("call", "texts", node("input", "texts"),
                     skill="s-compare")})
    programs = {"s-compare": COMPARE["executable_representation"]}
    record = verify_skill(wrapper, programs)
    assert record["kind"] == "compare"
    assert record["status"] == "verified", record


def test_compare_join_skill_verified():
    # Generation-4 shape: strip(research_compare_join(input)).
    skill = _skill(
        "s-join", "資料間の条件一致・分岐の列挙 [combination]",
        {"input_type": "texts", "output_type": "text",
         "ast": node("strip", "text",
                     node("research_compare_join", "text",
                          node("input", "texts")))})
    record = verify_skill(skill, {})
    assert record["kind"] == "compare_join"
    assert record["status"] == "verified", record


def test_text_lengths_verified():
    program = {"input_type": "texts", "output_type": "num",
               "ast": node("sum", "num",
                           node("map", "nums", node("input", "texts"),
                                node("text_len", "num",
                                     node("item", "text"))))}
    skill = _skill("s-len", "各文字列の文字数→数列の合計", program)
    assert verify_skill(skill, {})["status"] == "verified"


def test_broken_skill_misses_and_returns_to_candidates():
    broken = _skill("s-broken", "資料間の条件一致・分岐の列挙 [docs]",
                    _program("research_extract", "texts", "texts"))
    # extract-shaped program under a compare task: kind follows the
    # program, so use a compare program that cannot answer: compare
    # over a single constant document.
    broken = _skill(
        "s-broken", "資料間の条件一致・分岐の列挙 [docs]",
        {"input_type": "texts", "output_type": "texts",
         "ast": node("research_compare", "texts",
                     node("const", "texts", value=["首都=東京 通貨=円"]))})
    store = FakeStore([broken])
    checked = verify_unverified(store)
    assert checked["s-broken"]["status"] == "missed"
    assert practical_status(store.get("skills", "s-broken")) == "missed"
    candidates = [row for _key, row in store.rows("operational", 100)
                  if row.get("kind") == "signal_candidate"]
    assert len(candidates) == 1
    assert candidates[0]["state"] == "pending"
    assert candidates[0]["evidence"]["skill_id"] == "s-broken"
    # A second sweep does not re-check or duplicate the candidate.
    assert verify_unverified(store) == {}
    candidates = [row for _key, row in store.rows("operational", 100)
                  if row.get("kind") == "signal_candidate"]
    assert len(candidates) == 1


def test_unverified_adopted_skills_swept_immediately():
    store = FakeStore([COMPARE, MISSING, PROCEDURE])
    assert practical_counts(store)["unverified"] == 3
    checked = verify_unverified(store)
    assert set(checked) == {"s-compare", "s-missing", "s-procedure"}
    counts = practical_counts(store)
    assert counts["verified"] == 3 and counts["unverified"] == 0
    for skill_id in checked:
        record = store.get("operational", f"practical:{skill_id}")
        assert record["kind"] == "practical_verification"
        # Aggregate only: no case inputs or expected answers recorded.
        assert "input" not in record and "expected" not in record


def test_seen_source_dataset_is_excluded():
    seen = [dataset["source_url"] for dataset in DATASETS[:2]]
    kind, cases = build_cases(COMPARE, seen_urls=seen)
    assert kind == "compare"
    assert {case["dataset"] for case in cases} == {DATASETS[2]["id"]}
    all_seen = [dataset["source_url"] for dataset in DATASETS]
    record = verify_skill(COMPARE, {}, seen_urls=all_seen)
    assert record["status"] == "unmeasured"
    assert record["reason"] == "all_sources_seen"


def test_unknown_shape_is_unmeasured_not_missed():
    skill = _skill("s-unknown", "何か [x]",
                   _program("reverse_texts", "texts", "texts"))
    record = verify_skill(skill, {})
    assert record["status"] == "unmeasured"
    assert record["reason"] == "no_real_data_case_builder"


def test_tabulate_prose_reads_varied_phrasings():
    lines = tabulate_prose(
        "大阪府では県庁所在地が大阪市です。"
        "京都府について、地方は近畿とされる。関係ない文。")
    assert lines == ["大阪府の県庁所在地は大阪市である。",
                     "京都府の地方は近畿である。"]
    # A model tabulator may be supplied instead.
    assert tabulate_prose("raw", tabulator=lambda text: ["aのbはcである。"]) \
        == ["aのbはcである。"]
