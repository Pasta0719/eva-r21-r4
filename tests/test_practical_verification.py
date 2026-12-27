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
    DATASETS, JUDGE_VERSION, build_cases, practical_counts,
    practical_status, skill_stages, tabulate_prose, verify_skill,
    verify_unverified)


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
    assert record["passed"] == record["cases"] == 8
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
    assert record["kind"] == "missing+compare"
    assert record["stages"] == ["missing", "compare"]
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
    assert record["reason"] == "unsupported_shape"


def test_tabulate_prose_reads_varied_phrasings():
    lines = tabulate_prose(
        "大阪府では県庁所在地が大阪市です。"
        "京都府について、地方は近畿とされる。関係ない文。")
    assert lines == ["大阪府の県庁所在地は大阪市である。",
                     "京都府の地方は近畿である。"]
    # A model tabulator may be supplied instead.
    assert tabulate_prose("raw", tabulator=lambda text: ["aのbはcである。"]) \
        == ["aのbはcである。"]


def _chain(skill_id, task, ops):
    ast = node("input", "texts")
    for op in ops:
        ast = node(op, "texts", ast)
    return _skill(skill_id, task,
                  {"input_type": "texts", "output_type": "texts",
                   "ast": ast})


def test_compare_then_extract_judged_in_stage_order():
    # Generation-8 shape: 比較→抽出 was judged as plain 比較 by the
    # old set-of-ops kind and missed 0/4.  The cases must follow
    # the stage order: compare first, then extract its verdicts.
    skill = _chain("s-gen8", "資料間の条件一致・分岐の列挙→資料ごとの条件値の抽出",
                   ["research_compare", "research_extract"])
    assert skill_stages(skill) == ["compare", "extract"]
    record = verify_skill(skill, {})
    assert record["kind"] == "compare+extract"
    assert record["judge_version"] == JUDGE_VERSION
    assert record["status"] == "verified", record
    assert record["passed"] == record["cases"] == 8
    # Expected answers derived here from the case structure alone:
    # verdict per label over the labelled documents, then each
    # verdict line extracted with its document number.
    kind, cases = build_cases(skill)
    assert kind == "compare+extract"
    for case in cases:
        # Labelled material arrives as label=value tables, fact
        # sentences, or colon lines; derive the documents from
        # whichever form the case carries.
        if case["form"] == "table":
            docs = [dict(token.split("=", 1)
                         for token in doc.split())
                    for doc in case["input"]]
        else:
            docs = []
            for line in case["input"]:
                if case["form"] == "sentence":
                    head, value = line.rsplit("は", 1)
                    entity, label = head.split("の", 1)
                else:
                    head, value = line.split(": ", 1)
                    entity, label = head.split("の", 1)
                index = int(entity.removeprefix("資料")) - 1
                while len(docs) <= index:
                    docs.append({})
                docs[index][label] = value
        labels = []
        for doc in docs:
            for label in doc:
                if label not in labels:
                    labels.append(label)
        verdicts = []
        for label in labels:
            values = [doc.get(label) for doc in docs]
            agree = all(value is not None for value in values) and \
                len(set(values)) == 1
            verdicts.append((label, "一致" if agree else "分岐"))
        assert case["expected"] == [
            f"{index + 1}:{label}={result}"
            for index, (label, result) in enumerate(verdicts)]


def test_contradict_then_missing_not_reordered_by_parts():
    # Generation-9 shape: 矛盾→不足, with the missing stage as a
    # called part skill, was judged 不足→比較 through part
    # expansion.  Order and nesting must survive the call.
    skill = _skill(
        "s-gen9", "資料間の矛盾の特定→不足情報の特定",
        {"input_type": "texts", "output_type": "texts",
         "ast": node("call", "texts",
                     node("general_contradict", "texts",
                          node("input", "texts")),
                     skill="s-missing")})
    programs = {"s-missing": MISSING["executable_representation"]}
    assert skill_stages(skill, programs) == ["contradict", "missing"]
    record = verify_skill(skill, programs)
    assert record["kind"] == "contradict+missing"
    assert record["status"] == "verified", record
    # The reverse order is a different kind, also verified on its
    # own cases -- order is not collapsed either way.
    reverse = _chain("s-rev", "不足情報の特定→資料間の矛盾の特定",
                     ["general_missing", "general_contradict"])
    record = verify_skill(reverse, {})
    assert record["kind"] == "missing+contradict"
    assert record["status"] == "verified", record


def test_nested_part_skill_keeps_its_stage_order():
    # A composite part skill (missing->compare) called after
    # contradict is contradict+missing+compare, in that order.
    part = _chain("s-part", "不足情報の特定→資料間の条件一致・分岐の列挙",
                  ["general_missing", "research_compare"])
    skill = _skill(
        "s-nested", "資料間の矛盾の特定→不足情報の特定→資料間の条件一致・分岐の列挙",
        {"input_type": "texts", "output_type": "texts",
         "ast": node("call", "texts",
                     node("general_contradict", "texts",
                          node("input", "texts")),
                     skill="s-part")})
    programs = {"s-part": part["executable_representation"]}
    record = verify_skill(skill, programs)
    assert record["kind"] == "contradict+missing+compare"
    assert record["status"] == "verified", record


def test_unenumerated_stage_combinations_verified():
    # No enumerated combination list: three stages in combinations
    # nobody listed still get cases built in stage order.
    for ops, kind in (
            (["general_summarize", "general_contradict",
              "general_missing"], "summarize+contradict+missing"),
            (["research_extract", "general_contradict",
              "general_select"], "extract+contradict+select"),
            (["research_extract", "general_missing",
              "research_compare"], "extract+missing+compare"),
            (["general_claims", "research_compare",
              "research_extract"], "claims+compare+extract")):
        skill = _chain("s-combo", "→".join(ops), ops)
        record = verify_skill(skill, {})
        assert record["kind"] == kind, record
        assert record["status"] == "verified", (kind, record)


def test_unsupported_shapes_are_unmeasured_not_missed():
    branching = _skill(
        "s-branch", "何か",
        {"input_type": "texts", "output_type": "texts",
         "ast": node("append_text", "texts",
                     node("research_compare", "texts",
                          node("input", "texts")),
                     node("const", "text", value="x"))})
    record = verify_skill(branching, {})
    assert record["status"] == "unmeasured"
    assert record["reason"] == "unsupported_shape"
    unknown_call = _skill(
        "s-unknown-call", "何か",
        {"input_type": "texts", "output_type": "texts",
         "ast": node("call", "texts", node("input", "texts"),
                     skill="s-not-inherited")})
    record = verify_skill(unknown_call, {})
    assert record["status"] == "unmeasured"
    assert record["reason"] == "unknown_call"


def _old_missed(skill, kind="compare"):
    # A judgement recorded before judge versioning existed.
    return {**skill, "practical_verification": {
        "status": "missed", "at": "2026-12-27T00:00:00+00:00",
        "score": 0.0, "cases": 4, "passed": 0, "kind": kind,
        "evidence_ref": f"practical:{skill['id']}"}}


def _miss_candidate_row(skill_id, state="pending"):
    return {"id": f"signal-candidate:old-{skill_id}",
            "kind": "signal_candidate", "signal_type": "experience",
            "cluster_key": f"practical_miss:{skill_id}",
            "score": 5.0, "threshold": 1.0,
            "evidence": {"count": 1, "kind": "practical_miss",
                         "status": "missed", "skill_id": skill_id,
                         "outcome": "missed_on_real_data"},
            "label": "実資料で空振りしたスキル（0/4）",
            "experience": {"source": "practical_verification"},
            "state": state, "created_at": "2026-12-27T00:00:00+00:00"}


def test_old_missed_rechecked_and_candidate_invalidated():
    # Generation-8 skill misjudged missed under the old method,
    # with the learning candidate that misjudgement created.
    skill = _old_missed(_chain(
        "s-gen8", "資料間の条件一致・分岐の列挙→資料ごとの条件値の抽出",
        ["research_compare", "research_extract"]))
    store = FakeStore([skill])
    candidate = _miss_candidate_row("s-gen8")
    store.put("operational", candidate["id"], candidate)
    store.put("operational", "practical:s-gen8", {
        "kind": "practical_verification", "case_kind": "compare",
        "status": "missed", "score": 0.0, "cases": 4, "passed": 0,
        "skill_id": "s-gen8", "at": "2026-12-27T00:00:00+00:00"})
    checked = verify_unverified(store)
    assert checked["s-gen8"]["status"] == "verified"
    assert checked["s-gen8"]["kind"] == "compare+extract"
    updated = store.get("skills", "s-gen8")["practical_verification"]
    assert updated["status"] == "verified"
    assert updated["judge_version"] == JUDGE_VERSION
    assert updated["stages"] == ["compare", "extract"]
    # The candidate is kept, marked 誤判定により無効, and no longer
    # pending; its history (label, evidence) is untouched.
    row = store.get("operational", candidate["id"])
    assert row["state"] == "invalidated"
    assert row["invalidated_reason"] == "誤判定により無効"
    assert row["invalidated"]["previous_status"] == "missed"
    assert row["invalidated"]["new_status"] == "verified"
    assert row["label"] == candidate["label"]
    assert row["evidence"] == candidate["evidence"]
    # The previous judgement stays in the operational history.
    operational = store.get("operational", "practical:s-gen8")
    assert operational["history"][0]["status"] == "missed"
    assert operational["history"][0]["kind"] == "compare"
    assert operational["invalidated_candidates"] == [candidate["id"]]
    # A second sweep at the current version does not recheck.
    assert verify_unverified(store) == {}


def test_old_verified_also_rechecked():
    # A wrong case can pass as easily as fail, so old verified
    # judgements are recheck targets too.
    skill = {**COMPARE, "practical_verification": {
        "status": "verified", "score": 1.0, "cases": 4, "passed": 4,
        "kind": "compare", "at": "2026-12-27T00:00:00+00:00"}}
    store = FakeStore([skill])
    checked = verify_unverified(store)
    assert checked["s-compare"]["status"] == "verified"
    updated = store.get("skills", "s-compare")["practical_verification"]
    assert updated["judge_version"] == JUDGE_VERSION


def test_recheck_still_missed_keeps_candidate():
    broken = _old_missed(_skill(
        "s-broken2", "資料間の条件一致・分岐の列挙→資料ごとの条件値の抽出",
        {"input_type": "texts", "output_type": "texts",
         "ast": node("research_extract", "texts",
                     node("research_compare", "texts",
                          node("const", "texts",
                               value=["首都=東京 通貨=円"])))}))
    store = FakeStore([broken])
    candidate = _miss_candidate_row("s-broken2")
    store.put("operational", candidate["id"], candidate)
    checked = verify_unverified(store)
    assert checked["s-broken2"]["status"] == "missed"
    assert checked["s-broken2"]["kind"] == "compare+extract"
    row = store.get("operational", candidate["id"])
    assert row["state"] == "pending"
    assert "invalidated" not in row
    candidates = [r for _k, r in store.rows("operational", 100)
                  if r.get("kind") == "signal_candidate"]
    assert len(candidates) == 1  # no duplicate for the same miss


def test_admitted_candidate_keeps_state_but_records_invalidation():
    skill = _old_missed(_chain(
        "s-gen9", "資料間の矛盾の特定→不足情報の特定",
        ["general_contradict", "general_missing"]),
        kind="chain_missing_compare")
    store = FakeStore([skill])
    candidate = _miss_candidate_row("s-gen9", state="admitted")
    store.put("operational", candidate["id"], candidate)
    checked = verify_unverified(store)
    assert checked["s-gen9"]["status"] == "verified"
    row = store.get("operational", candidate["id"])
    assert row["state"] == "admitted"  # that history happened
    assert row["invalidated_reason"] == "誤判定により無効"


def test_const_part_after_head_is_unmeasured():
    # The called part ignores its argument, so the head stage's
    # output never reaches it; splicing would invent a data flow.
    part = {"input_type": "texts", "output_type": "texts",
            "ast": node("research_compare", "texts",
                        node("const", "texts",
                             value=["首都=東京 通貨=円"]))}
    skill = _skill(
        "s-const-part", "不足情報の特定→資料間の条件一致・分岐の列挙",
        {"input_type": "texts", "output_type": "texts",
         "ast": node("call", "texts",
                     node("general_missing", "texts",
                          node("input", "texts")),
                     skill="s-part")})
    record = verify_skill(skill, {"s-part": part})
    assert record["status"] == "unmeasured"
    assert record["reason"] == "unsupported_shape"


def test_unknown_call_rechecked_once_part_is_inherited():
    skill = _skill(
        "s-waits-part", "資料間の矛盾の特定→不足情報の特定",
        {"input_type": "texts", "output_type": "texts",
         "ast": node("call", "texts",
                     node("general_contradict", "texts",
                          node("input", "texts")),
                     skill="s-missing")})
    store = FakeStore([skill])
    checked = verify_unverified(store)
    assert checked["s-waits-part"]["status"] == "unmeasured"
    assert checked["s-waits-part"]["reason"] == "unknown_call"
    # The part skill is inherited later; the same sweep now
    # measures the chain instead of leaving it unmeasured forever.
    store.tables["skills"]["s-missing"] = dict(MISSING)
    store._genome["inherited_skill_ids"].append("s-missing")
    checked = verify_unverified(store)
    assert checked["s-waits-part"]["status"] == "verified"
    assert checked["s-waits-part"]["kind"] == "contradict+missing"


def test_compare_cases_include_agreeing_side_and_forms():
    kind, cases = build_cases(COMPARE)
    assert kind == "compare"
    verdicts = [line for case in cases for line in case["expected"]]
    assert any(line.endswith("=一致") for line in verdicts)
    assert any(line.endswith("=分岐") for line in verdicts)
    assert {case["side"] for case in cases} == {"agree", "differ"}
    assert {case["form"] for case in cases} == {
        "table", "sentence", "colon"}
    record = verify_skill(COMPARE, {})
    assert record["status"] == "verified"
    assert record["distinct_expected"] >= 2
    assert record["sides"] == ["agree", "differ"]


def test_missing_and_contradict_cases_include_negative_side():
    for skill, sentinel in ((MISSING, ["不足なし"]),):
        _kind, cases = build_cases(skill)
        assert sentinel in [case["expected"] for case in cases]
        assert verify_skill(skill, {})["status"] == "verified"
    contradict = _skill(
        "s-contradict", "資料間の矛盾の特定 [docs]",
        _program("general_contradict", "texts", "texts"))
    _kind, cases = build_cases(contradict)
    assert ["矛盾なし"] in [case["expected"] for case in cases]
    assert verify_skill(contradict, {})["status"] == "verified"


def test_constant_answer_cannot_pass_practical():
    # A program that always answers the differing side fails the
    # agreeing cases; a constant expected set is unmeasured.
    always_differ = _skill(
        "s-const", "資料間の条件一致・分岐の列挙 [docs]",
        {"input_type": "texts", "output_type": "texts",
         "ast": node("research_compare", "texts",
                     node("const", "texts",
                          value=["県庁所在地=札幌市",
                                 "県庁所在地=仙台市"]))})
    assert verify_skill(always_differ, {})["status"] == "missed"


def _stage_chain(skill_id, ops):
    """Chain skill from [(op, input_type, output_type), ...]."""
    ast = node("input", ops[0][1])
    for op, _source, target in ops:
        ast = node(op, target, ast)
    return _skill(skill_id, "→".join(op for op, _s, _t in ops),
                  {"input_type": ops[0][1],
                   "output_type": ops[-1][2], "ast": ast})


def test_table_after_formerly_fixed_size_worlds_discriminates():
    # compare / compare_text / explain / plan / procedure worlds
    # used to be built at one fixed size (3 labelled documents
    # with 2 labels, a 3-entity causal chain, a 2-action plan, a
    # 5-step procedure), so a following table stage counted the
    # same number on every case and these chains stayed
    # unmeasured (non_discriminating_cases) although other
    # answers are reachable and acceptance passes them.  World
    # size now rotates by case, so the expected answers split.
    table = ("general_table", "texts", "texts")
    for first, kind, distinct in (
            (("research_compare", "texts", "texts"),
             "compare+table", 2),
            (("research_compare_text", "text", "texts"),
             "compare_text+table", 2),
            (("general_explain", "text", "texts"),
             "explain+table", 4),
            (("general_plan", "text", "texts"),
             "plan+table", 4),
            (("general_procedure", "text", "texts"),
             "procedure+table", 4)):
        skill = _stage_chain(f"s-{kind}", [first, table])
        built_kind, cases = build_cases(skill)
        assert built_kind == kind
        assert len(cases) == 8, kind
        # compare+table counts the labels the real tables carry
        # (one or two); the text worlds rotate through four
        # sizes, so four expected answers differ over eight cases.
        assert len({tuple(case["expected"])
                    for case in cases}) == distinct, (kind, cases)
        record = verify_skill(skill, {})
        assert record["status"] == "verified", (kind, record)
        assert record["passed"] == record["cases"] == 8
        assert record["distinct_expected"] == distinct


def test_constant_cases_stay_unmeasured_and_constant_misses():
    # The gate itself is not relaxed: a chain whose expected
    # answer is still the same on every case (compare verdicts
    # always carry 判定, so missing always answers 不足なし)
    # remains unmeasured, never verified.
    skill = _stage_chain("s-compare-missing", [
        ("research_compare", "texts", "texts"),
        ("general_missing", "texts", "texts")])
    kind, cases = build_cases(skill)
    assert kind == "compare+missing" and cases == []
    record = verify_skill(skill, {})
    assert record["status"] == "unmeasured"
    assert record["reason"] == "non_discriminating_cases"
    # And a constant program cannot pass the newly discriminating
    # compare+table cases: it answers the two-label count on the
    # one-label cases too.
    constant = _skill(
        "s-const-table", "compare+table",
        {"input_type": "texts", "output_type": "texts",
         "ast": node("general_table", "texts",
                     node("research_compare", "texts",
                          node("const", "texts",
                               value=["県庁所在地=札幌市 地方=北海道",
                                      "県庁所在地=仙台市 地方=東北"])))})
    record = verify_skill(constant, {})
    assert record["status"] == "missed"
    assert record["passed"] < record["cases"] == 8
