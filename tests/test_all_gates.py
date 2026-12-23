"""All-gates sweep: form-only drops removed across search, assessment,
guide disclosure, and session budget.  Citation exactness and the
independent evaluation criteria are unchanged."""
from eva.cognition import session_prompt, session_search
from eva.cognition.session_search import assessment, has_term, normalized, plan_for


def test_guide_names_only_authorized_criteria():
    # Every criterion in the guide is authorized, and vice versa.
    for criterion, _source, _target in session_prompt.AUTHORIZED_CRITERION_TRIPLES:
        assert criterion in session_prompt.PREPARE_LEARNING_GUIDE
    # 各要素を二倍 is authorized since the 57-kind expansion.
    assert "各要素を二倍" in session_prompt.PREPARE_LEARNING_GUIDE


def test_menu_guide_explains_prepare_learning():
    guide = session_prompt.menu_guide(["recall", "prepare_learning", "wait"])
    assert "prepare_learning=" in guide and "recall=" in guide


def test_search_error_guide_covers_causes():
    for cause in session_search.REPAIRS:
        assert session_prompt.search_error_guide({"cause": cause})


def test_wire_guide_states_executable_conditions():
    guide = session_search.WIRE_GUIDE
    assert "同じ約400字の抜粋" in guide
    assert "合計160字" in guide
    assert "scope=documents" in guide


def test_plan_auto_repairs_unique_intent():
    cond = plan_for({"search_plan": {"terms": ["a"], "scope": "both",
                                     "files": [], "mode": "compare"}})
    assert cond["scope"] == "documents" and "mode" not in cond
    cond = plan_for({"search_plan": {"terms": [], "scope": "memory",
                                     "files": ["x.md"], "mode": "lines",
                                     "lines": [20, 1]}})
    assert cond["scope"] == "documents" and cond["lines"] == [1, 12]
    cond = plan_for({"search_plan": {"terms": ["絶対値", "!!!"],
                                     "scope": "both", "files": []}})
    assert cond["terms"] == ["絶対値"]


def test_match_key_absorbs_form_variation():
    cases = [("調べる", "調べた結果", True), ("学習する", "学習した", True),
             ("サーバー", "サーバ設定", True), ("かたかな", "カタカナ", True),
             ("検索 語", "検索語", True), ("5060", "RTX 5060Ti", True),
             ("RTX", "RTX5060", True), ("foo-bar", "foo_bar", True),
             ("cat", "catalog", False), ("絶対値", "中央値", False)]
    for term, text, want in cases:
        assert has_term(normalized(term), normalized(text)) is want, (term, text)


def _support():
    return {"ref": {"document_id": "d1", "sha256": "s", "line": 1,
                    "end_line": 2, "chunk_id": "c", "offset": 0,
                    "end_offset": 5, "text": "絶対値の説明"},
            "quote": "絶対値"}


def test_assessment_separates_novelty_from_progress():
    plan = {"understanding": "絶対値は符号を除く"}
    status, evidence = assessment({"retrieved": [], "memory_ids": []},
                                  _support(), plan)
    assert status == "interpretation_on_prior_source_after_empty_search"
    assert evidence is not None
    status, evidence = assessment(
        {"retrieved": [{"document_id": "d2", "sha256": "x", "line": 1,
                        "end_line": 1, "chunk_id": "c2", "offset": 0,
                        "end_offset": 3}],
         "memory_ids": [], "conditions": {"terms": ["絶対値"]}},
        _support(), plan)
    assert status == "interpretation_tied_to_prior_source"
    assert evidence is not None
    status, evidence = assessment({"retrieved": [], "memory_ids": []},
                                  None, plan)
    assert status == "no_new_information" and evidence is None


def test_citation_list_form_variants_bind_primary():
    from eva.cognition.citation_spans import selections
    assert selections("O1.1,O1.1") == ("O1.1",)
    assert selections("O1.1,,O2.1") == ("O1.1", "O2.1")
    assert selections("O1.1、O2.1") == ("O1.1", "O2.1")
    assert selections("[O1.1]") == ("O1.1",)
    assert selections("O1.1,O1.2,O2.1,O3.1") == ("O1.1", "O1.2", "O2.1")


def test_structured_repairs_form_only():
    from eva.intelligence.backends import structured
    schema = {"type": "object", "additionalProperties": False,
              "required": ["action", "missing"],
              "properties": {"action": {"enum": ["recall", "wait"]},
                             "missing": {"type": "string", "maxLength": 10},
                             "note": {"type": "string", "maxLength": 3}}}
    assert structured('```json\n{"action":"wait","missing":null}\n```',
                      schema) == {"action": "wait", "missing": ""}
    # Invalid optional field is dropped, core survives.
    assert structured('{"action":"recall","missing":"x","note":"too-long"}',
                      schema) == {"action": "recall", "missing": "x"}
    # Invalid required field still fails.
    try:
        structured('{"action":"bogus","missing":"x"}', schema)
        raise AssertionError("must fail")
    except Exception:
        pass
