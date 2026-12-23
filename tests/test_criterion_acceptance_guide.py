"""Criterion guide presentation and non-acceptance feedback.

The guide must stay in sync with the independent side's REFERENCES table;
presenting the exact strings is condition disclosure, not a relaxation of
the evaluation criteria.
"""
from eva.cognition import session_prompt


def test_guide_triples_match_independent_references():
    import daily_material_author

    assert set(session_prompt.AUTHORIZED_CRITERION_TRIPLES) == set(
        daily_material_author.REFERENCES.values())
    assert len(session_prompt.AUTHORIZED_CRITERION_TRIPLES) == 64


def test_guide_names_every_criterion():
    for criterion, _source, _target in session_prompt.AUTHORIZED_CRITERION_TRIPLES:
        assert criterion in session_prompt.PREPARE_LEARNING_GUIDE


def test_acceptance_authorized_triple():
    result = session_prompt.criterion_acceptance(
        {"criterion": "絶対値", "input_type": "num", "output_type": "num"})
    assert result["status"] == "criterion_triple_authorized"


def test_acceptance_outside_references_records_reason():
    result = session_prompt.criterion_acceptance(
        {"criterion": "論述の質", "operation": "良い文章を書く",
         "input_type": "text", "output_type": "text"})
    assert result["status"] == "criterion_triple_outside_approved_references"
    assert result["criterion"] == "論述の質"
    assert result["reason"]


def test_acceptance_paraphrase_maps_to_canonical():
    result = session_prompt.criterion_acceptance(
        {"criterion": "絶対値を求める", "input_type": "num", "output_type": "num"})
    assert result["status"] == "criterion_triple_authorized"
    assert result["canonical_criterion"] == "絶対値"


def test_completion_instructions_present_guide_for_prepare_learning():
    text = session_prompt.completion_instructions(
        "prepare_learning", {}, comparing=False, attachment=False)
    assert session_prompt.PREPARE_LEARNING_GUIDE in text
    other = session_prompt.completion_instructions(
        "recall", {}, comparing=False, attachment=False)
    assert session_prompt.PREPARE_LEARNING_GUIDE not in other
