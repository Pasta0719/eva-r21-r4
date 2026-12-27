"""Named certified parts must bind learning execution, not just proposal.

Real machine: generation 14 was accepted as a composite naming the
generation-7 skill, then adopted through generation 12 plus an
uncertified part; generation 15 was adopted calling no part at all.
The named part ids were recorded at acceptance (intended_parts /
request part_skill_ids) but never read back, candidate exploration
searched the whole inherited catalogue plus primitives by training
fit, and an early perfect fit could end the search before any
candidate calling the named parts was evaluated.  These tests pin
the repaired binding: the ids travel from acceptance to execution,
a candidate calling every named part is evaluated on a dedicated
slice of the attempt budget and keeps a frontier slot even when a
perfect candidate ignoring the parts comes first, and the composite
/ cumulative-growth claim is recognized only for a recipe that
actually calls both named parts.  Adoption criteria are unchanged:
a named-part candidate below the fit bar never displaces a fitting
one, and a fitting recipe that ignores the parts may still be
adopted -- with the claim recorded as unrecognized.
"""
from eva.cognition import learning_flow as lf
from eva.cognition.daily_training_nomination import select_candidate
from eva.dsl import node
from eva.evolution import dependencies
from eva.learning import Task, _finalists, named_part_claim, synthesize
from test_composite_real import FakeStore


def _skill(op):
    return {"input_type": "texts", "output_type": "texts",
            "ast": node(op, "texts", node("input", "texts"))}


def _summarize_task():
    training = [
        (["Zaaa111の温度はZval111である。"], ["Zaaa111の温度はZval111"]),
        (["Zbbb222の圧力はZval222である。"], ["Zbbb222の圧力はZval222"]),
        (["温度について、Zccc333ではZval333と報告されている。"],
         ["Zccc333の温度はZval333"]),
        (["記録ではZddd444の状態がZval444となっている。"],
         ["Zddd444の状態はZval444"]),
    ]
    return Task("part-bound", "要点をまとめる", "texts", "texts",
                training, training)


def _calls_both(row, parts=("s1", "s2")):
    return set(parts) <= set(dependencies(row["program"]["ast"]))


def test_named_part_candidate_evaluated_after_early_perfect_fit():
    # "bad" is an inherited skill whose bare call fits perfectly and
    # is reached in the first round, as is the primitive mechanism
    # op; without part binding the search ends there.  The named
    # parts s1/s2 must still get a candidate evaluated on their
    # dedicated budget slice and into the frontier.
    skills = {"bad": _skill("general_summarize"),
              "s1": _skill("reverse_texts"),
              "s2": _skill("sort_texts")}
    finalists, attempts = synthesize(
        _summarize_task(), skills, "compose", budget=8,
        part_skill_ids=["s1", "s2"])
    assert attempts <= 8
    assert finalists[0]["train_score"] >= 0.999999
    assert not _calls_both(finalists[0])
    bound = [row for row in finalists if _calls_both(row)]
    assert bound, [row["program"]["ast"] for row in finalists]
    # The named-part candidate was really scored on the training
    # rows, not merely listed: its wrapper over both parts fits.
    assert bound[0]["train_score"] >= 0.999999


def test_named_part_candidate_keeps_frontier_slot_when_weak():
    # Six perfect candidates ignoring the parts must not crowd the
    # only both-parts candidate out of the evaluation frontier.
    def row(score, ast):
        return (score, 1.0, {"input_type": "texts",
                             "output_type": "texts", "ast": ast}, ast)

    inp = node("input", "texts")
    ranking = [row(1.0, node(op, "texts", inp))
               for op in ("sort_texts", "reverse_texts", "general_claims",
                          "general_summarize", "general_infer",
                          "general_contradict")]
    both = node("sort_texts", "texts",
                node("call", "texts",
                     node("call", "texts", inp, skill="s1"),
                     skill="s2"))
    ranking.append(row(0.1, both))
    finalists = _finalists(ranking, ["s1", "s2"])
    assert len(finalists) == 6
    assert any(_calls_both(row_) for row_ in finalists)


def test_composite_claim_requires_calling_both_named_parts():
    inp = node("input", "texts")
    both = node("sort_texts", "texts",
                node("call", "texts",
                     node("call", "texts", inp, skill="s1"),
                     skill="s2"))
    claim = named_part_claim(["s1", "s2"], both)
    assert claim["composite_claim_recognized"] is True
    assert claim["cumulative_growth_claim_recognized"] is True
    assert claim["missing_part_skill_ids"] == []

    # Generation-14 shape: other skills instead of the named part.
    other = node("call", "texts",
                 node("call", "texts", inp, skill="s12"),
                 skill="s2")
    claim = named_part_claim(["s7", "s2"], other)
    assert claim["composite_claim_recognized"] is False
    assert claim["missing_part_skill_ids"] == ["s7"]
    assert claim["called_part_skill_ids"] == ["s2"]

    # Generation-15 shape: no part called at all.
    claim = named_part_claim(
        ["s1", "s2"], node("general_summarize", "texts", inp))
    assert claim["composite_claim_recognized"] is False
    assert claim["missing_part_skill_ids"] == ["s1", "s2"]

    # One named part is not a two-part composite claim.
    claim = named_part_claim(
        ["s1"], node("call", "texts", inp, skill="s1"))
    assert claim["composite_claim_recognized"] is False


def test_nomination_prefers_fitting_named_part_candidate():
    inp = node("input", "texts")

    def candidate(score, ast):
        return {"train_score": score,
                "program": {"input_type": "texts",
                            "output_type": "texts", "ast": ast}}

    ignoring = candidate(1.0, node("general_summarize", "texts", inp))
    bound = candidate(1.0, node(
        "general_summarize", "texts",
        node("call", "texts",
             node("call", "texts", inp, skill="s1"), skill="s2")))
    chosen = select_candidate([ignoring, bound], require_composed=True,
                              part_skill_ids=["s1", "s2"])
    assert chosen is bound

    # Hard binding (2026-12-27): below the fit bar the named-part
    # candidate is the only eligible one, so nothing is nominated
    # -- a fitting substitute that ignores the parts, or calls an
    # uncertified skill instead, must not be carried out under a
    # proposal that said it would use the parts.
    weak_bound = candidate(0.5, bound["program"]["ast"])
    composed_ignoring = candidate(1.0, node(
        "general_summarize", "texts",
        node("call", "texts", inp, skill="bad")))
    chosen = select_candidate([composed_ignoring, weak_bound],
                              require_composed=True,
                              part_skill_ids=["s1", "s2"])
    assert chosen is weak_bound
    # And with no named-part candidate at all, no nomination.
    assert select_candidate([composed_ignoring, ignoring],
                            require_composed=True,
                            part_skill_ids=["s1", "s2"]) is None
    # One named part binds too.
    one_part = candidate(1.0, node(
        "general_summarize", "texts",
        node("call", "texts", inp, skill="s1")))
    assert select_candidate([ignoring, one_part],
                            part_skill_ids=["s1"]) is one_part
    assert select_candidate([ignoring],
                            part_skill_ids=["s1"]) is None


def test_intended_parts_read_back_from_acceptance_journal():
    task = {"dataset": "d", "operation": "組み合わせる",
            "criterion": "不足情報の特定→資料間の条件一致・分岐の列挙",
            "input_type": "texts", "output_type": "texts",
            "part_skill_ids": ["s1", "s2"]}
    session = {"journal": [
        {"kind": "learning_preparation", "task": task,
         "intended_parts": ["s1", "s2"]}]}
    assert lf.intended_part_skill_ids(
        FakeStore(), session, task) == ["s1", "s2"]
    # The request task alone (experience-derived route) also binds.
    assert lf.intended_part_skill_ids(
        FakeStore(), {}, task) == ["s1", "s2"]
    # Nothing named, nothing bound.
    assert lf.intended_part_skill_ids(FakeStore(), {}, {}) == []


def test_no_named_parts_keeps_ordinary_search():
    skills = {"s1": _skill("reverse_texts")}
    finalists, attempts = synthesize(_summarize_task(), skills,
                                     "compose", budget=8)
    assert attempts <= 8
    assert finalists
    assert finalists[0]["train_score"] >= 0.999999
