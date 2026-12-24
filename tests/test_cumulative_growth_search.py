"""Cumulative growth: composed reuse candidates must actually be searched.

Audit finding: the candidate families are interleaved
(direct skill -> recipe -> mechanism op -> typed search -> composed),
and synthesize stopped as soon as any candidate fit the training rows
perfectly.  On research/general tasks the mechanism op fits perfectly
in the first round, before the composed family's first slot, so a
candidate reusing an inherited skill was never generated, never
evaluated, and reuse could never be recorded -- however many skills
accumulated.  These tests pin the repaired search order, the frontier
slots for both arms, and the recorded with/without comparison.
Adoption criteria are unchanged: a composed candidate below the bar
still loses, and the independent holdout still decides.
"""
import asyncio

from eva.dsl import node
from eva.evolution import Evolution, dependencies
from eva.learning import Task, _finalists, reuse_comparison, synthesize
from eva.memory import Store
from daily_material_author import reference


def _skill(op, source="texts", target="texts"):
    return {"input_type": source, "output_type": target,
            "ast": node(op, target, node("input", source))}


def _summarize_task():
    training = [
        (["Zaaa111の温度はZval111である。"], ["Zaaa111の温度はZval111"]),
        (["Zbbb222の圧力はZval222である。"], ["Zbbb222の圧力はZval222"]),
        (["温度について、Zccc333ではZval333と報告されている。"],
         ["Zccc333の温度はZval333"]),
        (["記録ではZddd444の状態がZval444となっている。"],
         ["Zddd444の状態はZval444"]),
    ]
    return Task("general-test", "要点をまとめる", "texts", "texts",
                training, training)


def _composed(rows):
    return [row for row in rows
            if dependencies(row["program"]["ast"])
            and row["program"]["ast"]["op"] != "call"]


def test_composed_candidate_generated_on_general_task():
    # The exact audit shape: an inherited research skill exists and
    # the new general task's mechanism op fits training perfectly.
    skills = {"skill-compare": _skill("research_compare")}
    finalists, _attempts = synthesize(_summarize_task(), skills, "compose")
    composed = _composed(finalists)
    assert composed, [row["program"]["ast"]["op"] for row in finalists]
    assert dependencies(composed[0]["program"]["ast"]) == ["skill-compare"]
    # The without-skill arm is in the frontier too, and still wins on
    # quality: reuse is generated and measured, not forced.
    assert finalists[0]["train_score"] >= 0.999999
    assert not dependencies(finalists[0]["program"]["ast"])
    comparison = reuse_comparison(finalists)
    assert comparison["without_skill_best_train_score"] >= 0.999999
    assert comparison["composed_best_train_score"] is not None
    assert comparison["skill_ids"] == ["skill-compare"]
    assert comparison["verdict"] == "reuse_worse"


def test_composed_candidate_can_win_and_is_ranked_first():
    # Inherited skill reverses the list; the new task sorts it.  The
    # composed sort(call(skill)) fits perfectly, as does sorting
    # alone, so the tie goes to the reusing candidate and the
    # comparison records the tie instead of hiding either arm.
    skills = {"skill-reverse": _skill("reverse_texts")}
    rows = [(["b", "a", "c"], ["a", "b", "c"]),
            (["z", "y"], ["y", "z"]),
            (["m", "a", "z", "b"], ["a", "b", "m", "z"]),
            (["d", "c", "b", "a"], ["a", "b", "c", "d"])]
    task = Task("sort-test", "並べ替える", "texts", "texts", rows, rows)
    finalists, _attempts = synthesize(task, skills, "compose")
    assert finalists[0]["train_score"] >= 0.999999
    assert _composed(finalists[:1]), finalists[0]["program"]["ast"]
    comparison = reuse_comparison(finalists)
    assert comparison["verdict"] == "tie"
    assert comparison["composed_best_train_score"] >= 0.999999
    assert comparison["without_skill_best_train_score"] >= 0.999999


def test_frontier_keeps_both_arms():
    # Near-duplicate perfect candidates of one kind must not crowd
    # the other arm out of the independent evaluation frontier.
    def row(score, ast):
        return (score, 1.0, {"input_type": "texts", "output_type": "texts",
                             "ast": ast}, ast)

    ranking = [row(1.0, node(op, "texts", node("input", "texts")))
               for op in ("sort_texts", "reverse_texts", "general_claims",
                          "general_summarize", "general_infer",
                          "general_contradict", "general_missing",
                          "general_select")]
    composed_ast = node("sort_texts", "texts",
                        node("call", "texts", node("input", "texts"),
                             skill="skill-reverse"))
    ranking.append(row(0.5, composed_ast))
    finalists = _finalists(ranking)
    assert len(finalists) == 6
    assert _composed(finalists)
    assert any(not dependencies(row["program"]["ast"])
               for row in finalists)


def test_below_bar_composed_candidate_is_not_adopted(tmp_path):
    # End to end: adopt the research skill, then learn the general
    # task.  The composed candidate is generated and compared, the
    # comparison is recorded, and adoption still goes to the
    # candidate that passes the independent holdout -- criteria are
    # not relaxed to manufacture reuse.
    def research_rows(seed):
        ref = "research/1:texts>texts:compare"
        out = []
        for i in range(8):
            docs = [f"場強=A{i + seed} 温度=B{i}",
                    f"温度=B{i} 場強=A{i + seed + (i % 2)}"]
            out.append((docs, reference(docs, ref)))
        return out

    async def run():
        store = Store(tmp_path / "eva.db")
        evolution = Evolution(store, tmp_path / "scratch")
        first = Task("cumulative:research", "条件の一致点を列挙する [d]",
                     "texts", "texts", research_rows(0), research_rows(100))
        result = await evolution.improve(first)
        assert result["status"] == "adopted", result
        inherited = store.genome()["inherited_skill_ids"]
        assert len(inherited) == 1

        task = _summarize_task()
        task = Task("cumulative:general", task.description, "texts",
                    "texts", task.training * 2, [
                        (["Zeee555の湿度はZval555である。"],
                         ["Zeee555の湿度はZval555"]),
                        (["Zfff666の流量はZval666である。"],
                         ["Zfff666の流量はZval666"]),
                        (["Zggg777の濃度はZval777である。"],
                         ["Zggg777の濃度はZval777"]),
                        (["Zhhh888の粘度はZval888である。"],
                         ["Zhhh888の粘度はZval888"]),
                    ])
        result = await evolution.improve(task)
        assert result["status"] == "adopted", result
        assert result["holdout_score"] == 1.0
        comparison = result["reuse_comparison"]
        assert comparison["composed_best_train_score"] is not None
        assert comparison["without_skill_best_train_score"] >= 0.999999
        assert comparison["skill_ids"] == inherited
        assert comparison["verdict"] in ("reuse_worse", "tie")
        # The adopted program is the one that passed, and the record
        # says plainly whether it reuses the inherited skill.
        if comparison["verdict"] == "reuse_worse":
            assert result["used_skills"] == []
        store.close()

    asyncio.run(run())


def test_frontier_reserves_direct_reuse_and_each_skill():
    # Six perfect primitives used to crowd out a direct reuse scoring
    # 0.9 and the second skill's best composed candidate: only the
    # single best composed candidate was reserved.
    def row(score, ast):
        return (score, 1.0, {"input_type": "texts", "output_type": "texts",
                             "ast": ast}, ast)

    inp = node("input", "texts")
    ranking = [row(1.0, node(op, "texts", inp))
               for op in ("sort_texts", "reverse_texts", "general_claims",
                          "general_summarize", "general_infer",
                          "general_contradict")]
    ranking.append(row(0.9, node("call", "texts", inp, skill="s1")))
    ranking.append(row(0.5, node("sort_texts", "texts",
                                 node("call", "texts", inp, skill="s2"))))
    ranking.append(row(0.4, node("sort_texts", "texts",
                                 node("call", "texts", inp, skill="s1"))))
    finalists = _finalists(ranking)
    assert len(finalists) == 6
    assert finalists[0]["train_score"] == 1.0
    used = {skill for row_ in finalists
            for skill in dependencies(row_["program"]["ast"])}
    assert used == {"s1", "s2"}
    assert any(row_["program"]["ast"]["op"] == "call"
               for row_ in finalists)


def test_perfect_without_skill_waits_for_matching_composed():
    # The matching composed candidate is the sixth composed yield
    # (general_summarize over the inherited reverse skill); stopping
    # after four composed candidates recorded reuse as worse.
    skills = {"skill-reverse": _skill("reverse_texts")}
    finalists, _attempts = synthesize(_summarize_task(), skills, "compose")
    comparison = reuse_comparison(finalists)
    assert comparison["composed_best_train_score"] >= 0.999999
    assert comparison["without_skill_best_train_score"] >= 0.999999
    assert comparison["verdict"] == "tie"


def test_composed_chains_reach_every_skill():
    # With 30 same-type skills, depth-3 chains used to pass only
    # through the first two skills, and the yield order grouped all
    # of the first skill's chains before the second skill appeared.
    from eva.learning import _ast_depth, composed_features

    inp = node("input", "texts")
    skills = {f"s{i}": _skill("sort_texts") for i in range(30)}
    first = []
    for ast in composed_features(inp, "texts", skills):
        first.append(ast)
        if len(first) >= 60:
            break
    early = {skill for ast in first
             for skill in dependencies(ast)}
    assert len(early) >= 20, early
    deep_inner = set()
    for ast in composed_features(inp, "texts", skills):
        if _ast_depth(ast) == 4:
            inner = ast["args"][0]["args"][0]
            if inner.get("skill"):
                deep_inner.add(inner["skill"])
    assert len(deep_inner) >= 20, deep_inner


def test_skill_catalog_keeps_older_skills():
    # The catalogue EVA is shown kept only the latest ten skills.
    class FakeStore:
        def get(self, _table, key):
            return {"task": f"task:{key}", "description": f"desc {key}",
                    "input_type": "texts", "output_type": "texts"}

    evolution = Evolution.__new__(Evolution)
    evolution.store = FakeStore()
    evolution.inherited = lambda: {f"s{i}": {} for i in range(15)}
    catalog = evolution.skill_catalog()
    assert [row["id"] for row in catalog] == [f"s{i}" for i in range(15)]
