import asyncio
from dataclasses import replace
import sqlite3

import pytest

from eva.dsl import execute, node, validate
from eva.evolution import Evolution, initial_tasks
from eva.kernel import PRINCIPLE, uid
from eva.laboratory import evaluate_worker
from eva.learning import Task, select_strategy
from eva.memory import Store


def test_learns_and_applies_composed_algorithm(tmp_path):
    async def run():
        store = Store(tmp_path / "eva.db")
        try:
            evolution = Evolution(store, tmp_path / "scratch")
            formula = lambda x: 2.5 * x * x + 13
            task = Task("examples", "未知の数値変換", "num", "num",
                        [(x, formula(x)) for x in [-8, -4, 0, 2, 5, 7]],
                        [(x, formula(x)) for x in [-11, 4, 10, 26]])
            assert not evolution.inherited()
            result = await evolution.improve(task)
            assert result["status"] == "adopted"
            key, = evolution.inherited()
            for x in [-17., 3.2, 32.]:
                assert evolution.use(key, x) == pytest.approx(formula(x))
            assert store.genome()["generation"] == 2
            assert store.rows("generation_history")[0][1]["status"] == "adopted"
        finally:
            store.close()
    asyncio.run(run())


def test_recursive_improvement_compares_inherited_and_cold_search(tmp_path):
    async def run():
        store = Store(tmp_path / "eva.db")
        try:
            evolution = Evolution(store, tmp_path / "scratch")
            base, next_task, _ = initial_tasks()
            assert (await evolution.improve(base))["generation"] == 2
            result = await evolution.improve(next_task)
            assert result["generation"] == 3
            assert result["used_skills"]
            cold = result["comparison_without_inherited"]
            assert result["attempts"] < cold["attempts"]
            assert result["holdout_score"] == cold["holdout_score"] == 1.
            method = store.rows("improvement_methods", 2, strategy="reuse")[0][1]
            assert method["historical_success_rate"] == 1
            assert method["required_capabilities"] == result["used_skills"]
            assert select_strategy(store, next_task, True) == "reuse"
        finally:
            store.close()
    asyncio.run(run())


def test_later_learning_preserves_and_checks_a_large_skill_inventory(tmp_path, monkeypatch):
    import eva.evolution as implementation

    async def run():
        path = tmp_path / "eva.db"
        store = Store(path)
        try:
            identity = store.identity()["id"]
            memory = store.episode("test", "継承する測定記録")
            evolution = Evolution(store, tmp_path / "scratch")
            base, later, _ = initial_tasks()
            assert (await evolution.improve(base))["status"] == "adopted"
            [(_, candidate)] = store.rows("evolution_candidates", status="adopted")
            method = store.genome()["improvement_method_ids"][0]

            # Populate a saved inventory fixture. Only the subsequent search,
            # candidate evaluation, regression checks and adoption are measured.
            for number in range(23):
                task = replace(base, key=f"fixture:{number}")
                with store.transaction():
                    evolution._adopt(store.genome(), task, {**candidate, "id": uid()}, method)
            before = store.genome()
            inherited = evolution.inherited()
            assert len(inherited) == 24
            store.close()
            store = Store(path)
            evolution = Evolution(store, tmp_path / "scratch")
            assert evolution.inherited() == inherited
            original = implementation.evaluate_worker
            regression_calls = []

            async def observe(programs, inputs, skills, scratch, **kwargs):
                if len(programs) == 1 and programs[0] == candidate["proposed_structure"]:
                    regression_calls.append((programs, inputs))
                return await original(programs, inputs, skills, scratch, **kwargs)

            monkeypatch.setattr(implementation, "evaluate_worker", observe)
            result = await evolution.improve(later)
            assert result["status"] == "adopted" and result["used_skills"]
            assert len(regression_calls) == 24
            after = store.genome()
            assert after["parent_genome_ids"] == [before["genome_id"]]
            assert after["inherited_skill_ids"][:-1] == before["inherited_skill_ids"]
            added = after["inherited_skill_ids"][-1]
            store.close()
            store = Store(path)
            evolution = Evolution(store, tmp_path / "scratch")
            assert store.identity()["id"] == identity
            assert store.get("episodes", memory)["text"] == "継承する測定記録"
            assert evolution.apply(added, 21)["output"] == pytest.approx(3 * (1.75 * 21 * 21 + 11) - 7)
        finally:
            store.close()

    asyncio.run(run())


def test_worker_keeps_transitive_dependencies_when_inventory_exceeds_packet_limit(tmp_path):
    def program(ast):
        return {"input_type": "num", "output_type": "num", "ast": ast}

    operand = node("input", "num")
    increment = program(node("add", "num", operand, node("const", "num", value=1)))
    doubled = program(node("mul", "num", node("call", "num", operand, skill="increment"),
                           node("const", "num", value=2)))
    inventory = {f"unrelated:{i}": increment for i in range(25)}
    inventory.update(increment=increment, doubled=doubled)
    top = program(node("call", "num", operand, skill="doubled"))
    result, = asyncio.run(evaluate_worker([top], [3, 8], inventory, tmp_path))
    assert result["outputs"] == [8, 18]


def test_unfit_candidate_is_rejected(tmp_path):
    async def run():
        store = Store(tmp_path / "eva.db")
        try:
            task = Task("nonmatching", "一貫した規則が得られない例", "num", "num",
                        [(x, x) for x in range(5)], [(x, -1e5 * x) for x in range(10, 14)])
            evolution = Evolution(store, tmp_path / "scratch")
            result = await evolution.improve(task)
            assert result["status"] == "rejected"
            assert store.rows("evolution_candidates", status="rejected")
            assert store.genome()["generation"] == 1
        finally:
            store.close()
    asyncio.run(run())


def test_adopted_generation_keeps_memory_across_restart(tmp_path):
    async def run():
        path = tmp_path / "eva.db"
        store = Store(path)
        identity = store.identity()["id"]
        memory = store.episode("test", "維持される長期記憶")
        evolution = Evolution(store, tmp_path / "scratch")
        await evolution.improve(next(initial_tasks()))
        store.close()
        store = Store(path)
        try:
            assert store.identity()["id"] == identity
            assert store.genome()["generation"] == 2
            assert store.get("episodes", memory)["text"] == "維持される長期記憶"
            assert store.identity()["principle"] == PRINCIPLE
        finally:
            store.close()
    asyncio.run(run())


def test_fault_during_adoption_rolls_back_every_write(tmp_path, monkeypatch):
    async def run():
        store = Store(tmp_path / "eva.db")
        try:
            evolution = Evolution(store, tmp_path / "scratch")
            first = store.identity()
            original = store.put

            def fail(table, key, item):
                if table == "generation_history":
                    raise OSError("simulated disk error")
                original(table, key, item)

            monkeypatch.setattr(store, "put", fail)
            with pytest.raises(OSError, match="disk error"):
                await evolution.improve(next(initial_tasks()))
            assert store.identity() == first
            assert len(store.rows("genomes")) == 1
            assert not store.rows("skills")
            assert store.rows("evolution_candidates", status="rolled_back")
            method=store.rows("improvement_methods")[0][1]
            assert method["evaluation_results"] and not method["recipes"]
            monkeypatch.setattr(store, "put", original)
            assert (await evolution.improve(next(initial_tasks())))["generation"] == 2
        finally:
            store.close()
    asyncio.run(run())


def test_protected_principle_and_identity_and_dsl_boundary(tmp_path):
    store = Store(tmp_path / "eva.db")
    try:
        with pytest.raises(sqlite3.IntegrityError):
            store.db.execute("UPDATE identity SET principle='change'")
        with pytest.raises(sqlite3.IntegrityError):
            store.db.execute("UPDATE identity SET id='change'")
        unsafe = {"input_type": "text", "output_type": "text", "ast": node("open", "text", node("input", "text"))}
        with pytest.raises(ValueError, match="許可されない"):
            validate(unsafe)
        output, = asyncio.run(evaluate_worker([unsafe], ["test"], {}, tmp_path / "scratch"))
        assert "error" in output
    finally:
        store.close()


def test_dsl_loop_branch_vector_and_graph_are_bounded():
    x = node("input", "nums")
    item, acc = node("item", "num"), node("acc", "num")
    zero = node("const", "num", value=0)
    absolute = node("if", "num", node("lt", "bool", item, zero), node("sub", "num", zero, item), item)
    body = node("fold", "num", x, zero, node("add", "num", acc, absolute))
    p = {"input_type": "nums", "output_type": "num", "ast": body}
    assert execute(p, [4, -3, 2])[0] == 9
    with pytest.raises(ValueError):
        execute(p, [0] * 129)
    graph = {"input_type": "graph", "output_type": "texts",
             "ast": node("neighbors", "texts", node("input", "graph"), node("const", "text", value="a"))}
    assert execute(graph, {"a": ["b"]})[0] == ["b"]
    norm = {"input_type": "nums", "output_type": "num", "ast": node("norm", "num", x)}
    assert execute(norm, [3, 4])[0] == 5.


def test_learning_derives_predicate_from_labeled_examples(tmp_path):
    async def run():
        store = Store(tmp_path / "eva.db")
        try:
            trainer = Evolution(store, tmp_path / "scratch")
            task = Task("classifier", "連続値から真偽を推定", "num", "bool",
                        [(-9, False), (-5, False), (1, False), (3, True), (5, True), (8, True)],
                        [(-6, False), (-2, False), (1.6, False), (2.8, True), (17, True)])
            result = await trainer.improve(task)
            assert result["status"] == "adopted"
            acquired, = trainer.inherited()
            assert trainer.use(acquired, -100) is False
            assert trainer.use(acquired, 100) is True
        finally:
            store.close()
    asyncio.run(run())


def test_validated_memory_policy_changes_real_search_ranking(tmp_path):
    async def run():
        from eva.learning import policy_value
        from eva.memory import index, search

        store = Store(tmp_path / "eva.db")
        try:
            first = store.episode("test", "first")
            second = store.episode("test", "second")
            store.put("episodes", first, {**store.get("episodes", first), "importance": .05})
            store.put("episodes", second, {**store.get("episodes", second), "importance": .9})
            index(store, first, "model:fixture:2", [1., 0.])
            index(store, second, "model:fixture:2", [.45, .55])
            assert search(store, "", space="model:fixture:2", embedded=[1, 0])[0]["id"] == first
            training = [([.15 + (i % 5) * .14, i / 20, .2 + (i % 3) * .2], i / 20) for i in range(12)]
            holdout = [([.23 + ((i + 2) % 5) * .15, i / 20, .8 - (i % 3) * .14], i / 20)
                       for i in range(12, 20)]
            trainer = Evolution(store, tmp_path / "scratch")
            task = Task("policy:memory_rank", "学習用の記憶順位", "nums", "num", training, holdout)
            result = await trainer.improve(task)
            assert result["status"] == "adopted"
            assert store.genome()["memory_processing_policy"]["rank_skill_id"]
            assert policy_value(store, task.key, [1, .3, .8], .9) == pytest.approx(.3)
            assert search(store, "", space="model:fixture:2", embedded=[1, 0])[0]["id"] == second
        finally:
            store.close()
    asyncio.run(run())


def test_method_ablation_holds_skills_and_independent_cases_fixed(tmp_path):
    async def run():
        store=Store(tmp_path/"eva.db")
        try:
            engine=Evolution(store,tmp_path/"lab")
            base,next_task,_=initial_tasks()
            # The old reversed fixture reuses the parent's inputs. This comparison
            # deliberately exercises actual transfer instead.
            from dataclasses import replace
            def shifted(rows):
                return [(x+400,3*(1.75*(x+400)**2+11)-7) for x,_ in rows]
            next_task=replace(next_task,training=shifted(next_task.training),holdout=shifted(next_task.holdout))
            await engine.improve(base)
            result=await engine.improve(next_task)
            trial=result["acquisition_method_trial"]
            assert trial["inheritance"]=="identical_in_both_arms" and trial["attempt_cap"]==24
            records=[store.get("experiments",trial[key]["experiment_id"]) for key in ("seeded","baseline")]
            assert records[0]["inputs"]==records[1]["inputs"]==[x for x,_ in next_task.holdout]
            assert records[0]["repeatable"] and records[1]["repeatable"]
            assert result["comparison_without_inherited"]["attempts"]>result["attempts"]
            assert trial["gain_scope"]=="task_local_not_generalized"
        finally:
            store.close()
    asyncio.run(run())


def test_learned_search_recipe_transfers_on_independent_text_examples(tmp_path):
    from eva.learning import reusable_recipes
    async def go():
        store=Store(tmp_path/"eva.db")
        try:
            engine=Evolution(store,tmp_path/"lab")
            def task(name, train, holdout):
                return Task(name,name,"text","text",[(s,s.strip().lower()) for s in train],
                            [(s,s.strip().lower()) for s in holdout])
            first=task("locations",[" EAST "," West"," Central ","OUT "],[" RAM "," FAR","MID "," UPPER "])
            later=task("titles",[" PEACH ","MINT ","KiWi "," PEAR"],[" PINE ","YAM "," BERRY"," MELON "])
            assert (await engine.improve(first))["status"]=="adopted"
            # In this controlled arm neither search can call the finished
            # ability; the only transferable object is the learned search recipe.
            recipes=reusable_recipes(store,later,{})
            assert recipes
            trial=await engine.compare_acquisition_methods(later,{},recipes)
            assert trial["gain_observed"],trial
            assert trial["baseline"]["score"]==trial["seeded"]["score"]==1.0
            assert trial["baseline"]["attempts"]>trial["seeded"]["attempts"]
            assert len(engine.inherited())==1
            print(f'method_recipe_ablation: {trial["baseline"]["attempts"]} -> {trial["seeded"]["attempts"]}, holdout 1.0 -> 1.0')
        finally:
            store.close()
    asyncio.run(go())
