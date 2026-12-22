import asyncio
from dataclasses import replace
import statistics

import pytest

from eva.learning.composition_probe import Book, CAP, TrainingProblem, _measure, compare, search
from test_method_outcomes import fixture, task
from eva.dsl import node
from eva.learning import Task
from eva.learning.method_outcomes import freeze


def fresh_targets():
    def oracle(x):
        return x.lower() + x.strip()
    composite_label = task("seismic:paired-label-projections", "text", "text",
                          [" ECHO-South ", " WestRift ", "   Caldera ", " Taal\t", " KILAUEA\t", " Etna   "],
                          [" Merapi-Cloud ", " stHelen ", " TAAL-SE ", " ELDORA\t"], oracle)
    composite_data = task("fiber:median-plus-average", "nums", "num",
                          [[-.5, 3.21, 2.2], [8.5, 4.77, -1.3, 5.9], [7.5, 8.13, -.71], [-8.12, 7.4, -.5, -5.63],
                           [3.6, 8.4, 3.46, 2.35, 3.3], [2.1, 6.3, 4.27, 7.74]],
                          [[.13, -.42, 10.3], [-.5, -4.3, -11., 7.6, 11.2], [9.5, 8.78, -7.2, -3.6, 12.2],
                           [7.3, 11.5, -9.07, 10.01]], lambda x: statistics.mean(x) + statistics.median(x))
    known_affine = task("optics:affine-reference", "num", "num",
                        [-52, -17.5, -6.5, 25, 12.4, 46.5], [-41.2, -20.5, 49.9, 60.1], lambda x: 2*x + 5)
    known_boolean = task("orbit:known-displacement-threshold", "num", "bool",
                         [-77.2, -55.0, -18.4, 17.5, 52.3, 80.5], [-70.7, -15.4, 10.9, 72.1],
                         lambda x: abs(x) > 40)
    return composite_label, composite_data, known_affine, known_boolean


def test_composition_probe_compares_matched_real_outcomes_and_existing_skills(tmp_path):
    async def go():
        app, backend, _, _, methods = await fixture(tmp_path)
        try:
            old = app.store.db.serialize()
            targets = fresh_targets()
            protocol = freeze(app.store, targets, methods)
            actual = await compare(app.store, protocol)
            assert app.store.db.serialize() == old
            assert actual["live_adoption_allowed"] is False
            assert actual["feature_attempt_cap"] == CAP == 24
            for row in actual["results"]:
                base, new = row["baseline"], row["prototype"]
                print(row["task"], row["heldout_delta"], [(arm["exact_matches"], arm["program_structure"], arm["search"])
                                                        for arm in (base, new)])
                assert row["preservation_passed"]
                assert base["status"] == new["status"] == "reproduced"
                assert base["preservation"]["matches"] == base["preservation"]["total"] == 12
                assert new["preservation"]["matches"] == new["preservation"]["total"] == 12
                assert base["comparison_receipt"] != new["comparison_receipt"]
                left, right = base["search"], new["search"]
                assert 0 < left["feature_attempts"] == right["feature_attempts"] <= CAP
                assert not left["preprocessing_trials"] and not left["composed_trials"]
                assert 0 <= right["preprocessing_trials"] + right["composed_trials"] <= right["feature_attempts"]
                assert left["dsl_calls"] >= left["feature_attempts"] and right["dsl_calls"] >= right["feature_attempts"]
                assert left["fitted_programs"] and right["fitted_programs"]
            rows = actual["results"]
            assert [row["heldout_delta"] for row in rows] == [4, 4, 4, 0]
            assert [row["prototype"]["search"]["winner_lane"] for row in rows[:3]] == [
                "composition", "composition", "operand"]
            assert rows[-1]["baseline"]["exact_matches"] == rows[-1]["prototype"]["exact_matches"] == 4
            assert rows[-1]["prototype"]["search"]["completed_dsl_steps"] > rows[-1]["baseline"]["search"]["completed_dsl_steps"]
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())


def test_composition_search_cannot_read_heldout_and_charges_failed_attempts():
    target = fresh_targets()[1]
    alternate_oracle = replace(target, holdout=[(x, 23.) for x, _ in target.holdout])
    projected = lambda t: TrainingProblem(t.key, t.description, t.input_type, t.output_type, tuple(t.training))
    # Search boundary refuses full tasks and never even receives a holdout member.
    with pytest.raises(ValueError, match="training_only"):
        search(alternate_oracle, {}, ())
    def deterministic(task):
        results = search(projected(task), {}, ())
        return [{k: v for k, v in row.items() if k != "elapsed_search_s"} for row in results]
    assert deterministic(target) == deterministic(alternate_oracle)
    # Invalid evaluated work is accounted even though no candidate can adopt.
    worked = Task("degenerate", "", "nums", "num", [([value, 0.], value + 4.) for value in (1.,2.,3.,4.,5.,6.)], [])
    a, b = deterministic(worked)
    assert a["feature_attempts"] == b["feature_attempts"] <= CAP
    assert b["preprocessing_trials"] and b["composed_trials"]
    input_ = node("input", "nums")
    division_by_zero = node("div", "num", node("sum", "num", input_), node("min", "num", input_))
    book = Book()
    _measure(projected(worked), worked, {}, book, (division_by_zero, "composition"))
    assert book.feature_attempts == book.composed_trials == book.dsl_calls == book.failures == 1
    assert book.best is None
