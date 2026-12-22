"""Independent synthetic oracles; no mocked candidates or experiment outputs."""
import asyncio
from copy import deepcopy
from dataclasses import replace
import json
import statistics

import pytest

from eva.dsl import node
from eva.kernel import canonical, digest
from eva.learning import Task
from eva.learning.method_outcomes import compare, freeze
from test_cognition_session import app_for


def task(key, inp, out, training, holdout, oracle):
    return Task(key, "independent fixture: " + key, inp, out,
                [(value, oracle(value)) for value in training],
                [(value, oracle(value)) for value in holdout])


def independent_fixtures():
    # Reference functions/data sets are defined independently of EVA's DSL
    # outputs, freeze before search, and differ in domain and target structure.
    acoustic = task("acoustic:quadratic-intensity", "num", "num",
                    [-21, -16, -12, 11, 14, 19], [-30, -25, 23, 28], lambda x: x*x)
    field = task("field:trimmed-name", "text", "text",
                 [" FEDERAL  ", " Riverway  ", " Gulf ", " Island  "],
                 [" LAGOON ", " ICEFALL", " Woodland  ", " ARROYO  "], lambda x: x.strip().lower())
    nursery = task("nursery:median-reading", "nums", "num",
                   [[11, -2, 19], [25, 4, 2, 9], [2, 14, 18], [53, 9, 24], [11, 12, 8], [1, 18, 3, 5, 9]],
                   [[20, 17, 9], [2, 4, 73, 91], [2, 9, 7], [16, 24, 14, 30]], statistics.median)
    pathology = task("pathology:preserve-space-fold-case", "text", "text",
                     [" PCR ", "   AFIP", "EXO  ", " iHC \t"],
                     [" FISH_2   ", "DNA9 ", " RNA\t", " H&E    "], str.lower)
    draught = task("ventilation:peak-to-peak", "nums", "num",
                   [[.2, 1.9, -8.7], [-2.7, -6.1, 3.2, 4.9], [2.7, 8.3, 1.2], [11.9, -.6, 2.2], [-6.1, -14.8, 2.6], [.7, 9.3, -7.1, 8.6]],
                   [[4.2, -13.9, 12.6], [11.7, -2.8, 9.6, -18.1], [13.2, 1.9, -1.2], [10.5, 16.1, 13.7, 7.4]],
                   lambda xs: max(xs) - min(xs))
    chemistry = task("chemistry:cubic-volume", "num", "num", [-10, -7, -4, 3, 6, 9], [-8, -5, 5, 8], lambda x: x**3)
    compliance = task("airport:minimum-signal", "num", "bool", [-32, -29, -18, 20, 34, 36], [-33, -20, 18, 33], lambda x: abs(x) >= 25)
    return (acoustic, field, nursery), (pathology, draught, chemistry, compliance)


async def fixture(tmp_path):
    def impossible(req):
        pytest.fail("This strictly offline experiment cannot contact any model")
    app, backend = await app_for(tmp_path, impossible)
    source, targets = independent_fixtures()
    methods = []
    try:
        for prior in source:
            learned = await app.evolution.improve(prior)
            assert learned["status"] == "adopted", learned
            methods.append(digest([prior.features, learned["method"]]))
    except BaseException:
        await app.close()
        await backend.close()
        raise
    return app, backend, source, targets, methods


def test_frozen_offline_method_outcomes_differ_from_attempt_savings(tmp_path):
    async def go():
        app, backend, _, targets, methods = await fixture(tmp_path)
        try:
            genome_before = app.store.genome()
            before = app.store.db.serialize()
            registered = freeze(app.store, targets, methods)
            measured = await compare(app.store, registered)
            assert app.store.db.serialize() == before  # No experiments/sync/states written to origin.
            assert app.store.genome() == genome_before
            assert measured["live_adoption_allowed"] is False and measured["feature_attempt_cap_per_arm"] == 24
            by_key = {row["task"]: row for row in measured["results"]}
            assert len({row["oracle_hash"] for row in by_key.values()}) == len(targets)
            assert len({row["type_shape"] for row in by_key.values()}) == len(targets)
            receipts = set()
            for row in by_key.values():
                print(row["task"], row["recipe_status"], row["heldout_delta"], row["attempt_savings"],
                      [(row[k]["exact_matches"], row[k]["feature_attempts"], row[k]["preservation"])
                        for k in ("baseline", "with_method")])
                assert row["evaluated_preservation"]
                assert type(row["heldout_delta"]) is int and type(row["attempt_savings"]) is int
                for role in ("baseline", "with_method"):
                    arm = row[role]
                    assert arm["status"] == "reproduced" and 0 < arm["feature_attempts"] <= 24
                    assert arm["comparison_receipt"] not in receipts
                    receipts.add(arm["comparison_receipt"])
                    assert arm["preservation"]["matches"] == arm["preservation"]["total"] == 12
            assert [by_key[t.key]["recipe_status"] for t in targets] == ["available"]*3+["no_verified_same_shape_recipe"]
            assert by_key[targets[-1].key]["baseline"]["program_hash"] == by_key[targets[-1].key]["with_method"]["program_hash"]
            assert all(row["heldout_delta"] == 0 for row in by_key.values())
            # A constructive positive control: the missing range routine is
            # expressible. This independently authored program is held outside
            # both searches and evaluated only after they have finished.
            missing = by_key[targets[1].key]
            assert missing["baseline"]["exact_matches"] < missing["oracle_cases"]
            assert missing["with_method"]["exact_matches"] < missing["oracle_cases"]
            values = node("input", "nums")
            executable = {"input_type":"nums", "output_type":"num",
                          "ast":node("sub", "num", node("max", "num", values), node("min", "num", values))}
            _, witness = await app.evolution.lab.evaluate(executable, targets[1].holdout, {},
                                                            local_examples=True, independent_replay=True)
            assert witness["repeatable"] and witness["all_examples_matched"]
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())


def test_source_exposure_and_changed_frozen_criterion_fail_closed(tmp_path):
    async def go():
        app, backend, prior, targets, methods = await fixture(tmp_path)
        try:
            protocol = freeze(app.store, targets, methods)
            changed = json.loads(protocol.snapshot)
            key = "holdout"
            changed["designs"][0]["task"][key][0][1] = "alternate outcome"
            with pytest.raises(ValueError, match="protocol_changed"):
                await compare(app.store, replace(protocol, snapshot=canonical(changed)))
            overlap = deepcopy(targets[2])
            from_acoustic = prior[0].holdout[0][0]
            overlap.holdout[0] = (float(from_acoustic), from_acoustic**3)
            with pytest.raises(ValueError, match="exposed_prior_skill"):
                freeze(app.store, [targets[0], overlap], methods)
            artificial = "all-the-strings-but-no-adopted-method"
            assert app.store.get("improvement_methods", artificial) is None
            with pytest.raises(ValueError, match="requires_adopted_method"):
                freeze(app.store, targets, [artificial])
            # The program and known exposure digest are unchanged, but a
            # forged preservation row must not count a new holdout as old.
            skill_id=app.store.genome()["inherited_skill_ids"][0]
            skill=app.store.get("skills",skill_id)
            value=targets[2].holdout[0][0]
            replaced={**skill,"regression_inputs":[value,*skill["regression_inputs"][1:]],
                      "regression_outputs":[value*value,*skill["regression_outputs"][1:]]}
            app.store.put("skills",skill_id,replaced)
            with pytest.raises(ValueError,match="unverified_preservation_cases"):
                freeze(app.store,targets,methods)
            with pytest.raises(ValueError,match="unverified_preservation_cases"):
                await compare(app.store,protocol)
            app.store.put("skills",skill_id,skill)
            assert freeze(app.store,targets,methods)==protocol
            # Editing the old expected result alone must not pass either.
            app.store.put("skills",skill_id,{**skill,"regression_outputs":[-999,*skill["regression_outputs"][1:]]})
            with pytest.raises(ValueError,match="unverified_preservation_cases"):
                freeze(app.store,targets,methods)
            app.store.put("skills",skill_id,skill)
            # Removing a stored record releases no previously seen examples:
            # provenance-less records cannot become evidence in this study.
            selected = app.store.genome()["inherited_skill_ids"][0]
            app.store.delete("operational", "skill-origin:" + selected)
            with pytest.raises(ValueError, match="unverified_or_exposed_prior_skill"):
                await compare(app.store, protocol)
            assert app.evolution.use(selected, prior[0].holdout[0][0]) == prior[0].holdout[0][1]
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())
