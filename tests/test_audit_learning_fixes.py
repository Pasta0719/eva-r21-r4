"""Audit fixes: learning search, method evidence, supply recovery.

Each test pins a mechanism, not a conclusion: the typed search must
reach exact training fit for the accepted kinds from training rows
alone, untried methods must earn trial slots, expired offers/tickets
must be reissuable without releasing single-use reservations, and
degenerate compositions must be refused learner-side with the same
verdict the supply side gives.
"""
import json
import os
import random
import sqlite3

from eva.cognition import session_prompt
from eva.cognition.session_prompt import (
    AUTHORIZED_CRITERION_TRIPLES, composition_rejection_reason,
    criterion_acceptance)
from eva.kernel import canonical, digest
from eva.learning import Task, record_method, select_method, synthesize
from eva.learning.method_evidence import (
    register_proposed_method, score_method)
from daily_material_author import REFERENCES, parse_triple, reference


def _rows(source, target, function, seed=7, count=8):
    rng = random.Random(seed)
    rows = []
    for _ in range(count):
        if source == "num":
            value = rng.choice([-1, 1]) * rng.randint(10000, 99999)
        elif source == "nums":
            value = [rng.choice([-1, 1]) * rng.randint(10000, 99999)
                     for _ in range(rng.randint(2, 6))]
        elif source == "text":
            token = "".join(rng.choice("AbCxz9-")
                            for _ in range(rng.randint(5, 13)))
            value = " " * rng.randint(0, 2) + token + " " * rng.randint(0, 2)
        elif source == "texts":
            value = ["".join(rng.choice("AbCxz9-")
                             for _ in range(rng.randint(2, 11)))
                     for _ in range(rng.randint(2, 5))]
        else:
            value = {"root": ["".join(rng.choice("AbCxz9-")
                                      for _ in range(rng.randint(2, 11)))
                              for _ in range(rng.randint(2, 4))]}
        rows.append((value, function(value)))
    return rows


def _best(rows, source, target, skills=None, budget=40):
    task = Task("audit-task", "課題", source, target, rows,
                [(value, answer) for value, answer in rows[:4]])
    frontier, _attempts = synthesize(task, skills or {}, budget=budget)
    return max((row["train_score"] for row in frontier), default=0.0)


def test_every_accepted_kind_reaches_exact_training_fit():
    # Audit #2: 28/64 kinds were below exact fit, five had no candidate.
    failures = {}
    for ref, (criterion, source, target) in REFERENCES.items():
        rows = _rows(source, target, lambda v, r=ref: reference(
            v.strip() if r == "ascii-identifier-length/1" else v, r))
        if ref == "ascii-identifier-length/1":
            rows = [(value.strip(), answer) for value, answer in rows]
        best = _best(rows, source, target)
        if best < 0.999:
            failures[ref] = best
    assert failures == {}


def test_spec_and_compositions_reach_exact_fit():
    rows = [(x, x % 2 == 0) for x in (12346, -23457, 34568, -45679,
                                      56790, -67891, 78902, -89013)]
    assert _best(rows, "num", "bool") >= 0.999
    small = [[3, -2, 4], [-5, 6], [7, -8, 9, -10], [11, 12, -13],
             [-14, -15, 16], [17, -18, 19, 20], [-21, 22], [23, -24, 25]]
    for function in (
            lambda v: sum(1 for a in v if a % 2 == 0),      # count-even
            lambda v: sum((a > 0) - (a < 0) for a in v),    # sign-sum
            lambda v: [2 * a for a in v if a < 0],           # filter+map
            lambda v: sorted(abs(a) for a in v)):            # map+sort
        rows = [(list(v), function(v)) for v in small]
        target = "nums" if isinstance(rows[0][1], list) else "num"
        assert _best(rows, "nums", target) >= 0.999


def test_skill_catalogue_growth_cannot_starve_basic_candidates():
    # Audit #10: family quotas keep a search slot inside the budget.
    from eva.dsl import node
    skills = {}
    for index in range(60):
        ast = node("map", "nums", node("input", "texts"),
                   node("const", "num", value=index))
        skills[f"skill-{index}"] = {
            "input_type": "texts", "output_type": "nums",
            "ast": ast}
    rows = _rows("texts", "nums", lambda v: [len(a) for a in v])
    assert _best(rows, "texts", "nums", skills=skills, budget=10) >= 0.999


def test_untried_method_earns_a_trial_slot(tmp_path):
    # Audit #7: exploration grows with total evidence, so an untried
    # proposed method eventually wins a trial slot over a failing
    # incumbent instead of losing every tie to compose forever.
    from eva.memory import Store
    fresh = {"trials": 0, "successes": 0, "quality": 0.0, "attempts": 0}
    assert score_method(fresh, 200) > score_method(fresh, 0)
    store = Store(tmp_path / "eva.db")
    method_id = register_proposed_method(
        store, "まず身につけた能力を試し、だめなら合計を優先する", "nums>num")
    task = Task("t1", "課題", "nums", "num",
                [([1], 1), ([2], 2), ([3], 3), ([4], 4)],
                [([5], 5), ([6], 6), ([7], 7), ([8], 8)])
    for _ in range(30):
        record_method(store, task, "compose", False, 40, {})
        record_method(store, task, "reuse", False, 40, {})
        record_method(store, task, "novelty", False, 40, {})
    chosen, _spec, receipt = select_method(store, task, True)
    assert chosen == method_id
    assert receipt["chosen_evidence"]["exploration"] > 0
    assert "wilson_lower" in receipt["chosen_evidence"]
    assert receipt["total_trials"] >= 90


def test_degenerate_composition_verdict_matches_supply_side():
    # Audit #15: learner-side acceptance mirrors the supply gate for
    # every type-valid two-step composition, with an immediate reason.
    for first, source, middle in AUTHORIZED_CRITERION_TRIPLES:
        for second, second_source, target in AUTHORIZED_CRITERION_TRIPLES:
            if middle != second_source:
                continue
            criterion = f"{first}→{second}"
            mine = composition_rejection_reason(criterion, source, target)
            theirs = parse_triple(criterion, source, target)
            assert (mine is None) == (theirs is not None), criterion
    verdict = criterion_acceptance(
        {"criterion": "絶対値→0-1制限", "input_type": "num",
         "output_type": "num"})
    assert verdict["status"] == "criterion_triple_outside_approved_references"
    assert verdict["composition_rejection"] == "composition_degenerate_clip"
    assert "general" not in verdict["status"]


def test_guide_discloses_limits_and_plan_families():
    # Audit #18.
    guide = session_prompt.SUPPLY_GUIDE
    for family in ("claims", "summarize", "infer", "explain", "verify",
                   "contradict", "missing", "plan", "procedure", "predict",
                   "select", "choose", "translate"):
        assert family in guide
    meanings = session_prompt.MENU_MEANINGS["prepare_learning"]
    assert "1000字" in meanings and "400回" in meanings


def test_generated_sign_predicates_have_both_outcomes(tmp_path):
    # Audit #4: any-negative/all-nonnegative must not be constant under
    # the generated distribution; diversity criteria stay as they are.
    from daily_evaluation_supply import generate_domain
    records = tmp_path / "records"
    records.mkdir()
    banks = {}
    for split in ("training", "holdout", "replay"):
        value = dict(split=split, seed=os.urandom(32).hex(),
                     origin=split + "-independent-bank")
        (records / (split + ".json")).write_text(canonical(value),
                                                 encoding="utf8")
        banks[split] = dict(file=split + ".json", sha256=digest(value))
    policy = dict(format="eva-generated-domain/1",
                  references=list(REFERENCES), context="typed evidence",
                  metric="existing-protected-lab/1",
                  generation="bounded-disjoint/1",
                  scope="standing-domain/1",
                  exposure_inventory="stopped-wire/1",
                  basis="separate evidence", banks=banks)
    for ref in ("any-negative/1", "all-nonnegative/1"):
        criterion, source, target = REFERENCES[ref]
        row = dict(id=digest(["request", ref]), identity="owner",
                   sources=[digest("unknown source")],
                   task=dict(dataset="unknown-study", criterion=criterion,
                             operation="初めて見る言い回し",
                             input_type=source, output_type=target),
                   status="pending_independent_material")
        out = tmp_path / ref.split("/")[0]
        out.mkdir()
        generate_domain(policy, row, records, out)
        for split in ("training", "holdout", "replay"):
            generated = json.loads(
                (out / f"generated-{split}.json").read_text(encoding="utf8"))
            answers = {reference(value, ref)
                       for value in generated["inputs"]}
            assert answers == {True, False}, (ref, split)


def test_training_offer_expiry_and_bounded_reissue(tmp_path, monkeypatch):
    # Audit #1: issuer expiry must satisfy the receiver's one-day bound,
    # and an expired offer can be reissued a bounded number of times
    # without duplicating single-use input reservations.
    import daily_training_supply as supply_module
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PrivateKey)
    from eva.cognition.daily_training_nomination import decode
    task = {"dataset": "study", "criterion": "絶対値",
            "input_type": "num", "output_type": "num"}
    sources = [digest("source")]
    ident = digest(["session-1", task, sources, "protected_training/1"])
    row = {"id": ident, "identity": "owner-1", "session": "session-1",
           "task": task, "sources": sources,
           "status": "pending_independent_material",
           "resume_when": "protected_assessment", "required": ["training"]}
    requests = tmp_path / "evaluation-requests.json"
    requests.write_text(canonical(
        {"format": "eva-evaluation-requests/1", "requests": [row]}),
        encoding="utf8")
    training = {"format": "eva-observed-examples/1", "split": "training",
                "schema": {"dataset": "study", "context": "ctx",
                           "criterion": "絶対値", "input_type": "num",
                           "output_type": "num"},
                "rows": [[value, abs(value)] for value in
                         (12345, -23456, 34567, -45678,
                          56789, -67890, 78901, -89012)]}
    item = {"material": {"training": training}}
    spec = {key: task[key] for key in
            ("dataset", "criterion", "input_type", "output_type")}
    monkeypatch.setattr(
        supply_module, "reviewed_material",
        lambda reviewed, reviewer, request: (
            digest("material"), item, spec,
            [digest(["input", index]) for index in range(8)]))
    monkeypatch.setattr(supply_module, "screened",
                        lambda *args: True)
    db = sqlite3.connect(":memory:")
    issuer = Ed25519PrivateKey.generate()
    reviewer = Ed25519PrivateKey.generate().public_key()
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    reviewed = tmp_path / "reviewed"
    reviewed.mkdir()
    clock = {"now": 1_700_000_000}
    monkeypatch.setattr(supply_module.time, "time", lambda: clock["now"])
    result = supply_module.supply(
        requests, reviewed, inbox, db, issuer, reviewer)
    assert result == {ident: "delivered"}, result
    raw = (inbox / (ident + ".training.json")).read_bytes()
    offer = json.loads(raw)["offer"]
    assert offer["expires"] - offer["issued"] == 86400
    decoded = decode(raw, issuer.public_key(), row, clock["now"])
    assert len(decoded.training) == 8
    used = db.execute("SELECT COUNT(*) FROM used_input").fetchone()[0]
    assert used == 8
    clock["now"] += 90000
    result = supply_module.supply(
        requests, reviewed, inbox, db, issuer, reviewer)
    assert result == {ident: "delivered"}, result
    raw = (inbox / (ident + ".training.json")).read_bytes()
    decode(raw, issuer.public_key(), row, clock["now"])
    assert db.execute(
        "SELECT COUNT(*) FROM used_input").fetchone()[0] == used


def test_visible_examples_paginates_past_inventory_cap(monkeypatch):
    # Audit #21: more than 4097 observed documents must not stop all
    # registration; the non-exposure inventory stays complete.
    from eva.cognition import independent_material
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE observed_documents"
               "(id INTEGER PRIMARY KEY, body TEXT)")
    body = canonical({"extension": ".json", "status": "complete",
                      "characters": 2})
    db.executemany("INSERT INTO observed_documents(body) VALUES (?)",
                   [(body,)] * 5000)

    class Store:
        pass
    store = Store()
    store.db = db
    monkeypatch.setattr(independent_material, "chunks",
                        lambda store, row: [])
    monkeypatch.setattr(independent_material, "evaluation_only",
                        lambda value: False)
    assert independent_material.visible_examples(store) == set()


def test_transient_review_problems_are_not_content_refusals():
    # Audit #5.
    from daily_supply_review import _is_transient_problem
    from daily_evaluation_supply import _transient_refusal
    assert _is_transient_problem("request_not_pending_or_identity_mismatch")
    assert not _is_transient_problem("exposure_not_clear")
    assert not _is_transient_problem("answer_diversity_insufficient")
    assert _transient_refusal({"last_problems": ["request_not_pending_or_identity_mismatch"]})
    assert not _transient_refusal(
        {"last_problems": ["request_not_pending_or_identity_mismatch",
                           "answer_diversity_insufficient"]})


def test_watch_stamp_notices_request_change(tmp_path):
    # Audit #6/#26.
    from daily_evaluation_supply import watch_stamp
    target = tmp_path / "evaluation-requests.json"
    target.write_text("{}", encoding="utf8")
    before = watch_stamp([target], [tmp_path])
    target.write_text('{"requests": [1]}', encoding="utf8")
    assert watch_stamp([target], [tmp_path]) != before
