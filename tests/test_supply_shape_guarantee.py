"""Supply-side world-shape guarantee for document chains.

Acceptance (chain_nondegenerate) passes a chain whose probe answers
take two distinct values, while supply must reach the diversity
standard (answers_diverse: three distinct answers, at most six of
eight rows) on every split.  When the generated world only rotated
through a few fixed shapes with fresh tokens, a later stage that
crushes tokens into verdicts/counts (compare, missing, dialogue,
table, ...) answered with at most two distinct values however the
tokens varied, the repair loop resampled the same shapes, and
generation died as input_generation_exhausted (measured before the
fix: 7 of 157 accepted two-step chains, 186 of the then-counted
1476 accepted three-step chains (1466 under the corrected
repeated-act alignment in chain_nondegenerate), and the
seven-step chain
claims+missing+compare+extract+missing+compare+dialogue).

The supply worlds now draw their structural shape from the bank
stream (entity/attribute/document counts, presence, conflict and
agreement patterns, shared versus distinct values, graph shape,
reachability, vote distribution), so token-crushing stages still
have distinct answers to reach.  No accepted chain is returned
before acceptance.

The shape draw left 34 chains (1 two-step, 33 three-step) whose
final answer is intrinsically two-valued under the current act
output forms -- e.g. infer emits only derived lines or its
sentinel, and compare on derived lines can only answer
[根拠=分岐, 帰結=分岐] or 判定なし, because the root premise of a
derivation never carries 根拠 and a leaf conclusion never carries
帰結, so 一致 is unreachable.  No world shape can create a third
answer there.  Those chains are recognised by measurement, not by
list: chain_two_valued() exhausts a rich shape probe (every
structural dimension the first act reads, enumerated
deterministically rather than drawn by the supply generator, plus
token-identity, token-order and label-rotation passes) and calls a
chain two-valued only when the whole probe reaches exactly two
answers.  A chain whose third answer merely needs a shape the
generator draws poorly is found by the probe and keeps the
three-answer standard.  For a measured two-valued chain,
answers_diverse -- the one predicate supply generation repairs
against and auto-review accepts by -- requires both values with
the minority in at least two of eight rows, the same majority
bound as the three-answer standard, so a constant guess still
cannot pass the unseen split and a 7/1 split still fails.

The full enumeration is opt-in (EVA_SUPPLY_ENUMERATION=1) because it
generates material for every accepted two-, three- and four-step
chain (168 / 1709 / 16081 accepted; the two- and three-step
counts rose when acceptance stopped judging degeneracy on four
probe worlds alone and started consulting the rich shape space --
the criterion is unchanged, chains a single act only appeared to
reproduce on four worlds are now recognised);
the representative chains below run in the normal suite.
"""
import itertools
import json
import os
from pathlib import Path

import pytest

from eva.cognition.criterion_general import (
    DOCUMENT_ACTS, chain_nondegenerate, chain_reachable_answers,
    chain_two_valued)
from eva.cognition.daily_wire_exposure import typed_atoms
from eva.kernel import canonical, digest
from daily_evaluation_supply import (
    FULL_COMPOSITION, FULL_GENERAL, FULL_PARAPHRASE, FULL_RESEARCH,
    FULL_SPEC, generate_domain, matching_reference)
from daily_material_author import REFERENCES, answers_diverse, reference

SEVEN_STEP = ["claims", "missing", "compare", "extract", "missing",
              "compare", "dialogue"]

# Representative accepted chains whose final stages crush planted
# tokens into verdicts/counts -- the shape that used to exhaust
# generation -- plus research-first and text-first chains.
REPRESENTATIVE = [
    SEVEN_STEP,
    # Single acts whose answer carries most of the world: the
    # labelled entry bound, not the input bound, is what bites.
    ["claims"],
    ["summarize"],
    ["missing", "compare"],
    ["missing", "dialogue"],
    ["extract", "dialogue"],
    ["compare", "dialogue"],
    ["claims", "compare"],
    ["contradict", "compare"],
    ["table", "compare"],
    ["dialogue", "compare"],
    ["record", "compare"],
    ["state_action", "table"],
    ["procedure_record", "compare"],
    ["claims", "missing", "compare"],
    ["extract", "missing", "compare"],
    ["compare", "extract", "missing"],
    ["explain", "missing"],
    ["summarize", "compare"],
    ["choose", "table"],
    ["explain", "dialogue"],
    # Intrinsically two-valued chains: no shape reaches a third
    # answer, so both values with minority >= 2 is the standard.
    ["infer", "compare"],
    ["plan", "table", "compare"],
    ["select", "table", "missing"],
    ["state_action", "compare", "table"],
    ["extract", "contradict", "compare"],
    # Four- to six-stage chains (accepted; generation measured
    # 2026-12-28 on a stratified sample of 38 chains per length for
    # lengths 4, 5 and 6 with no failures -- the full enumeration below
    # covers length 4 opt-in, lengths 5-7 remain sample-verified).
    ["claims", "missing", "compare", "dialogue"],
    ["extract", "missing", "compare", "table"],
    ["summarize", "contradict", "missing", "compare"],
    ["claims", "missing", "compare", "extract", "dialogue"],
    ["infer", "missing", "compare", "extract", "table"],
    ["claims", "missing", "compare", "extract", "missing", "dialogue"],
    ["explain", "missing", "compare", "extract", "missing", "compare"],
    # Four-step chains that exhausted generation in the full
    # enumeration (2026-12-28): the first act's output count never
    # took the small values (procedure always planted 3-5 steps,
    # select almost always selected one entity), and the large
    # counts that would have answered differently outgrew the
    # 1024-byte labelled-entry bound once extract+claims expanded
    # every label, leaving one reachable answer inside the bound.
    # The supply shape draws now cover one/two-entity worlds, the
    # undecidable procedure shape, a planted selected count from
    # none to all, and one-document worlds.
    ["procedure", "state_action", "missing", "compare"],
    ["procedure", "state_action", "extract", "claims"],
    ["procedure", "procedure_record", "extract", "claims"],
    ["select", "claims", "extract", "contradict"],
    ["select", "state_action", "extract", "claims"],
    ["select", "state_action", "extract", "missing"],
    ["select", "procedure_record", "extract", "claims"],
    ["select", "record", "extract", "contradict"],
    # Remaining four-step failures from the same enumeration: the
    # research-chain world never reported nothing, so the sentinel
    # answer (判定なし) a final compare needed was unreachable, and
    # record values were never shared across attributes per entity,
    # so extract+contradict+compare could practically never agree.
    ["record", "extract", "contradict", "compare"],
    ["extract", "summarize", "state_action", "compare"],
    ["extract", "select", "claims", "compare"],
    ["extract", "select", "record", "compare"],
    ["extract", "select", "summarize", "compare"],
    ["extract", "select", "state_action", "compare"],
    ["extract", "select", "dialogue", "compare"],
    ["extract", "select", "procedure_record", "compare"],
]


def _policy(records):
    """Standing policy with fixed bank seeds (deterministic rows)."""
    records.mkdir(parents=True, exist_ok=True)
    banks = {}
    for index, split in enumerate(("training", "holdout", "replay")):
        value = dict(split=split, seed=(bytes([index + 1]) * 32).hex(),
                     origin=split + "-independent-bank")
        (records / (split + ".json")).write_text(
            canonical(value), encoding="utf8")
        banks[split] = dict(file=split + ".json", sha256=digest(value))
    return dict(format="eva-generated-domain/1",
                references=list(REFERENCES),
                composition=dict(FULL_COMPOSITION),
                paraphrase=dict(FULL_PARAPHRASE),
                spec_authoring=dict(FULL_SPEC),
                research_authoring=dict(FULL_RESEARCH),
                general_authoring=dict(FULL_GENERAL),
                context="typed evidence",
                metric="existing-protected-lab/1",
                generation="bounded-disjoint/1",
                scope="standing-domain/1",
                exposure_inventory="stopped-wire/1",
                basis="separate evidence", banks=banks)


def _row(ref):
    return dict(id=digest(["request", ref]), identity="owner",
                sources=[digest("unknown source")],
                task=dict(dataset="unknown-study", criterion=ref,
                          operation="組み合わせる",
                          input_type="texts", output_type="texts"),
                status="pending_independent_material")


def _generate(acts, policy, records, root):
    """Generate one chain and assert the supply guarantee on it."""
    ref = "general/1:" + "+".join(acts)
    if len(acts) > 1:
        assert chain_nondegenerate(acts), ref
    row = _row(ref)
    assert matching_reference(policy, row) == ref
    tmp = Path(root) / ref.replace("/", "_").replace(":", "_")
    tmp.mkdir(parents=True)
    resolved = generate_domain(policy, row, records, tmp)
    for split in ("training", "holdout", "replay"):
        data = json.loads(
            (tmp / resolved["records"][split]["file"])
            .read_text(encoding="utf8"))
        assert len(data["inputs"]) == 8
        # One labelled entry -- input and expected answer together
        # -- stays inside the manifest bound the parser enforces.
        assert all(len(canonical(
            [value, reference(value, ref)]).encode()) <= 1024
            for value in data["inputs"]), ref
        # Exposure atoms stay disjoint across rows of a split.
        seen = set()
        for value in data["inputs"]:
            atoms = typed_atoms(value)
            assert not seen & atoms, ref
            seen |= atoms
        answers = [repr(reference(value, ref))
                   for value in data["inputs"]]
        # The diversity standard: three distinct answers, no answer
        # taking more than six of eight rows -- or, for a chain the
        # rich shape probe measures as two-valued, both values with
        # the minority in at least two rows.
        assert answers_diverse(ref, answers), (ref, split, answers)
        if len(set(answers)) == 2:
            # A two-answer split passes only for a measured
            # two-valued chain, with minority at least two.
            counts = sorted(answers.count(answer)
                            for answer in set(answers))
            assert chain_two_valued(acts) and counts[0] >= 2, \
                (ref, split, answers)
    return resolved


def test_representative_chains_generate_diverse_material(tmp_path):
    records = tmp_path / "records"
    policy = _policy(records)
    for acts in REPRESENTATIVE:
        _generate(acts, policy, records, tmp_path)


def test_seven_step_chain_generates(tmp_path):
    records = tmp_path / "records"
    policy = _policy(records)
    _generate(SEVEN_STEP, policy, records, tmp_path)


def test_generation_is_deterministic(tmp_path):
    records = tmp_path / "records"
    policy = _policy(records)
    first = _generate(SEVEN_STEP, policy, records, tmp_path / "a")
    second = _generate(SEVEN_STEP, policy, records, tmp_path / "b")
    assert first["records"] == second["records"]


def _accepted_chains(length):
    return [list(chain)
            for chain in itertools.product(DOCUMENT_ACTS,
                                           repeat=length)
            if all(a != b for a, b in zip(chain, chain[1:]))
            and all(DOCUMENT_ACTS[a][2] == DOCUMENT_ACTS[b][1]
                    for a, b in zip(chain, chain[1:]))
            and chain_nondegenerate(list(chain))]


@pytest.mark.skipif(os.environ.get("EVA_SUPPLY_ENUMERATION") != "1",
                    reason="full chain enumeration is opt-in: "
                           "EVA_SUPPLY_ENUMERATION=1")
@pytest.mark.parametrize("length,expected", [(2, 168), (3, 1709), (4, 16081)])
def test_every_accepted_chain_generates(tmp_path, length, expected):
    chains = _accepted_chains(length)
    assert len(chains) == expected
    records = tmp_path / "records"
    policy = _policy(records)
    failures = []
    for acts in chains:
        try:
            _generate(acts, policy, records, tmp_path)
        except Exception as exc:  # collect every failure, not just one
            failures.append(("+".join(acts),
                             f"{type(exc).__name__}:{exc}"))
    assert not failures, failures


def test_two_valued_chains_judged_by_both_values_minority_two():
    # Measured two-valued: exactly two reachable answers over the
    # whole rich shape probe.
    assert chain_two_valued(["infer", "compare"])
    assert len(chain_reachable_answers(["infer", "compare"],
                                       limit=99)) == 2
    ref = "general/1:infer+compare"
    both = ["a"] * 6 + ["b"] * 2
    assert answers_diverse(ref, both)
    assert answers_diverse(ref, ["a"] * 4 + ["b"] * 4)
    # A 7/1 or constant split still fails: a constant guess must
    # not pass the unseen split.
    assert not answers_diverse(ref, ["a"] * 7 + ["b"])
    assert not answers_diverse(ref, ["a"] * 8)
    # Three distinct answers still pass by the ordinary standard.
    assert answers_diverse(ref, ["a"] * 6 + ["b", "c"])


def test_chain_with_reachable_third_answer_keeps_three_standard():
    # missing+compare reaches a third answer under other shapes,
    # and verify+claims carries a planted token into its answer, so
    # fresh token identities alone give more answers.  Neither is
    # two-valued, and a two-answer split does not pass for them
    # however balanced it is.
    for acts in (["missing", "compare"], ["verify", "claims"],
                 ["infer", "claims", "compare"]):
        assert not chain_two_valued(acts), acts
        ref = "general/1:" + "+".join(acts)
        assert not answers_diverse(ref, ["a"] * 4 + ["b"] * 4), acts
        assert answers_diverse(ref, ["a"] * 6 + ["b", "c"]), acts


def test_repeated_act_comparison_rows_stay_aligned():
    # A repeated act used to append its single-act answer once per
    # occurrence, so the composite answers were compared against
    # world0, world0, world1, world1 and ten three-step chains
    # passed acceptance although one act reproduces each of them
    # on the aligned probe worlds.  Acceptance now also consults
    # the rich shape space (the same worlds two-valuedness is
    # measured on): the five select-first chains genuinely differ
    # from every single act there, so they are nondegenerate --
    # the criterion is unchanged, only the evidence is no longer
    # limited to four probe worlds.  The other five stay
    # degenerate on every rich world too.
    for acts in (["contradict", "claims", "contradict"],
                 ["contradict", "summarize", "contradict"],
                 ["record", "claims", "record"],
                 ["record", "summarize", "record"],
                 ["summarize", "claims", "summarize"]):
        assert not chain_nondegenerate(acts), acts
    for acts in (["select", "claims", "select"],
                 ["select", "dialogue", "select"],
                 ["select", "procedure_record", "select"],
                 ["select", "record", "select"],
                 ["select", "summarize", "select"]):
        assert chain_nondegenerate(acts), acts
    # A repeated act is not itself degenerate: this chain still
    # differs from every single act on the aligned worlds.
    assert chain_nondegenerate(
        ["claims", "missing", "compare", "extract", "missing",
         "dialogue"])
