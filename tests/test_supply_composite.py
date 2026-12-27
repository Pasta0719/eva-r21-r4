"""Two-step document material from the supply side.

A composite task combines two skills; until now only calculation
chains and spec/1 were actually supplied as two steps, so a declared
document composite mapped to one general kind and one inherited skill
reproduced it ("already able").  Document acts now chain with ``→``:
the first act's answer lines are the second act's only input, the
final answer is computed stage by stage by two independent
implementations, and a chain one act alone reproduces stays held
with that reason.  Independent evaluation criteria are unchanged,
no conclusion is handed over, and single tasks are not banned.
"""
import json

from eva.cognition import learning_flow as lf
from eva.cognition import session_prompt
from eva.cognition.criterion_general import (
    DOCUMENT_ACTS, _probe_worlds, chain_nondegenerate)
from eva.dsl import execute, node
from eva.kernel import canonical, digest
from eva.learning import Task, synthesize
from daily_evaluation_supply import (
    generate_domain, matching_reference, supply_reason)
from daily_material_author import reference, reference_triple
from test_composite_real import DECLARED, FakeStore
from test_general_evaluation import _policy, _row

CHAIN = "不足情報の特定→資料間の矛盾の特定"
CHAIN_REF = "general/1:missing+contradict"


def test_document_chain_maps_to_composite_reference():
    acceptance = session_prompt.criterion_acceptance(
        {"criterion": CHAIN, "operation": "組み合わせる",
         "input_type": "texts", "output_type": "texts"})
    assert acceptance["status"] == "criterion_triple_authorized"
    assert acceptance["canonical_criterion"] == CHAIN_REF
    assert reference_triple(CHAIN_REF) == (CHAIN, "texts", "texts")
    # Supply mirror derives the same kind under the existing grants.
    row = _row(CHAIN, "組み合わせる")
    assert matching_reference(_policy(), row) == CHAIN_REF
    assert supply_reason(row, policies=[_policy()]) == "no_approved_match"
    # Without the general grant it is a deployment gap, named as such.
    assert matching_reference(_policy(general=None), row) is None
    assert supply_reason(row, policies=[_policy(general=None)]) == \
        "supply_authorization_missing_general"
    # A chain with a research stage also needs the research grant.
    research_row = _row("資料ごとの条件値の抽出→不足情報の特定",
                        "組み合わせる")
    policy = _policy()
    del policy["research_authoring"]
    assert matching_reference(policy, research_row) is None
    assert matching_reference(_policy(), research_row) == \
        "general/1:extract+missing"


def test_degenerate_chain_held_with_reason_not_remapped():
    # Summarize then contradict is reproduced by contradict alone.
    task = {"criterion": "資料の要約（事実の網羅と根拠）→資料間の矛盾の特定",
            "operation": "組み合わせる",
            "input_type": "texts", "output_type": "texts"}
    acceptance = session_prompt.criterion_acceptance(task)
    assert acceptance["status"] == \
        "criterion_triple_outside_approved_references"
    assert acceptance["general_mapping"] == "composite_degenerate"
    assert "単体で再現" in acceptance["reason"]
    row = _row(task["criterion"], "組み合わせる")
    assert matching_reference(_policy(), row) is None


def test_learner_and_oracle_agree_on_every_valid_chain():
    valid = [(a, b) for a in DOCUMENT_ACTS for b in DOCUMENT_ACTS
             if a != b
             and DOCUMENT_ACTS[a][2] == DOCUMENT_ACTS[b][1]
             and chain_nondegenerate([a, b])]
    assert len(valid) >= 30
    for first, second in valid:
        ref = f"general/1:{first}+{second}"
        for world in _probe_worlds(first):
            # reference() itself cross-checks the learner mechanism
            # against the oracle stage by stage and raises on drift.
            answer = reference(world, ref)
            assert isinstance(answer, list) and answer


def test_representative_chains_generate_diverse_material(tmp_path):
    chains = [
        CHAIN,
        "不足情報の特定→条件を満たす対象の抽出と順序付け",
        "資料ごとの条件値の抽出→不足情報の特定",
        "資料間の条件一致・分岐の列挙→資料の要約（事実の網羅と根拠）",
        "資料の要約（事実の網羅と根拠）→不足情報の特定",
        "資料間の矛盾の特定→不足情報の特定",
    ]
    records = tmp_path / "records"
    policy = _policy(records)
    for criterion in chains:
        row = _row(criterion, "組み合わせる")
        ref = matching_reference(policy, row)
        assert ref and "+" in ref, criterion
        tmp = tmp_path / ref.replace("/", "_").replace(":", "_")
        tmp.mkdir()
        resolved = generate_domain(policy, row, records, tmp)
        seen = set()
        for split in ("training", "holdout", "replay"):
            data = json.loads(
                (tmp / resolved["records"][split]["file"]).read_text(encoding=chr(39)+chr(117)+chr(116)+chr(102)+chr(45)+chr(56)+chr(39)))
            assert len(data["inputs"]) == 8
            answers = [reference(value, ref) for value in data["inputs"]]
            # Not constant: at least three distinct final answers.
            assert len({canonical(a) for a in answers}) >= 3, criterion
            # One labelled entry stays inside the manifest bound.
            assert all(len(canonical(v).encode()) <= 1024
                       for v in data["inputs"])
            inputs = {canonical(v) for v in data["inputs"]}
            assert not seen & inputs
            seen |= inputs


def test_final_answer_not_decided_by_first_stage_alone(tmp_path):
    # Same first-stage answer shape, different final answers across
    # rows, and neither single act reproduces the chain on the
    # generated material.
    records = tmp_path / "records"
    policy = _policy(records)
    row = _row(CHAIN, "組み合わせる")
    tmp = tmp_path / "gen"
    tmp.mkdir()
    resolved = generate_domain(policy, row, records, tmp)
    inputs = json.loads(
        (tmp / resolved["records"]["training"]["file"]).read_text(encoding=chr(39)+chr(117)+chr(116)+chr(102)+chr(45)+chr(56)+chr(39)))["inputs"]
    chain = [reference(v, CHAIN_REF) for v in inputs]
    missing = [reference(v, "general/1:missing") for v in inputs]
    contradict = [reference(v, "general/1:contradict") for v in inputs]
    assert chain != missing and chain != contradict
    assert len({canonical(a) for a in chain}) >= 3


def test_candidates_and_draft_show_writable_form():
    candidates = lf.composite_candidates(FakeStore(), limit=12)
    writable = [c for c in candidates if c.get("criterion_form")]
    assert writable
    assert candidates[0].get("criterion_form")
    draft = lf.composite_draft(candidates)
    form = draft["learning_task"]["criterion"]
    assert "→" in form
    acceptance = session_prompt.criterion_acceptance(
        draft["learning_task"])
    assert acceptance["status"] == "criterion_triple_authorized"
    assert "+" in acceptance["canonical_criterion"]
    # The draft as written is a real composition, not returned.
    assert lf.composite_single_solvable(
        FakeStore(), draft["learning_task"], acceptance) is None
    guide = lf.composite_writing_guide(candidates)
    assert form in guide
    # Examples come from the presented candidates, not a fixed
    # example that steers every proposal to the same form.
    assert "既に持っている能力と同じ形" in guide


def test_declaration_only_still_returned_and_single_route_open():
    # The undeclared composite prose is held, not converted; with an
    # explicit plan/1 declaration it maps to the single kind it
    # declares and the return judgement still catches it.
    held = session_prompt.criterion_acceptance(DECLARED)
    assert held["status"] == \
        "criterion_triple_outside_approved_references"
    assert held["general_mapping"] == "undeclared"
    task = {**DECLARED, "criterion": "plan/1:missing",
            "output_type": "texts"}
    acceptance = session_prompt.criterion_acceptance(task)
    covered = lf.composite_single_solvable(FakeStore(), task,
                                           acceptance)
    assert covered and covered["declared_composite"] is True
    fb = lf.composite_return_feedback(
        FakeStore(), {"id": "a", "journal": []}, task, covered)
    # The example form is a presented candidate form, not fixed.
    assert "→" in fb["detail"]
    assert "single_reason" in fb["detail"]


def test_chain_material_is_learnable_with_skill_reuse(tmp_path):
    records = tmp_path / "records"
    policy = _policy(records)
    row = _row(CHAIN, "組み合わせる")
    tmp = tmp_path / "gen"
    tmp.mkdir()
    resolved = generate_domain(policy, row, records, tmp)
    data = {}
    for split in ("training", "holdout"):
        inputs = json.loads(
            (tmp / resolved["records"][split]["file"]).read_text(encoding=chr(39)+chr(117)+chr(116)+chr(102)+chr(45)+chr(56)+chr(39)))["inputs"]
        data[split] = [(v, reference(v, CHAIN_REF)) for v in inputs]
    task = Task("chain", CHAIN, "texts", "texts",
                data["training"], data["holdout"])
    skills = {
        "s1": {"input_type": "texts", "output_type": "texts",
               "ast": node("general_missing", "texts",
                           node("input", "texts"))},
        "s2": {"input_type": "texts", "output_type": "texts",
               "ast": node("research_compare", "texts",
                           node("input", "texts"))},
    }
    for strategy in ("compose", "reuse"):
        finalists, _attempts = synthesize(
            task, skills, strategy=strategy, budget=40)
        assert finalists and finalists[0]["train_score"] >= 0.999999, \
            strategy
        program = finalists[0]["program"]
        assert all(execute(program, x, skills)[0] == y
                   for x, y in data["holdout"]), strategy


def test_chain_draft_review_and_issue_end_to_end(tmp_path):
    """Draft -> reviewer check/sign -> issuance for a document chain,
    under the already-provisioned general/research grants."""
    import sqlite3

    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PublicKey)
    from cryptography.hazmat.primitives.serialization import (
        load_pem_private_key)

    from eva.cognition.daily_wire_exposure import FORMAT, literal
    from daily_evaluation_supply import emit
    from daily_supply_provision import provision
    from daily_supply_review import check_draft, list_drafts, sign_draft

    root = tmp_path / "EVA-Eval"
    provision(root)
    policy = json.loads((root / "issuer/policy-standing.json").read_text(encoding=chr(39)+chr(117)+chr(116)+chr(102)+chr(45)+chr(56)+chr(39)))
    row = _row(CHAIN_REF, "既存スキルを組み合わせる", "texts", "texts",
               criterion_original=CHAIN,
               paraphrase_mapped_from="criterion")
    profile = tmp_path / "profile"
    profile.mkdir()
    requests = profile / "evaluation-requests.json"
    requests.write_text(canonical(
        {"format": "eva-evaluation-requests/1", "requests": [row]}),
        encoding="utf8")
    exposure = {"format": FORMAT, "identity": row["identity"],
                "requests": [row["id"]], "calls": 2, "head": digest("ok"),
                "literal_fields": [literal("previous")], "seen": [],
                "typed_capture": "bounded-atoms/1"}
    (profile / "evaluation-exposure.json").write_text(
        canonical(exposure), encoding="utf8")
    ledger = sqlite3.connect(root / "issuer/ledger.sqlite")
    ledger.executescript(
        "CREATE TABLE issuance(request TEXT PRIMARY KEY,"
        "item TEXT UNIQUE,payload TEXT);"
        "CREATE TABLE reserved(input TEXT PRIMARY KEY);")
    issuer = load_pem_private_key(
        (root / "issuer/issuer.pem").read_bytes(), password=None)
    domains = [(policy, root / "issuer/records")]
    result = emit(requests, root / "issuer/pool", root / "inbox", ledger,
                  issuer, review_queue=root / "issuer/review-queue.json",
                  generated_domains=domains,
                  draft_dir=root / "reviewer/drafts")
    assert result == {"new_issuance": 0, "waiting_for_qualified_material": 1}
    listed = list_drafts(root)
    assert listed == [(row["id"], "pending", CHAIN_REF, [])]
    envelope = json.loads(
        (root / "reviewer/drafts" / (row["id"] + ".draft.json")).read_text(encoding=chr(39)+chr(117)+chr(116)+chr(102)+chr(45)+chr(56)+chr(39)))
    for split in ("training", "holdout"):
        rows = envelope["draft"]["material"][split]["rows"]
        assert len(rows) == 8
        assert all(answer == reference(value, CHAIN_REF)
                   for value, answer in rows)
        assert len({canonical(answer) for _value, answer in rows}) >= 3
    assert check_draft(envelope, row["id"]) == []
    sign_draft(root, row["id"],
               input_fn=lambda prompt: f"APPROVE {row['id'][:8]}",
               out=lambda line: None)
    reviewer_pub = (root / "public/reviewer.pub.hex").read_text(encoding=chr(39)+chr(117)+chr(116)+chr(102)+chr(45)+chr(56)+chr(39)).strip()
    result = emit(requests, root / "issuer/pool", root / "inbox", ledger,
                  issuer, reviewed_dir=root / "reviewer/reviewed",
                  reviewer=Ed25519PublicKey.from_public_bytes(
                      bytes.fromhex(reviewer_pub)),
                  generated_domains=domains,
                  draft_dir=root / "reviewer/drafts")
    assert result == {"new_issuance": 1, "waiting_for_qualified_material": 0}
    assert (root / "inbox" / (row["id"] + ".evidence.json")).is_file()
    ledger.close()
