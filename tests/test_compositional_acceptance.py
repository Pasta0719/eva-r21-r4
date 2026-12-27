"""Compositional acceptance: breadth without relaxing evaluation criteria.

A criterion may chain base kinds whose types line up ("A→B", at most 4
steps) plus parameterized numeric steps.  Acceptance still requires the
exact canonical criterion, a dual-implementation oracle per step, and a
standing policy that explicitly authorizes composition; degenerate or
overflowing chains stay outside.
"""
import json
import os

from eva.cognition import session_prompt
from eva.kernel import canonical, digest
from daily_evaluation_supply import (
    FULL_COMPOSITION, OUTSIDE_TRIPLE, composition_drift, generate_domain,
    matching_reference, supply_reason, validate_standing_policy)
from daily_material_author import (
    REFERENCES, parse_triple, reference, reference_triple)
from daily_supply_provision import provision


def _policy(records=None, composition=FULL_COMPOSITION, references=None):
    policy = dict(format="eva-generated-domain/1",
                  references=list(REFERENCES) if references is None
                  else references,
                  context="typed evidence",
                  metric="existing-protected-lab/1",
                  generation="bounded-disjoint/1",
                  scope="standing-domain/1",
                  exposure_inventory="stopped-wire/1",
                  basis="separate evidence", banks={})
    if composition is not None:
        policy["composition"] = dict(composition)
    if records is not None:
        records.mkdir(parents=True, exist_ok=True)
        banks = {}
        for split in ("training", "holdout", "replay"):
            value = dict(split=split, seed=os.urandom(32).hex(),
                         origin=split + "-independent-bank")
            (records / (split + ".json")).write_text(
                canonical(value), encoding="utf8")
            banks[split] = dict(file=split + ".json", sha256=digest(value))
        policy["banks"] = banks
    return policy


def _row(criterion, source, target):
    return dict(id=digest(["request", criterion]), identity="owner",
                sources=[digest("unknown source")],
                task=dict(dataset="unknown-study", criterion=criterion,
                          operation="初めて見る言い回し",
                          input_type=source, output_type=target),
                status="pending_independent_material")


def test_composition_grammar_accepts_type_chained_kinds():
    cases = [
        ("各要素の絶対値→数列の合計", "nums", "num"),
        ("文字列リストの連結→空白を含む文字数", "texts", "num"),
        ("rootの隣接ノードを格納順に列挙→要素小文字化→文字数合計",
         "graph", "num"),
        ("数列の合計→3倍→100を加える", "nums", "num"),
        ("絶対値→50000より大きい判定", "num", "bool"),
        ("3倍", "num", "num"),
        ("-250を加える", "num", "num"),
        ("各文字列の文字数→最大値→2倍", "texts", "num"),
    ]
    for criterion, source, target in cases:
        ref = parse_triple(criterion, source, target)
        assert ref is not None and ref.startswith("compose/1:"), criterion
        assert reference_triple(ref) == (criterion, source, target)


def test_composition_answers_match_plain_meaning():
    ref = parse_triple("各要素の絶対値→数列の合計", "nums", "num")
    assert reference([-12345, 23456, -34567], ref) == 12345 + 23456 + 34567
    ref = parse_triple("文字列リストの連結→空白除去と小文字化",
                       "texts", "text")
    assert reference(["AbC-123", "Z9x8"], ref) == "abc-123z9x8"
    ref = parse_triple("数列の合計→3倍→100を加える", "nums", "num")
    assert reference([11111, -22222], ref) == (11111 - 22222) * 3 + 100


def test_degenerate_and_malformed_chains_stay_outside():
    outside = [
        ("二乗→二乗", "num", "num"),               # overflow on generated inputs
        ("数列の逆順→数列の逆順", "nums", "nums"),  # identity, adjacent repeat
        ("空白区切りの文字列リスト→文字列リストの要素数", "text", "num"),
        ("999999より大きい判定", "num", "bool"),    # constant on generated inputs
        ("絶対値の二乗", "num", "num"),             # not the canonical form
        ("絶対値→数列の合計", "num", "num"),        # type mismatch in chain
        ("絶対値→二乗→符号反転→二倍→3倍", "num", "num"),  # over 4 steps
        ("13倍", "num", "num"),                    # parameter out of range
        ("未知の操作→二倍", "num", "num"),
    ]
    for criterion, source, target in outside:
        assert parse_triple(criterion, source, target) is None, criterion


def test_matching_requires_explicit_policy_composition():
    row = _row("各要素の絶対値→数列の合計", "nums", "num")
    assert matching_reference(_policy(), row) == \
        "compose/1:absolute-list/1+sum/1"
    # No composition field: enumerated kinds only, composite held.
    assert matching_reference(_policy(composition=None), row) is None
    # Depth cap and step authorization are honoured.
    deep = _row("各要素の絶対値→数列の合計→3倍", "nums", "num")
    capped = _policy(composition={"max_steps": 2, "parameterized": True})
    assert matching_reference(capped, deep) is None
    no_param = _policy(composition={"max_steps": 4, "parameterized": False})
    assert matching_reference(no_param, deep) is None
    subset = _policy(references=["absolute-list/1"])
    assert matching_reference(subset, row) is None
    # Base kinds still match exactly as before.
    base = _row("絶対値", "num", "num")
    assert matching_reference(_policy(composition=None), base) == "absolute/1"


def test_supply_reason_distinguishes_composition_authorization():
    row = _row("各要素の絶対値→数列の合計", "nums", "num")
    assert supply_reason(row, policies=[_policy()]) == "no_approved_match"
    assert supply_reason(row, policies=[_policy(composition=None)]) == \
        "supply_authorization_missing_references"
    outside = _row("論述の質", "text", "text")  # taste-only: the only outside hold
    assert supply_reason(outside, policies=[_policy()]) == OUTSIDE_TRIPLE


def test_generated_supply_covers_composite(tmp_path):
    records = tmp_path / "records"
    policy = _policy(records)
    assert validate_standing_policy(policy, records) == []
    row = _row("各要素の絶対値→数列の合計→3倍", "nums", "num")
    out = tmp_path / "out"
    out.mkdir()
    resolved = generate_domain(policy, row, records, out)
    assert resolved["reference"] == "compose/1:absolute-list/1+sum/1+scale:3"
    assert (resolved["criterion"], resolved["input_type"],
            resolved["output_type"]) == \
        ("各要素の絶対値→数列の合計→3倍", "nums", "num")
    for split in ("training", "holdout", "replay"):
        generated = json.loads(
            (out / f"generated-{split}.json").read_text(encoding="utf8"))
        answers = {reference(value, resolved["reference"])
                   for value in generated["inputs"]}
        assert len(answers) >= 2  # material is not constant


def test_policy_composition_shape_is_validated(tmp_path):
    records = tmp_path / "records"
    for bad in ({"max_steps": 9, "parameterized": True},
                {"max_steps": 4},
                {"max_steps": 4, "parameterized": True, "extra": 1},
                "yes"):
        policy = _policy(records, composition=None)
        policy["composition"] = bad
        assert "policy_composition" in validate_standing_policy(
            policy, records)


def test_provision_sync_authorizes_composition(tmp_path):
    root = tmp_path / "EVA-Eval"
    report = provision(root, references=["absolute/1"])
    # Even a subset provision carries the composition grammar; steps are
    # still limited to authorized references at matching time.
    assert report["composition"] == FULL_COMPOSITION
    assert report["composition_drift"] is False
    policy_path = root / "issuer/policy-standing.json"
    policy = json.loads(policy_path.read_text())
    del policy["composition"]
    policy["references"] = sorted(REFERENCES)
    policy_path.write_text(canonical(policy), encoding="utf8")
    assert composition_drift(policy) is True
    synced = provision(root, sync_references=True)
    assert synced["policy_synced"] is True
    assert synced["composition"] == FULL_COMPOSITION
    assert synced["composition_drift"] is False


def test_learner_feedback_mirrors_grammar():
    for criterion, source, target in [
            ("各要素の絶対値→数列の合計", "nums", "num"),
            ("3倍", "num", "num"),
            ("正数個数", "nums", "num")]:
        task = dict(criterion=criterion, input_type=source,
                    output_type=target)
        assert session_prompt.criterion_acceptance(task)["status"] == \
            "criterion_triple_authorized", criterion
    task = dict(criterion="絶対値の二乗", input_type="num",
                output_type="num")
    # Non-taste wording outside the catalogue with no declaration is
    # held with the reason, not silently converted to a neighbouring
    # kind; declaring the composition maps it in its own structure.
    held = session_prompt.criterion_acceptance(task)
    assert held["status"] == \
        "criterion_triple_outside_approved_references"
    assert held["general_mapping"] == "undeclared"
    declared = dict(criterion="絶対値→二乗", input_type="num",
                    output_type="num")
    assert session_prompt.criterion_acceptance(declared)["status"] == \
        "criterion_triple_authorized"
    assert "→" in session_prompt.PREPARE_LEARNING_GUIDE
    assert "64種" in session_prompt.SUPPLY_GUIDE


def test_composite_draft_review_and_issue_end_to_end(tmp_path):
    """Composite request: draft -> reviewer check/sign -> issuance."""
    import sqlite3

    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PrivateKey, Ed25519PublicKey)
    from cryptography.hazmat.primitives.serialization import (
        load_pem_private_key)

    from eva.cognition.daily_wire_exposure import FORMAT, literal
    from daily_evaluation_supply import emit
    from daily_supply_review import check_draft, list_drafts, sign_draft

    root = tmp_path / "EVA-Eval"
    provision(root)
    policy = json.loads((root / "issuer/policy-standing.json").read_text())
    row = _row("各要素の絶対値→数列の合計→3倍", "nums", "num")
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
    assert listed == [(row["id"], "pending",
                       "compose/1:absolute-list/1+sum/1+scale:3", [])]
    envelope = json.loads(
        (root / "reviewer/drafts" / (row["id"] + ".draft.json")).read_text())
    assert check_draft(envelope, row["id"]) == []
    sign_draft(root, row["id"],
               input_fn=lambda prompt: f"APPROVE {row['id'][:8]}",
               out=lambda line: None)
    reviewer_pub = (root / "public/reviewer.pub.hex").read_text().strip()
    result = emit(requests, root / "issuer/pool", root / "inbox", ledger,
                  issuer, reviewed_dir=root / "reviewer/reviewed",
                  reviewer=Ed25519PublicKey.from_public_bytes(
                      bytes.fromhex(reviewer_pub)),
                  generated_domains=domains,
                  draft_dir=root / "reviewer/drafts")
    assert result == {"new_issuance": 1, "waiting_for_qualified_material": 0}
    assert (root / "inbox" / (row["id"] + ".evidence.json")).is_file()
    ledger.close()
