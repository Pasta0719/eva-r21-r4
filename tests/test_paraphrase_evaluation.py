"""Paraphrase evaluation: free wording mapped to canonical kinds.

A free-text criterion is evaluable only when the deterministic synonym
mapper resolves it, without ambiguity, onto a semantic kind (or type-
chained composition) whose answer the independent side computes with its
dual-implementation oracle.  The standing policy must explicitly
authorize the mapper; ambiguous, negated, or unmapped wording stays
outside and is held with its reason.  No criterion is relaxed: exposure
screening, reviewer signature, key separation, and single use all stay.
"""
import json
import os

from eva.cognition import session_prompt
from eva.cognition.criterion_paraphrase import (
    SYNONYMS, canonicalize_criterion)
from eva.kernel import canonical, digest
from daily_evaluation_supply import (
    FULL_COMPOSITION, FULL_PARAPHRASE, OUTSIDE_TRIPLE, matching_reference,
    paraphrase_drift, row_canonical_criterion, supply_reason,
    validate_standing_policy)
from daily_material_author import REFERENCES
from daily_supply_provision import provision

TRIPLES = session_prompt.AUTHORIZED_CRITERION_TRIPLES


def _policy(records=None, paraphrase=FULL_PARAPHRASE):
    policy = dict(format="eva-generated-domain/1",
                  references=list(REFERENCES),
                  composition=dict(FULL_COMPOSITION),
                  context="typed evidence",
                  metric="existing-protected-lab/1",
                  generation="bounded-disjoint/1",
                  scope="standing-domain/1",
                  exposure_inventory="stopped-wire/1",
                  basis="separate evidence", banks={})
    if paraphrase is not None:
        policy["paraphrase"] = dict(paraphrase)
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


def _row(criterion, source, target, operation="初めて見る言い回し", **extra):
    return dict(id=digest(["request", criterion, source, target]),
                identity="owner",
                sources=[digest("unknown source")],
                task=dict(dataset="unknown-study", criterion=criterion,
                          operation=operation,
                          input_type=source, output_type=target, **extra),
                status="pending_independent_material")


def test_every_synonym_maps_to_its_canonical_kind():
    assert set(SYNONYMS) == {criterion for criterion, _s, _t in TRIPLES}
    for criterion, source, target in TRIPLES:
        for form in SYNONYMS[criterion]:
            mapped, _status = canonicalize_criterion(
                form, source, target, TRIPLES)
            assert mapped == criterion, (form, criterion, mapped)


def test_free_wording_maps_unambiguously():
    cases = [
        ("入力された数列の合計を求める", "nums", "num", "数列の合計"),
        ("文字列の長さ", "text", "num", "空白を含む文字数"),
        ("各要素の絶対値を取ってから全部足す", "nums", "num",
         "各要素の絶対値→数列の合計"),
        ("絶対値を取ってから二倍にする", "num", "num", "絶対値→二倍"),
        ("3を掛ける", "num", "num", "3倍"),
        ("五を足す", "num", "num", "5を加える"),
        ("10を超えるかどうか", "num", "bool", "10より大きい判定"),
        ("数列を小さい順に並べる", "nums", "nums", "数列の昇順整列"),
        ("小文字化して空白で分割", "text", "texts",
         "小文字化後の空白区切りリスト"),
    ]
    for wording, source, target, expected in cases:
        mapped, status = canonicalize_criterion(
            wording, source, target, TRIPLES)
        assert (mapped, status) == (expected, "mapped"), wording


def test_ambiguous_negated_and_unmapped_stay_outside():
    # Type mismatch: 合計 of texts is not 数列の合計.
    assert canonicalize_criterion("合計", "texts", "num", TRIPLES) == \
        (None, "unmapped")
    # Negation never maps.
    assert canonicalize_criterion(
        "最大値ではないもの", "nums", "num", TRIPLES)[0] is None
    # A genuinely new meaning has no oracle and stays outside.
    assert canonicalize_criterion(
        "偶数かどうか", "num", "bool", TRIPLES) == (None, "unmapped")
    # Substring inside a longer different task does not map.
    assert canonicalize_criterion(
        "合計と平均の差", "nums", "num", TRIPLES)[0] is None


def test_learner_feedback_reports_canonical_form():
    result = session_prompt.criterion_acceptance(
        {"criterion": "入力された数列の合計を求める",
         "operation": "合計する", "input_type": "nums", "output_type": "num"})
    assert result["status"] == "criterion_triple_authorized"
    assert result["canonical_criterion"] == "数列の合計"
    assert result["mapped_from"] == "criterion"
    # Operation wording carries the spec when the criterion does not.
    result = session_prompt.criterion_acceptance(
        {"criterion": "よく分からない不足", "operation": "絶対値を取る",
         "input_type": "num", "output_type": "num"})
    assert result["canonical_criterion"] == "絶対値"
    assert result["mapped_from"] == "operation"
    # A genuinely new meaning is no longer outside: it is extracted
    # into an authored spec (see test_spec_authoring.py).
    result = session_prompt.criterion_acceptance(
        {"criterion": "偶数かどうか", "operation": "偶数判定",
         "input_type": "num", "output_type": "bool"})
    assert result["status"] == "criterion_triple_authorized"
    assert result["canonical_criterion"] == "spec/1:num>bool:eq(mod(x,2),0)"
    assert result["spec_mapping"] == "extracted"
    assert "言い換え" in session_prompt.PREPARE_LEARNING_GUIDE


def test_matching_requires_explicit_policy_paraphrase():
    row = _row("数列の合計", "nums", "num",
               criterion_original="入力された数列の合計を求める",
               paraphrase_mapped_from="criterion")
    assert matching_reference(_policy(), row) == "sum/1"
    assert matching_reference(_policy(paraphrase=None), row) is None
    assert supply_reason(row, policies=[_policy()]) == "no_approved_match"
    assert supply_reason(row, policies=[_policy(paraphrase=None)]) == \
        "supply_authorization_missing_paraphrase"
    # Legacy row: criterion itself is free wording.
    legacy = _row("入力された数列の合計を求める", "nums", "num")
    assert matching_reference(_policy(), legacy) == "sum/1"
    assert matching_reference(_policy(paraphrase=None), legacy) is None
    # Exact canonical wording needs no paraphrase authorization.
    exact = _row("数列の合計", "nums", "num")
    assert matching_reference(_policy(paraphrase=None), exact) == "sum/1"
    # A canonical string the mapper does not reproduce is not trusted.
    forged = _row("最大値", "nums", "num",
                  criterion_original="入力された数列の合計を求める",
                  paraphrase_mapped_from="criterion")
    assert row_canonical_criterion(forged) == (None, True)
    assert matching_reference(_policy(), forged) is None


def test_policy_paraphrase_shape_is_validated(tmp_path):
    records = tmp_path / "records"
    assert validate_standing_policy(_policy(records), records) == []
    for bad in ({"mapper": "other/1", "version": 1},
                {"mapper": "deterministic-synonym/1", "version": 2},
                "yes"):
        policy = _policy(records, paraphrase=None)
        policy["paraphrase"] = bad
        assert "policy_paraphrase" in validate_standing_policy(
            policy, records)


def test_provision_authorize_paraphrase_is_explicit(tmp_path):
    root = tmp_path / "EVA-Eval"
    report = provision(root)
    assert report["paraphrase"] == FULL_PARAPHRASE
    assert report["paraphrase_drift"] is False
    policy_path = root / "issuer/policy-standing.json"
    policy = json.loads(policy_path.read_text())
    del policy["paraphrase"]
    policy_path.write_text(canonical(policy), encoding="utf8")
    assert paraphrase_drift(policy) is True
    # Syncing references alone does not silently authorize paraphrase.
    synced = provision(root, sync_references=True)
    assert synced["paraphrase_drift"] is True
    authorized = provision(root, authorize_paraphrase=True)
    assert authorized["paraphrase"] == FULL_PARAPHRASE
    assert authorized["paraphrase_drift"] is False


def test_paraphrase_draft_review_and_issue_end_to_end(tmp_path):
    """Free wording: draft -> reviewer check/sign -> issuance."""
    import sqlite3

    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PublicKey)
    from cryptography.hazmat.primitives.serialization import (
        load_pem_private_key)

    from eva.cognition.daily_wire_exposure import FORMAT, literal
    from daily_evaluation_supply import emit
    from daily_supply_review import check_draft, list_drafts, sign_draft

    root = tmp_path / "EVA-Eval"
    provision(root)
    policy = json.loads((root / "issuer/policy-standing.json").read_text())
    row = _row("各要素の絶対値→数列の合計", "nums", "num",
               criterion_original="各要素の絶対値を取ってから全部足す",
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
    assert listed == [(row["id"], "pending",
                       "compose/1:absolute-list/1+sum/1", [])]
    envelope = json.loads(
        (root / "reviewer/drafts" / (row["id"] + ".draft.json")).read_text())
    assert envelope["paraphrase"]["original_criterion"] == \
        "各要素の絶対値を取ってから全部足す"
    assert envelope["paraphrase"]["canonical_criterion"] == \
        "各要素の絶対値→数列の合計"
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
