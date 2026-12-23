"""Authored spec kinds: tasks outside the enumerated catalogue.

A meaning with no pre-approved kind (even/odd, divisible by K, a filter,
upper case, ...) becomes supply-able when it is extracted from plain
wording or stated as a bounded typed expression.  The standing policy
must explicitly authorize the grammar; answers are computed by two
independent implementations; generated splits must actually exercise
the task; the reviewer signature remains required.  Degenerate,
identity, lookup-style, negated, or unstatable tasks stay held.
"""
import json
import os

from eva.cognition import session_prompt
from eva.cognition.criterion_spec import (
    canonical_spec, spec_answer, spec_dsl_program, spec_from_wording)
from eva.dsl import execute
from eva.kernel import canonical, digest
from daily_evaluation_supply import (
    FULL_COMPOSITION, FULL_PARAPHRASE, FULL_SPEC, OUTSIDE_TRIPLE,
    matching_reference, spec_drift, supply_reason,
    validate_standing_policy)
from daily_material_author import REFERENCES, reference, reference_triple
from daily_supply_provision import provision


def _policy(records=None, spec=FULL_SPEC):
    policy = dict(format="eva-generated-domain/1",
                  references=list(REFERENCES),
                  composition=dict(FULL_COMPOSITION),
                  paraphrase=dict(FULL_PARAPHRASE),
                  context="typed evidence",
                  metric="existing-protected-lab/1",
                  generation="bounded-disjoint/1",
                  scope="standing-domain/1",
                  exposure_inventory="stopped-wire/1",
                  basis="separate evidence", banks={})
    if spec is not None:
        policy["spec_authoring"] = dict(spec)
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


def _row(criterion, source, target, operation="初めての操作", **extra):
    return dict(id=digest(["request", criterion, source, target]),
                identity="owner",
                sources=[digest("unknown source")],
                task=dict(dataset="unknown-study", criterion=criterion,
                          operation=operation,
                          input_type=source, output_type=target, **extra),
                status="pending_independent_material")


def test_plain_wording_new_meanings_extract_to_spec():
    cases = [
        ("偶数かどうか", "num", "bool", "spec/1:num>bool:eq(mod(x,2),0)"),
        ("奇数判定", "num", "bool", "spec/1:num>bool:eq(mod(x,2),1)"),
        ("7の倍数かどうか", "num", "bool", "spec/1:num>bool:eq(mod(x,7),0)"),
        ("7で割った余り", "num", "num", "spec/1:num>num:mod(x,7)"),
        ("偶数個数", "nums", "num",
         "spec/1:nums>num:fold(x,0,if(eq(mod(item,2),0),add(acc,1),acc))"),
        ("大文字化", "text", "text", "spec/1:text>text:upper(x)"),
    ]
    for wording, source, target, expected in cases:
        canonical, status = spec_from_wording(wording, source, target)
        assert (canonical, status) == (expected, "extracted"), wording
        assert reference_triple(expected) == (expected, source, target)


def test_explicit_spec_notation_and_dual_oracle():
    canonical, status = spec_from_wording(
        "spec/1:eq(mod(x,3),1)", "num", "bool")
    assert status == "spec"
    assert canonical == "spec/1:num>bool:eq(mod(x,3),1)"
    for value in (10000, 10001, -10002, 30001):
        expected = value % 3 == 1
        assert spec_answer(canonical, value) is expected
        assert execute(spec_dsl_program(canonical), value)[0] is expected
        assert reference(value, canonical) is expected
    # Operation wording can carry the definition.
    result = session_prompt.criterion_acceptance(
        {"criterion": "余りの判定",
         "operation": "仕様: eq(mod(x,5),2)",
         "input_type": "num", "output_type": "bool"})
    assert result["status"] == "criterion_triple_authorized"
    assert result["canonical_criterion"] == "spec/1:num>bool:eq(mod(x,5),2)"
    assert result["mapped_from"] == "operation"
    assert "仕様" in session_prompt.PREPARE_LEARNING_GUIDE


def test_degenerate_identity_lookup_and_negation_stay_outside():
    assert canonical_spec("x", "num", "num") is None
    assert canonical_spec("add(x,0)", "num", "num") is None
    assert canonical_spec("eq(x,12345)", "num", "bool") is None
    assert canonical_spec("mul(x,0)", "num", "num") is None
    assert canonical_spec("div(x,0)", "num", "num") is None
    assert canonical_spec("call(x)", "num", "num") is None
    assert spec_from_wording("偶数ではないもの", "num", "bool") == \
        (None, "unmapped")
    assert spec_from_wording("合計と平均の差", "nums", "num")[0] is None
    result = session_prompt.criterion_acceptance(
        {"criterion": "論述の質", "operation": "良い文章を書く",
         "input_type": "text", "output_type": "text"})
    assert result["status"] == OUTSIDE_TRIPLE
    assert result["spec_mapping"] == "unmapped"


def test_matching_requires_explicit_policy_spec():
    row = _row("spec/1:num>bool:eq(mod(x,2),0)", "num", "bool",
               criterion_original="偶数かどうか",
               paraphrase_mapped_from="criterion")
    assert matching_reference(_policy(), row) == \
        "spec/1:num>bool:eq(mod(x,2),0)"
    assert matching_reference(_policy(spec=None), row) is None
    assert supply_reason(row, policies=[_policy()]) == "no_approved_match"
    assert supply_reason(row, policies=[_policy(spec=None)]) == \
        "supply_authorization_missing_spec"
    # Legacy row: criterion itself is the plain wording.
    legacy = _row("偶数かどうか", "num", "bool")
    assert matching_reference(_policy(), legacy) == \
        "spec/1:num>bool:eq(mod(x,2),0)"
    assert matching_reference(_policy(spec=None), legacy) is None
    # A spec the extraction does not reproduce is not trusted.
    forged = _row("spec/1:num>bool:eq(mod(x,3),0)", "num", "bool",
                  criterion_original="偶数かどうか",
                  paraphrase_mapped_from="criterion")
    assert matching_reference(_policy(), forged) is None


def test_policy_spec_shape_and_provision_authorize(tmp_path):
    records = tmp_path / "records"
    assert validate_standing_policy(_policy(records), records) == []
    policy = _policy(records, spec=None)
    policy["spec_authoring"] = {"grammar": "other/1", "version": 1}
    assert "policy_spec_authoring" in validate_standing_policy(
        policy, records)

    root = tmp_path / "EVA-Eval"
    report = provision(root)
    assert report["spec_authoring"] == FULL_SPEC
    assert report["spec_drift"] is False
    policy_path = root / "issuer/policy-standing.json"
    policy = json.loads(policy_path.read_text())
    del policy["spec_authoring"]
    policy_path.write_text(canonical(policy), encoding="utf8")
    assert spec_drift(policy) is True
    # Syncing references alone does not silently authorize spec kinds.
    synced = provision(root, sync_references=True)
    assert synced["spec_drift"] is True
    authorized = provision(root, authorize_spec=True)
    assert authorized["spec_authoring"] == FULL_SPEC
    assert authorized["spec_drift"] is False


def test_spec_draft_review_and_issue_end_to_end(tmp_path):
    """New kind: draft -> reviewer check/sign -> issuance, both outcomes."""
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
    row = _row("spec/1:num>bool:eq(mod(x,7),0)", "num", "bool",
               criterion_original="7の倍数かどうか",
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
                       "spec/1:num>bool:eq(mod(x,7),0)", [])]
    envelope = json.loads(
        (root / "reviewer/drafts" / (row["id"] + ".draft.json")).read_text())
    assert envelope["spec"]["original_criterion"] == "7の倍数かどうか"
    assert envelope["spec"]["canonical_criterion"] == \
        "spec/1:num>bool:eq(mod(x,7),0)"
    # Each split exercises both outcomes, answers independently correct.
    for split in ("training", "holdout"):
        rows = envelope["draft"]["material"][split]["rows"]
        assert {answer for _value, answer in rows} == {True, False}
        assert all(answer == (value % 7 == 0) for value, answer in rows)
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
