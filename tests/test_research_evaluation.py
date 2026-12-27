"""Research extraction/comparison tasks: not calculations, still evaluable.

EVA's real proposals extract conditions from several documents and list
agreement/divergence.  The capability is evaluated on unseen synthetic
documents with planted labelled fields; answers are computed by two
independent implementations.  Mapping is by declaration only
(plan/1:compare|extract or the exact canonical name): undeclared
free wording is held with the reason instead of being silently
converted by document/comparison cue words.  Explicit policy
authorization and reviewer signing remain.
"""
import json
import os

from eva.cognition import session_prompt
from eva.cognition.criterion_research import research_from_wording
from eva.dsl import execute, node
from eva.kernel import canonical, digest
from eva.learning import Task, synthesize
from daily_evaluation_supply import (
    FULL_COMPOSITION, FULL_PARAPHRASE, FULL_RESEARCH, FULL_SPEC,
    OUTSIDE_TRIPLE, matching_reference, research_drift, supply_reason,
    validate_standing_policy)
from daily_material_author import REFERENCES, reference, reference_triple
from daily_supply_provision import provision

REAL_PROPOSALS = [
    ("O2とO3の場強・散乱・温度・伝導定義を原文から抽出し一致・衝突を判定",
     "条件文抽出と照合", "texts", "texts"),
    ("条件と結論の一致点の列挙（既存受理表に一致なし、本来の課題）",
     "各資料から条件（所在地・所属）と結論（属性）を抜き出し、"
     "同名固有名の一致点と相違を列挙する", "texts", "texts"),
    ("資料ごとに4条件を埋め、一致条件と分岐点を列挙できること",
     "各資料から対象者・評価尺度・薬の種類と用量・継続期間を抽出し、"
     "条件を対比表にまとめる", "texts", "texts"),
    ("T>T:要素小文字化",
     "各資料の冒頭行・本文上行から条件語を抽出し、条件→結論の対応表を作る",
     "texts", "texts"),
    ("t>T",
     "2資料の結論節を抽出し、駆動要因の共通軸で一致点と分岐を"
     "根拠ID付きで並べる", "text", "texts"),
]


def _policy(records=None, research=FULL_RESEARCH):
    policy = dict(format="eva-generated-domain/1",
                  references=list(REFERENCES),
                  composition=dict(FULL_COMPOSITION),
                  paraphrase=dict(FULL_PARAPHRASE),
                  spec_authoring=dict(FULL_SPEC),
                  context="typed evidence",
                  metric="existing-protected-lab/1",
                  generation="bounded-disjoint/1",
                  scope="standing-domain/1",
                  exposure_inventory="stopped-wire/1",
                  basis="separate evidence", banks={})
    if research is not None:
        policy["research_authoring"] = dict(research)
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


def _row(criterion, operation, source, target, **extra):
    return dict(id=digest(["request", criterion, operation, source, target]),
                identity="owner",
                sources=[digest("unknown source")],
                task=dict(dataset="unknown-study", criterion=criterion,
                          operation=operation,
                          input_type=source, output_type=target, **extra),
                status="pending_independent_material")


def test_real_research_proposals_map_to_compare_when_declared():
    for criterion, operation, source, target in REAL_PROPOSALS:
        # The original wording alone no longer converts silently.
        assert research_from_wording(criterion, operation,
                                     source, target) == \
            (None, "undeclared"), criterion
        operation = operation + " plan/1:compare"
        ref, status = research_from_wording(criterion, operation,
                                            source, target)
        assert status == "compare", criterion
        assert ref == f"research/1:{source}>texts:compare"
        assert reference_triple(ref)[1:] == (source, target)
        result = session_prompt.criterion_acceptance(
            {"criterion": criterion, "operation": operation,
             "input_type": source, "output_type": target})
        assert result["status"] == "criterion_triple_authorized"
        assert result["research_mapping"] == "compare"
    assert "compare|extract" in session_prompt.PREPARE_LEARNING_GUIDE


def test_only_sensibility_stays_outside():
    for criterion, operation in (
            ("論述の質", "良い文章を書く"),
            ("面白い結論かどうか", "資料を読んで感想を書く")):
        assert research_from_wording(criterion, operation,
                                     "texts", "texts") == \
            (None, "undeclared")
    # Declared extraction maps to extract; the exact canonical name
    # is a declaration itself.
    ref, status = research_from_wording(
        "各資料の条件値を抽出", "資料ごとに項目を抜き出す plan/1:extract",
        "texts", "texts")
    assert (ref, status) == ("research/1:texts>texts:extract", "extract")


def test_dual_oracle_and_learner_program_agree():
    docs = ["場強=A1 温度=B2 散乱=C3", "温度=B2 場強=A9 散乱=C3"]
    assert reference(docs, "research/1:texts>texts:compare") == \
        ["場強=分岐", "温度=一致", "散乱=一致"]
    assert reference(docs, "research/1:texts>texts:extract")[0] == "1:場強=A1"
    program = {"input_type": "texts", "output_type": "texts",
               "ast": node("research_compare", "texts",
                           node("input", "texts"))}
    assert execute(program, docs)[0] == \
        reference(docs, "research/1:texts>texts:compare")
    # The learner's own search finds the mechanism from training rows.
    training = [
        (["場強=A1 温度=B2"], ["場強=分岐", "温度=分岐"]),
        (["場強=A1 温度=B2", "場強=A1 温度=B9"],
         ["場強=一致", "温度=分岐"]),
        (["温度=B2 散乱=C3", "散乱=C3 温度=B2"],
         ["温度=一致", "散乱=一致"]),
        (["場強=A1", "場強=A2", "場強=A1"], ["場強=分岐"]),
    ]
    task = Task("research-test", "資料間の条件一致・分岐の列挙",
                "texts", "texts", training, training)
    finalists, _attempts = synthesize(task, {})
    assert finalists and finalists[0]["train_score"] >= 0.999999


def test_matching_requires_explicit_policy_research():
    criterion, operation, source, target = REAL_PROPOSALS[2]
    operation = operation + " plan/1:compare"
    legacy = _row(criterion, operation, source, target)
    assert matching_reference(_policy(), legacy) == \
        "research/1:texts>texts:compare"
    assert matching_reference(_policy(research=None), legacy) is None
    assert supply_reason(legacy, policies=[_policy()]) == "no_approved_match"
    assert supply_reason(legacy, policies=[_policy(research=None)]) == \
        "supply_authorization_missing_research"
    # A canonical string the wording does not reproduce is not trusted.
    forged = _row("research/1:texts>texts:extract", operation,
                  source, target, criterion_original=criterion,
                  paraphrase_mapped_from="criterion")
    assert matching_reference(_policy(), forged) is None


def test_policy_shape_and_provision_authorize(tmp_path):
    records = tmp_path / "records"
    assert validate_standing_policy(_policy(records), records) == []
    policy = _policy(records, research=None)
    policy["research_authoring"] = {"grammar": "other/1", "version": 1}
    assert "policy_research_authoring" in validate_standing_policy(
        policy, records)

    root = tmp_path / "EVA-Eval"
    report = provision(root)
    assert report["research_authoring"] == FULL_RESEARCH
    assert report["research_drift"] is False
    policy_path = root / "issuer/policy-standing.json"
    policy = json.loads(policy_path.read_text())
    del policy["research_authoring"]
    policy_path.write_text(canonical(policy), encoding="utf8")
    assert research_drift(policy) is True
    synced = provision(root, sync_references=True)
    assert synced["research_drift"] is True
    authorized = provision(root, authorize_research=True)
    assert authorized["research_authoring"] == FULL_RESEARCH
    assert authorized["research_drift"] is False


def test_research_draft_review_and_issue_end_to_end(tmp_path):
    """Research kind: draft -> reviewer check/sign -> issuance."""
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
    criterion, operation, source, target = REAL_PROPOSALS[2]
    operation = operation + " plan/1:compare"
    row = _row("research/1:texts>texts:compare", operation, source, target,
               criterion_original=criterion,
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
                       "research/1:texts>texts:compare", [])]
    envelope = json.loads(
        (root / "reviewer/drafts" / (row["id"] + ".draft.json")).read_text())
    assert envelope["research"]["original_criterion"] == criterion
    # Unseen synthetic documents; both outcomes occur; answers correct.
    for split in ("training", "holdout"):
        rows = envelope["draft"]["material"][split]["rows"]
        assert len(rows) == 8
        outcomes = {entry.rsplit("=", 1)[1]
                    for _docs, answer in rows for entry in answer}
        assert outcomes == {"一致", "分岐"}
        assert all(answer == reference(docs, "research/1:texts>texts:compare")
                   for docs, answer in rows)
    train_inputs = {canonical(r[0]) for r in
                    envelope["draft"]["material"]["training"]["rows"]}
    holdout_inputs = {canonical(r[0]) for r in
                      envelope["draft"]["material"]["holdout"]["rows"]}
    assert not train_inputs & holdout_inputs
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
