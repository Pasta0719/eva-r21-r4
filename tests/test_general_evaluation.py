"""General evaluation: declared non-taste tasks are evaluable.

Summary, inference, explanation, verification, planning, procedure,
prediction, selection, decision, translation, contradiction/missing
detection, table aggregation, state/action decisions, dialogue
intent, procedure records and record consolidation are evaluated on
unseen prose worlds whose answers are computed by two independent
implementations, when the proposal declares its evaluation
(plan/1:<family> or the exact canonical name).  Undeclared free
wording is held with the reason instead of being silently converted
by cue words or a claims fallback; sensibility/preference wording
stays outside with its own reason.  Explicit policy authorization
and reviewer signing remain.
"""
import json
import os

from eva.cognition import session_prompt
from eva.cognition.criterion_general import FAMILIES, general_from_wording
from eva.dsl import execute, node
from eva.kernel import canonical, digest
from eva.learning import Task, synthesize
from daily_evaluation_supply import (
    FULL_COMPOSITION, FULL_GENERAL, FULL_PARAPHRASE, FULL_RESEARCH,
    FULL_SPEC, OUTSIDE_TRIPLE, general_drift, matching_reference,
    supply_reason, validate_standing_policy)
from daily_material_author import REFERENCES, reference, reference_triple
from daily_supply_provision import provision

# (criterion, operation, expected family): declared proposals, one
# per family shape; exact canonical names (contradict/missing) map
# as declarations themselves, the rest state plan/1:<family>.
PROPOSALS = [
    ("論文の要約", "要点をまとめて報告する plan/1:summarize", "summarize"),
    ("規則から結論を導く推論", "条件から結論を導く plan/1:infer", "infer"),
    ("なぜ起きたか原因を説明", "因果の連鎖を説明できること plan/1:explain", "explain"),
    ("主張の真偽判定", "主張を検証し裏付けを示す plan/1:verify", "verify"),
    ("資料間の矛盾の特定", "食い違う記述を見つける", "contradict"),
    ("不足情報の特定", "未入手の項目を挙げる", "missing"),
    ("目標達成の計画", "段取りを作成する plan/1:plan", "plan"),
    ("作業手順の点検", "手順の順序を正す plan/1:procedure", "procedure"),
    ("次の状態の予測", "今後どうなるか予測する plan/1:predict", "predict"),
    ("条件を満たす対象の分類", "該当する対象を絞り込む plan/1:select", "select"),
    ("選択肢の意思決定", "制約を満たす案を選定する plan/1:choose", "choose"),
    ("用語の翻訳", "対応表で変換する plan/1:translate", "translate"),
    ("未知の現象の調査報告", "資料を調べて報告する plan/1:claims", "claims"),
    ("plan/1:plan", "新しい種類の課題", "plan"),
]


def _policy(records=None, general=FULL_GENERAL):
    policy = dict(format="eva-generated-domain/1",
                  references=list(REFERENCES),
                  composition=dict(FULL_COMPOSITION),
                  paraphrase=dict(FULL_PARAPHRASE),
                  spec_authoring=dict(FULL_SPEC),
                  research_authoring=dict(FULL_RESEARCH),
                  context="typed evidence",
                  metric="existing-protected-lab/1",
                  generation="bounded-disjoint/1",
                  scope="standing-domain/1",
                  exposure_inventory="stopped-wire/1",
                  basis="separate evidence", banks={})
    if general is not None:
        policy["general_authoring"] = dict(general)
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


def _row(criterion, operation, source="texts", target="texts", **extra):
    return dict(id=digest(["request", criterion, operation, source, target]),
                identity="owner",
                sources=[digest("unknown source")],
                task=dict(dataset="unknown-study", criterion=criterion,
                          operation=operation,
                          input_type=source, output_type=target, **extra),
                status="pending_independent_material")


def test_every_non_taste_family_maps():
    for criterion, operation, family in PROPOSALS:
        ref, status = general_from_wording(criterion, operation,
                                           "texts", "texts")
        assert (ref, status) == (f"general/1:{family}", family), criterion
        assert reference_triple(ref) == FAMILIES[family]
        result = session_prompt.criterion_acceptance(
            {"criterion": criterion, "operation": operation,
             "input_type": "texts", "output_type": "texts"})
        assert result["status"] == "criterion_triple_authorized", criterion
        assert result["general_mapping"] == family
    # The guide is byte-budget compact; it states the same rule in
    # short form (declaration maps, undeclared free wording and taste
    # are held with a reason, never silently converted).
    assert "宣言の無い自由文は別の種類へ黙って変換されず理由付き保持" in \
        session_prompt.PREPARE_LEARNING_GUIDE
    assert "plan/1:claims|" in session_prompt.PREPARE_LEARNING_GUIDE
    assert "table|state_action|dialogue|procedure_record|record" in \
        session_prompt.PREPARE_LEARNING_GUIDE


def test_only_taste_stays_outside_and_mixed_maps_checkable_part():
    for criterion, operation in (
            ("論述の質", "良い文章を書く"),
            ("面白い結論かどうか", "資料を読んで感想を書く"),
            ("詩的な魅力", "美しい表現を選ぶ")):
        assert general_from_wording(criterion, operation,
                                    "texts", "texts") == (None, "taste")
        result = session_prompt.criterion_acceptance(
            {"criterion": criterion, "operation": operation,
             "input_type": "texts", "output_type": "texts"})
        assert result["status"] == \
            "criterion_triple_outside_approved_references"
        assert result["general_mapping"] == "taste"
    # Mixed: the declared checkable act proceeds; taste is not a
    # refusal reason.  Without the declaration the same wording is
    # held undeclared, not converted by its cue words.
    ref, status = general_from_wording(
        "良い要約を書く", "要点をまとめる plan/1:summarize",
        "texts", "texts")
    assert (ref, status) == ("general/1:summarize", "summarize")
    assert general_from_wording(
        "良い要約を書く", "要点をまとめる", "texts", "texts") == \
        (None, "undeclared")


def test_dual_oracle_and_learner_program_agree():
    cases = {
        "general/1:summarize": [
            "Zabc123の温度はZval111である。"
            "圧力について、Zabc123ではZval222と報告されている。"],
        "general/1:infer": [
            "Zaaa111である。Zaaa111ならばZbbb222である。"
            "Zbbb222ならばZccc333である。"],
        "general/1:plan":
            "現在はZsta111である。目標はZsta333である。"
            "行動Zact111はZsta111のときにZsta222にする。"
            "行動Zact222はZsta222のときにZsta333にする。",
        "general/1:predict":
            "規則は前の値に3000を加えることである。"
            "履歴は12000、15000、18000である。",
        "general/1:translate":
            "用語対応はZaaa111がZxxx111、Zbbb222がZyyy222である。"
            "文はZbbb222 Zaaa111である。",
    }
    for ref, value in cases.items():
        family = ref.rsplit(":", 1)[1]
        _criterion, source, target = reference_triple(ref)
        program = {"input_type": source, "output_type": target,
                   "ast": node(f"general_{family}", target,
                               node("input", source))}
        assert execute(program, value)[0] == reference(value, ref)
    # The learner's own search finds the mechanism from training rows.
    training = [
        (["Zaaa111の温度はZval111である。"], ["Zaaa111の温度はZval111"]),
        (["Zbbb222の圧力はZval222である。"], ["Zbbb222の圧力はZval222"]),
        (["温度について、Zccc333ではZval333と報告されている。"],
         ["Zccc333の温度はZval333"]),
        (["記録ではZddd444の状態がZval444となっている。"],
         ["Zddd444の状態はZval444"]),
    ]
    task = Task("general-test", FAMILIES["summarize"][0],
                "texts", "texts", training, training)
    finalists, _attempts = synthesize(task, {})
    assert finalists and finalists[0]["train_score"] >= 0.999999


def test_matching_requires_explicit_policy_general():
    criterion, operation, family = PROPOSALS[0]
    legacy = _row(criterion, operation)
    assert matching_reference(_policy(), legacy) == f"general/1:{family}"
    assert matching_reference(_policy(general=None), legacy) is None
    assert supply_reason(legacy, policies=[_policy()]) == "no_approved_match"
    assert supply_reason(legacy, policies=[_policy(general=None)]) == \
        "supply_authorization_missing_general"
    # A canonical string the wording does not reproduce is not trusted.
    forged = _row("general/1:plan", operation,
                  criterion_original=criterion,
                  paraphrase_mapped_from="criterion")
    assert matching_reference(_policy(), forged) is None
    # Taste-only wording never matches, even when authorized.
    taste = _row("論述の質", "良い文章を書く")
    assert matching_reference(_policy(), taste) is None
    assert supply_reason(taste, policies=[_policy()]) == OUTSIDE_TRIPLE


def test_policy_shape_and_provision_authorize(tmp_path):
    records = tmp_path / "records"
    assert validate_standing_policy(_policy(records), records) == []
    policy = _policy(records)
    policy["general_authoring"] = {"grammar": "other/1", "version": 1}
    assert "policy_general_authoring" in validate_standing_policy(
        policy, records)

    root = tmp_path / "EVA-Eval"
    report = provision(root)
    assert report["general_authoring"] == FULL_GENERAL
    assert report["general_drift"] is False
    policy_path = root / "issuer/policy-standing.json"
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    del policy["general_authoring"]
    policy_path.write_text(canonical(policy), encoding="utf8")
    assert general_drift(policy) is True
    synced = provision(root, sync_references=True)
    assert synced["general_drift"] is True
    authorized = provision(root, authorize_general=True)
    assert authorized["general_authoring"] == FULL_GENERAL
    assert authorized["general_drift"] is False


def test_general_draft_review_and_issue_end_to_end(tmp_path):
    """General kind: draft -> reviewer check/sign -> issuance, for a
    planning task (not a calculation, not extraction/comparison)."""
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
    policy = json.loads((root / "issuer/policy-standing.json").read_text(encoding="utf-8"))
    criterion, operation = "目標達成の計画", "段取りを作成する plan/1:plan"
    row = _row("general/1:plan", operation, "text", "texts",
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
    assert listed == [(row["id"], "pending", "general/1:plan", [])]
    envelope = json.loads(
        (root / "reviewer/drafts" / (row["id"] + ".draft.json")).read_text(encoding="utf-8"))
    assert envelope["general"]["original_criterion"] == criterion
    for split in ("training", "holdout"):
        rows = envelope["draft"]["material"][split]["rows"]
        assert len(rows) == 8
        assert all(answer == reference(value, "general/1:plan")
                   for value, answer in rows)
        # Answers vary: a constant guess cannot pass the unseen split.
        assert len({canonical(answer) for _value, answer in rows}) >= 3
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


def test_every_family_generates_diverse_unseen_material(tmp_path):
    """Each family: unseen inputs per split, dual-oracle answers, and
    at least three distinct answers so a constant guess cannot pass."""
    from daily_evaluation_supply import generate_domain

    root = tmp_path / "EVA-Eval"
    provision(root)
    policy = json.loads((root / "issuer/policy-standing.json").read_text(encoding="utf-8"))
    for family, (_criterion, source, target) in FAMILIES.items():
        row = _row(f"general/1:{family}", f"plan/1:{family}", source, target,
                   criterion_original=f"plan/1:{family}",
                   paraphrase_mapped_from="criterion")
        tmp = tmp_path / family
        tmp.mkdir()
        resolved = generate_domain(policy, row, root / "issuer/records", tmp)
        seen = set()
        for split in ("training", "holdout", "replay"):
            data = json.loads(
                (tmp / resolved["records"][split]["file"]).read_text(encoding="utf-8"))
            assert len(data["inputs"]) == 8
            answers = [reference(value, f"general/1:{family}")
                       for value in data["inputs"]]
            assert len({canonical(answer) for answer in answers}) >= 3
            inputs = {canonical(value) for value in data["inputs"]}
            assert not seen & inputs
            seen |= inputs
