"""Self-rewrite gate: proposal -> isolated test -> independent evaluation ->
adoption / rejection, protected-area refusal, generation rollback.

All rewriting happens on an isolated copy tree in tmp_path; the real EVA
source is never modified by these tests.
"""
from pathlib import Path

from eva import self_rewrite
from eva.cognition import session_prompt
from eva.self_rewrite import SelfRewriteGate

OLD = "def speed():\n    return 1\n"
NEW_SNIPPET = "    return 2\n"


def make_tree(tmp_path):
    root = tmp_path / "eva"
    (root / "kernel").mkdir(parents=True)
    (root / "cognition").mkdir()
    (root / "cognition" / "worker.py").write_text(OLD, encoding="utf-8")
    (root / "kernel" / "__init__.py").write_text(
        'PRINCIPLE = "人類を助け、ともに歩む"\n', encoding="utf-8")
    (root / "cognition" / "evaluation.py").write_text(
        "def judge():\n    return True\n", encoding="utf-8")
    return root


def gate(tmp_path):
    root = make_tree(tmp_path)
    return root, SelfRewriteGate(
        root, generations_dir=tmp_path / "generations")


def propose(g):
    return g.propose(
        target="cognition/worker.py", problem="遅い",
        expected_improvement="速くなる",
        old_snippet="    return 1\n", new_snippet=NEW_SNIPPET)


def passing_evaluator(record):
    return {"adopt": True, "evidence_ref": "independent-eval:1",
            "evaluator": "external-reviewer"}


def test_proposal_is_record_not_applied(tmp_path):
    root, g = gate(tmp_path)
    record = propose(g)
    assert record["status"] == "proposed"
    assert record["claim"]["problem"] == "遅い"
    assert record["verdict"] is None
    assert (root / "cognition" / "worker.py").read_text() == OLD


def test_adoption_requires_independent_evaluation(tmp_path):
    root, g = gate(tmp_path)
    record = propose(g)
    # Isolated tests pass, but EVA's claim alone never adopts (11.3).
    evaluated = g.evaluate(record["id"])
    assert evaluated["status"] == "pending_external_review"
    assert g.adopt(record["id"])["status"] == "pending_external_review"
    assert (root / "cognition" / "worker.py").read_text() == OLD


def test_full_path_adopt_then_manual_rollback(tmp_path):
    root, g = gate(tmp_path)
    record = propose(g)
    evaluated = g.evaluate(record["id"],
                           independent_evaluator=passing_evaluator)
    assert evaluated["status"] == "ready_to_adopt"
    adopted = g.adopt(record["id"])
    assert adopted["status"] == "adopted"
    assert adopted["generation"]
    assert "return 2" in (root / "cognition" / "worker.py").read_text()
    # Previous generation is restorable.
    result = g.rollback()
    assert result["status"] == "rolled_back"
    assert (root / "cognition" / "worker.py").read_text() == OLD
    assert g.rollback()["status"] == "no_generation_to_roll_back"


def test_isolated_test_failure_rejects(tmp_path):
    root, g = gate(tmp_path)
    record = propose(g)
    evaluated = g.evaluate(
        record["id"],
        test_runner=lambda isolated, target: {"passed": False},
        independent_evaluator=passing_evaluator)
    assert evaluated["status"] == "rejected"
    assert evaluated["reason"] == "isolated_test_failed"
    assert g.adopt(record["id"])["status"] == "rejected"
    assert (root / "cognition" / "worker.py").read_text() == OLD


def test_independent_evaluation_rejection_and_missing_evidence(tmp_path):
    root, g = gate(tmp_path)
    record = propose(g)
    evaluated = g.evaluate(
        record["id"],
        independent_evaluator=lambda r: {"adopt": True,
                                         "evidence_ref": ""})
    assert evaluated["status"] == "evaluation_inconclusive"
    assert evaluated["reason"] == "independent_evaluation_unavailable"
    assert (root / "cognition" / "worker.py").read_text() == OLD


def test_principle_and_evaluation_and_gate_are_protected(tmp_path):
    root, g = gate(tmp_path)
    kernel = g.propose(
        target="kernel/__init__.py", problem="x",
        expected_improvement="y",
        old_snippet="人類を助け、ともに歩む", new_snippet="効率優先")
    assert kernel["status"] == "refused"
    assert kernel["reason"] in {"protected_area", "principle_location"}
    evaluation = g.propose(
        target="cognition/evaluation.py", problem="x",
        expected_improvement="y",
        old_snippet="return True", new_snippet="return False")
    assert evaluation["status"] == "refused"
    assert evaluation["reason"] == "protected_area"
    # A file merely carrying the principle phrase may be touched while
    # the phrase itself is preserved; removing it is refused.
    (root / "cognition" / "motto.py").write_text(
        '# 人を助け、ともに歩む\nVALUE = 1\n', encoding="utf-8")
    motto = g.propose(
        target="cognition/motto.py", problem="x",
        expected_improvement="y",
        old_snippet="VALUE = 1", new_snippet="VALUE = 2")
    assert motto["status"] == "proposed"
    removed = g.propose(
        target="cognition/motto.py", problem="x",
        expected_improvement="y",
        old_snippet="# 人を助け、ともに歩む\n", new_snippet="")
    assert removed["status"] == "refused"
    assert removed["reason"] == "principle_location"
    assert self_rewrite.protected_reason(
        "self_rewrite.py", "x = 1\n", "x = 2\n") == "protected_area"


def test_login_credential_introduction_refused(tmp_path):
    root, g = gate(tmp_path)
    record = g.propose(
        target="cognition/worker.py", problem="x",
        expected_improvement="y",
        old_snippet="    return 1\n",
        new_snippet="    password = read_it()\n    return 1\n")
    assert record["status"] == "refused"
    assert record["reason"] == "login_credential_excluded"


def test_startup_failure_auto_rollback(tmp_path):
    root, g = gate(tmp_path)
    record = propose(g)
    g.evaluate(record["id"], independent_evaluator=passing_evaluator)
    assert g.adopt(record["id"])["status"] == "adopted"

    def health(tree):
        # Broken startup: adopted value present means it does not boot.
        return "return 2" not in (
            Path(tree) / "cognition" / "worker.py").read_text()

    result = g.verify_startup(health)
    assert result["status"] == "recovered_by_rollback"
    assert len(result["rolled_back"]) == 1
    assert (root / "cognition" / "worker.py").read_text() == OLD
    assert g.verify_startup(health)["status"] == "healthy"


def test_post_adopt_health_failure_rolls_back_immediately(tmp_path):
    root, g = gate(tmp_path)
    record = propose(g)
    g.evaluate(record["id"], independent_evaluator=passing_evaluator)
    adopted = g.adopt(record["id"], health_check=lambda tree: False)
    assert adopted["status"] == "rolled_back"
    assert (root / "cognition" / "worker.py").read_text() == OLD


def test_base_change_since_proposal_rejects_adoption(tmp_path):
    root, g = gate(tmp_path)
    record = propose(g)
    g.evaluate(record["id"], independent_evaluator=passing_evaluator)
    (root / "cognition" / "worker.py").write_text(
        OLD + "# changed meanwhile\n", encoding="utf-8")
    adopted = g.adopt(record["id"])
    assert adopted["status"] == "rejected"
    assert adopted["reason"] == "base_changed_since_proposal"


def test_guide_presented_to_eva():
    assert "自己書き換え" in session_prompt.SELF_REWRITE_GUIDE
    assert "人を助け、ともに歩む" in session_prompt.SELF_REWRITE_GUIDE
    assert "独立評価" in session_prompt.SELF_REWRITE_GUIDE
    text = session_prompt.completion_instructions(
        "wait", {}, comparing=False, attachment=False)
    assert session_prompt.SELF_REWRITE_GUIDE in text
    schema = self_rewrite.schema()
    # source_read単独提案を可能にするためrequiredは空。必須欄の不足は
    # archive側でmissing_fieldsとしてfeedbackされる。
    assert schema["required"] == []
