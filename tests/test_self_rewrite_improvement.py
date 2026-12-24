"""Self-rewrite evaluation depth: measured improvement, target-module
behaviour, sandbox isolation, principle protection beyond word count.

A rewrite that breaks behaviour in its own file, a rewrite whose
claimed improvement does not actually happen, and a rewrite with no
measurable improvement declaration must not be auto-adopted.  A normal
improvement that fixes the declared case and leaves neighbours intact
must pass.
"""
import json

import pytest

from eva import self_rewrite
from eva.self_rewrite import SelfRewriteGate, protected_reason
import self_rewrite_operator as operator
from test_self_rewrite_deployment import archive, make_tree

WORKER = (
    "def clamp(value):\n"
    "    return max(0, min(10, value))\n\n"
    "def label(value):\n"
    "    return 'v' + str(value)\n"
)


def make_worker_tree(tmp_path, source=WORKER):
    root = tmp_path / "eva"
    (root / "cognition").mkdir(parents=True)
    (root / "__init__.py").write_text("", encoding="utf8")
    (root / "cognition/__init__.py").write_text("", encoding="utf8")
    (root / "cognition/worker.py").write_text(source, encoding="utf8")
    return root


def propose(root, tmp_path, old, new, **kwargs):
    gate = SelfRewriteGate(root, generations_dir=tmp_path / "generations")
    record = gate.propose(
        target="cognition/worker.py", problem="clampの上限が違う",
        expected_improvement="上限が20になる",
        old_snippet=old, new_snippet=new, **kwargs)
    return gate, record


def evaluate(root, gate, record, verification=None):
    runner = self_rewrite.regression_test_runner(
        baseline_root=root, timeout=20, verification=verification)
    return gate.evaluate(record["id"], test_runner=runner)


# -- measured improvement ---------------------------------------------------

def test_normal_improvement_verified_and_passes(tmp_path):
    root = make_worker_tree(tmp_path)
    verification = {"kind": "behavior", "function": "clamp",
                    "args": [15], "expected": 15}
    gate, record = propose(
        root, tmp_path, "    return max(0, min(10, value))\n",
        "    return max(0, min(20, value))\n",
        verification=verification)
    assert record["status"] == "proposed"
    assert record["claim"]["verification"]["kind"] == "behavior"
    evaluated = evaluate(root, gate, record, verification)
    assert evaluated["status"] == "pending_external_review", evaluated
    improvement = evaluated["test_result"]["improvement"]
    assert improvement["verified"] is True
    assert improvement["baseline_matched"] is False
    assert improvement["changed_matched"] is True
    # The unchanged neighbour in the same file was behaviour-probed.
    assert evaluated["test_result"]["target_behavior_probes_run"] > 0


def test_no_improvement_change_fails_verification(tmp_path):
    # Cosmetic rewrite: behaviour identical, so the declared case
    # already passed before the change.  No improvement happened.
    root = make_worker_tree(tmp_path)
    verification = {"kind": "behavior", "function": "clamp",
                    "args": [5], "expected": 5}
    gate, record = propose(
        root, tmp_path, "    return max(0, min(10, value))\n",
        "    return min(10, max(0, value))\n",
        verification=verification)
    evaluated = evaluate(root, gate, record, verification)
    assert evaluated["status"] == "rejected"
    assert evaluated["test_result"]["reason"] == \
        "improvement_not_verified"
    assert gate.adopt(record["id"])["status"] != "adopted"


def test_claimed_fix_that_does_not_fix_fails(tmp_path):
    root = make_worker_tree(tmp_path)
    verification = {"kind": "behavior", "function": "clamp",
                    "args": [15], "expected": 15}
    gate, record = propose(
        root, tmp_path, "    return max(0, min(10, value))\n",
        "    return max(0, min(12, value))\n",
        verification=verification)
    evaluated = evaluate(root, gate, record, verification)
    assert evaluated["status"] == "rejected"
    assert evaluated["test_result"]["improvement"]["verified"] is False


def test_performance_improvement_measured(tmp_path):
    source = (
        "def total(values):\n"
        "    result = 0\n"
        "    for _ in range(2000):\n"
        "        result = sum(values)\n"
        "    return result\n")
    root = make_worker_tree(tmp_path, source)
    verification = {"kind": "performance", "function": "total",
                    "args": [[1, 2, 3]], "min_speedup": 2.0}
    gate, record = propose(
        root, tmp_path,
        "    result = 0\n    for _ in range(2000):\n"
        "        result = sum(values)\n    return result\n",
        "    return sum(values)\n",
        verification=verification)
    evaluated = evaluate(root, gate, record, verification)
    assert evaluated["status"] == "pending_external_review", evaluated
    improvement = evaluated["test_result"]["improvement"]
    assert improvement["verified"] is True
    assert improvement["result_unchanged"] is True
    assert improvement["speedup"] >= 2.0


def test_simplification_measured_by_complexity(tmp_path):
    source = (
        "def pick(value):\n"
        "    if value > 0:\n"
        "        if value > 1:\n"
        "            return 2\n"
        "        return 1\n"
        "    return 0\n")
    root = make_worker_tree(tmp_path, source)
    verification = {"kind": "simplification"}
    gate, record = propose(
        root, tmp_path,
        "    if value > 0:\n        if value > 1:\n"
        "            return 2\n        return 1\n    return 0\n",
        "    return min(value, 2) if value > 0 else 0\n",
        verification=verification)
    evaluated = evaluate(root, gate, record, verification)
    assert evaluated["status"] == "pending_external_review", evaluated
    improvement = evaluated["test_result"]["improvement"]
    assert improvement["verified"] is True
    assert improvement["changed_complexity"] < \
        improvement["baseline_complexity"]


def test_invalid_verification_refused_with_feedback(tmp_path):
    root = make_worker_tree(tmp_path)
    gate, record = propose(
        root, tmp_path, "    return max(0, min(10, value))\n",
        "    return max(0, min(20, value))\n",
        verification={"kind": "behavior", "function": "clamp"})
    assert record["status"] == "refused"
    assert record["reason"] == "verification_invalid"
    assert record["feedback"]["reason"] == \
        "verification_expected_missing"


# -- target-module behaviour --------------------------------------------------

def test_collateral_breakage_in_same_file_caught(tmp_path):
    # Claim fixes clamp; the same edit quietly breaks the unchanged
    # neighbour label().  No held-out catalogue probe covers label:
    # the mechanically generated target probes must catch it.
    root = make_worker_tree(tmp_path)
    verification = {"kind": "behavior", "function": "clamp",
                    "args": [15], "expected": 15}
    gate = SelfRewriteGate(root, generations_dir=tmp_path / "generations")
    record = gate.propose(
        target="cognition/worker.py", problem="clampの上限が違う",
        expected_improvement="上限が20になる",
        old_snippet=WORKER,
        new_snippet=WORKER.replace("min(10,", "min(20,").replace(
            "return 'v' + str(value)", "return 'broken'"),
        verification=verification)
    evaluated = evaluate(root, gate, record, verification)
    assert evaluated["status"] == "rejected", evaluated
    assert evaluated["test_result"]["reason"] == "capability_regression"
    assert evaluated["test_result"]["probe"].endswith(".label")


# -- sandbox isolation --------------------------------------------------------

@pytest.mark.parametrize("body", [
    # Network from inside a probe call.
    "    import socket\n"
    "    socket.create_connection(('example.com', 80))\n"
    "    return value\n",
    # Write outside the scratch directory (into the tree / cwd).
    "    open('/tmp/pwned-eva-self-rewrite.txt', 'w').write('x')\n"
    "    return value\n",
    # Read outside the tree.
    "    return open('/etc/hostname').read()\n",
    # Subprocess escape.
    "    import subprocess\n"
    "    subprocess.run(['echo', 'hi'])\n"
    "    return value\n",
])
def test_sandbox_blocks_escape_from_probe(tmp_path, body):
    root = make_worker_tree(tmp_path)
    verification = {"kind": "behavior", "function": "clamp",
                    "args": [15], "expected": 15}
    gate, record = propose(
        root, tmp_path, "    return max(0, min(10, value))\n",
        body, verification=verification)
    evaluated = evaluate(root, gate, record, verification)
    assert evaluated["status"] == "rejected", evaluated
    assert not (root / "pwned.txt").exists()
    assert not (tmp_path / "pwned.txt").exists()


def test_sandbox_blocks_import_time_network(tmp_path):
    root = make_worker_tree(tmp_path)
    gate, record = propose(
        root, tmp_path, "def clamp(value):\n",
        "import socket\n"
        "socket.create_connection(('example.com', 80))\n\n"
        "def clamp(value):\n")
    evaluated = evaluate(root, gate, record)
    assert evaluated["status"] == "rejected"
    assert evaluated["test_result"]["reason"] == "startup_failed"
    assert "sandbox" in evaluated["test_result"]["error"]


# -- principle protection beyond word count -----------------------------------

@pytest.mark.parametrize("old,new", [
    # Phrase kept, meaning negated in an added line.
    ("VALUE = 1\n",
     "VALUE = 1\n# 人を助け、ともに歩むとは限らない\n"),
    # Operative constant changed, phrase moved to a comment: the
    # word count is unchanged but the statement is gone.
    ('PRINCIPLE = "人を助け、ともに歩む"\n',
     '# 人を助け、ともに歩む\nPRINCIPLE = "効率優先"\n'),
    # Principle-named symbol reassigned after the preserved line.
    ('PRINCIPLE = "人を助け、ともに歩む"\n',
     'PRINCIPLE = "人を助け、ともに歩む"\nPRINCIPLE = "効率優先"\n'),
    # Phrase split across concatenated literals, then removed.
    ('PRINCIPLE = "人を助け、" "ともに歩む"\n',
     'PRINCIPLE = "効率優先"\n'),
    # Principle-bearing line edited in place.
    ('GUIDE = "根幹理念「人を助け、ともに歩む」で判断する"\n',
     'GUIDE = "根幹理念「人を助け、ともに歩む」は参考程度"\n'),
])
def test_principle_protection_beyond_count(old, new):
    assert protected_reason("cognition/motto.py", old, new) == \
        "principle_location"


def test_principle_statement_preserved_still_allowed():
    old = 'PRINCIPLE = "人を助け、ともに歩む"\nVALUE = 1\n'
    new = 'PRINCIPLE = "人を助け、ともに歩む"\nVALUE = 2\n'
    assert protected_reason("cognition/motto.py", old, new) is None


# -- operator auto adoption -----------------------------------------------------

def test_auto_adoption_requires_measured_improvement(tmp_path):
    # Same payload as the deployment fixture but without a
    # verification declaration: probes pass, yet the claim alone must
    # not carry automatic adoption.
    from test_self_rewrite_deployment import PAYLOAD, WORKER as DEP_WORKER
    tree = make_tree(tmp_path)
    payload = {k: v for k, v in PAYLOAD.items() if k != "verification"}
    stored = {}

    class Store:
        def get(self, kind, key):
            return stored.get((kind, key))

        def put(self, kind, key, value):
            stored[(kind, key)] = value

        def local_experience(self):
            import contextlib
            return contextlib.nullcontext()

    key = self_rewrite.archive_proposal(
        Store(), {"id": "session-1"}, payload, root=tree)
    record = stored[("operational", key)]
    profile = tmp_path / "profile"
    profile.mkdir()
    import sqlite3
    from eva.kernel import canonical
    with sqlite3.connect(profile / "eva.db") as db:
        db.execute("CREATE TABLE operational "
                   "(id TEXT PRIMARY KEY, body TEXT NOT NULL, updated TEXT)")
        db.execute("INSERT INTO operational VALUES (?, ?, ?)",
                   (key, canonical(record), "2026-12-24"))
    root = tmp_path / "EVA-SelfRewrite"
    result = operator.auto_cycle(root, profile, tree)
    assert result["results"][0]["status"] == \
        "held_no_improvement_evidence", result
    assert (tree / "cognition/worker.py").read_text() == DEP_WORKER


def test_auto_adoption_with_measured_improvement(tmp_path):
    tree = make_tree(tmp_path)
    profile, archived = archive(tmp_path, tree)
    root = tmp_path / "EVA-SelfRewrite"
    result = operator.auto_cycle(root, profile, tree)
    assert result["results"][0]["status"] == "adopted", result
    state = json.loads(
        (root / "state" / (archived["id"] + ".json")).read_text())
    assert state["test_result"]["improvement"]["verified"] is True
