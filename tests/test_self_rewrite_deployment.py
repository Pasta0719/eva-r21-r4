"""Self-rewrite deployment: payload persistence, signed verdicts, probes,
operator evaluate/verdict/adopt/rollback/verify-startup.

EVA's claim is never adoption evidence: adoption requires isolated tests
plus held-out probes plus a human-confirmed signed verdict, and source
writes are refused while EVA is running.
"""
import contextlib
import hashlib
import json
import os
import sqlite3

import pytest

from eva import self_rewrite
from eva.kernel import canonical
from eva.self_rewrite import SelfRewriteGate
import self_rewrite_operator as operator
import self_rewrite_probes as probes

WORKER = "def speed():\n    return 1\n\n\ndef label():\n    return 'slow'\n"
PAYLOAD = {
    "target": "cognition/worker.py",
    "problem": "遅い",
    "expected_improvement": "速くなる",
    "old_snippet": "    return 1\n",
    "new_snippet": "    return 2\n",
    "declared_symbols": ["speed"],
    "declared_effects": [],
    "verification": {"kind": "behavior", "function": "speed",
                     "args": [], "expected": 2},
}


def make_tree(tmp_path):
    root = tmp_path / "eva"
    (root / "cognition").mkdir(parents=True)
    (root / "kernel").mkdir()
    (root / "__init__.py").write_text("", encoding="utf8")
    (root / "cognition/__init__.py").write_text("", encoding="utf8")
    (root / "cognition/worker.py").write_text(WORKER, encoding="utf8")
    (root / "kernel/__init__.py").write_text(
        "import hashlib, json\n"
        "def canonical(value):\n"
        "    return json.dumps(value, sort_keys=True, ensure_ascii=False)\n"
        "def digest(value):\n"
        "    return hashlib.sha256(canonical(value).encode()).hexdigest()\n"
        "def unit(value):\n"
        "    return max(0.0, min(1.0, float(value)))\n",
        encoding="utf8")
    (root / "dsl.py").write_text(
        "def typecheck(value, kind):\n"
        "    return {'num': type(value) in (int, float),"
        " 'bool': type(value) is bool, 'text': type(value) is str,"
        " 'nums': type(value) is list, 'texts': type(value) is list,"
        " 'graph': type(value) is dict}.get(kind, False)\n"
        "def node(op, result, *args, **params):\n"
        "    return {'op': op, 'type': result,"
        " **({'args': list(args)} if args else {}), **params}\n"
        "def execute(program, value):\n"
        "    return sorted(value), 1\n",
        encoding="utf8")
    (root / "interest_record.py").write_text(
        "def fraction(value, default=None):\n"
        "    return value if type(value) in (int, float) and 0 <= value <= 1"
        " else default\n"
        "def nonnegative_int(value):\n"
        "    return value if type(value) is int and value >= 0 else 0\n"
        "def normalize_interest(cid, raw):\n"
        "    return {'id': cid, 'strength': fraction(raw.get('strength'))}\n",
        encoding="utf8")
    return root


def archive(tmp_path, tree):
    stored = {}

    class Store:
        def get(self, kind, key):
            return stored.get((kind, key))

        def put(self, kind, key, value):
            stored[(kind, key)] = value

        def local_experience(self):
            return contextlib.nullcontext()

    key = self_rewrite.archive_proposal(
        Store(), {"id": "session-1"}, dict(PAYLOAD), root=tree)
    assert key
    record = stored[("operational", key)]
    profile = tmp_path / "profile"
    profile.mkdir(exist_ok=True)
    with sqlite3.connect(profile / "eva.db") as db:
        db.execute("CREATE TABLE operational "
                   "(id TEXT PRIMARY KEY, body TEXT NOT NULL, updated TEXT)")
        db.execute("INSERT INTO operational VALUES (?, ?, ?)",
                   (key, canonical(record), "2026-12-23"))
    return profile, record


def test_archive_persists_reconstructable_payload(tmp_path):
    tree = make_tree(tmp_path)
    _, record = archive(tmp_path, tree)
    assert record["proposal_payload"] == PAYLOAD
    expected = hashlib.sha256(json.dumps(
        PAYLOAD, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    assert record["proposal_payload_sha256"] == expected
    # Archiving never applies anything.
    assert (tree / "cognition/worker.py").read_text() == WORKER


def passing_verdict(record, adopt=True):
    return {"format": operator.VERDICT_FORMAT,
            "proposal_id": record["id"],
            "new_sha256": record["new_sha256"],
            "adopt": adopt, "evidence_ref": "eval:1",
            "evaluator": "external-reviewer"}


def test_submit_verdict_binding_and_outcomes(tmp_path):
    tree = make_tree(tmp_path)
    gate = SelfRewriteGate(tree, generations_dir=tmp_path / "generations")
    record = gate.propose(**PAYLOAD)
    # Verdict before isolated evaluation is refused, not recorded.
    early = gate.submit_verdict(record["id"], passing_verdict(record))
    assert early["verdict_refused"] == "not_pending_external_review"
    record = gate.evaluate(record["id"])
    assert record["status"] == "pending_external_review"
    # Unbound verdicts are refused without burning the proposal.
    for bad in ({**passing_verdict(record), "proposal_id": "0" * 32},
                {**passing_verdict(record), "new_sha256": "0" * 64},
                {**passing_verdict(record), "evidence_ref": ""},
                {**passing_verdict(record), "adopt": "yes"}):
        refused = gate.submit_verdict(record["id"], bad)
        assert refused["status"] == "pending_external_review"
        assert refused["verdict_refused"]
    ready = gate.submit_verdict(record["id"], passing_verdict(record))
    assert ready["status"] == "ready_to_adopt"

    gate2 = SelfRewriteGate(tree, generations_dir=tmp_path / "generations2")
    record2 = gate2.propose(**PAYLOAD)
    gate2.evaluate(record2["id"])
    rejected = gate2.submit_verdict(
        record2["id"], passing_verdict(record2, adopt=False))
    assert rejected["status"] == "rejected"
    assert gate2.adopt(record2["id"])["status"] == "rejected"


def test_health_check_healthy_broken_and_import_raise(tmp_path):
    tree = make_tree(tmp_path)
    assert self_rewrite.health_check(tree) is True
    assert self_rewrite.health_check_detail(tree)["passed"] is True
    (tree / "cognition/worker.py").write_text("def broken(:\n",
                                              encoding="utf8")
    detail = self_rewrite.health_check_detail(tree)
    assert detail["passed"] is False and detail["reason"] == "syntax_error"
    (tree / "cognition/worker.py").write_text(WORKER, encoding="utf8")
    (tree / "__init__.py").write_text("raise RuntimeError('boom')\n",
                                      encoding="utf8")
    assert self_rewrite.health_check(tree) is False


def test_probe_generation_and_selection_rules(tmp_path):
    tree = make_tree(tmp_path)
    data = probes.generate_probes(tree, per_function=2)
    assert data["format"] == probes.FORMAT
    assert data["probes"] and not data["dropped"]
    assert all("expected" in probe for probe in data["probes"])
    selected = probes.select_probes(
        data, "dsl.py", changed_symbols=["execute"])
    # Changed-symbol probes are excluded; expected values never reach
    # the runner (and therefore never EVA-side state).
    assert selected
    assert all(probe["function"] != "execute" for probe in selected)
    assert all("expected" not in probe for probe in selected)
    # Target-module probes sort first.
    assert selected[0]["module"] == "dsl"


def test_operator_end_to_end_adopt_and_verify_startup(tmp_path):
    tree = make_tree(tmp_path)
    profile, archived = archive(tmp_path, tree)
    root = tmp_path / "EVA-SelfRewrite"
    report = operator.provision(root, profile, tree)
    assert report["probes"] > 0 and report["verdict_key_created"] is True
    again = operator.provision(root, profile, tree)
    assert again["verdict_key_created"] is False
    assert again["probes_created"] is False
    listed = operator.list_proposals(root, profile)
    assert listed[0]["id"] == archived["id"]
    assert listed[0]["payload"] is True
    assert listed[0]["operator_status"] is None

    # Adoption before evaluation/verdict is refused.
    with pytest.raises(SystemExit, match="not ready_to_adopt"):
        operator.adopt_proposal(root, profile, tree, archived["id"])

    evaluated = operator.evaluate_proposal(
        root, profile, tree, archived["id"])
    assert evaluated["status"] == "pending_external_review"
    assert evaluated["probes_run"] > 0
    state = json.loads(
        (root / "state" / (archived["id"] + ".json")).read_text())
    # Held-out inputs/expected values are not in operator state.
    assert "expected" not in json.dumps(state)
    assert state["probe_ids"] and state["probes_sha256"]

    # Wrong confirmation phrase signs nothing.
    with pytest.raises(SystemExit, match="not signed"):
        operator.sign_verdict(
            root, profile, tree, archived["id"], adopt=True,
            evaluator="owner-review", input_fn=lambda prompt: "yes",
            out=lambda line: None)
    verdict = operator.sign_verdict(
        root, profile, tree, archived["id"], adopt=True,
        evaluator="owner-review",
        input_fn=lambda prompt: f"VERDICT {archived['id'][:8]} ADOPT",
        out=lambda line: None)
    assert verdict["status"] == "ready_to_adopt"

    # Source writes are refused while EVA is running.
    (profile / "daily-status.json").write_text(json.dumps(
        {"stage": "running", "pid": os.getpid()}), encoding="utf8")
    assert operator.eva_running(profile) is True
    with pytest.raises(SystemExit, match="EVA is running"):
        operator.adopt_proposal(root, profile, tree, archived["id"])
    assert (tree / "cognition/worker.py").read_text() == WORKER
    (profile / "daily-status.json").write_text(json.dumps(
        {"stage": "stopped", "pid": os.getpid()}), encoding="utf8")

    adopted = operator.adopt_proposal(root, profile, tree, archived["id"])
    assert adopted["status"] == "adopted"
    assert "return 2" in (tree / "cognition/worker.py").read_text()
    assert operator.verify_startup(root, profile, tree)["status"] == "healthy"

    # A later breakage is rolled back by pre-start verification.
    (tree / "cognition/worker.py").write_text("def broken(:\n",
                                              encoding="utf8")
    recovered = operator.verify_startup(root, profile, tree)
    assert recovered["status"] == "recovered_by_rollback"
    assert (tree / "cognition/worker.py").read_text() == WORKER


def test_operator_rollback_and_root_containment(tmp_path):
    tree = make_tree(tmp_path)
    profile, archived = archive(tmp_path, tree)
    root = tmp_path / "EVA-SelfRewrite"
    with pytest.raises(SystemExit, match="outside the EVA profile"):
        operator.provision(profile / "inside", profile, tree)
    operator.provision(root, profile, tree)
    operator.evaluate_proposal(root, profile, tree, archived["id"])
    operator.sign_verdict(
        root, profile, tree, archived["id"], adopt=True,
        evaluator="owner-review",
        input_fn=lambda prompt: f"VERDICT {archived['id'][:8]} ADOPT",
        out=lambda line: None)
    operator.adopt_proposal(root, profile, tree, archived["id"])
    result = operator.rollback(root, profile, tree)
    assert result["status"] == "rolled_back"
    assert (tree / "cognition/worker.py").read_text() == WORKER
    state = json.loads(
        (root / "state" / (archived["id"] + ".json")).read_text())
    assert state["status"] == "rolled_back"


def test_operator_rejecting_verdict_blocks_adoption(tmp_path):
    tree = make_tree(tmp_path)
    profile, archived = archive(tmp_path, tree)
    root = tmp_path / "EVA-SelfRewrite"
    operator.provision(root, profile, tree)
    operator.evaluate_proposal(root, profile, tree, archived["id"])
    rejected = operator.sign_verdict(
        root, profile, tree, archived["id"], adopt=False,
        evaluator="owner-review",
        input_fn=lambda prompt: f"VERDICT {archived['id'][:8]} REJECT",
        out=lambda line: None)
    assert rejected["status"] == "rejected"
    with pytest.raises(SystemExit, match="not ready_to_adopt"):
        operator.adopt_proposal(root, profile, tree, archived["id"])
    assert (tree / "cognition/worker.py").read_text() == WORKER


def test_auto_cycle_recovers_from_probe_shortage_hold(tmp_path):
    # Fewer than MIN_PROBES probes: hold, never adopt on a token set.
    # Once a full probe set is provisioned, the next automatic cycle
    # re-evaluates the held proposal and adopts it -- no manual step.
    tree = make_tree(tmp_path)
    profile, archived = archive(tmp_path, tree)
    root = tmp_path / "EVA-SelfRewrite"
    operator.provision(root, profile, tree)
    probe_path = root / "probes" / "probes.json"
    full = json.loads(probe_path.read_text(encoding="utf8"))
    assert len(full["probes"]) >= operator.MIN_PROBES
    probe_path.write_text(
        canonical({**full, "probes": []}), encoding="utf8")

    result = operator.auto_cycle(root, profile, tree)
    assert result["results"][0]["status"] == "held_no_probes", result
    assert (tree / "cognition/worker.py").read_text() == WORKER
    # A token set below the floor is still short: stays held.
    probe_path.write_text(
        canonical({**full, "probes": full["probes"][:3]}),
        encoding="utf8")
    result = operator.auto_cycle(root, profile, tree)
    assert result["results"][0]["status"] == "held_no_probes", result
    assert (tree / "cognition/worker.py").read_text() == WORKER

    probe_path.write_text(canonical(full), encoding="utf8")
    result = operator.auto_cycle(root, profile, tree)
    assert result["results"][0]["status"] == "adopted", result
    assert "return 2" in (tree / "cognition/worker.py").read_text()
    state = json.loads(
        (root / "state" / (archived["id"] + ".json")).read_text())
    assert state["probes_run"] >= operator.MIN_PROBES
