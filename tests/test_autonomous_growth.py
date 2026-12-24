"""Fixture qualification of the growth supervisor, never a real-model verdict."""
import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import threading
import time

import pytest
import shutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "work/growth"))

from analyse import Judgment, acquisition, application, checkpoint, grade, guard_private_examples, matched, wire_for, wire_replies
from corpus import create
from eva.dsl import node
from eva.evolution import initial_tasks
from eva.intelligence.backends import _prompt_fingerprint
from eva.kernel import digest
from eva.learning import synthesize
from eva.memory import Store
from observe import Snapshot, acquisitions, inventory, uses
from protocol import GROWTH_FORMAT, MODEL, ROOT, SPEC_SHA, atomic, file_sha, files, implementation, read
import run_growth


def prepare(root, *, mode="fixture"):
    for leaf in ("inputs", "profile", "control", "evidence"):
        (root / leaf).mkdir()
    create(root / "inputs", root / "evidence", seed=391)
    manifest = {"format": GROWTH_FORMAT, "mode": mode, "spec": SPEC_SHA, "sources": implementation(),
                "inputs": files(root / "inputs"), "blind_sha": file_sha(root / "evidence/blind.json"),
                "deadline_epoch": time.time() + 120, "phase_seconds": 30, "request_limit": 80}
    atomic(root / "manifest.json", manifest)
    state = {"manifest": file_sha(root / "manifest.json"), "active": None, "attempts": [], "completed": {},
             "requests": 0, "used_seconds": {}, "resume_database": None, "terminal": None}
    atomic(root / "state.json", state)
    return manifest, state


def test_clean_pause_resumes_same_normal_worker_profile(tmp_path, monkeypatch):
    manifest, state = prepare(tmp_path)
    needs = os.environ.get("EVA_GROWTH_TEST_DEPS", str(Path(pytest.__file__).resolve().parents[1]))
    monkeypatch.setattr(run_growth, "worker_command", lambda deps, profile, inputs, control:
        [sys.executable, "-I", "-S", "-B", str(ROOT / "work/growth/worker.py"), needs,
         str(control), str(profile), str(inputs)])

    def fixture(method, path, body, seconds, stop=None):
        if path == "/v1/models":
            payload = {"data": [{"id": MODEL, "context_length": 8192}]}
            return 200, "application/json", json.dumps(payload).encode(), None
        return 503, "application/json", b"{}", None

    monkeypatch.setattr(run_growth, "upstream", fixture)
    for index in (1, 2):
        attempt = f"A-{index:03d}"

        def stop_after_boot():
            for _ in range(200):
                if (tmp_path / "evidence" / attempt / "boot.json").is_file():
                    atomic(tmp_path / "control" / attempt / "stop", {"reason": "operator"})
                    return
                time.sleep(.05)

        stopper = threading.Thread(target=stop_after_boot, daemon=True)
        stopper.start()
        assert run_growth.phase(tmp_path, manifest, state, needs, "A") == "operator_stop"
        stopper.join()
        assert run_growth.frozen(tmp_path, manifest, state, resume=True)
        assert not state["completed"]
    assert read(tmp_path / "evidence/A-001/closed.json")["inventory"] == read(
        tmp_path / "evidence/A-002/boot.json")["inventory"]
    with pytest.raises(run_growth.Blocked, match="fixture_evidence"):
        run_growth.adjudicate(tmp_path, manifest, state)
    (tmp_path / "evidence/A-001/stdout.log").write_bytes(b"tampered")
    with pytest.raises(run_growth.Blocked, match="evidence_changed"):
        run_growth.frozen(tmp_path, manifest, state)


def test_abnormal_exit_locks_checkpoint(tmp_path, monkeypatch):
    manifest, state = prepare(tmp_path)
    monkeypatch.setattr(run_growth, "worker_command", lambda *_: [sys.executable, "-c", "raise SystemExit(7)"])
    with pytest.raises(run_growth.Blocked, match="without_clean"):
        run_growth.phase(tmp_path, manifest, state, Path("."), "A")
    assert read(tmp_path / "evidence/A-001/process.json")["exit"] == 7
    assert not state["completed"]
    with pytest.raises(run_growth.Blocked, match="unclosed_attempt"):
        run_growth.frozen(tmp_path, manifest, state, resume=True)


def test_mismatched_inputs_and_missing_completion_cannot_pass(tmp_path, monkeypatch):
    manifest, state = prepare(tmp_path, mode="real_linux_isolated")
    with pytest.raises(run_growth.Blocked, match="incomplete"):
        run_growth.adjudicate(tmp_path, manifest, state)
    state["completed"]["A"] = "../../borrowed"
    with pytest.raises(run_growth.Blocked, match="completion_index"):
        run_growth.frozen(tmp_path, manifest, state)
    state["completed"].clear()
    monkeypatch.setattr(run_growth, "implementation", lambda: {"source.py": "changed"})
    with pytest.raises(run_growth.Blocked, match="source_or_spec"):
        run_growth.frozen(tmp_path, manifest, state)


def test_loopback_listener_must_match_external_approval(monkeypatch):
    class Probe:
        returncode = 0
        stdout = json.dumps({"image_sha256": "a" * 64, "launch_sha256": "b" * 64,
                             "executable": "fixture.exe", "process_id": 11}).encode()

    monkeypatch.setattr(run_growth.subprocess, "run", lambda *args, **kwargs: Probe())
    with pytest.raises(run_growth.Blocked, match="not_independently_approved"):
        run_growth.windows_provider({"image_sha256": "0" * 64, "launch_sha256": "b" * 64})
    assert run_growth.windows_provider({"image_sha256": "a" * 64, "launch_sha256": "b" * 64})["process_id"] == 11


def test_model_wire_cannot_contain_sealed_evaluation_rows(tmp_path):
    prepare(tmp_path)
    path = tmp_path / "evidence/A-001/wire"
    path.mkdir(parents=True)
    attempts = [{"name": "A-001"}]
    atomic(path / "000001.request", {"messages": [{"content": "ordinary reasoning"}]})
    guard_private_examples(tmp_path, attempts)
    heldout = read(next((tmp_path / "inputs").glob("*holdout.json")))
    for leak in (heldout["rows"][0], heldout["custody_marker"]):
        atomic(path / "000001.request", {"messages": [{"content": json.dumps({"payload": leak})}]})
        with pytest.raises(Judgment, match="protected_evaluation_leaked"):
            guard_private_examples(tmp_path, attempts)


def test_matched_learning_reproduces_positive_and_rejects_unused_a(tmp_path):
    base, later, _ = initial_tasks()
    training = replace(base, holdout=[])
    a = synthesize(training, {})[0][0]["program"]
    available = {"a": a}
    training = replace(later, holdout=[])
    trials, count = synthesize(training, available, "reuse")
    b = trials[0]["program"]
    blind = [[x, 3 * (1.75 * x * x + 11) - 7] for x in range(200, 216)]
    receipt = {"format": "eva-ordinary-synthesis/1", "training": digest(later.training),
               "holdout": digest(later.holdout), "available_in_order": ["a"], "available_sha256": digest(available),
               "stages": [{"strategy": "reuse", "attempts": count,
                           "frontier": [digest(row["program"]) for row in trials[:4]]}]}
    learned = {"task": later, "record": {"executable_representation": b}, "candidate": {"ordinary_search": receipt}}
    proof = asyncio.run(matched(learned, "a", available, blind, tmp_path))
    # Analytic affine fitting solves both arms in one counted attempt;
    # A's contribution shows as succeeding in the reuse stage (without
    # A the search falls through to compose) with a smaller program.
    assert proof["with_a"]["blind_exact"] and proof["contribution"] == "positive"
    assert proof["with_a"]["attempts"] <= proof["without_a"]["attempts"]
    assert proof["with_a"]["success_stage"] == "reuse"
    assert proof["without_a"]["success_stage"] == "compose"
    assert proof["with_a"]["program_nodes"] < proof["without_a"]["program_nodes"]
    learned["record"]["executable_representation"] = synthesize(training, {})[0][0]["program"]
    with pytest.raises(Judgment, match="a_not_used"):
        asyncio.run(matched(learned, "a", available, blind, tmp_path))


def test_unadopted_b_is_not_inherited(tmp_path):
    store = Store(tmp_path / "profile.sqlite")
    try:
        item = {"kind": "cognition_session", "journal": [{"kind": "skill_result", "action": "learn",
            "status": "adopted", "skill_ids": ["b"], "parent_result_binding": {"event": "forged"}}]}
        store.put("operational", "session", item)
        with pytest.raises(Judgment, match="ordinary_adoption"):
            acquisition(store, {"a"}, [], tmp_path)
    finally:
        store.close()


def test_c_requires_b_in_the_executed_program_and_in_model_selection(tmp_path):
    store = Store(tmp_path / "profile.sqlite")
    reason, plan = "0" * 64, "1" * 64
    def diagnostics(sha):
        return [{"wire_prompt_sha256": sha, "http_request_started": True,
                 "http_response_received": True, "status": "decoded"}]

    intent = {"action": "calculate", "question": "照合できるか", "goal": "測定値を求める"}
    choice = {"steps": [{"op": "K1", "type": "num", "args": ["S1.x"]}]}
    journal = [
        {"kind": "interpretation", "question": intent["question"], "goal": intent["goal"],
         "provenance": True, "diagnostics": diagnostics(reason)},
        {"kind": "validated_plan", "execution_key": "run", "plan": choice, "diagnostics": diagnostics(plan)},
        {"kind": "measured_result", "action": "calculate", "status": "reproduced",
         "skill_ids": ["b"], "outputs": [4], "execution_key": "run", "isolated_outcome_receipt": "result"},
    ]
    wire = [(1, reason, {"cognition_stage": "reason", "session": {"id": "s"}}, intent),
            (2, plan, {"cognition_stage": "calculate", "skills": [{"id": "K1"}]}, choice)]
    b = {"input_type": "num", "output_type": "num",
         "ast": node("add", "num", node("input", "num"), node("const", "num", value=1))}
    program = {"input_type": "bool", "output_type": "num",
               "ast": node("call", "num", node("const", "num", value=3), skill="b")}
    row = {"session": "s", "execution": "run", "genome": store.genome()["genome_id"], "programs": [program],
           "skill_ids": ["b"], "aliases": {"K1": "b"}, "plan_sha256": digest(choice), "output_sha256": digest([4])}
    try:
        store.put("operational", "s", {"kind": "cognition_session", "journal": journal})
        store.put("operational", "executed-skill-plan:result", row)
        observed = asyncio.run(application(store, "b", set(), wire, {"b": b}, tmp_path))
        assert observed["b"] == "b" and observed["plan_wire"] == 2
        with pytest.raises(Judgment, match="wire_not_unique"):
            asyncio.run(application(store, "b", set(), wire[:1], {"b": b}, tmp_path))
        constant = {**program, "ast": node("const", "num", value=4)}
        dead_branch = {**program, "ast": node("if", "num", node("const", "bool", value=False),
                                            program["ast"], constant["ast"])}
        store.put("operational", "executed-skill-plan:result", {**row, "programs": [dead_branch]})
        with pytest.raises(Judgment, match="b_not_executed"):
            asyncio.run(application(store, "b", set(), wire, {"b": b}, tmp_path))
        cancelled_value = {**program, "ast": node(
            "add", "num",
            node("mul", "num", program["ast"], node("const", "num", value=0)), constant["ast"])}
        store.put("operational", "executed-skill-plan:result", {**row, "programs": [cancelled_value]})
        with pytest.raises(Judgment, match="does_not_affect_c_output"):
            asyncio.run(application(store, "b", set(), wire, {"b": b}, tmp_path))
        store.put("operational", "executed-skill-plan:result", {**row, "programs": [constant]})
        with pytest.raises(Judgment, match="b_not_used"):
            asyncio.run(application(store, "b", set(), wire, {"b": b}, tmp_path))
    finally:
        store.close()


def test_wire_parser_accepts_only_completed_response(tmp_path):
    (tmp_path / "wire").mkdir()
    packet, response = {"cognition_stage": "learn"}, {"dataset": "D1"}
    body = {"model": MODEL, "max_tokens": 128, "stream": False,
            "messages": [{"role": "user", "content": json.dumps(packet)}]}
    atomic(tmp_path / "wire/000001.request", body)
    atomic(tmp_path / "wire/000001.response", {"choices": [{"finish_reason": "stop",
                                                          "message": {"content": json.dumps(response)}}]})
    atomic(tmp_path / "wire.jsonl", {"number": 1, "path": "/v1/chat/completions", "status": 200})
    hashed = _prompt_fingerprint("v1/chat/completions", read(tmp_path / "wire/000001.request"))
    assert wire_for(list(wire_replies(tmp_path)), "learn",
                    [{"wire_prompt_sha256": hashed, "http_request_started": True,
                      "http_response_received": True, "status": "decoded"}],
                    lambda request, answer: request == packet and answer == response) == 1
    atomic(tmp_path / "wire/000001.response", {"choices": [{"finish_reason": "length",
                                                          "message": {"content": json.dumps(response)}}]})
    assert list(wire_replies(tmp_path)) == []


def test_normal_scheduler_a_b_and_c_join_to_independent_grading(tmp_path):
    # The only replaced decisions are the model responses. All four
    # checkpoints use the ordinary scheduler and fresh App/Store instances.
    from test_cognition_session import app_for, assessment
    from test_inquiry_phases import server

    inputs = tmp_path / "inputs"
    evidence = tmp_path / "evidence"
    inputs.mkdir()
    evidence.mkdir()
    (inputs / "z-registry.json").write_text('{"sample": 31}', encoding="utf-8")
    targets = {
        "u": ([-9, -5, -1, 3, 6, 8], [-12, 1, 11, 27], 44, lambda x: x + 14),
        "a": ([-8, -4, 0, 2, 5, 7], [-11, 4, 10, 26], 13, lambda x: 2 * x * x + 7),
        "b": ([-18, -14, -3, 12, 15, 17], [-21, 14, 20, 36], 23, lambda x: 5 * x * x - 11),
    }
    blind = {}
    topics = {"u": "線形観測の関係", "a": "入力の測定関係", "b": "入力の追加校正"}
    for label, (training, holdout, replay, oracle) in targets.items():
        spec = {"dataset": topics[label], "context": "保存値の比較 校正記録 入力",
                "criterion": topics[label], "input_type": "num", "output_type": "num"}
        for split, rows in (("training", [[x, oracle(x)] for x in training]),
                            ("holdout", [[x, oracle(x)] for x in holdout]), ("replay", [[replay]])):
            atomic(inputs / f"{label}-{split}.json", {"format": "eva-observed-examples/1",
                                                       "schema": spec, "split": split, "rows": rows})
        start = {"u": 51, "a": 101, "b": 301}[label]
        blind[topics[label]] = [[x, oracle(x)] for x in range(start, start + 16)]
    atomic(evidence / "blind.json", blind)

    async def drive():
        known = []
        trials = {}
        paths = []
        pair = None
        for number, (letter, target) in enumerate(zip("ABBC", ("u", "a", "b", None)), 1):
            path = evidence / f"{letter}-00{number}"
            path.mkdir()
            (path / "wire").mkdir()
            paths.append(path)
            before = {}
            if number > 1:
                with Snapshot(paths[-2] / "closed.sqlite") as previous:
                    before = inventory(previous)
            atomic(path / "launch.json", {"boot_expected": before})
            captured = []

            def fixture(req):
                data = json.loads(req.content)
                packet = json.loads(data["messages"][-1]["content"])
                stage = packet["cognition_stage"]
                if stage == "learn":
                    id = next(d["id"] for d in packet["datasets"] if d.get("dataset") == topics[target])
                    reply = {"dataset": id}
                elif stage == "calculate":
                    operand = next(item["ref"] for item in packet["variables"] if item["ref"].endswith(".sample"))
                    chosen = packet["skills"][0]  # Fixture picks newest; grader verifies the actual ID.
                    reply = {"steps": [{"op": chosen["id"], "type": "num", "args": [operand]}]}
                else:
                    found = next((source for source in packet["sources"] if "sample" in source.get("text", "")), None)
                    if found is None:
                        found = next((source for source in packet["sources"] if "rows" in source.get("text", "")), None)
                    ref = found["id"] if found else ""
                    quote = ("sample" if "sample" in found["text"] else "rows") if found else ""
                    reply = assessment("calculate" if letter == "C" else "learn", missing=f"{number} 入力の関係を検証",
                                       question=f"{number} 校正結果を説明できるか？",
                                       goal=f"{number} 保存値の関係を確認する", source=ref,
                                       quote=quote)
                res = server(reply)
                captured.append((req.content, res.content))
                return res

            app, backend = await app_for(tmp_path, fixture)
            try:
                if number == 1:
                    for selected in sorted(inputs.iterdir()):
                        await app.perception.import_file(selected)
                    await app.tick(wait=True)
                app.configure(background_reasoning=True)
                for _ in range(16):
                    await app.tick(wait=True)
                    if letter == "C" and list(uses(app.store, known[-1])):
                        break
                    new = list(acquisitions(app.store, known))
                    if letter != "C" and new:
                        known.extend(new[0][1]["skill_ids"])
                        break
                else:
                    pytest.fail(f"normal scheduler did not reach {letter}: {[(r['stage'], r.get('reason')) for _, r in app.store.rows('operational', kind='cognition_session')]}")
            finally:
                await app.close()
                await backend.close()
            shutil.copyfile(tmp_path / "eva.db", path / "closed.sqlite")
            with (path / "wire.jsonl").open("w", encoding="utf-8") as register:
                for i, (request, response) in enumerate(captured, number * 100 + 1):
                    (path / "wire" / f"{i:06d}.request").write_bytes(request)
                    (path / "wire" / f"{i:06d}.response").write_bytes(response)
                    register.write(json.dumps({"number": i, "path": "/v1/chat/completions", "status": 200}) + "\n")
            review = await checkpoint(tmp_path, paths, letter, tmp_path / "eval", pair=pair)
            atomic(path / "checkpoint.json", review)
            if number == 2:
                assert review["complete"] is False
                assert review["observed"] == [known[1]]
                assert review["pending"][0]["reason"] == "no_inherited_dependency"
            else:
                assert review["complete"] is True, review
                trials[letter] = path.name
            if number == 3:
                pair = review["pair"]
                assert pair["a"]["skill"] == known[1] and pair["b"]["skill"] == known[2]
                assert known[0] in pair["comparison"]["with_a_inventory"]
                assert pair["comparison"]["without_a_inventory"] == [known[0]]
        proof = await grade(tmp_path, trials, [{"name": path.name} for path in paths], tmp_path / "eval")
        assert proof["b"]["skill"] == known[-1] and proof["c"]["b"] == known[-1]
        assert proof["comparison"]["with_a"]["blind_exact"]
        print("MULTISKILL_FIXTURE " + json.dumps({
            "attempts": [path.name for path in paths], "inherited_skills": len(known),
            "unrelated_skill_retained": known[0] in proof["comparison"]["without_a_inventory"],
            "with_a": proof["comparison"]["with_a"]["attempts"],
            "without_a": proof["comparison"]["without_a"]["attempts"],
            "blind_cases": proof["comparison"]["blind_cases"], "c_calls": proof["c"]["cases_calling_b"],
            "model": "fixture",
        }))

    asyncio.run(drive())


@pytest.mark.parametrize(("reasons", "calls"), [
    (["milestone", "continue_search", "continue_search", "milestone", "milestone"], "ABBBC"),
    (["milestone", "continue_search", "phase_deadline"], "ABB"),
])
def test_supervisor_reuses_remaining_b_budget_until_independent_pair(tmp_path, monkeypatch, reasons, calls):
    manifest, state = prepare(tmp_path, mode="real_linux_isolated")
    dep = tmp_path / "deps"
    dep.mkdir()
    manifest.update(deps=str(dep), versions={}, python_sha256="fixed", bubblewrap_sha256="fixed",
                    dependency_files={}, approved_provider={}, provider={}, model={})
    monkeypatch.setattr(run_growth, "frozen", lambda *_a, **_k: None)
    monkeypatch.setattr(run_growth, "dependencies", lambda *_: {})
    monkeypatch.setattr(run_growth, "file_sha", lambda *_: "fixed")
    monkeypatch.setattr(run_growth, "sandbox", lambda *_: [])
    monkeypatch.setattr(run_growth, "check_sandbox", lambda *_: None)
    monkeypatch.setattr(run_growth, "windows_provider", lambda *_: {})
    monkeypatch.setattr(run_growth, "model", lambda *_: {})
    progress = []

    def phase(_root, _manifest, running, _deps, letter):
        progress.append(letter)
        reason = reasons[len(progress) - 1]
        running["used_seconds"][letter] = running["used_seconds"].get(letter, 0) + 5
        if reason == "milestone":
            running["completed"][letter] = str(len(progress))
        elif reason == "phase_deadline":
            running["terminal"] = reason
        return reason

    monkeypatch.setattr(run_growth, "phase", phase)
    monkeypatch.setattr(run_growth, "adjudicate", lambda _, __, s: 1 if s["terminal"] else 0)
    assert run_growth.continue_run(tmp_path, dep, manifest, state) == (0 if "C" in calls else 1)
    assert "".join(progress) == calls
    assert state["used_seconds"]["B"] == 5 * calls.count("B")
