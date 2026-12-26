"""Daily CLI and Qt lifecycle with separate evaluator process.

Public handoff and model decisions are test fixtures. The launch, scheduler,
request publication, evaluation intake, worker, adoption and stop are real.
"""
import hashlib
import json

from r4_citation_fixture import select as citation_fixture, text as source_text
import os
from pathlib import Path
import runpy
import sqlite3
import subprocess
import sys
import time

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import httpx
import pytest

from eva.app import EVA
from eva.daily import Daily, LAMQ, MODEL
from eva.cognition.daily_wire_exposure import FORMAT, literal
from eva.kernel import canonical, digest
from eva.learning import input_signature
from eva.research import public_lane
from test_daily_audit_fixes import SPEC as NORMAL_SPEC, TASK as NORMAL_TASK
from test_daily_desktop import SAMPLE


ROOT = Path(__file__).resolve().parents[1]
LENGTH_SPEC = {**NORMAL_SPEC, "criterion": "識別子の文字数", "output_type": "num"}
LENGTH_TASK = {**NORMAL_TASK, "criterion": LENGTH_SPEC["criterion"],
               "output_type": "num", "operation": "観測地点識別子の文字数を数える"}
PROFILES = {
    "normalization": (NORMAL_SPEC, NORMAL_TASK, "ascii-trim-lower/1"),
    "identifier-length": (LENGTH_SPEC, LENGTH_TASK, "ascii-identifier-length/1"),
}


def model_fixture(request, task):
    if request.method == "GET":
        return httpx.Response(200, json={"data": [{"id": MODEL, "context_length": 8192}]})
    try:
        packet = json.loads(json.loads(request.content)["messages"][-1]["content"])
    except (ValueError, TypeError, KeyError):
        return httpx.Response(400)
    if packet.get("cognition_stage") == "learn":
        result = {"dataset": packet["datasets"][0]["id"]}
    else:
        menu = packet.get("available_actions", [])
        ref = next(iter(packet.get("sources", [])), {})
        action = ("learn" if "learn" in menu else "prepare_learning"
                  if "prepare_learning" in menu and ref else "wait")
        if packet.get("budget_phase") == "select":
            # Split budget protocol: selection returns the action only;
            # the completion call then carries the full assessment.
            result = {"action": action}
            return httpx.Response(200, json={"choices": [{"message": {
                "content": json.dumps(result, ensure_ascii=False)}, "finish_reason": "stop"}]})
        result = {
            "action": action, "goal": "観測地点の表記を検証する", "hypothesis": "地点表記を統一できる",
            "source": ref.get("id", "") if action == "prepare_learning" else "",
            "quote": ref.get("text", "")[:42].strip() if action == "prepare_learning" else "",
            "question": "観測地点の表記を揃えられるか？", "missing": "観測地点を正規化する能力が必要",
            "understanding": "資料中に観測地点の記録がある", "reason": "地点の表記を照合する",
        }
        if action == "prepare_learning":
            result["learning_task"] = task
        citation_fixture(packet, result, ref)
    return httpx.Response(200, json={"choices": [{"message": {
        "content": json.dumps(result, ensure_ascii=False)}, "finish_reason": "stop"}]})


def fixture_gui(seed, profile):
    _, task, _ = PROFILES[profile]
    upstream_configure = Daily.configure

    def configure(daily, app):
        upstream_configure(daily, app)
        app.resources.pressure = lambda *_: .1
        app.configure(semantic_memory=False, initiative=False)
        app.registry.transports[LAMQ] = httpx.MockTransport(lambda request: model_fixture(request, task))
        if seed:
            daily.permit(True)
            batch = {"epoch": daily.epoch, "query": "river monitoring", "at": "fixture",
                     "sources": [public_lane.source(SAMPLE[0])]}
            daily.ingest(app, {"batches": [{**batch, "id": digest(batch)}]})
            daily.permit(False)

    Daily.configure = configure
    # Force only discovery timing; use the real registry and mocked LAMQ.
    start = EVA.start

    async def start_with_fixture(app):
        await start(app)
        await app.registry.refresh()

    EVA.start = start_with_fixture
    runpy.run_module("eva", run_name="__main__", alter_sys=True)


@pytest.mark.parametrize("research", tuple(PROFILES))
def test_launch_cli_supplies_adopts_and_reopens(tmp_path, research):
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        # Secure inbox reads refuse root (ordinary_OS_user_required);
        # without this the adoption wait just times out.
        pytest.skip("secure inbox reads require an ordinary (non-root) OS user")
    try:
        import PySide6.QtWidgets  # noqa: F401
    except ImportError:
        pytest.skip("Qt GUI tests need loadable PySide6")
    spec, task, reference_id = PROFILES[research]
    profile, inbox, pool = (tmp_path / name for name in ("daily", "inbox", "pool"))
    inbox.mkdir()
    pool.mkdir()
    private = Ed25519PrivateKey.generate()
    key_path = pool / "fixture-only.pem"
    fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(private.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                           serialization.NoEncryption()))
    public = private.public_key().public_bytes_raw().hex()
    source = public_lane.source(SAMPLE[0])
    anchor = digest([source["url"], source["body"]])
    catalogue = pool / "catalogue.json"
    public_lane.publish(catalogue, {"approved_files": {}})
    review_queue = pool / "review.json"

    environ = {k: v for k, v in os.environ.items() if not k.upper().startswith("EVA_")}
    environ.update(QT_QPA_PLATFORM="offscreen", PYTHONDONTWRITEBYTECODE="1")
    evaluator = [sys.executable, "-B", str(ROOT / "work/operator/daily_evaluation_supply.py"),
                 "--requests", str(profile / "evaluation-requests.json"), "--pool", str(pool),
                 "--inbox", str(inbox), "--ledger", str(pool / "ledger.sqlite"),
                 "--private-key", str(key_path), "--review-queue", str(review_queue)]

    review_inbox = tmp_path / "reviewed"
    reviewer = Ed25519PrivateKey.generate()
    if research == "identifier-length":
        review_inbox.mkdir()
        evaluator.extend(["--reviewed-dir", str(review_inbox), "--reviewer-public-key",
                          reviewer.public_key().public_bytes_raw().hex()])

    def wait_for(proc, path, accepts):
        deadline = time.monotonic() + 75
        while time.monotonic() < deadline:
            assert proc.poll() is None, f"Daily closed before {path.name}: {proc.returncode}"
            data = public_lane.read(path)
            if accepts(data):
                return data
            time.sleep(.2)
        raise AssertionError(f"Timed out waiting for {path.name}: {public_lane.read(path)}")

    def launch(seed):
        args = [sys.executable, "-B", str(Path(__file__).resolve()), str(int(seed)), research, "--daily",
                "--data-dir", str(profile), "--experiment-dir", str(profile / "experiments"),
                "--evaluation-inbox", str(inbox), "--evaluation-signer", public]
        return subprocess.Popen(args, cwd=ROOT / "work/EVA", env=environ)

    status_path = profile / "daily-status.json"

    def closed_genome():
        db = (profile / "eva.db").as_uri() + "?mode=ro"
        with sqlite3.connect(db, uri=True) as connection:
            identity, pointer, body = connection.execute(
                "SELECT i.id, i.current_genome, g.body FROM identity AS i "
                "JOIN genomes AS g ON i.current_genome=g.id WHERE i.singleton=1"
            ).fetchone()
            genome = json.loads(body)
            assert pointer == genome["genome_id"]
            assert pointer == digest({k: v for k, v in genome.items() if k != "genome_id"})
            inherited = genome["inherited_skill_ids"]
            assert len(inherited) == 1
            skill = connection.execute("SELECT body FROM skills WHERE id=?", (inherited[0],)).fetchone()
            assert skill is not None
            return {"identity": identity, "generation": genome["generation"], "genome": pointer,
                    "skill": inherited[0], "skill_row_sha256": hashlib.sha256(skill[0].encode()).hexdigest()}

    def stop(proc, running):
        public_lane.publish(profile / "daily-stop.json", {"instance": running["instance"]})
        assert proc.wait(timeout=35) == 0
        record = public_lane.read(status_path)
        assert record["stage"] == "stopped" and record["instance"] == running["instance"]
        return record

    with launch(True) as proc:
        try:
            initial = wait_for(proc, status_path, lambda r: r.get("stage") == "running")
            request = wait_for(proc, profile / "evaluation-requests.json",
                               lambda r: any(x["status"] == "pending_independent_material" for x in r.get("requests", [])))
            assert len(request["requests"]) == 1 and anchor in request["requests"][0]["sources"]
            assert initial["skills"] == 0
            request_id = request["requests"][0]["id"]
            awaiting = subprocess.run(evaluator, cwd=ROOT / "work/EVA", env=environ,
                                      check=True, capture_output=True, text=True, timeout=30)
            assert json.loads(awaiting.stdout) == {"new_issuance": 0, "waiting_for_qualified_material": 1}
            review = public_lane.read(review_queue)
            # The review queue carries the operation wording too: the
            # independent author re-derives the task from it.
            assert review["requests"] == [{"request": request_id, "identity": initial["identity"],
                "research_sources": [anchor], "task": {k: task[k] for k in ("dataset", "criterion", "input_type", "output_type")},
                "operation": task["operation"],
                "state": "requires_independent_review", "reason": "no_approved_match"}]
            assert not list(inbox.iterdir())
            assert public_lane.read(status_path)["skills"] == 0
            assert public_lane.read(profile / "evaluation-requests.json")["requests"][0]["id"] == request_id
            print("DAILY_UNAPPROVED_MATERIAL_HELD_FOR_REVIEW")
            # Independent fixture custody supplies raw inputs only, never expected values.
            records = pool / "records"
            records.mkdir()
            def record(name, value):
                data = canonical(value).encode()
                (records / name).write_bytes(data)
                return {"file": name, "sha256": hashlib.sha256(data).hexdigest()}
            samples = {"training": [" ALTA  ", " NR ", "EAST", "P-20 "],
                       "holdout": [" UNSEEN-2", " WEST ", " RIM", " B-77"],
                       "replay": ["  NEWLAB  "]}
            if research == "identifier-length":
                samples = {"training": ["ALT-Z5", "NX", "ES8", "Y"],
                           "holdout": ["XLL-2", "Z3", "RK9", "V"],
                           "replay": ["NLC-Q7P"]}
            files = {split: record(split + ".json", {"format": "eva-daily-evaluator-records/1",
                "split": split, "origin": "fixture independent record " + split, "inputs": entries})
                for split, entries in samples.items()}
            inventory = wait_for(proc, profile / "evaluation-exposure.json",
                                 lambda data: request_id in data.get("requests", []))
            assert inventory["format"] == FORMAT and inventory["identity"] == initial["identity"]
            assert literal("river") in inventory["literal_fields"]
            assert "River sediment monitoring" not in canonical(inventory)
            def exposure(data):
                return {**record("exposure.json", data), "kind": FORMAT}
            def policy(exposed):
                return record("policy.json", {**spec, "format": "eva-daily-material-author-policy/1",
                    "reference": reference_id, "research_sources": [anchor],
                    "records": files, "exposure_inventory": exposed})["sha256"]
            author = [sys.executable, "-B", str(ROOT / "work/operator/daily_material_author.py"),
                      "--queue", str(review_queue), "--records", str(records), "--policy", str(records / "policy.json"),
                      "--request", request_id, "--output", str(tmp_path / "unsigned-review")]
            pinned = policy(exposure({"status": "incomplete"}))
            wrong = subprocess.run([*author, "--policy-sha256", "0" * 64], env=environ, capture_output=True, text=True)
            assert wrong.returncode == 2 and "evaluator_policy_digest_mismatch" in wrong.stderr
            incomplete = subprocess.run([*author, "--policy-sha256", pinned], env=environ, capture_output=True, text=True)
            assert incomplete.returncode == 2 and "unbound_exposure_inventory" in incomplete.stderr
            clean_holdout = {"format": "eva-daily-evaluator-records/1", "split": "holdout",
                             "origin": "fixture independent record holdout", "inputs": samples["holdout"]}
            files["holdout"] = record("holdout.json", {**clean_holdout,
                                      "inputs": [" RIVER " if research == "normalization" else "RIVER", *samples["holdout"][1:]]})
            pinned = policy(exposure(inventory))
            overlapping = subprocess.run([*author, "--policy-sha256", pinned], env=environ, capture_output=True, text=True)
            assert overlapping.returncode == 2 and "input_overlap_or_exposure" in overlapping.stderr
            assert not (tmp_path / "unsigned-review").exists()
            files["holdout"] = record("holdout.json", clean_holdout)
            fixed_pin = policy(exposure(inventory))
            prepared = subprocess.run([*author, "--policy-sha256", fixed_pin], env=environ,
                                      check=True, capture_output=True, text=True, timeout=30)
            authored = json.loads(prepared.stdout)
            assert authored["rows"] == {"training": 4, "holdout": 4, "replay": 1}
            content = (tmp_path / "unsigned-review/candidate.dataset.json").read_bytes()
            assert hashlib.sha256(content).hexdigest() == authored["candidate_sha256"]
            draft = json.loads(content)
            assert draft["non_exposure_attested"] is False
            if research == "identifier-length":
                assert draft["material"]["holdout"]["rows"] == [["XLL-2", 5], ["Z3", 2], ["RK9", 3], ["V", 1]]
            payload = canonical({**draft, "non_exposure_attested": True}).encode()
            # This explicit fixture approval is not part of the author process.
            (pool / "station.dataset.json").write_bytes(content)
            public_lane.publish(catalogue, {"approved_files": {
                "station.dataset.json": hashlib.sha256(content).hexdigest()}})
            refused = subprocess.run(evaluator, env=environ, capture_output=True, text=True, timeout=30)
            assert refused.returncode != 0 and "approved_item_hash_or_attestation" in refused.stderr
            assert not list(inbox.iterdir())
            if research == "identifier-length":
                public_lane.publish(catalogue, {"approved_files": {}})
                approval = {
                    "format": "eva-daily-reviewed-material/1", "request": request_id,
                    "identity": initial["identity"], "candidate_sha256": authored["candidate_sha256"],
                    "decision": "approve_independent_material",
                }
                packet = {"approval": approval, "draft": draft}
                reviewed = review_inbox / (request_id + ".review.json")
                signature = reviewer.sign(canonical(approval).encode()).hex()
                wrong_identity = {**approval, "identity": "different-individual"}
                wrong_request = {**approval, "request": "0" * 64}
                for refusal in (
                    {**packet, "signature": private.sign(canonical(approval).encode()).hex()},
                    {**packet, "signature": signature, "draft": {**draft, "provenance": {}}},
                    *({**packet, "approval": changed,
                       "signature": reviewer.sign(canonical(changed).encode()).hex()}
                      for changed in (wrong_identity, wrong_request)),
                ):
                    public_lane.publish(reviewed, refusal)
                    held = subprocess.run(evaluator, cwd=ROOT / "work/EVA", env=environ,
                                          check=True, capture_output=True, text=True, timeout=30)
                    assert json.loads(held.stdout) == {"new_issuance": 0, "waiting_for_qualified_material": 1}
                    assert not list(inbox.iterdir())
                public_lane.publish(reviewed, {**packet, "signature": signature})
                print("DAILY_SEPARATE_REVIEW_REQUIRED_EXACT_DRAFT_AND_REQUEST")
            else:
                (pool / "station.dataset.json").write_bytes(payload)
                public_lane.publish(catalogue, {"approved_files": {
                    "station.dataset.json": hashlib.sha256(payload).hexdigest()}})
            issued = subprocess.run(evaluator, cwd=ROOT / "work/EVA", env=environ,
                                    check=True, capture_output=True, text=True, timeout=30)
            assert json.loads(issued.stdout)["new_issuance"] == 1
            assert public_lane.read(review_queue)["requests"] == []
            assert list(inbox.glob("*.evidence.json")) == [inbox / (request_id + ".evidence.json")]
            print("EVALUATOR_ISSUED_ONCE_FOR_ORIGINAL_REQUEST")
            adopted = wait_for(proc, status_path, lambda r: r.get("stage") == "running" and r.get("skills") == 1)
            assert adopted["identity"] == initial["identity"]
            # Provisional adoption: skill registered, generation unchanged
            # until certification.
            assert adopted["generation"] == initial["generation"]
            closed = stop(proc, adopted)
            before = closed_genome()
            assert before["identity"] == closed["identity"] and before["generation"] == closed["generation"]

            # Characterization of the legacy Daily lane, NOT a production
            # custody assertion: even after a genuine approval and clean close,
            # the app identity can read the exact labelled holdout from its own
            # profile, not just a signed decision from the evaluator.
            labelled = draft["material"]["holdout"]
            published = [json.loads(path.read_text(encoding="utf-8"))
                         for path in (profile / "evaluation-material").glob("*.json")]
            matches = [artifact for artifact in published if artifact.get("split") == "holdout"]
            assert matches == [labelled]
            print("DAILY_LEGACY_PROFILE_RETAINS_LABELLED_HOLDOUT")
            print("DAILY_ADOPTED_AND_CLEANLY_STOPPED")
        finally:
            if proc.poll() is None:
                proc.kill()
    with launch(False) as proc:
        try:
            resumed = wait_for(proc, status_path, lambda r: r.get("stage") == "running" and
                               r.get("instance") != closed["instance"])
            for key in ("identity", "generation", "skills"):
                assert resumed[key] == closed[key]
            stop(proc, resumed)
            after = closed_genome()
            assert before == after
            public_lane.publish(tmp_path / "checkpoints.json", {"edition": "fixture", "issued": 1,
                                "unsigned_author_receipt": authored, "unsigned_refused": True,
                                "first": closed, "cold": resumed, "genome_before": before, "genome_after": after})
            print("DAILY_COLD_REOPEN_PRESERVED_IDENTITY_AND_SKILL")
        finally:
            if proc.poll() is None:
                proc.kill()


if __name__ == "__main__":
    seed = sys.argv.pop(1) == "1"
    fixture_gui(seed, sys.argv.pop(1))
