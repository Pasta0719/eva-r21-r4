"""Replay the audited A/B prefix and run only C in a new evidence series."""
import argparse
import asyncio
from contextlib import contextmanager
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

import run_growth as supervisor
from observe import Snapshot, inventory
from protocol import (ROOT, atomic, file_sha, files, implementation, read, sha, stamp)

FORMAT = "eva-r21-c-recheck/1"
ACTIVITY_SECONDS = 1200
PARENT_SHA = "69a1ac9ffc8219f576b2e1c7b08fe1f6fb952920b8da47209b42d1561160351c"
PARENT_SIZE = 2053724
PARENT_SOURCES = {
    "work/growth/run_growth.py": "df1f605628d85f3691b4bd4497457a1d374575379d390f0ec7413568c53fe862",
    "work/growth/worker.py": "106a30ca0d187b9e59a94c8e991957f13862b3089192b59e3b1b7a15e933aa66",
}
C_NAME = "C-001"
insist = supervisor.insist


@contextmanager
def preserved(archive):
    # Parse the same verified bytes; do not reopen a replaceable path.
    with archive.open("rb") as stream:
        payload = stream.read(PARENT_SIZE + 1)
    insist(len(payload) == PARENT_SIZE and sha(payload) == PARENT_SHA, "preserved_archive_sha256_mismatch")
    with tempfile.TemporaryDirectory(prefix="eva-c-parent-") as directory:
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tar:
            members = tar.getmembers()
            insist(all(item.isfile() or item.isdir() for item in members), "invalid_parent_archive_member")
            tar.extractall(directory, filter="data")
        yield Path(directory) / "runs" / "multiskill-001"


def source_before():
    current = implementation()
    current.pop("work/growth/recheck_c.py")
    return {**current, **PARENT_SOURCES}


def parent_checkpoint(parent, scratch):
    from analyse import checkpoint, guard_private_examples

    manifest, state, result = (read(parent / key) for key in ("manifest.json", "state.json", "result.json"))
    insist(result["verdict"] == "BLOCKED" and result["manifest_sha256"] == file_sha(parent / "manifest.json")
           and state["active"]["name"] == "C-003" and state["active"]["phase"] == "C"
           and set(state["completed"]) == {"A", "B"} and state["terminal"] is None
           and manifest["mode"] == "real_linux_isolated", "not_the_preserved_blocked_c_trial")
    failed = read(parent / "evidence/C-003/process.json")
    insist(failed["exit"] == -9 and failed["closed"] is None, "original_c_exit_not_verified")
    # Validate the finished prefix, not the interrupted phase or the live profile.
    chain = supervisor.frozen(parent, manifest, {**state, "active": None}, source_inventory=source_before())
    paths = [parent / "evidence" / entry["name"] for entry in chain]
    insist(paths[-1].name == state["completed"]["B"], "b_must_be_last_closed_predecessor")
    previous_budget = 0
    for path in paths:
        close, proc = read(path / "closed.json"), read(path / "process.json")
        insist(proc["exit"] == 0 and proc["closed"] == close["terminal"]
               and close["terminal"]["type"] == "closed"
               and close["terminal"]["reason"] in {"milestone", "phase_deadline", "operator_stop"},
               "parent_process_did_not_close_cleanly")
        database = path / "closed.sqlite"
        insist(supervisor.checked_database(database) == close["database_sha256"], "parent_database_changed")
        with Snapshot(database) as saved:
            insist(inventory(saved) == close["inventory"], "parent_database_inventory_mismatch")
        budget = close["model_budget"]
        insist(type(budget) is int and previous_budget <= budget <= manifest["request_limit"],
               "parent_request_budget_invalid")
        previous_budget = budget
    guard_private_examples(parent, chain)
    review = asyncio.run(checkpoint(parent, paths, "B", scratch))
    insist(review.get("complete") is True and review == read(paths[-1] / "checkpoint.json")
           and review["pair"]["comparison"]["contribution"] == "positive", "independent_pair_not_reproduced")
    close = read(paths[-1] / "closed.json")
    proof = {"parent_archive_sha256": PARENT_SHA, "manifest_sha256": state["manifest"],
             "blocked_result_sha256": file_sha(parent / "result.json"), "original_result": "BLOCKED",
             "original_c_exit": failed["exit"], "attempts": chain, "b_database_sha256": close["database_sha256"],
             "b_request_count": close["model_budget"], "pair": review["pair"]}
    return manifest, paths, proof


def configure_output(root, parent, paths, old, proof):
    insist(proof["b_request_count"] < old["request_limit"], "no_frozen_request_budget_remaining")
    for name in ("evidence", "inputs", "profile", "control"):
        (root / name).mkdir(mode=0o700)
    for source in (parent / "inputs").iterdir():
        shutil.copyfile(source, root / "inputs" / source.name)
    shutil.copyfile(parent / "evidence/blind.json", root / "evidence/blind.json")
    initial = root / "profile/eva.sqlite"
    shutil.copyfile(paths[-1] / "closed.sqlite", initial)
    insist(supervisor.checked_database(initial) == proof["b_database_sha256"], "b_snapshot_copy_changed")
    atomic(root / "parent-audit.json", proof)
    manifest = {**old, "format": FORMAT, "sources": implementation(), "phase_seconds": ACTIVITY_SECONDS,
                "deadline_epoch": None, "at": stamp(), "start_command": sys.argv,
                "parent_audit_sha256": file_sha(root / "parent-audit.json")}
    atomic(root / "manifest.json", manifest)
    state = {"manifest": file_sha(root / "manifest.json"), "active": None, "attempts": [], "completed": {},
             "requests": proof["b_request_count"], "used_seconds": {}, "resume_database": proof["b_database_sha256"],
             "terminal": None}
    atomic(root / "state.json", state)
    return manifest, state


def runtime(root, deps, old):
    insist(sys.platform == "linux" and sys.version_info[:2] == (3, 12) and deps == Path(old["deps"])
           and supervisor.dependencies(deps) == old["versions"]
           and file_sha(Path(sys.executable).resolve()) == old["python_sha256"]
           and file_sha(Path(shutil.which("bwrap") or "/missing")) == old["bubblewrap_sha256"]
           and files(deps) == old["dependency_files"], "runtime_changed_since_original_precommit")
    command = supervisor.sandbox(deps, root / "profile", root / "inputs", root / "control")
    protection = supervisor.check_sandbox(command, root)
    insist(supervisor.windows_provider(old["approved_provider"]) == old["provider"], "lamq_listener_instance_changed")
    insist(supervisor.model(root) == old["model"], "lamq_model_metadata_changed")
    return protection


def regrade(root, paths, proof, old, scratch):
    from analyse import checkpoint, guard_private_examples

    manifest, state = read(root / "manifest.json"), read(root / "state.json")
    insist(manifest["format"] == FORMAT and manifest["sources"] == implementation()
           and state["manifest"] == file_sha(root / "manifest.json")
           and manifest["parent_audit_sha256"] == file_sha(root / "parent-audit.json")
           and read(root / "parent-audit.json") == proof
           and manifest["phase_seconds"] == ACTIVITY_SECONDS
           and all(manifest[k] == old[k] for k in ("inputs", "blind_sha", "provider", "approved_provider",
                   "model", "criteria", "mode", "inference", "request_limit", "deps", "dependency_files",
                   "versions", "python_sha256", "bubblewrap_sha256")),
           "recheck_manifest_or_parent_changed")
    insist(manifest["protection"]["exit"] == 0 and
           re.fullmatch(r"net:\[\d+\]", manifest["protection"]["isolated_net"]), "c_sandbox_preflight_missing")
    insist(files(root / "inputs") == old["inputs"] and
           file_sha(root / "evidence/blind.json") == old["blind_sha"], "observations_or_blind_changed")
    insist(state["active"] is None and len(state["attempts"]) == 1
           and state["attempts"][0]["name"] == C_NAME, "c_did_not_close_cleanly")
    out = root / "evidence" / C_NAME
    seal = read(out / "seal.json")
    actual = files(out)
    insist(actual.pop("seal.json") == state["attempts"][0]["seal"]
           and seal == {"format": supervisor.GROWTH_FORMAT, "source": state["manifest"],
                        "command_exit": 0, "previous": {}, "files": actual}, "c_seal_mismatch")
    config, boot, close, process = (read(out / k) for k in ("launch.json", "boot.json", "closed.json", "process.json"))
    original = read(paths[-1] / "closed.json")["inventory"]
    launch = config["config"]
    terminal = close["terminal"]
    insist(config["resume_database"] == proof["b_database_sha256"] and
           config["boot_expected"] == boot["inventory"] == original
           and launch["token"] == boot["token"] == terminal["token"]
           and launch["phase"] == boot["phase"] == "C"
           and launch["seconds"] == ACTIVITY_SECONDS and launch["initialize"] is False
           and launch["observe_full_window"] is True and launch["skill_b"] == proof["pair"]["b"]["skill"]
           and config["provider"] == close["provider"] == old["provider"]
           and process["exit"] == 0 and process["closed"] == terminal and terminal["type"] == "closed"
           and terminal["reason"] in {"phase_deadline", "operator_stop"}
           and supervisor.checked_database(out / "closed.sqlite") == close["database_sha256"]
           and state["resume_database"] == close["database_sha256"]
           and proof["b_request_count"] <= state["requests"] == close["model_budget"] <= old["request_limit"],
           "c_terminal_or_cold_binding_invalid")
    with Snapshot(out / "closed.sqlite") as saved:
        current = inventory(saved)
        insist(current == close["inventory"] and current["identity"]["id"] == original["identity"]["id"]
               and all(current["skills"].get(k) == v for k, v in original["skills"].items()),
               "cold_inheritance_missing")
    guard_private_examples(root, state["attempts"])
    review = asyncio.run(checkpoint(root, [*paths, out], "C", scratch, pair=proof["pair"]))
    insist(review == read(out / "checkpoint.json")
           and state["completed"] == ({"C": C_NAME} if review["complete"] else {}),
           "independent_application_not_reproduced")
    if terminal["reason"] != "phase_deadline" or (
            close["stop"] and close["stop"]["reason"] != "phase_deadline"):
        return "BLOCKED", "c_observation_stopped_early", review
    insist(process["closed_elapsed_s"] >= ACTIVITY_SECONDS, "c_deadline_reported_before_activity_window")
    if review["complete"]:
        return "PASS", "independent_c_application_reproduced", review
    if any(item["status"] == "BLOCKED" for item in review["pending"]):
        return "BLOCKED", "c_application_evidence_incomplete", review
    return "FAIL", "no_verified_c_application_depends_on_b", review


def print_result(status, reason, root=None, **details):
    body = {"format": FORMAT, "verdict": status, "reason": reason, **details}
    if root is not None:
        atomic(root / "result.json", body)
    print(json.dumps(body, ensure_ascii=False), flush=True)
    return {"PASS": 0, "FAIL": 1, "BLOCKED": 2}[status]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit-parent", "run", "verify", "stop", "status"))
    parser.add_argument("directory", nargs="?", type=Path)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--deps", type=Path)
    args = parser.parse_args(argv)
    output = args.directory.resolve() if args.directory else None
    if args.action != "audit-parent" and output is None:
        parser.error("directory is required")
    if args.action in {"run", "verify", "audit-parent"} and args.parent is None:
        parser.error("--parent is required")
    write_to = None
    lock = None
    try:
        if args.action in {"status", "stop"}:
            insist(read(output / "manifest.json")["format"] == FORMAT, "not_a_c_recheck_directory")
            if args.action == "stop":
                insist((output / "runner.lock").is_file(), "no_active_c_recheck")
                atomic(output / "control/stop-request.json", {"reason": "operator", "at": stamp()})
                print("C_RECHECK_GRACEFUL_STOP_REQUESTED")
            else:
                print(json.dumps({"state": read(output / "state.json"),
                                  "result": read(output / "result.json") if (output / "result.json").is_file()
                                  else None}, ensure_ascii=False))
            return 0
        with preserved(args.parent) as parent, tempfile.TemporaryDirectory(prefix="eva-c-audit-") as scratch:
            old = read(parent / "manifest.json")
            deps = (args.deps or Path(old["deps"])).resolve()
            supervisor.python_env(deps)
            old, paths, proof = parent_checkpoint(parent, Path(scratch))
            if args.action == "audit-parent":
                print(json.dumps({"audit": "PARENT_AB_REPRODUCED", **proof}, ensure_ascii=False))
                return 0
            if args.action == "run":
                output.mkdir(mode=0o700, exist_ok=False)
                with (output / "runner.lock").open("x") as f:
                    f.write(str(__import__("os").getpid()))
                lock = output / "runner.lock"
                write_to = output
                manifest, state = configure_output(output, parent, paths, old, proof)
                manifest["protection"] = runtime(output, deps, old)
                manifest["deadline_epoch"] = time.time() + ACTIVITY_SECONDS + supervisor.SHUTDOWN_GRACE_SECONDS
                atomic(output / "manifest.json", manifest)
                state["manifest"] = file_sha(output / "manifest.json")
                atomic(output / "state.json", state)
                supervisor.phase(output, manifest, state, deps, "C", predecessors=paths)
            else:
                insist(not (output / "runner.lock").exists(), "c_recheck_still_running_or_abandoned")
            status, reason, review = regrade(output, paths, proof, old, Path(scratch))
            return print_result(status, reason, write_to, parent=proof, c=review)
    except (supervisor.Blocked, OSError, ValueError, KeyError, TypeError, ImportError,
            subprocess.SubprocessError, tarfile.TarError) as exc:
        return print_result("BLOCKED", str(exc)[:220], write_to)
    finally:
        if lock is not None:
            lock.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
