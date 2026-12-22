"""Run or independently verify the disposable EVA growth experiment."""
import argparse
import asyncio
import base64
from contextlib import closing, ExitStack, contextmanager
from importlib.metadata import distributions
import http.client
import json
import os
from pathlib import Path
import platform
import queue
import re
import secrets
import shutil
import socket
import stat
import subprocess
import sys
import threading
import time

from corpus import create
from observe import Snapshot, inventory, uses
from protocol import (GROWTH_FORMAT, ROOT, SPEC_SHA, MODEL, MAX_CONTEXT, MAX_REQUEST, MAX_RESPONSE,
                      MAX_TOKENS, TIMEOUT, PHASES, append_line, atomic, file_sha, files,
                      implementation, read, stamp)


SHUTDOWN_GRACE_SECONDS = 60


class Blocked(RuntimeError):
    pass


def insist(condition, reason):
    if not condition:
        raise Blocked(reason)


def result(root, status, reason, **values):
    record = {"format": GROWTH_FORMAT, "verdict": status, "reason": reason, "at": stamp(), **values}
    if (root / "manifest.json").is_file():
        record["manifest_sha256"] = file_sha(root / "manifest.json")
    atomic(root / "result.json", record)
    print(json.dumps(record, ensure_ascii=False), flush=True)
    return {"PASS": 0, "FAIL": 1, "BLOCKED": 2}[status]


def python_env(deps):
    sys.path[:0] = [str(ROOT / "work/EVA"), str(deps)]


def dependencies(deps):
    versions = {item.metadata["Name"]: item.version for item in distributions(path=[str(deps)])}
    insist({"httpx", "numpy", "scikit-learn", "psutil", "jsonschema"} <= versions.keys(), "growth_dependencies_missing")
    return versions


def sandbox(deps, profile, inputs, control):
    bind = shutil.which("bwrap")
    python = Path(sys.executable).resolve()
    insist(sys.platform == "linux" and bind and python.is_relative_to("/usr"),
           "requires_linux_bubblewrap_and_system_python")
    cmd = [bind, "--unshare-all", "--die-with-parent", "--new-session", "--clearenv", "--cap-drop", "ALL"]
    for folder in ("/usr", "/lib", "/lib64", "/bin"):
        if Path(folder).is_dir():
            cmd += ["--ro-bind", folder, folder]
    # The corpus generator, blind cases, grading code and host evidence have
    # no path inside the worker namespace.
    for file in ("worker.py", "observe.py", "protocol.py"):
        cmd += ["--ro-bind", str(ROOT / "work/growth" / file), "/source/work/growth/" + file]
    cmd += ["--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
            "--ro-bind", str(ROOT / "work/EVA"), "/source/work/EVA",
            "--ro-bind", str(deps), "/deps", "--tmpfs", "/inputs",
            "--ro-bind", str(control), "/control", "--bind", str(profile), "/profile",
            "--chdir", "/profile", "--setenv", "HOME", "/tmp", "--setenv", "PATH", "/usr/bin",
            "--setenv", "OPENBLAS_NUM_THREADS", "1", "--setenv", "OMP_NUM_THREADS", "1", "--",
            str(python), "-I", "-S", "-B"]
    return cmd


@contextmanager
def staged_inputs(command, inputs):
    """Copy only the observation corpus into a private, read-only tmpfs."""
    if "--tmpfs" not in command or "/inputs" not in command:
        yield command, {}
        return
    with ExitStack() as stack:
        args, fds = [], []
        for path in sorted(inputs.iterdir()):
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
            stack.callback(os.close, fd)
            info = os.fstat(fd)
            insist(stat.S_ISREG(info.st_mode) and info.st_nlink == 1,
                   "invalid_observation_source")
            args += ["--file", str(fd), "/inputs/" + path.name]
            fds.append(fd)
        index = command.index("--")
        yield (command[:index] + args + ["--remount-ro", "/inputs"] + command[index:],
               {"pass_fds": tuple(fds)})


def check_sandbox(command, root):
    probe = ("import os,sys; sys.path[:0]=['/source/work/EVA','/deps']; "
             "from eva.app import EVA; from eva.perception.file_access import _linux_open; "
             "from pathlib import Path; "
             "assert all(p.is_file() for p in Path('/inputs').iterdir()); "
             "exec(\"for p in Path('/inputs').iterdir():\\n with _linux_open(p, want_dir=False) as opened: os.read(opened[0], 1)\"); "
             "assert not os.path.exists('/source/work/growth/corpus.py'); "
             "assert not os.path.exists('/source/work/growth/analyse.py'); "
             "print(os.readlink('/proc/self/ns/net'))")
    with staged_inputs(command, root / "inputs") as (actual, options):
        checked = subprocess.run([*actual, "-c", probe], capture_output=True, timeout=35, check=False, **options)
    target = root / "sandbox-preflight"
    target.mkdir(exist_ok=True)
    number = len(list(target.glob("*.stdout"))) + 1
    (target / f"{number}.stdout").write_bytes(checked.stdout)
    (target / f"{number}.stderr").write_bytes(checked.stderr)
    net = checked.stdout.decode("utf-8").strip()
    insist(checked.returncode == 0 and re.fullmatch(r"net:\[\d+\]", net)
           and net != os.readlink("/proc/self/ns/net"), "sandbox_preflight_failed")
    return {"command": [*actual, "-c", probe], "exit": checked.returncode, "isolated_net": net}


def upstream(method, path, body, seconds, stop=None):
    chunks, status, content_type = [], None, None
    try:
        with closing(http.client.HTTPConnection("127.0.0.1", 8000, timeout=seconds)) as client:
            client.connect()
            wire = client.sock

            def interrupt():
                try:
                    wire.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

            timer = threading.Timer(seconds, interrupt)
            timer.daemon = True
            timer.start()
            done = threading.Event()

            def stop_if_requested():
                while not done.wait(.15):
                    if stop():
                        interrupt()
                        return

            if stop is not None:
                threading.Thread(target=stop_if_requested, daemon=True).start()
            try:
                client.request(method, path, body=body or None,
                               headers={"Content-Type": "application/json", "Accept-Encoding": "identity"})
                response = client.getresponse()
                status, content_type = response.status, response.getheader("Content-Type")
                remaining = MAX_RESPONSE
                while True:
                    chunk = response.read1(min(remaining + 1, 32768))
                    if not chunk:
                        if response.length:
                            raise http.client.IncompleteRead(b"")
                        break
                    remaining -= len(chunk)
                    if remaining < 0:
                        raise ValueError("response_body_exceeds_limit")
                    chunks.append(chunk)
            finally:
                done.set()
                timer.cancel()
    except (OSError, ValueError, http.client.HTTPException) as exc:
        return status, content_type, b"".join(chunks), type(exc).__name__
    return status, content_type, b"".join(chunks), None


def model(root):
    target = root / "model-preflight"
    target.mkdir(exist_ok=True)
    attempt = len(list(target.glob("*.json"))) + 1
    code, _, payload, error = upstream("GET", "/v1/models", b"", 8)
    (target / f"{attempt}.raw").write_bytes(payload)
    atomic(target / f"{attempt}.json", {"status": code, "error": error, "at": stamp()})
    insist(code == 200 and error is None, "lamq_unavailable_start_lamq_and_check_loopback_8000")
    rows = [item for item in json.loads(payload)["data"] if item.get("id") == MODEL]
    insist(len(rows) == 1, "lamq_required_model_missing")
    context = rows[0].get("context_length")
    insist(context is None or context == MAX_CONTEXT, "lamq_context_does_not_match_precommit")
    return {key: value for key, value in rows[0].items() if key != "created"}


def windows_provider(approved):
    command = shutil.which("powershell.exe") or "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
    script = Path(__file__).with_name("Get-LamqIdentity.ps1").read_text(encoding="utf-8")
    encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    observed = subprocess.run([command, "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
                              capture_output=True, timeout=15, check=False)
    insist(observed.returncode == 0, "cannot_attest_windows_loopback_listener")
    identity = json.loads(observed.stdout)
    insist(all(identity.get(field) == expected for field, expected in approved.items()),
           "loopback_listener_not_independently_approved")
    return identity


def frozen(root, manifest, state, *, resume=False, source_inventory=None):
    insist(manifest.get("format") == GROWTH_FORMAT and manifest.get("spec") == SPEC_SHA
           and manifest.get("sources") == (implementation() if source_inventory is None else source_inventory), "source_or_spec_changed")
    insist(manifest.get("inputs") == files(root / "inputs")
           and manifest.get("blind_sha") == file_sha(root / "evidence" / "blind.json"),
           "observations_or_blind_changed")
    insist(state.get("manifest") == file_sha(root / "manifest.json"), "precommit_changed")
    insist(state.get("active") is None, "unclosed_attempt_preserved_resume_blocked")
    chain = state["attempts"]
    previous = {}
    previous_db = None
    previous_inventory = None
    completed = {}
    current_phase = 0
    for number, entry in enumerate(chain, 1):
        insist(current_phase < len(PHASES) and entry["name"] == f"{PHASES[current_phase]}-{number:03d}",
               "attempt_order_or_path_invalid")
        location = root / "evidence" / entry["name"]
        seal = read(location / "seal.json")
        insist(file_sha(location / "seal.json") == entry["seal"] and seal["previous"] == previous
               and seal["source"] == state["manifest"] and seal["command_exit"] == 0,
               "attempt_seal_mismatch")
        known = files(location)
        known.pop("seal.json")
        insist(known == seal["files"], "attempt_evidence_changed_or_missing")
        launch = read(location / "launch.json")
        boot = read(location / "boot.json")
        closed = read(location / "closed.json")
        insist(launch["config"]["token"] == boot["token"] == closed["terminal"]["token"]
               and launch["config"]["phase"] == boot["phase"] == PHASES[current_phase]
               and known.get("closed.sqlite") == closed["database_sha256"]
               and launch["resume_database"] == previous_db
               and (previous_inventory is None or
                    launch["boot_expected"] == boot["inventory"] == previous_inventory),
               "attempt_end_to_end_binding_mismatch")
        if manifest["mode"] == "real_linux_isolated":
            insist(launch["provider"] == closed["provider"] == manifest["provider"],
                   "phase_listener_identity_not_attested")
        previous_db = closed["database_sha256"]
        previous_inventory = closed["inventory"]
        checkpoint = read(location / "checkpoint.json")
        insist(type(checkpoint.get("complete")) is bool, "checkpoint_review_missing")
        if checkpoint["complete"]:
            completed[PHASES[current_phase]] = entry["name"]
            current_phase += 1
        previous = entry
    insist(completed == state["completed"], "completion_index_does_not_follow_sealed_attempts")
    insist(state["resume_database"] == previous_db, "resume_index_does_not_follow_sealed_attempts")
    if resume:
        current = root / "profile" / "eva.sqlite"
        expected = state["resume_database"]
        insist(not current.exists() if expected is None else checked_database(current) == expected,
               "resume_database_changed")
    return chain


def checked_database(path):
    info = path.lstat()
    insist(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and not any(
        os.path.lexists(str(path) + suffix) for suffix in ("-wal", "-shm", "-journal", ".recovery-required")),
        "database_was_not_closed_cleanly")
    return file_sha(path)


def request(frame):
    from eva.preview_model_transport import _CHAT_FIELDS, permitted_utility

    method, path = frame["method"], frame["path"]
    body = base64.b64decode(frame["body"], validate=True)
    insist(len(body) <= MAX_REQUEST, "worker_request_limit")
    if (method, path) == ("GET", "/v1/models") and not body:
        return method, path, body
    data = json.loads(body)
    if method == "POST" and path in ("/apply-template", "/tokenize") and permitted_utility(path, data):
        return method, path, body
    if method == "POST" and path == "/v1/chat/completions" and type(data) is dict:
        insist(data.keys() <= _CHAT_FIELDS and permitted_utility("/apply-template", data),
               "worker_chat_request_refused")
        return method, path, body
    raise Blocked("worker_requested_unapproved_destination_or_operation")


def consume(pipe, messages, log):
    with log.open("wb", buffering=0) as stream:
        while raw := pipe.readline(MAX_REQUEST * 2):
            stream.write(raw)
            if not raw.endswith(b"\n"):
                messages.put({"type": "invalid"})
                break
            try:
                messages.put(json.loads(raw))
            except ValueError:
                messages.put({"type": "invalid"})
                break
    messages.put({"type": "eof"})


def worker_command(deps, profile, inputs, control):
    return [*sandbox(deps, profile, inputs, control), "/source/work/growth/worker.py", "/deps",
            "/control", "/profile", "/inputs"]


def phase(root, manifest, state, deps, letter, *, predecessors=None):
    recheck = predecessors is not None
    insist(not recheck or (letter == "C" and not state["attempts"] and bool(predecessors)),
           "invalid_c_recheck_prefix")
    name = f"{letter}-{len(state['attempts']) + 1:03d}"
    out, control = root / "evidence" / name, root / "control" / name
    profile = root / "profile"
    out.mkdir()
    (out / "wire").mkdir()
    (out / "wire.jsonl").touch()
    control.mkdir()
    previous_uses = []
    skill_b = None
    pair = None
    original = {}
    if state["resume_database"] is not None:
        insist(checked_database(profile / "eva.sqlite") == state["resume_database"], "resume_database_changed")
        with Snapshot(profile / "eva.sqlite") as saved:
            original = inventory(saved)
            if letter == "C":
                origin = predecessors[-1] if recheck else root / "evidence" / state["completed"]["B"]
                pair = read(origin / "checkpoint.json")["pair"]
                skill_b = pair["b"]["skill"]
                previous_uses = [entry["isolated_outcome_receipt"] for _, entry in uses(saved, skill_b)]
    frozen_budget = min(manifest["phase_seconds"] - state["used_seconds"].get(letter, 0),
                        manifest["deadline_epoch"] - time.time())
    insist(frozen_budget >= 1, "trial_budget_expired")
    launch = {"phase": letter, "seconds": frozen_budget, "token": secrets.token_hex(16),
              "initialize": state["resume_database"] is None, "previous_skills": list(original.get("skills", {})),
              "previous_uses": previous_uses, "skill_b": skill_b}
    if recheck:
        launch["observe_full_window"] = True
    worker_launch = {k: v for k, v in launch.items() if k not in {"skill_b", "previous_uses"}} if recheck else launch
    atomic(control / "launch.json", worker_launch)
    command = worker_command(deps, profile, root / "inputs", control)
    provider = None
    if manifest["mode"] == "real_linux_isolated":
        provider = windows_provider(manifest["approved_provider"])
        insist(provider == manifest["provider"], "lamq_listener_instance_changed")
    started = time.monotonic()
    activity_limit = started + frozen_budget
    shutdown_limit = None
    relay_disconnected = False
    state["active"] = {"name": name, "phase": letter, "started": stamp()}
    atomic(root / "state.json", state)
    atomic(out / "launch.json", {"config": launch, "command": command, "boot_expected": original,
                                 "resume_database": state["resume_database"], "provider": provider})
    boot, closed, closed_elapsed = None, None, None
    stop_requested = root / "control" / "stop-request.json"
    with (out / "stderr.log").open("wb") as stderr, (out / "wire.jsonl").open("ab") as index:
        with staged_inputs(command, root / "inputs") as (actual, options):
            atomic(out / "launch.json", {"config": launch, "command": actual, "boot_expected": original,
                                         "resume_database": state["resume_database"], "provider": provider})
            process = subprocess.Popen(actual, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, **options)
        messages = queue.Queue(maxsize=8)
        thread = threading.Thread(target=consume, args=(process.stdout, messages, out / "stdout.log"), daemon=True)
        thread.start()
        def stop_worker(reason):
            nonlocal shutdown_limit
            if not (control / "stop").exists():
                atomic(control / "stop", {"reason": reason})
            if shutdown_limit is None:
                shutdown_limit = time.monotonic() + SHUTDOWN_GRACE_SECONDS

        try:
            while True:
                now = time.monotonic()
                if shutdown_limit is not None and now >= shutdown_limit:
                    raise Blocked("worker_shutdown_grace_expired")
                if stop_requested.exists() and closed is None:
                    stop_worker("operator")
                if now >= activity_limit and closed is None:
                    stop_worker("phase_deadline")
                if (control / "stop").exists() and shutdown_limit is None:
                    shutdown_limit = now + SHUTDOWN_GRACE_SECONDS
                try:
                    frame = messages.get(timeout=.2)
                except queue.Empty:
                    continue
                kind = frame.get("type")
                if kind == "boot" and boot is None and frame.get("token") == launch["token"]:
                    boot = frame
                    insist(frame.get("phase") == letter and
                           (frame["inventory"] == original if original else not frame["inventory"]["skills"]),
                           "cold_start_inventory_changed")
                    atomic(out / "boot.json", frame)
                elif kind == "request" and boot is not None and closed is None:
                    method, path, body = request(frame)
                    number = state["requests"] + 1
                    if time.monotonic() >= activity_limit:
                        stop_worker("phase_deadline")
                    if number > manifest["request_limit"]:
                        stop_worker("request_budget")
                    blocked = (control / "stop").exists() or relay_disconnected
                    if not blocked:
                        state["requests"] = number
                        atomic(root / "state.json", state)
                        prefix = out / "wire" / f"{number:06d}"
                        prefix.with_suffix(".request").write_bytes(body)
                        code, kind, payload, error = upstream(method, path, body,
                             max(.1, min(TIMEOUT if path == "/v1/chat/completions" else 8, activity_limit - time.monotonic())),
                             stop=lambda: (control / "stop").exists() or stop_requested.exists()
                             or time.monotonic() >= activity_limit)
                        prefix.with_suffix(".response").write_bytes(payload)
                        append_line(index, {"number": number, "method": method, "path": path,
                                            "status": code, "error": error, "at": stamp()})
                        answer = {"status": code, "content_type": kind, "error": error,
                                  "body": base64.b64encode(payload).decode("ascii")}
                    else:
                        answer = {"error": "phase_stop_requested"}
                    try:
                        process.stdin.write(json.dumps(answer).encode("ascii") + b"\n")
                        process.stdin.flush()
                    except BrokenPipeError:
                        # The worker may already have sent the terminal frame on stdout.
                        # A closed stdin is not proof of an unclean shutdown.
                        relay_disconnected = True
                        if shutdown_limit is None:
                            shutdown_limit = time.monotonic() + SHUTDOWN_GRACE_SECONDS
                elif kind == "closed" and boot and closed is None and frame.get("token") == launch["token"]:
                    closed = frame
                    closed_elapsed = time.monotonic() - started
                    if shutdown_limit is None:
                        shutdown_limit = time.monotonic() + SHUTDOWN_GRACE_SECONDS
                elif kind == "eof":
                    break
                else:
                    raise Blocked("worker_protocol_error")
            exit_limit = shutdown_limit or (time.monotonic() + SHUTDOWN_GRACE_SECONDS)
            try:
                exit_code = process.wait(timeout=max(.01, exit_limit - time.monotonic()))
            except subprocess.TimeoutExpired as exc:
                raise Blocked("worker_exit_grace_expired") from exc
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=6)
            atomic(out / "process.json", {"exit": process.returncode, "closed": closed, "at": stamp(),
                                          "relay_disconnected": relay_disconnected,
                                          "closed_elapsed_s": closed_elapsed})
    insist(exit_code == 0 and closed is not None and closed.get("reason") in
           ("milestone", "operator_stop", "phase_deadline"), "worker_exit_without_clean_checkpoint")
    if provider is not None:
        insist(windows_provider(manifest["approved_provider"]) == provider, "lamq_listener_instance_changed")
    active_db = profile / "eva.sqlite"
    db_sha = checked_database(active_db)
    shutil.copyfile(active_db, out / "closed.sqlite")
    insist(file_sha(out / "closed.sqlite") == db_sha, "closed_profile_copy_changed")
    with Snapshot(out / "closed.sqlite") as saved:
        final = inventory(saved)
    insist(final["identity"]["id"] == boot["inventory"]["identity"]["id"], "profile_identity_changed")
    stop = read(control / "stop") if (control / "stop").is_file() else None
    atomic(out / "closed.json", {"terminal": closed, "inventory": final, "model_budget": state["requests"],
                                  "stop": stop, "database_sha256": db_sha, "provider": provider})
    from analyse import checkpoint
    prior = predecessors if recheck else [root / "evidence" / entry["name"] for entry in state["attempts"]]
    review = asyncio.run(checkpoint(root, [*prior, out], letter, root / "evaluation-scratch", pair=pair))
    atomic(out / "checkpoint.json", review)
    manifest_files = files(out)
    for name_to_sync in manifest_files:
        with (out / name_to_sync).open("r+b") as stream:
            os.fsync(stream.fileno())
    seal = {"format": GROWTH_FORMAT, "source": state["manifest"], "command_exit": exit_code,
            "previous": state["attempts"][-1] if state["attempts"] else {}, "files": manifest_files}
    atomic(out / "seal.json", seal)
    state["attempts"].append({"name": name, "seal": file_sha(out / "seal.json")})
    state["active"] = None
    state["resume_database"] = db_sha
    state["used_seconds"][letter] = state["used_seconds"].get(letter, 0) + time.monotonic() - started
    reason = closed["reason"]
    if review["complete"]:
        state["completed"][letter] = name
    if reason == "milestone" and not review["complete"]:
        reason = "continue_search"
    if stop and stop["reason"] == "request_budget":
        reason = "request_budget"
    state["terminal"] = reason if reason in {"phase_deadline", "request_budget"} else None
    atomic(root / "state.json", state)
    print(f"{letter} {reason} {name}", flush=True)
    return reason


def adjudicate(root, manifest, state):
    from analyse import Judgment, grade

    frozen(root, manifest, state)
    if manifest.get("mode") != "real_linux_isolated":
        raise Blocked("fixture_evidence_is_not_real_model_evidence")
    if state.get("terminal"):
        return result(root, "FAIL", state["terminal"], completed=state["completed"],
                      attempts=state["attempts"])
    if set(state["completed"]) != set(PHASES):
        raise Blocked("growth experiment incomplete")
    # Join each claimed milestone to its sealed transcript and prove both cold
    # transitions from the pre-start inventory recorded by the independent host.
    for left, right in zip(PHASES, PHASES[1:]):
        before = root / "evidence" / state["completed"][left]
        starts = [root / "evidence" / x["name"] for x in state["attempts"] if x["name"].startswith(right + "-")]
        insist(bool(starts) and file_sha(before / "closed.sqlite") == read(starts[0] / "launch.json")["resume_database"]
               and read(before / "closed.json")["inventory"] == read(starts[0] / "boot.json")["inventory"],
               "cold_checkpoint_does_not_match")
    try:
        proof = asyncio.run(grade(root, state["completed"], state["attempts"], root / "evaluation-scratch"))
    except Judgment as exc:
        return result(root, exc.status, str(exc))
    return result(root, "PASS", "ordinary_growth_conditions_satisfied", proof=proof, attempts=state["attempts"])


def continue_run(root, deps, manifest, state):
    frozen(root, manifest, state, resume=True)
    if state.get("terminal") or set(state["completed"]) == set(PHASES):
        return adjudicate(root, manifest, state)
    insist(manifest["mode"] == "real_linux_isolated" and deps.resolve() == Path(manifest["deps"])
           and dependencies(deps) == manifest["versions"]
           and file_sha(Path(sys.executable).resolve()) == manifest["python_sha256"]
           and file_sha(Path(shutil.which("bwrap") or "/missing")) == manifest["bubblewrap_sha256"]
           and files(deps) == manifest["dependency_files"],
           "runtime_changed_since_precommit")
    command = sandbox(deps, root / "profile", root / "inputs", root / "control")
    check_sandbox(command, root)
    insist(windows_provider(manifest["approved_provider"]) == manifest["provider"], "lamq_listener_instance_changed")
    insist(model(root) == manifest["model"], "lamq_model_metadata_changed")
    while letter := next((p for p in PHASES if p not in state["completed"]), None):
        if min(manifest["phase_seconds"] - state["used_seconds"].get(letter, 0),
               manifest["deadline_epoch"] - time.time()) < 1:
            state["terminal"] = "phase_deadline"
            atomic(root / "state.json", state)
            break
        if (root / "control" / "stop-request.json").exists():
            return result(root, "BLOCKED", "paused_between_phases_resume_available")
        reason = phase(root, manifest, state, deps, letter)
        if reason == "operator_stop":
            return result(root, "BLOCKED", "paused_cleanly_resume_available")
        if reason not in {"milestone", "continue_search"}:
            break
    return adjudicate(root, manifest, state)


def start(root, deps, args):
    insist(30 <= args.phase_seconds <= 3660 and 20 <= args.requests <= 2048,
           "invalid_trial_budget")
    insist(sys.platform == "linux" and sys.version_info[:2] == (3, 12), "real_run_requires_separate_linux_python312")
    approved = {"image_sha256": args.lamq_image_sha256, "launch_sha256": args.lamq_launch_sha256}
    insist(all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) for value in approved.values()),
           "approve_windows_lamq_image_and_command_hashes_before_run")
    for name in ("evidence", "inputs", "profile", "control"):
        (root / name).mkdir(mode=0o700)
    command = sandbox(deps, root / "profile", root / "inputs", root / "control")
    versions = dependencies(deps)
    provider = windows_provider(approved)
    discovered = model(root)
    seed = secrets.randbits(128)
    create(root / "inputs", root / "evidence", seed)
    protection = check_sandbox(command, root)
    manifest = {"format": GROWTH_FORMAT, "mode": "real_linux_isolated", "spec": SPEC_SHA,
                "sources": implementation(), "deps": str(deps), "versions": versions, "model": discovered,
                "approved_provider": approved, "provider": provider,
                "runtime": platform.platform(), "python": sys.version, "python_sha256": file_sha(Path(sys.executable).resolve()),
                "bubblewrap_sha256": file_sha(Path(shutil.which("bwrap"))), "dependency_files": files(deps),
                "protection": protection, "inputs": files(root / "inputs"), "corpus_seed": seed,
                "blind_sha": file_sha(root / "evidence" / "blind.json"), "start_command": sys.argv,
                "inference": {"url": "http://127.0.0.1:8000/v1", "context": MAX_CONTEXT, "max_tokens": MAX_TOKENS,
                              "seconds_per_request": TIMEOUT, "reasoning_effort": "low"},
                "phase_seconds": args.phase_seconds, "request_limit": args.requests,
                "deadline_epoch": time.time() + args.phase_seconds * len(PHASES) + 900, "at": stamp(),
                "criteria": "ordinary_exact_blind_matched_budget_cold_use_v2_multiskill"}
    atomic(root / "manifest.json", manifest)
    state = {"manifest": file_sha(root / "manifest.json"), "active": None, "attempts": [], "completed": {},
             "requests": 0, "used_seconds": {}, "resume_database": None, "terminal": None}
    atomic(root / "state.json", state)
    return continue_run(root, deps, manifest, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "resume", "stop", "status", "verify"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--deps", type=Path)
    parser.add_argument("--phase-seconds", type=int, default=1200)
    parser.add_argument("--requests", type=int, default=512)
    parser.add_argument("--lamq-image-sha256")
    parser.add_argument("--lamq-launch-sha256")
    args = parser.parse_args()
    root = args.directory.resolve()
    if args.action == "run":
        try:
            root.mkdir(mode=0o700, exist_ok=False)
        except OSError:
            print("BLOCKED: result directory must be a new directory with an existing parent", file=sys.stderr)
            return 2
    elif not (root / "manifest.json").is_file():
        print("BLOCKED: growth manifest missing", file=sys.stderr)
        return 2
    if args.action == "status":
        print(json.dumps({"state": read(root / "state.json"),
                          "result": read(root / "result.json") if (root / "result.json").exists() else None},
                         ensure_ascii=False, indent=2))
        return 0
    if args.action == "stop":
        if (root / "runner.lock").is_file():
            atomic(root / "control" / "stop-request.json", {"reason": "operator", "at": stamp()})
            print("Graceful stop requested")
            return 0
        print("BLOCKED: no active process")
        return 2
    lock = root / "runner.lock"
    try:
        handle = lock.open("x", encoding="utf-8")
    except FileExistsError:
        print("BLOCKED: runner already active or died without proving clean stop", file=sys.stderr)
        return 2
    try:
        with handle:
            handle.write(str(os.getpid()))
        if args.action == "run":
            insist(args.deps is not None, "pass_python312_dependency_directory")
            deps = args.deps.resolve()
            python_env(deps)
            return start(root, deps, args)
        manifest = read(root / "manifest.json")
        state = read(root / "state.json")
        deps = (args.deps or Path(manifest["deps"])).resolve()
        python_env(deps)
        if args.action == "resume":
            frozen(root, manifest, state, resume=True)
            (root / "control" / "stop-request.json").unlink(missing_ok=True)
            return continue_run(root, deps, manifest, state)
        return adjudicate(root, manifest, state)
    except (Blocked, OSError, ValueError, KeyError, TypeError, ImportError, subprocess.SubprocessError) as exc:
        return result(root, "BLOCKED", str(exc)[:250])
    finally:
        lock.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
