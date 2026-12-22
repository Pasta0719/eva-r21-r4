"""Fresh ordinary EVA process for the supervisor's verified disposable handoff."""
import asyncio
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import socket
import sys
import time


def _fd(arg):
    if not re.fullmatch(r"[0-9]{1,10}", arg) or int(arg) <= 2:
        raise PermissionError("preview_bad_cold_descriptor")
    return int(arg)


async def _cold(payload, proof, proof_hash):
    from cold_operator import _run_cold
    from deployment_material import _applicability, _current_authority, _data_json, _file_bytes
    from cold_later_sources import _admit_later_sources
    from eva.learning.preview_retained_snapshot import _load_supervised_retained_file
    from eva.learning.preview_start import _PreviewProfilePin

    root, db, owner = payload["root_id"], payload["db_id"], payload["owner"]
    pin = _PreviewProfilePin(Path(payload["profile"]), tuple(root), tuple(db), owner)
    trust = Path(payload["trust"])
    authority = lambda item: _current_authority(trust/"current-evaluator.json", item)
    offers = {}
    source_lease = None
    sink = None
    captured_attempt = None
    receipt = _load_supervised_retained_file(proof, proof_hash, operator_uid=payload["operator_uid"])
    started = json.loads(receipt.raw)["expires_at"]

    capture = payload.get("matched_capture", False)
    if type(capture) is not bool:
        raise PermissionError("preview_invalid_matched_capture_gate")
    later_file = trust / "later-task.json"

    def applies(store, binding, training, scope):
        if source_lease is None or source_lease() is not True:
            return None
        checked = _applicability(later_file, binding, training, scope)
        if checked is not None and authority(receipt.expected) is not None:
            # Remember the live, independently scoped request, not just a
            # matching key found later in historical memory.
            offers[(training.key, binding.method_id)] = (binding, training, scope)
            return checked
        return None

    def require_live():
        if (time.time() >= started or source_lease is None or source_lease() is not True
                or authority(receipt.expected) is None):
            raise PermissionError("preview_matched_cold_authority_changed")

    def configure(app, binding):
        from cold_factual_sink import FactualSink, WALL_S
        from matched_factual_capture import run_matched_actual
        from eva.learning import Task
        from eva.cognition.experience_learning import PAIRED_OUTSIDE_SCOPE
        policy_raw = _file_bytes(later_file, uid=0, limit=4096, private=False)
        prospective_scope = _data_json(policy_raw)["proof"]["task_scope_sha256"]

        async def protected(task, attempt, *, task_scope, source_check):
            nonlocal sink, captured_attempt
            if task_scope != prospective_scope:
                # Observe normal unrelated work, without opening the capture
                # path or letting it spend the only matched observation.
                return PAIRED_OUTSIDE_SCOPE
            training = Task(task.key, "", task.input_type, task.output_type, task.training, [])

            def current():
                source_check()
                require_live()
                if (_file_bytes(later_file, uid=0, limit=4096, private=False) != policy_raw
                        or _applicability(later_file,binding,training,task_scope) is None):
                    raise PermissionError("preview_matched_cold_scope_changed")

            current()
            if sink is not None:
                raise PermissionError("preview_matched_cold_capture_already_spent")
            sink=scope_stack.enter_context(FactualSink(pin.root,pin.root_id,pin.db_id,require_live=current))
            captured_attempt = dict(attempt)
            return await run_matched_actual(app,task,attempt,task_scope=task_scope,wall_s=WALL_S,
                        source_check=current,publish_before=sink.publish_before,publish_after=sink.publish_after)

        if app.experience_learning._protected_paired_acquisition is not None:
            raise PermissionError("preview_matched_cold_hook_already_bound")
        app.experience_learning._protected_paired_acquisition = protected

    async def progress(app, baseline):
        nonlocal source_lease
        # Observe ordinary runtime outcomes only. No fixture drives selection
        # and no timeout is interpreted as a rejected method or successful use.
        deadline = time.monotonic() + min(payload["deadline"], max(0, started - time.time()))
        source_lease = await _admit_later_sources(app, trust, receipt, authority=authority)
        while time.monotonic() < deadline:
            if source_lease() is not True:
                raise PermissionError("preview_later_sources_revoked")
            for key, method in app.store.rows("operational", 64, kind="typed_method_acquisition"):
                if key in baseline:
                    continue
                ident = method.get("method_id")
                candidate = app.store.get("evolution_candidates", key.removeprefix("typed-method-acquisition:"), {})
                expr = app.store.get("experiments", method.get("experiment") or "", {})
                current = offers.get((candidate.get("target_capability"), ident))
                if (ident == receipt.link.method_id and current is not None and source_lease() is True
                        and authority(receipt.expected) is not None
                        and _applicability(later_file, *current) is not None
                        and time.time() < started and method.get("status") == "adopted"
                        and all(expr.get(k) is True for k in ("passed", "repeatable", "independent_replay"))):
                    if capture:
                        # The real ExperienceLearning replay must have committed,
                        # and the corresponding one-shot factual bundle completed.
                        if (sink is None or sink.phase != "completed" or captured_attempt is None
                                or sink.completion["status"] != "adopted"
                                or sink.completion["typed_method_use"] != key):
                            continue
                        applied = app.store.get("experience_learning",captured_attempt["owner"],{})
                        if (applied.get("state")!="applied" or applied.get("task")!=current[1].key
                                or applied.get("evaluation_origin")!="own_attempt"
                                or applied.get("evaluation_attempt")!=captured_attempt):
                            continue
                    return
            await asyncio.sleep(.2)
        raise RuntimeError("preview_later_use_unobserved")

    with ExitStack() as scope_stack:
        await _run_cold(pin=pin, snapshot_fd=proof, snapshot_sha256=proof_hash,
                        operator_uid=payload["operator_uid"], current_evaluator=authority,
                        verify_applicability=applies, drive=progress,
                        configure=configure if capture else None)



def _namespace_uid(host_uid, rows, overflow):
    # The native supervisor verified the original owner in the host UID map.
    # In a user namespace an otherwise valid host-owned file may be presented
    # as the overflow UID; that display is not provenance by itself.
    if (type(host_uid) is not int or host_uid < 0 or type(overflow) is not int
            or not 0 < overflow < 2**32-1):
        raise PermissionError("preview_invalid_cold_uid_mapping")
    for row in rows.splitlines():
        inner, outer, count = map(int,row.split())
        if outer <= host_uid < outer+count:
            return inner + host_uid - outer
    return overflow


_C_PATH = Path("/trusted/matched-research.json")
_C_FORMAT = "eva-preview-native-matched-research/1"
_C_MAX = 4096


def _checked_c_capsule(raw, expected):
    from hashlib import sha256
    from deployment_material import _data_json
    from eva.kernel import canonical
    from eva.learning.method_lifecycle import _hex
    from matched_research_projection import Anchor, valid_result

    if (type(raw) is not bytes or not 1 <= len(raw) <= _C_MAX or not _hex(expected)
            or sha256(raw).hexdigest() != expected):
        raise PermissionError("preview_cold_comparison_capsule_unbound")
    try:
        packet = _data_json(raw)
        if (type(packet) is not dict or set(packet) != {"format", "anchor", "view"}
                or packet["format"] != _C_FORMAT
                or type(packet["anchor"]) is not dict
                or set(packet["anchor"]) != set(Anchor.__dataclass_fields__)
                or type(packet["view"]) is not dict
                or packet["view"].get("kind") != "matched_research_comparison"
                or not valid_result({k:v for k,v in packet["view"].items() if k!="kind"})
                or canonical(packet).encode() != raw):
            raise PermissionError("preview_cold_comparison_capsule_invalid")
        anchor = Anchor(**packet["anchor"])
        anchor.check()
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise PermissionError("preview_cold_comparison_capsule_invalid") from exc
    return anchor, packet["view"]


async def _research(raw_pin, proof_hash, duration, sock, proof, approval, *, comparison_sha=None):
    """Keyless, unfixed ordinary research; C receives only an authenticated view."""
    from cold_operator import _drive_cold_research
    from continuation_lamq import Transport, cold_authority_current
    from continuation_limits import valid
    from deployment_material import _data_json, _file_bytes
    from eva.kernel import digest
    from eva.learning.method_lifecycle import _hex
    from eva.learning.preview_start import _PreviewProfilePin
    from eva.learning.preview_retained_snapshot import _load_supervised_retained_file
    from eva.learning.independent_method_outcome_receipt import EvaluatorAuthority, ROLE, _authority_shape

    pins = _data_json(raw_pin.encode())
    if (type(pins) is not dict or set(pins) != {"owner", "root_id", "db_id", "operator_uid", "proof_id", "evaluator_public_key", "evaluator_revision"}
            or any(type(pins[k]) is not list or len(pins[k]) != 2 or
                   not all(type(x) is int and x >= 0 for x in pins[k])
                   for k in ("root_id", "db_id", "proof_id"))
            or type(pins["operator_uid"]) is not int or pins["operator_uid"] <= 0
            or pins["operator_uid"] == os.geteuid()
            or not _hex(pins["evaluator_public_key"]) or not _hex(proof_hash) or not re.fullmatch(r"[0-9]{2,4}", duration)
            or not valid(int(duration))):
        raise PermissionError("preview_cold_research_pin_required")
    pin = _PreviewProfilePin(Path("/trial"), tuple(pins["root_id"]), tuple(pins["db_id"]), pins["owner"])

    uid_map = Path("/proc/self/uid_map").read_text()
    overflow = int(Path("/proc/sys/kernel/overflowuid").read_text())
    observed = os.fstat(proof)
    operator_uid = _namespace_uid(pins["operator_uid"],uid_map,overflow)
    if ((observed.st_dev,observed.st_ino) != tuple(pins["proof_id"])
            or operator_uid == os.geteuid() or operator_uid <= 0):
        raise PermissionError("preview_wrong_cold_proof_descriptor")

    def committed_index(expected):
        # This file is mounted individually by the trusted supervisor. A
        # structurally valid but uncommitted index is never an applicability proof.
        obj = _data_json(_file_bytes(Path("/trusted/scope-index.json"), uid=_namespace_uid(0,uid_map,overflow), limit=16384, private=False))
        if digest(obj) != expected:
            raise PermissionError("preview_cold_research_index_changed")
        return obj

    receipt = _load_supervised_retained_file(proof, proof_hash, operator_uid=operator_uid)
    role = EvaluatorAuthority(bytes.fromhex(pins["evaluator_public_key"]), pins["evaluator_revision"], ROLE)
    if not _authority_shape(role):
        raise PermissionError("preview_cold_research_invalid_authority")
    transport = Transport(sock)

    def authority(expected):
        return role if expected == receipt.expected and cold_authority_current(approval) else None

    options = {"scope_index_reader": committed_index, "capture_matched": True}
    if comparison_sha is not None:
        from matched_research_projection import ColdResearchReceipt

        def capsule():
            raw = _file_bytes(_C_PATH,uid=_namespace_uid(0,uid_map,overflow),
                              limit=_C_MAX,private=False)
            return _checked_c_capsule(raw,comparison_sha)

        # The expected digest and projected bytes both originate outside this
        # role. An A signature does not itself authenticate the B comparison.
        anchor, view = capsule()
        if ((anchor.owner,anchor.original_install_sha256,anchor.method)
                != (pin.owner,proof_hash,receipt.link.method_id)
                or authority(receipt.expected) is None):
            raise PermissionError("preview_cold_comparison_capsule_scope_changed")

        def read(expected):
            if expected != anchor or authority(receipt.expected) is None:
                return None
            observed, refreshed = capsule()
            if observed != anchor or refreshed != view:
                raise PermissionError("preview_cold_comparison_capsule_changed")
            return dict(refreshed) if authority(receipt.expected) is not None else None

        # C cannot reserve B again, and does not see an applicability index.
        options = {"research_receipt": ColdResearchReceipt(anchor,read),
                   "capture_matched": False}
    return await _drive_cold_research(pin=pin, snapshot_fd=proof, snapshot_sha256=proof_hash,
        operator_uid=operator_uid, current_evaluator=authority,
        transport=transport, seconds=int(duration), **options)


def _research_main(args):
    is_c = args[0] == "research-c"
    if len(args) != (8 if is_c else 7):
        raise PermissionError("preview_bad_cold_research_args")
    sys.path.insert(0, "/eva/operator")
    from launch_ready import _ready_then_wait
    proof = _fd(args[-2])
    try:
        with socket.socket(fileno=_fd(args[-3])) as sock, socket.socket(fileno=_fd(args[-1])) as approval:
            _ready_then_wait(sock)
            approval.settimeout(2.)
            sys.path[:0] = ["/eva/EVA", "/deps"]
            asyncio.run(_research(*args[1:4], sock, proof, approval,
                                  comparison_sha=args[4] if is_c else None))
    finally:
        os.close(proof)


def _main(args):
    if os.geteuid() <= 0 or os.geteuid() != os.getuid() or os.getegid() != os.getgid():
        raise PermissionError("preview_invalid_cold_uid")
    if args and args[0] in {"research", "research-c"}:
        return _research_main(args)
    if len(args) == 2 and args[0] == "research-probe":
        sys.path.insert(0, "/eva/operator")
        from launch_ready import _ready_then_wait
        with socket.socket(fileno=_fd(args[1])) as sock:
            _ready_then_wait(sock)
        return
    if not args or args[0] not in {"probe", "run"}:
        raise ValueError("preview_invalid_cold_mode")
    if len(args) != (2 if args[0] == "probe" else 6):
        raise ValueError("preview_invalid_cold_args")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from launch_ready import _ready_then_wait
    with socket.socket(fileno=_fd(args[-1] if args[0] == "probe" else args[-2])) as handle:
        _ready_then_wait(handle)
    if args[0] == "probe":
        return
    payload = json.loads(args[1])
    deps = Path(args[2])
    if not deps.is_absolute() or ".." in deps.parts:
        raise PermissionError("preview_bad_cold_dependency_root")
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]/"EVA"), str(deps)]
    fd = _fd(args[-1])
    try:
        asyncio.run(_cold(payload, fd, args[3]))
    finally:
        os.close(fd)


if __name__ == "__main__":
    _main(sys.argv[1:])
