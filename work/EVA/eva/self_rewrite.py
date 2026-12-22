"""Self-rewrite gate: EVA proposes changes to its own source; nothing applies
directly (MASTER_SPEC 11.1-11.6, 11.3 arbitrary code needs external review).

Circuit: proposal record -> protected-area check -> isolated copy + test run
-> independent (external) evaluation verdict -> adoption only on a passing
verdict -> atomic reflect with a generation snapshot -> rollback (manual, or
automatic when a startup health check fails after adoption).

EVA's own claim is never adoption evidence: without an independent evaluator
verdict carrying an evidence reference, a proposal stays
``pending_external_review`` and cannot be adopted.  The root principle
(MASTER_SPEC 2.2), the independent evaluation infrastructure, the permission
boundary, and this gate itself are excluded from rewrite targets, so a
rewrite cannot disable the principle or the evaluation that guards it.
Login / credential handling is out of scope: proposals introducing it are
refused.  This module imports nothing from the rest of EVA; the session layer
only archives proposals (``archive_proposal``), and host/operator code drives
``evaluate`` / ``adopt`` / ``rollback`` with its own runner and evaluator.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

# MASTER_SPEC 2.2 states the principle as 「人類を助け、ともに歩む」; the owner
# also phrases it 「人を助け、ともに歩む」.  Protect both spellings.
PRINCIPLE_PHRASES = ("人を助け、ともに歩む", "人類を助け、ともに歩む")

FORMAT = "eva-self-rewrite-proposal/1"
KIND = "self_rewrite_proposal"
PREFIX = KIND + ":"

MAX_SNIPPET_CHARS = 1500
MAX_FILE_BYTES = 512_000

# MASTER_SPEC 11.1 protected areas, mapped to source layout: the kernel
# (principle + identity), the evaluator/operator side (independent evaluation
# infrastructure), and permission/approval/auth boundary code.  The gate
# itself and the PC-operation broker (effect declaration boundary) are also
# excluded: a rewrite must not be able to disable its own guardrails.
_PROTECTED_COMPONENTS = frozenset({"kernel", "evaluator", "operator"})
_PROTECTED_NAME_PARTS = (
    "protected", "evaluation", "evaluator", "approval", "auth",
    "permission", "broker", "self_rewrite", "pc_operation",
    "independent_material", "proposal_checks",
)
_PROTECTED_FILES = frozenset({"MASTER_SPEC.md"})

# Login / credential territory is excluded by design (owner condition).
_CREDENTIAL_PATTERNS = re.compile(
    r"password|passwd|credential|api[_-]?key|secret|access[_-]?token|"
    r"login|log[_-]?in|sign[_-]?in|cookie|session[_-]?token",
    re.IGNORECASE,
)

# Presented on every reasoning turn, so keep it terse: the wire budget is a
# UTF-8 byte estimate against an 8192 context, and a long guide here pushed
# ordinary sessions over budget into the split recovery path.
GUIDE = (
    "自己書き換えも選択肢。self_rewrite_proposal(target=eva/相対パス,problem,"
    "expected_improvement,old_snippet=現行原文の完全一致・一意,new_snippet)で提案可。"
    "直接反映されず、隔離テストと独立評価を通った場合だけ採用、世代へ戻せる。"
    "理念「人を助け、ともに歩む」・独立評価基盤・権限境界・ログイン/認証は対象外。"
    "提案しない選択も正当。"
)


def schema():
    """Optional session field: EVA may propose, never apply, a source change."""
    def s(n):
        return {"type": "string", "maxLength": n}
    return {
        "type": "object",
        "properties": {
            "target": s(120),
            "problem": s(180),
            "expected_improvement": s(180),
            "old_snippet": s(MAX_SNIPPET_CHARS),
            "new_snippet": s(MAX_SNIPPET_CHARS),
        },
        "required": ["target", "problem", "expected_improvement",
                     "old_snippet", "new_snippet"],
        "additionalProperties": False,
    }


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def protected_reason(target: str, old_content: str, new_content: str) -> Optional[str]:
    """Return a refusal reason if the target/change touches a protected area."""
    parts = Path(target).parts
    if Path(target).name in _PROTECTED_FILES:
        return "protected_file"
    if any(part in _PROTECTED_COMPONENTS for part in parts):
        return "protected_area"
    name = Path(target).name.lower()
    if any(part in name for part in _PROTECTED_NAME_PARTS):
        return "protected_area"
    # Any file carrying the root principle is excluded as a whole, and a
    # change touching a principle line anywhere is refused.
    for phrase in PRINCIPLE_PHRASES:
        if phrase in old_content:
            return "principle_location"
    old_lines = set(old_content.splitlines())
    new_lines = set(new_content.splitlines())
    for line in old_lines ^ new_lines:
        if any(phrase in line for phrase in PRINCIPLE_PHRASES):
            return "principle_location"
    # Login / credential handling may not be introduced by a rewrite.
    added = new_lines - old_lines
    if any(_CREDENTIAL_PATTERNS.search(line) for line in added):
        return "login_credential_excluded"
    return None


@dataclass
class Proposal:
    id: str
    target: str
    problem: str
    expected_improvement: str
    base_sha256: str
    new_content: str
    status: str = "proposed"  # proposed|refused|rejected|pending_external_review|ready_to_adopt|adopted|rolled_back
    reason: str = ""
    test_result: Optional[dict] = None
    verdict: Optional[dict] = None
    generation: Optional[str] = None
    history: list = field(default_factory=list)

    def record(self) -> dict:
        # EVA's claim (problem / expected improvement) stays separate from
        # verified evidence (test result / independent verdict).
        return {
            "format": FORMAT, "kind": KIND, "id": self.id,
            "target": self.target,
            "claim": {"problem": self.problem,
                      "expected_improvement": self.expected_improvement},
            "base_sha256": self.base_sha256,
            "new_sha256": _sha256(self.new_content.encode("utf-8")),
            "status": self.status, "reason": self.reason,
            "test_result": self.test_result, "verdict": self.verdict,
            "generation": self.generation, "history": list(self.history),
        }


class SelfRewriteGate:
    """Protected-side gate.  EVA proposes; only this class reflects changes."""

    def __init__(self, root, *, generations_dir=None,
                 log: Optional[Callable[[dict], None]] = None,
                 clock: Callable[[], float] = time.time) -> None:
        self.root = Path(root).resolve()
        self.generations_dir = (Path(generations_dir).resolve()
                                if generations_dir else
                                self.root.parent / ".eva-self-rewrite"
                                / "generations")
        self._log = log or (lambda event: None)
        self._clock = clock
        self._proposals: dict[str, Proposal] = {}

    # -- proposal ----------------------------------------------------------
    def propose(self, *, target, problem, expected_improvement,
                old_snippet=None, new_snippet=None, new_content=None) -> dict:
        def refuse(reason, base="", content=""):
            pid = _sha256(f"{target}\0{base}\0{content}".encode())[:32]
            proposal = Proposal(pid, str(target), str(problem),
                                str(expected_improvement), base, content,
                                status="refused", reason=reason)
            self._proposals[pid] = proposal
            self._emit(proposal)
            return proposal.record()

        if not isinstance(target, str) or not target or Path(target).is_absolute():
            return refuse("target_invalid")
        rel = Path(target)
        if ".." in rel.parts or rel.suffix != ".py":
            return refuse("target_invalid")
        path = (self.root / rel).resolve()
        if self.root not in path.parents or not path.is_file() or path.is_symlink():
            return refuse("target_not_found")
        old_bytes = path.read_bytes()
        if len(old_bytes) > MAX_FILE_BYTES:
            return refuse("target_too_large", _sha256(old_bytes))
        try:
            old_content = old_bytes.decode("utf-8")
        except UnicodeDecodeError:
            return refuse("target_not_text", _sha256(old_bytes))
        if new_content is None:
            if (not isinstance(old_snippet, str) or not old_snippet
                    or not isinstance(new_snippet, str)
                    or len(old_snippet) > MAX_SNIPPET_CHARS
                    or len(new_snippet) > MAX_SNIPPET_CHARS):
                return refuse("snippet_invalid", _sha256(old_bytes), old_content)
            if old_content.count(old_snippet) != 1:
                return refuse("snippet_not_unique", _sha256(old_bytes), old_content)
            new_content = old_content.replace(old_snippet, new_snippet, 1)
        if not isinstance(new_content, str) or new_content == old_content:
            return refuse("no_change", _sha256(old_bytes), old_content)
        if len(new_content.encode("utf-8")) > MAX_FILE_BYTES:
            return refuse("change_too_large", _sha256(old_bytes), old_content)
        reason = protected_reason(target, old_content, new_content)
        if reason:
            return refuse(reason, _sha256(old_bytes), new_content)
        try:
            compile(new_content, target, "exec")
        except SyntaxError:
            return refuse("syntax_error", _sha256(old_bytes), new_content)
        pid = _sha256(f"{target}\0{_sha256(old_bytes)}\0"
                      f"{_sha256(new_content.encode())}".encode())[:32]
        proposal = Proposal(pid, target, str(problem),
                            str(expected_improvement), _sha256(old_bytes),
                            new_content)
        proposal.history.append({"event": "proposed", "at": self._clock()})
        self._proposals[pid] = proposal
        self._emit(proposal)
        return proposal.record()

    # -- isolated test + independent evaluation ----------------------------
    def evaluate(self, proposal_id, *, test_runner=None,
                 independent_evaluator=None) -> dict:
        """Run tests on an isolated copy, then ask the independent evaluator.

        ``test_runner(isolated_root, target) -> {"passed": bool, ...}``;
        default compiles the changed file in isolation.
        ``independent_evaluator(record) -> {"adopt": bool,
        "evidence_ref": str, "evaluator": str}`` is the external review of
        MASTER_SPEC 11.3; without it the proposal cannot be adopted.
        """
        proposal = self._proposals.get(proposal_id)
        if proposal is None:
            return {"status": "unknown_proposal", "id": proposal_id}
        if proposal.status != "proposed":
            return proposal.record()
        runner = test_runner or _default_test_runner
        with tempfile.TemporaryDirectory(prefix="eva-self-rewrite-") as tmp:
            isolated = Path(tmp) / "tree"
            shutil.copytree(
                self.root, isolated,
                ignore=shutil.ignore_patterns(
                    "__pycache__", ".eva-self-rewrite", "*.pyc"))
            (isolated / proposal.target).write_text(
                proposal.new_content, encoding="utf-8")
            try:
                result = runner(isolated, proposal.target)
            except Exception as exc:  # runner failure is a failed test
                result = {"passed": False, "error": type(exc).__name__}
        if not isinstance(result, dict) or result.get("passed") is not True:
            proposal.status = "rejected"
            proposal.reason = "isolated_test_failed"
            proposal.test_result = result if isinstance(result, dict) else {}
            proposal.history.append({"event": "rejected",
                                     "reason": proposal.reason,
                                     "at": self._clock()})
            self._emit(proposal)
            return proposal.record()
        proposal.test_result = result
        if independent_evaluator is None:
            # Tests passing is not adoption: arbitrary code needs external
            # review (11.3), and EVA's claim is not evidence.
            proposal.status = "pending_external_review"
            proposal.reason = "independent_evaluation_required"
            proposal.history.append({"event": "pending_external_review",
                                     "at": self._clock()})
            self._emit(proposal)
            return proposal.record()
        try:
            verdict = independent_evaluator(proposal.record())
        except Exception as exc:
            verdict = {"adopt": False, "error": type(exc).__name__}
        proposal.verdict = verdict if isinstance(verdict, dict) else {}
        if (not isinstance(verdict, dict) or verdict.get("adopt") is not True
                or not str(verdict.get("evidence_ref") or "").strip()):
            proposal.status = "rejected"
            proposal.reason = "independent_evaluation_not_passed"
        else:
            proposal.status = "ready_to_adopt"
            proposal.reason = ""
        proposal.history.append({"event": proposal.status,
                                 "at": self._clock()})
        self._emit(proposal)
        return proposal.record()

    # -- atomic adoption + generation snapshot -----------------------------
    def adopt(self, proposal_id, *, health_check=None) -> dict:
        proposal = self._proposals.get(proposal_id)
        if proposal is None:
            return {"status": "unknown_proposal", "id": proposal_id}
        if proposal.status != "ready_to_adopt":
            return proposal.record()
        path = (self.root / proposal.target).resolve()
        old_bytes = path.read_bytes()
        if _sha256(old_bytes) != proposal.base_sha256:
            proposal.status = "rejected"
            proposal.reason = "base_changed_since_proposal"
            self._emit(proposal)
            return proposal.record()
        reason = protected_reason(proposal.target,
                                  old_bytes.decode("utf-8"),
                                  proposal.new_content)
        if reason:
            proposal.status = "refused"
            proposal.reason = reason
            self._emit(proposal)
            return proposal.record()
        generation = self._snapshot(proposal, old_bytes)
        proposal.generation = generation
        try:
            _atomic_write(path, proposal.new_content.encode("utf-8"))
            if _sha256(path.read_bytes()) != _sha256(
                    proposal.new_content.encode("utf-8")):
                raise OSError("post_write_hash_mismatch")
            compile(proposal.new_content, proposal.target, "exec")
            if health_check is not None and health_check(self.root) is not True:
                raise OSError("post_adopt_health_check_failed")
        except Exception:
            # Never leave a half-applied or broken tree behind.
            _atomic_write(path, old_bytes)
            proposal.status = "rolled_back"
            proposal.reason = "adoption_failed_rolled_back"
            proposal.history.append({"event": "rolled_back",
                                     "generation": generation,
                                     "at": self._clock()})
            self._emit(proposal)
            return proposal.record()
        proposal.status = "adopted"
        proposal.history.append({"event": "adopted",
                                 "generation": generation,
                                 "at": self._clock()})
        self._emit(proposal)
        return proposal.record()

    def reject(self, proposal_id, reason="rejected_by_reviewer") -> dict:
        proposal = self._proposals.get(proposal_id)
        if proposal is None:
            return {"status": "unknown_proposal", "id": proposal_id}
        if proposal.status in {"proposed", "pending_external_review",
                               "ready_to_adopt"}:
            proposal.status = "rejected"
            proposal.reason = reason
            proposal.history.append({"event": "rejected", "reason": reason,
                                     "at": self._clock()})
            self._emit(proposal)
        return proposal.record()

    # -- rollback: manual and startup-failure automatic --------------------
    def generations(self) -> list[dict]:
        if not self.generations_dir.is_dir():
            return []
        out = []
        for manifest in sorted(self.generations_dir.glob("*/manifest.json")):
            try:
                out.append(json.loads(manifest.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        return out

    def rollback(self, generation=None) -> dict:
        """Restore the pre-adoption content of one generation (default latest
        not-yet-rolled-back).  Manual recovery path."""
        entries = [g for g in self.generations()
                   if not g.get("rolled_back")]
        if generation is not None:
            entries = [g for g in entries if g["generation"] == generation]
        if not entries:
            return {"status": "no_generation_to_roll_back"}
        entry = entries[-1]
        snapshot = (self.generations_dir / entry["generation"] / "previous.py")
        previous = snapshot.read_bytes()
        if _sha256(previous) != entry["previous_sha256"]:
            return {"status": "snapshot_corrupt",
                    "generation": entry["generation"]}
        path = (self.root / entry["target"]).resolve()
        _atomic_write(path, previous)
        if _sha256(path.read_bytes()) != entry["previous_sha256"]:
            return {"status": "rollback_verify_failed",
                    "generation": entry["generation"]}
        entry["rolled_back"] = True
        entry["rolled_back_at"] = self._clock()
        (self.generations_dir / entry["generation"] / "manifest.json"
         ).write_text(json.dumps(entry, ensure_ascii=False, indent=1),
                      encoding="utf-8")
        proposal = self._proposals.get(entry.get("proposal_id"))
        if proposal is not None and proposal.status == "adopted":
            proposal.status = "rolled_back"
            proposal.reason = "rolled_back"
            proposal.history.append({"event": "rolled_back",
                                     "generation": entry["generation"],
                                     "at": self._clock()})
            self._emit(proposal)
        return {"status": "rolled_back", "generation": entry["generation"],
                "target": entry["target"]}

    def verify_startup(self, health_check) -> dict:
        """Automatic recovery: if the current tree fails its startup health
        check, roll back adopted generations (newest first) until it passes
        or none remain.  ``health_check(root) -> bool``."""
        def healthy():
            try:
                return health_check(self.root) is True
            except Exception:
                return False
        if healthy():
            return {"status": "healthy", "rolled_back": []}
        rolled = []
        while True:
            result = self.rollback()
            if result["status"] != "rolled_back":
                return {"status": "unhealthy_no_generation_left",
                        "rolled_back": rolled}
            rolled.append(result["generation"])
            if healthy():
                return {"status": "recovered_by_rollback",
                        "rolled_back": rolled}

    # -- internals ---------------------------------------------------------
    def _snapshot(self, proposal, old_bytes) -> str:
        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime(self._clock()))
        generation = f"{stamp}-{proposal.id[:12]}"
        directory = self.generations_dir / generation
        directory.mkdir(parents=True, exist_ok=False)
        (directory / "previous.py").write_bytes(old_bytes)
        manifest = {
            "generation": generation, "proposal_id": proposal.id,
            "target": proposal.target,
            "previous_sha256": _sha256(old_bytes),
            "adopted_sha256": _sha256(proposal.new_content.encode("utf-8")),
            "adopted_at": self._clock(), "rolled_back": False,
        }
        (directory / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=1),
            encoding="utf-8")
        return generation

    def _emit(self, proposal):
        self._log(proposal.record())


def _atomic_write(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=str(path.parent),
                               prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _default_test_runner(isolated_root: Path, target: str) -> dict:
    """Compile the changed file in the isolated copy (no imports executed)."""
    source = (isolated_root / target).read_text(encoding="utf-8")
    try:
        compile(source, target, "exec")
    except SyntaxError as exc:
        return {"passed": False, "error": f"SyntaxError:{exc.lineno}"}
    return {"passed": True, "runner": "isolated_compile"}


def command_test_runner(command: Sequence[str], *, timeout=600):
    """Host-supplied test command run inside the isolated copy only."""
    def run(isolated_root: Path, target: str) -> dict:
        env = {k: v for k, v in os.environ.items()
               if k in {"PATH", "HOME", "LANG", "LC_ALL", "SYSTEMROOT"}}
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run(
            [c.replace("{python}", sys.executable) for c in command],
            cwd=str(isolated_root), env=env, timeout=timeout,
            capture_output=True, text=True)
        return {"passed": proc.returncode == 0,
                "returncode": proc.returncode,
                "stdout_tail": proc.stdout[-2000:],
                "stderr_tail": proc.stderr[-2000:]}
    return run


def archive_proposal(store, row, proposed, *, root=None) -> Optional[str]:
    """Session-side intake: validate shape + protected area against the real
    source tree and persist the proposal record.  Never applies anything;
    evaluation/adoption remain protected-side operations."""
    if type(proposed) is not dict or set(proposed) != {
            "target", "problem", "expected_improvement",
            "old_snippet", "new_snippet"}:
        return None
    if not all(type(v) is str for v in proposed.values()):
        return None
    gate = SelfRewriteGate(root or Path(__file__).resolve().parent)
    record = gate.propose(**proposed)
    key = PREFIX + record["id"]
    stored = {**record, "_local_experience": True,
              "session": row.get("id") if type(row) is dict else None,
              "apply_allowed": False}
    before = store.get("operational", key)
    if before is None:
        with store.local_experience():
            store.put("operational", key, stored)
    elif before != stored:
        return None
    return key
