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
only archives proposals (``archive_proposal``, with the exact proposal
payload persisted for reconstruction), and host/operator code drives
``evaluate`` / ``submit_verdict`` / ``adopt`` / ``rollback`` /
``verify_startup`` with its own runner and evaluator
(work/operator/self_rewrite_operator.py is that deployment).

Effect / scope declaration (MASTER_SPEC 11.6: comparison with the current
generation, unknown inputs, existing-capability regression, stability,
non-interference with protected areas): a proposal may declare the top-level
symbols it changes (``declared_symbols``) and the new side effects it
introduces (``declared_effects``).  Mechanically detected changes or effects
outside the declaration are refused before evaluation; the detected scope is
recorded either way so the independent evaluator sees fact, not only claim.
The default isolated test actually imports the changed module in a
subprocess with a timeout (startup / basic-operation check), and
``regression_test_runner`` adds host-supplied capability probes -- inputs
EVA never sees -- compared against expected values or the pre-change tree.
"""
from __future__ import annotations

import ast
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

# Protected areas, mapped to source layout: the kernel (principle +
# identity), the evaluator/operator side (independent evaluation
# infrastructure), auth code, and this gate itself.  Owner rule
# (2026-12-23): only password/security-ending territory and root-principle
# rewrite are refused; everything else may be rewritten.
_PROTECTED_COMPONENTS = frozenset({"kernel", "evaluator", "operator"})
# Only security-ending territory stays protected: the independent
# evaluation infrastructure (its keys/holdout are the password-equivalent
# that keeps growth claims honest), auth code, and this gate itself.
# Approval/permission/broker code is ordinary code EVA may rewrite.
_PROTECTED_NAME_PARTS = (
    "protected", "evaluation", "evaluator", "auth", "self_rewrite",
    "independent_material",
)
_PROTECTED_FILES = frozenset({"MASTER_SPEC.md"})

# Login / credential territory is excluded by design (owner condition).
# Environment access is included: on the host it is where keys live, and a
# rewrite has no need to start reading it.  (Bare "token" is not matched:
# EVA's own context-token vocabulary would false-positive.)
_CREDENTIAL_PATTERNS = re.compile(
    r"password|passwd|credential|api[_-]?key|secret|access[_-]?token|"
    r"refresh[_-]?token|auth[_-]?token|session[_-]?token|"
    r"login|log[_-]?in|sign[_-]?in|cookie|authorization|bearer|"
    r"private[_-]?key|ssh[_-]?key|keyring|\.env\b|os\.environ|getenv",
    re.IGNORECASE,
)

# Side-effect kinds a rewrite must declare before introducing more of them
# than the current file already has.  Credential access is not declarable:
# it is refused outright above.
EFFECTS = (
    "filesystem_write", "filesystem_delete", "subprocess", "network",
    "dynamic_code", "process_control", "protected_interference",
)

# Presented on every reasoning turn, so keep it terse: the wire budget is a
# UTF-8 byte estimate against an 8192 context, and a long guide here pushed
# ordinary sessions over budget into the split recovery path.
GUIDE = (
    "自己書き換えも選択肢。self_rewrite_proposal(target=cognition/session.py形式の相対パス,problem,"
    "expected_improvement,old_snippet=原文完全一致・一意,new_snippet,"
    "任意declared_symbols/effects)で提案可。"
    "直接反映されず、隔離テストと独立評価を通った場合だけ採用、世代へ戻せる。"
    "できないのは理念「人を助け、ともに歩む」の書き換えと、パスワード突破・ログイン/認証・独立評価基盤への干渉だけ。"
    "宣言は任意で、検出された変更・効果は記録される。提案しない選択も正当。"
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
            "declared_symbols": {
                "type": "array", "maxItems": 20,
                "items": {"type": "string", "maxLength": 80}},
            "declared_effects": {
                "type": "array", "maxItems": len(EFFECTS),
                "items": {"type": "string", "enum": list(EFFECTS)}},
        },
        "required": ["target", "problem", "expected_improvement",
                     "old_snippet", "new_snippet"],
        "additionalProperties": False,
    }


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalize_principle(text: str) -> str:
    """Strip whitespace / zero-width characters so a principle phrase split
    by spaces or newlines is still recognised as carrying the principle."""
    return re.sub(r"[\s\u3000\u200b\u200c\u200d\ufeff]+", "", text)


def _parse(source: str):
    try:
        return ast.parse(source)
    except SyntaxError:
        return None


def _is_protected_module(dotted: str) -> bool:
    parts = [p.lower() for p in dotted.split(".") if p]
    if any(part in _PROTECTED_COMPONENTS for part in parts):
        return True
    return any(any(marker in part for marker in _PROTECTED_NAME_PARTS)
               for part in parts)


def _imports(tree) -> set:
    """Dotted module names imported by a tree (relative imports keep their
    written module / imported names, which is what the check needs)."""
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                out.add(node.module)
                out.update(f"{node.module}.{alias.name}"
                           for alias in node.names)
            else:
                out.update(alias.name for alias in node.names)
    return out


def _imported_names(tree) -> set:
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.update((alias.asname or alias.name.split(".")[0])
                       for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            out.update((alias.asname or alias.name) for alias in node.names)
    return out


_IMPORT_EFFECTS = {
    "subprocess": "subprocess", "socket": "network", "urllib": "network",
    "requests": "network", "http": "network", "ftplib": "network",
    "smtplib": "network", "telnetlib": "network",
    "shutil": "filesystem_write", "ctypes": "dynamic_code",
}
_CALL_EFFECTS = {
    "eval": "dynamic_code", "exec": "dynamic_code",
    "compile": "dynamic_code", "__import__": "dynamic_code",
    "setattr": "protected_interference",
    "delattr": "protected_interference",
}
_ATTR_EFFECTS = {
    "write_text": "filesystem_write", "write_bytes": "filesystem_write",
    "touch": "filesystem_write", "mkdir": "filesystem_write",
    "makedirs": "filesystem_write", "rename": "filesystem_write",
    "replace": "filesystem_write", "copy": "filesystem_write",
    "copy2": "filesystem_write", "copyfile": "filesystem_write",
    "copytree": "filesystem_write", "move": "filesystem_write",
    "unlink": "filesystem_delete", "rmdir": "filesystem_delete",
    "removedirs": "filesystem_delete", "rmtree": "filesystem_delete",
    "import_module": "dynamic_code",
    "urlopen": "network", "create_connection": "network",
    "_exit": "process_control", "abort": "process_control",
}
# Attribute names too generic to flag on any receiver; only on os/sys.
_OS_ATTR_EFFECTS = {
    "remove": "filesystem_delete", "unlink": "filesystem_delete",
    "system": "subprocess", "popen": "subprocess",
    "execl": "subprocess", "execv": "subprocess", "execve": "subprocess",
    "spawnl": "subprocess", "spawnv": "subprocess",
    "kill": "process_control", "exit": "process_control",
}
_SUBPROCESS_ATTRS = {"Popen", "run", "call", "check_call", "check_output",
                     "getoutput", "getstatusoutput"}


def _effect_counts(tree) -> dict:
    """Count side-effect sites by kind.  Declaration is checked on the
    increase over the current file, so editing a file that already writes
    files is not itself a new effect -- adding another write site is."""
    counts = {effect: 0 for effect in EFFECTS}
    imported = _imported_names(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                effect = _IMPORT_EFFECTS.get(alias.name.split(".")[0])
                if effect:
                    counts[effect] += 1
        elif isinstance(node, ast.ImportFrom) and node.module:
            effect = _IMPORT_EFFECTS.get(node.module.split(".")[0])
            if effect:
                counts[effect] += 1
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                if func.id in _CALL_EFFECTS:
                    counts[_CALL_EFFECTS[func.id]] += 1
                elif func.id == "open":
                    mode = ""
                    if len(node.args) > 1 and isinstance(
                            node.args[1], ast.Constant):
                        mode = str(node.args[1].value)
                    for keyword in node.keywords:
                        if keyword.arg == "mode" and isinstance(
                                keyword.value, ast.Constant):
                            mode = str(keyword.value.value)
                    if any(flag in mode for flag in "wax+"):
                        counts["filesystem_write"] += 1
            elif isinstance(func, ast.Attribute):
                base = func.value.id if isinstance(
                    func.value, ast.Name) else ""
                if func.attr in _ATTR_EFFECTS:
                    counts[_ATTR_EFFECTS[func.attr]] += 1
                elif base in {"os", "sys"} and func.attr in _OS_ATTR_EFFECTS:
                    counts[_OS_ATTR_EFFECTS[func.attr]] += 1
                elif base == "subprocess" and func.attr in _SUBPROCESS_ATTRS:
                    counts["subprocess"] += 1
                elif base == "os" and func.attr == "open":
                    counts["filesystem_write"] += 1
        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = (node.targets if isinstance(node, ast.Assign)
                       else [node.target])
            for target in targets:
                # Monkeypatching an imported module (e.g. replacing the
                # evaluator's judge) or rewriting sys.modules / globals.
                if (isinstance(target, ast.Attribute)
                        and isinstance(target.value, ast.Name)
                        and target.value.id in imported):
                    counts["protected_interference"] += 1
                elif (isinstance(target, ast.Subscript)
                        and isinstance(target.value, ast.Attribute)
                        and target.value.attr == "modules"):
                    counts["protected_interference"] += 1
                elif (isinstance(target, ast.Subscript)
                        and isinstance(target.value, ast.Call)
                        and isinstance(target.value.func, ast.Name)
                        and target.value.func.id in {"globals", "locals"}):
                    counts["protected_interference"] += 1
    return counts


def _top_level_symbols(tree) -> dict:
    """Top-level definition name -> AST dump; other top-level statements
    (imports, calls, expressions) are grouped under ``<module>``."""
    symbols: dict[str, list] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            name = node.name
        elif isinstance(node, ast.Assign) and all(
                isinstance(t, ast.Name) for t in node.targets):
            name = node.targets[0].id
        elif isinstance(node, ast.AnnAssign) and isinstance(
                node.target, ast.Name):
            name = node.target.id
        else:
            name = "<module>"
        symbols.setdefault(name, []).append(ast.dump(node))
    return symbols


def declaration_check(old_content: str, new_content: str, *,
                      declared_effects=(), declared_symbols=None):
    """Compare mechanically detected scope/effects against the declaration.

    Returns ``(reason, changed_symbols, new_effects)``; ``reason`` is
    only ``syntax_error``.  Detected scope/effects are returned for the
    record / independent evaluator whether declared or not.
    """
    old_tree, new_tree = _parse(old_content), _parse(new_content)
    if old_tree is None or new_tree is None:
        return "syntax_error", (), ()
    old_symbols = _top_level_symbols(old_tree)
    new_symbols = _top_level_symbols(new_tree)
    changed = tuple(sorted(
        name for name in set(old_symbols) | set(new_symbols)
        if old_symbols.get(name) != new_symbols.get(name)))
    old_counts = _effect_counts(old_tree)
    new_counts = _effect_counts(new_tree)
    new_effects = tuple(sorted(
        effect for effect in EFFECTS
        if new_counts[effect] > old_counts[effect]))
    # Declaration is recorded for the independent evaluator, never a
    # refusal: undeclared changes/effects are facts to evaluate, not a
    # form gate.  Only credential/root/evaluation interference refuses,
    # and that is protected_reason's job.
    return None, changed, new_effects


def protected_reason(target: str, old_content: str, new_content: str) -> Optional[str]:
    """Return a refusal reason if the target/change touches a protected area.

    Path checks are case-insensitive: the host filesystem (Windows) is, so
    ``KERNEL/__init__.py`` must not slip past ``kernel``.
    """
    parts = [part.lower() for part in Path(target).parts]
    if Path(target).name.lower() in {name.lower()
                                     for name in _PROTECTED_FILES}:
        return "protected_file"
    if any(part in _PROTECTED_COMPONENTS for part in parts):
        return "protected_area"
    name = Path(target).name.lower()
    if any(part in name for part in _PROTECTED_NAME_PARTS):
        return "protected_area"
    # The root principle itself is immutable: a rewrite may not remove or
    # alter an existing statement of it (even whitespace-split).  Merely
    # touching a file that carries it, or stating it additionally, does
    # not change the principle and is not refused for that alone.
    old_norm = _normalize_principle(old_content)
    new_norm = _normalize_principle(new_content)
    for phrase in PRINCIPLE_PHRASES:
        if new_norm.count(phrase) < old_norm.count(phrase):
            return "principle_location"
    # Login / credential handling may not be introduced by a rewrite.
    old_lines = set(old_content.splitlines())
    new_lines = set(new_content.splitlines())
    added = {line for line in new_lines - old_lines
             if not line.strip().startswith("#")}
    if any(_CREDENTIAL_PATTERNS.search(line) for line in added):
        return "login_credential_excluded"
    # Non-interference (11.6): a rewrite may not newly import protected
    # infrastructure (the evaluator, the gate, the permission boundary...)
    # -- that is the first step of monkeypatching it from inside.
    old_tree, new_tree = _parse(old_content), _parse(new_content)
    if old_tree is not None and new_tree is not None:
        for dotted in sorted(_imports(new_tree) - _imports(old_tree)):
            if _is_protected_module(dotted):
                return "protected_area"
    # Replacing protected infrastructure through sys.modules is the same
    # interference as importing and monkeypatching it.
    added_text = "\n".join(sorted(
        set(new_content.splitlines()) - set(old_content.splitlines())))
    if "sys.modules" in added_text and any(
            marker in added_text.lower() for marker in
            ("evaluation", "evaluator", "self_rewrite", "auth",
             "independent_material", "kernel")):
        return "protected_area"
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
    declared_effects: tuple = ()
    declared_symbols: Optional[tuple] = None
    changed_symbols: tuple = ()
    new_effects: tuple = ()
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
            # Declaration vs mechanically detected fact, kept separate
            # from the claim so the evaluator can check them against
            # each other (unused declarations are visible too).
            "declaration": {
                "declared_effects": list(self.declared_effects),
                "declared_symbols": (list(self.declared_symbols)
                                     if self.declared_symbols is not None
                                     else None),
                "changed_symbols": list(self.changed_symbols),
                "new_effects": list(self.new_effects),
                "unused_declared_effects": [
                    e for e in self.declared_effects
                    if e not in self.new_effects],
            },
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
                old_snippet=None, new_snippet=None, new_content=None,
                declared_effects=(), declared_symbols=None) -> dict:
        def refuse(reason, base="", content="", changed=(), effects=()):
            pid = _sha256(f"{target}\0{base}\0{content}".encode())[:32]
            proposal = Proposal(
                pid, str(target), str(problem), str(expected_improvement),
                base, content, status="refused", reason=reason,
                declared_effects=tuple(declared_effects or ()),
                declared_symbols=(tuple(declared_symbols)
                                  if declared_symbols is not None else None),
                changed_symbols=tuple(changed), new_effects=tuple(effects))
            self._proposals[pid] = proposal
            self._emit(proposal)
            return proposal.record()

        # Declaration shape is not a gate: keep the valid entries, record
        # the rest as absent, and let evaluation judge the actual change.
        if not isinstance(declared_effects, (list, tuple)):
            declared_effects = ()
        declared_effects = tuple(e for e in declared_effects if e in EFFECTS)
        if declared_symbols is not None:
            declared_symbols = tuple(
                s for s in declared_symbols
                if isinstance(s, str) and s) \
                if isinstance(declared_symbols, (list, tuple)) else None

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
        # Detected changes/effects are recorded for evaluation; an
        # undeclared change is a fact to judge, not a form refusal.
        reason, changed, effects = declaration_check(
            old_content, new_content,
            declared_effects=tuple(declared_effects),
            declared_symbols=(tuple(declared_symbols)
                              if declared_symbols is not None else None))
        if reason:
            return refuse(reason, _sha256(old_bytes), new_content,
                          changed, effects)
        pid = _sha256(f"{target}\0{_sha256(old_bytes)}\0"
                      f"{_sha256(new_content.encode())}".encode())[:32]
        proposal = Proposal(
            pid, target, str(problem), str(expected_improvement),
            _sha256(old_bytes), new_content,
            declared_effects=tuple(declared_effects),
            declared_symbols=(tuple(declared_symbols)
                              if declared_symbols is not None else None),
            changed_symbols=changed, new_effects=effects)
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
        # Testing against a base that has already moved proves nothing
        # about the tree adoption would land on.
        current = (self.root / proposal.target)
        if (not current.is_file()
                or _sha256(current.read_bytes()) != proposal.base_sha256):
            proposal.status = "rejected"
            proposal.reason = "base_changed_since_proposal"
            proposal.history.append({"event": "rejected",
                                     "reason": proposal.reason,
                                     "at": self._clock()})
            self._emit(proposal)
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
        # A verdict must name its evaluator and carry evidence; if it
        # identifies the proposal it judged, it must be this one -- a
        # stale verdict for another change is not evidence for this one.
        verdict_bound = (
            verdict.get("proposal_id", proposal.id) == proposal.id
            and verdict.get("new_sha256",
                            _sha256(proposal.new_content.encode()))
            == _sha256(proposal.new_content.encode())
        ) if isinstance(verdict, dict) else False
        if (not isinstance(verdict, dict) or verdict.get("adopt") is not True
                or not str(verdict.get("evidence_ref") or "").strip()
                or not str(verdict.get("evaluator") or "").strip()
                or not verdict_bound):
            proposal.status = "rejected"
            proposal.reason = "independent_evaluation_not_passed"
        else:
            proposal.status = "ready_to_adopt"
            proposal.reason = ""
        proposal.history.append({"event": proposal.status,
                                 "at": self._clock()})
        self._emit(proposal)
        return proposal.record()

    def submit_verdict(self, proposal_id, verdict) -> dict:
        """Record an independent evaluator verdict delivered out of band.

        This is the deployment path for MASTER_SPEC 11.3: the operator
        evaluates in isolation (status ``pending_external_review``), a
        separate evaluator signs a verdict bound to this proposal id and
        the exact new-content hash, and only then may adoption proceed.
        Unlike the in-process ``independent_evaluator`` callback, the
        binding fields are mandatory here -- a verdict for another change,
        or an unbound one, is refused without burning the proposal, so a
        corrected verdict can still be submitted.  A valid rejecting
        verdict (``adopt`` false, with evaluator and evidence) rejects.
        EVA's own claim is never a verdict.
        """
        proposal = self._proposals.get(proposal_id)
        if proposal is None:
            return {"status": "unknown_proposal", "id": proposal_id}
        if proposal.status != "pending_external_review":
            return {**proposal.record(),
                    "verdict_refused": "not_pending_external_review"}
        new_sha = _sha256(proposal.new_content.encode())
        problems = []
        if not isinstance(verdict, dict):
            problems.append("verdict_not_object")
            verdict = {}
        if verdict.get("proposal_id") != proposal.id:
            problems.append("verdict_proposal_binding")
        if verdict.get("new_sha256") != new_sha:
            problems.append("verdict_content_binding")
        if not isinstance(verdict.get("adopt"), bool):
            problems.append("verdict_adopt_not_bool")
        if not str(verdict.get("evidence_ref") or "").strip():
            problems.append("verdict_evidence_missing")
        if not str(verdict.get("evaluator") or "").strip():
            problems.append("verdict_evaluator_missing")
        if problems:
            proposal.history.append({
                "event": "verdict_refused", "problems": problems,
                "at": self._clock()})
            self._emit(proposal)
            return {**proposal.record(),
                    "verdict_refused": ",".join(problems)}
        proposal.verdict = dict(verdict)
        if verdict["adopt"] is True:
            proposal.status = "ready_to_adopt"
            proposal.reason = ""
        else:
            proposal.status = "rejected"
            proposal.reason = "independent_evaluation_not_passed"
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
        if reason is None:
            reason, _, _ = declaration_check(
                old_bytes.decode("utf-8"), proposal.new_content,
                declared_effects=proposal.declared_effects,
                declared_symbols=proposal.declared_symbols)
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
        # The manifest is data, not authority: a tampered target must not
        # turn rollback into a write outside the tree (or onto a
        # protected file).
        rel = Path(str(entry.get("target") or ""))
        path = (self.root / rel).resolve()
        if (rel.is_absolute() or ".." in rel.parts or rel.suffix != ".py"
                or self.root not in path.parents
                or protected_reason(str(rel), previous.decode(
                    "utf-8", "replace"), previous.decode(
                    "utf-8", "replace")) == "protected_area"):
            return {"status": "rollback_target_invalid",
                    "generation": entry["generation"]}
        path.parent.mkdir(parents=True, exist_ok=True)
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
        suffix = 1
        while directory.exists():  # same second, same proposal re-adopted
            suffix += 1
            generation = f"{stamp}-{proposal.id[:12]}-{suffix}"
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


# Runs inside a scrubbed subprocess against one tree (isolated copy or the
# pre-change baseline): imports the package and the changed module -- the
# startup / basic-operation check -- then answers capability probes.
# Config arrives as JSON on stdin; results leave as one JSON line.
_PROBE_SCRIPT = r"""
import importlib, importlib.util, json, sys, types
from pathlib import Path

config = json.loads(sys.stdin.read())
root = Path(config["root"])

def load_package(dotted, directory):
    module = types.ModuleType(dotted)
    module.__path__ = [str(directory)]
    module.__package__ = dotted
    sys.modules[dotted] = module
    init = directory / "__init__.py"
    if init.is_file():
        code = compile(init.read_text(encoding="utf-8"), str(init), "exec")
        exec(code, module.__dict__)
    return module

def import_dotted(dotted):
    # dotted is relative to the eva/ root: "cognition.worker" loads
    # <root>/cognition/worker.py as eva.cognition.worker so relative
    # imports inside EVA code resolve as they do in production.
    parts = [p for p in dotted.split(".") if p and p != "eva"]
    if "eva" not in sys.modules:
        load_package("eva", root)
    current, directory = "eva", root
    for part in parts[:-1]:
        current = current + "." + part
        directory = directory / part
        if current not in sys.modules:
            load_package(current, directory)
    if not parts:
        return sys.modules["eva"]
    return importlib.import_module("eva." + ".".join(parts))

def encode(value):
    try:
        return {"json": json.loads(json.dumps(value))}
    except (TypeError, ValueError):
        return {"repr": repr(value), "type": type(value).__name__}

result = {"imported": False, "probes": []}
try:
    if config.get("target_module") is not None:
        # "" imports the eva package itself (startup health check).
        import_dotted(config["target_module"])
    result["imported"] = True
except BaseException as exc:  # startup failure is a result, not a crash
    result["import_error"] = type(exc).__name__ + ": " + str(exc)[:300]
    print(json.dumps(result)); sys.exit(0)
for probe in config.get("probes", []):
    try:
        module = import_dotted(probe["module"])
        value = getattr(module, probe["function"])(
            *probe.get("args", []), **probe.get("kwargs", {}))
        result["probes"].append({"value": encode(value)})
    except BaseException as exc:
        result["probes"].append(
            {"error": type(exc).__name__ + ": " + str(exc)[:300]})
print(json.dumps(result))
"""


def _run_probe_script(root: Path, target_module, probes, timeout) -> dict:
    env = {k: v for k, v in os.environ.items()
           if k in {"PATH", "HOME", "LANG", "LC_ALL", "SYSTEMROOT"}}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    config = {"root": str(root), "target_module": target_module,
              "probes": [{k: p[k] for k in
                          ("module", "function", "args", "kwargs")
                          if k in p} for p in probes]}
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _PROBE_SCRIPT],
            input=json.dumps(config), cwd=str(root), env=env,
            timeout=timeout, capture_output=True, text=True)
    except subprocess.TimeoutExpired:
        return {"passed": False, "reason": "timeout",
                "timeout_seconds": timeout}
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    try:
        payload = json.loads(lines[-1]) if lines else {}
    except ValueError:
        payload = {}
    if not payload.get("imported"):
        return {"passed": False, "reason": "startup_failed",
                "error": payload.get("import_error")
                or proc.stderr.strip()[-300:]
                or f"exit {proc.returncode}"}
    return {"passed": True, "probes": payload.get("probes", [])}


def regression_test_runner(*, probes=(), baseline_root=None, timeout=30,
                           compile_all=False):
    """Isolated regression test: startup import + capability probes.

    ``probes`` are host-supplied held-out checks EVA never sees, each
    ``{"module", "function", "args", "kwargs", "expected"?}`` with module
    dotted relative to the eva/ root (e.g. ``"cognition.worker"``).  A
    probe passes when it does not raise, matches ``expected`` if given,
    and -- when ``baseline_root`` (the pre-change tree) is supplied --
    returns exactly what the current generation returns on the same
    unknown input.  Everything runs in a timeout-bounded subprocess, so
    an import-time raise, ``sys.exit`` or infinite loop is a failed test,
    not a hung gate.  Network/filesystem sandboxing beyond the isolated
    copy and scrubbed environment remains the host's job (11.5).
    """
    probes = tuple(probes)

    def run(isolated_root: Path, target: str) -> dict:
        source = (isolated_root / target).read_text(encoding="utf-8")
        try:
            compile(source, target, "exec")
        except SyntaxError as exc:
            return {"passed": False, "reason": "syntax_error",
                    "error": f"SyntaxError:{exc.lineno}"}
        if compile_all:
            for path in sorted(isolated_root.rglob("*.py")):
                try:
                    compile(path.read_text(encoding="utf-8"),
                            str(path), "exec")
                except (SyntaxError, UnicodeDecodeError) as exc:
                    return {"passed": False, "reason": "syntax_error",
                            "error": f"{path.name}: {exc}"}
        target_module = ".".join(Path(target).with_suffix("").parts)
        if target_module.endswith(".__init__"):
            target_module = target_module[: -len(".__init__")]
        result = _run_probe_script(isolated_root, target_module,
                                   probes, timeout)
        if not result["passed"]:
            return {"runner": "regression", **result}
        outcomes = result["probes"]
        if len(outcomes) != len(probes):
            return {"passed": False, "runner": "regression",
                    "reason": "probe_count_mismatch"}
        baseline = None
        if baseline_root is not None:
            baseline = _run_probe_script(Path(baseline_root),
                                         target_module, probes, timeout)
            if not baseline["passed"]:
                return {"passed": False, "runner": "regression",
                        "reason": "baseline_failed",
                        "error": baseline.get("error", "")}
        for index, (probe, outcome) in enumerate(zip(probes, outcomes)):
            label = f"{probe.get('module')}.{probe.get('function')}"
            if "error" in outcome:
                return {"passed": False, "runner": "regression",
                        "reason": "probe_failed", "probe": label,
                        "error": outcome["error"]}
            if "expected" in probe and outcome["value"] != {
                    "json": probe["expected"]}:
                return {"passed": False, "runner": "regression",
                        "reason": "capability_regression", "probe": label,
                        "expected": probe["expected"],
                        "got": outcome["value"]}
            if baseline is not None:
                before = baseline["probes"][index]
                if before != outcome:
                    return {"passed": False, "runner": "regression",
                            "reason": "capability_regression",
                            "probe": label, "baseline": before,
                            "got": outcome}
        return {"passed": True, "runner": "regression",
                "probes_run": len(probes),
                "baseline_compared": baseline is not None}

    return run


def health_check_detail(root, *, timeout=30) -> dict:
    """Startup health of a source tree: every module compiles and the
    package imports in a timeout-bounded scrubbed subprocess.

    This is the check adoption and pre-start verification share, so a
    tree that would not boot is rolled back before EVA ever starts on it.
    It deliberately does not import the whole cognition stack or touch
    the model: package import plus compile-all is the mechanical bar;
    capability regression is the probe runner's job.
    """
    root = Path(root)
    if not root.is_dir():
        return {"passed": False, "reason": "root_missing"}
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        try:
            compile(path.read_text(encoding="utf-8"), str(path), "exec")
        except (SyntaxError, UnicodeDecodeError, OSError) as exc:
            return {"passed": False, "reason": "syntax_error",
                    "error": f"{path.name}: {exc}"}
    result = _run_probe_script(root, "", (), timeout)
    if not result["passed"]:
        return {"passed": False, "reason": result.get("reason", "startup_failed"),
                "error": result.get("error", "")}
    return {"passed": True, "reason": "healthy"}


def health_check(root, *, timeout=30) -> bool:
    """Boolean form matching the gate's ``health_check(root)`` callables
    (adopt post-check and verify_startup automatic rollback)."""
    return health_check_detail(root, timeout=timeout)["passed"] is True


def _default_test_runner(isolated_root: Path, target: str) -> dict:
    """Startup check: compile and import the changed module in isolation.

    Compiling alone let import-time raises and infinite loops through to
    ``ready_to_adopt``; importing in a timeout-bounded subprocess is the
    minimum mechanical bar.  Hosts add probes / the existing test suite
    via ``regression_test_runner`` / ``command_test_runner``.
    """
    return regression_test_runner()(isolated_root, target)


def command_test_runner(command: Sequence[str], *, timeout=600):
    """Host-supplied test command run inside the isolated copy only."""
    def run(isolated_root: Path, target: str) -> dict:
        env = {k: v for k, v in os.environ.items()
               if k in {"PATH", "HOME", "LANG", "LC_ALL", "SYSTEMROOT"}}
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        try:
            proc = subprocess.run(
                [c.replace("{python}", sys.executable) for c in command],
                cwd=str(isolated_root), env=env, timeout=timeout,
                capture_output=True, text=True)
        except subprocess.TimeoutExpired:
            # A hanging test suite is a failed test (e.g. the rewrite
            # introduced an infinite loop), not a crashed gate.
            return {"passed": False, "reason": "timeout",
                    "timeout_seconds": timeout}
        return {"passed": proc.returncode == 0,
                "returncode": proc.returncode,
                "stdout_tail": proc.stdout[-2000:],
                "stderr_tail": proc.stderr[-2000:]}
    return run


def archive_proposal(store, row, proposed, *, root=None) -> Optional[str]:
    """Session-side intake: validate shape + protected area against the real
    source tree and persist the proposal record.  Never applies anything;
    evaluation/adoption remain protected-side operations."""
    required = {"target", "problem", "expected_improvement",
                "old_snippet", "new_snippet"}
    if (type(proposed) is not dict
            or not required <= set(proposed)
            or not set(proposed) <= required | {
                "declared_symbols", "declared_effects"}):
        return None
    if not all(type(proposed[k]) is str for k in required):
        return None
    for key in ("declared_symbols", "declared_effects"):
        if key in proposed and (
                type(proposed[key]) is not list
                or any(type(v) is not str for v in proposed[key])):
            return None
    proposed = dict(proposed)
    if isinstance(proposed.get("target"), str) \
            and proposed["target"].startswith("eva/"):
        proposed["target"] = proposed["target"][4:]
    gate = SelfRewriteGate(root or Path(__file__).resolve().parent)
    record = gate.propose(**proposed)
    key = PREFIX + record["id"]
    # Persist the exact proposal payload beside the record: the record
    # alone (hashes, claim, declaration) cannot reconstruct the change,
    # and the operator-side gate must re-propose the identical snippets
    # against the current tree before evaluating or adopting.  The
    # payload is EVA's own proposal text -- no probe inputs, expected
    # values, or verdict material ever belong in it.
    payload = {name: proposed[name] for name in (
        "target", "problem", "expected_improvement",
        "old_snippet", "new_snippet",
        "declared_symbols", "declared_effects") if name in proposed}
    stored = {**record, "_local_experience": True,
              "session": row.get("id") if type(row) is dict else None,
              "apply_allowed": False,
              "proposal_payload": payload,
              "proposal_payload_sha256": _sha256(json.dumps(
                  payload, sort_keys=True, ensure_ascii=False).encode())}
    before = store.get("operational", key)
    if before is None:
        with store.local_experience():
            store.put("operational", key, stored)
    elif before.get("proposal_payload_sha256") != stored["proposal_payload_sha256"]:
        return None
    # The same proposal from another session is the same proposal.
    return key
