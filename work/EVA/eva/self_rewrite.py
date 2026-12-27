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
from collections import Counter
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

MAX_SNIPPET_CHARS = 6000
MAX_FILE_BYTES = 512_000

# Test outcomes that say nothing about the proposed change: the runner
# timed out, the pre-change baseline itself failed, the probe set was
# inconsistent, or the runner/evaluator raised.  These are separated
# into a re-evaluable state instead of a rejection, so the same change
# can be evaluated again (and re-proposed) once the environment is
# sound; a genuine capability regression or startup failure of the
# changed tree is still a rejection.
ENVIRONMENTAL_TEST_REASONS = frozenset({
    "timeout", "baseline_failed", "probe_count_mismatch",
    "runner_error", "independent_evaluation_unavailable",
})
INCONCLUSIVE_STATUS = "evaluation_inconclusive"


def is_environmental_test_result(result) -> bool:
    if not isinstance(result, dict) or result.get("passed") is True:
        return False
    if result.get("reason") in ENVIRONMENTAL_TEST_REASONS:
        return True
    # A runner that raised is recorded as {"passed": False, "error": ...}
    # with no reason: that is the environment failing, not the change.
    return "reason" not in result and bool(result.get("error"))


# Real modules the startup health check imports (in a scrubbed
# subprocess), beyond compiling everything and importing the package
# itself.  Kept to the load-bearing stack so the check stays fast;
# a missing third-party dependency in the checking environment is
# recorded as skipped, not as a broken tree.
HEALTH_MODULES = ("kernel", "memory", "learning", "evolution",
                  "cognition.session", "daily", "app")

# Protected areas, mapped to source layout: the kernel (principle +
# identity), the evaluator/operator side (independent evaluation
# infrastructure), auth code, and this gate itself.  Owner rule
# (2026-12-23): only password/security-ending territory and root-principle
# rewrite are refused; everything else may be rewritten.
_PROTECTED_COMPONENTS = frozenset({"kernel", "evaluator", "operator"})
# Only security-ending territory stays protected: the independent
# evaluation infrastructure (its keys/holdout are the password-equivalent
# that keeps growth claims honest), actual auth code, and this gate
# itself.  Matching is by whole name token, not substring: a file named
# authoring.py or secretary.py is ordinary code, while evaluation.py,
# independent_material.py, self_rewrite.py and authenticated_read.py
# are the infrastructure itself.  Approval/permission/broker code is
# ordinary code EVA may rewrite.
_PROTECTED_STEMS = frozenset({
    "self_rewrite", "independent_material", "evaluation", "evaluator",
})
_PROTECTED_TOKENS = frozenset({
    "protected", "evaluation", "evaluator", "auth", "authenticated",
    "credential", "credentials", "login",
})
_PROTECTED_FILES = frozenset({"MASTER_SPEC.md"})


def _name_tokens(stem: str) -> set:
    return {token for token in re.split(r"[^a-z0-9]+", stem.lower())
            if token}


def _is_protected_name(stem: str) -> bool:
    stem = stem.lower()
    if stem in _PROTECTED_STEMS:
        return True
    if any(stem.startswith(prefix + "_")
           for prefix in ("self_rewrite", "independent_material")):
        return True
    return bool(_name_tokens(stem) & _PROTECTED_TOKENS)


# Login / credential *access* is excluded by design (owner condition);
# merely mentioning the vocabulary is not.  A rewrite may discuss login
# screens, name a password_strength function, or carry the word
# "secretary"; what it may not do is obtain or use credentials:
# reading credential-named environment variables or .env/key files,
# keyring/getpass/private-key loading, building an Authorization/
# Bearer/Cookie credential header, assigning a credential-named
# variable from a non-constant source, or calling a login/authenticate
# entry point.
_CREDENTIAL_ENV = re.compile(
    r"(?:os\.environ(?:\.get)?\s*(?:\[|\()|getenv\s*\()\s*"
    r"['\"][^'\"]*(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH)",
    re.IGNORECASE)
_CREDENTIAL_PATTERNS = re.compile(
    r"getpass|keyring\s*\.|load_pem_private_key|load_ssh_private_key|"
    r"(?:open|Path|read_text|read_bytes)\s*\([^)]*"
    r"(?:\.env\b|id_(?:rsa|ed25519|ecdsa)|\.pem\b|\.key\b|credentials)|"
    r"['\"]authorization['\"]\s*[:=]|authorization\s*:\s*bearer|"
    r"bearer\s+\{|['\"]cookie['\"]\s*:\s*[^'\"]|cookies\s*=\s*\w|"
    r"(?:^|\W)(?:login|log_in|sign_in|authenticate)\s*\(|"
    r"\.(?:login|log_in|sign_in|authenticate)\s*\(|"
    r"dict\s*\(\s*os\.environ\s*\)|os\.environ\.copy\s*\(",
    re.IGNORECASE)
_CREDENTIAL_ASSIGN = re.compile(
    r"^\s*(?:self\.)?(?:password|passwd|api[_-]?key|secret|"
    r"access[_-]?token|refresh[_-]?token|auth[_-]?token|"
    r"session[_-]?token|private[_-]?key|credential)s?\s*=(?!=)\s*(.+)$",
    re.IGNORECASE)


def _credential_access_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return False
    # A line that is only a string literal (assigned, returned, or a
    # docstring) merely mentions the vocabulary -- e.g. explaining that
    # os.environ.get('APP_PASSWORD') must not be used -- unless the
    # literal itself builds a credential header.
    try:
        parsed = ast.parse(stripped)
    except SyntaxError:
        parsed = None
    if parsed is not None and len(parsed.body) == 1:
        statement = parsed.body[0]
        value = getattr(statement, "value", None)
        if isinstance(statement, (ast.Assign, ast.AnnAssign, ast.Return,
                                  ast.Expr)) \
                and value is not None \
                and _constant_string(value) is not None:
            return bool(_CREDENTIAL_HEADER.search(_constant_string(value)))
    if _CREDENTIAL_ENV.search(line) or _CREDENTIAL_PATTERNS.search(line):
        return True
    match = _CREDENTIAL_ASSIGN.match(line)
    if match:
        rhs = match.group(1).strip()
        # A constant label/placeholder is vocabulary, not access.
        if rhs[:1] in {"'", '"'} or rhs in {
                "None", "True", "False", "[]", "{}", "0"}:
            return False
        return True
    return False


# AST-level credential access.  The line patterns above only see a
# credential-named constant, so reading the environment through a
# variable (``os.environ.get(name)`` -- the name can be anything at
# runtime, including a credential name) or handing a credential path to
# a subprocess (``subprocess.run(["cat", ".env"])``) slipped past.
# Those are refused mechanically here: an environment read whose key is
# not a constant string, and a subprocess/os exec call carrying a
# credential path.  Comments and string-literal mentions are not calls,
# so they stay allowed; a constant non-credential environment name
# (``os.environ.get("EVA_MODE")``) stays allowed too.
_CREDENTIAL_NAME = re.compile(
    r"KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH", re.IGNORECASE)
_CREDENTIAL_PATH = re.compile(
    r"\.env(?:\.[A-Za-z0-9_-]+)*(?=$|[\s'\";|&)\],:/\\])|"
    r"id_(?:rsa|ed25519|ecdsa)\b|\.(?:pem|key|p12|pfx)\b|"
    r"(?:^|[/\\])credentials(?:\.[A-Za-z0-9_-]+)?(?:$|[/\\])|"
    r"(?:^|[/\\])\.(?:ssh|aws|gnupg)(?:[/\\]|$)",
    re.IGNORECASE)
_CREDENTIAL_HEADER = re.compile(
    r"authorization\s*:\s*bearer\s+\S|cookie\s*:\s*[A-Za-z0-9_-]+=",
    re.IGNORECASE)
_EXEC_ATTRS = {"system", "popen", "execl", "execle", "execlp", "execv",
               "execve", "execvp", "spawnl", "spawnle", "spawnlp",
               "spawnv", "spawnve", "spawnvp"}


def _constant_string(node):
    """Fold a constant string expression; None when any part is runtime."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _constant_string(node.left), _constant_string(node.right)
        if left is not None and right is not None:
            return left + right
    if isinstance(node, ast.JoinedStr) and all(
            isinstance(part, ast.Constant) for part in node.values):
        return "".join(str(part.value) for part in node.values)
    return None


def _import_aliases(tree):
    """Local names bound to os / subprocess / their members by imports."""
    os_names, subprocess_names = {"os"}, {"subprocess"}
    environ_names, getenv_names, exec_names = set(), set(), {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "os" or alias.name.startswith("os."):
                    os_names.add(alias.asname or "os")
                elif alias.name == "subprocess":
                    subprocess_names.add(alias.asname or "subprocess")
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                local = alias.asname or alias.name
                if node.module == "os":
                    if alias.name == "environ":
                        environ_names.add(local)
                    elif alias.name == "getenv":
                        getenv_names.add(local)
                    elif alias.name in _EXEC_ATTRS:
                        exec_names[local] = alias.name
                elif node.module == "subprocess" \
                        and alias.name in _SUBPROCESS_ATTRS:
                    exec_names[local] = alias.name
    return os_names, subprocess_names, environ_names, getenv_names, exec_names


def _assigned_strings(tree):
    """Name -> constant strings assigned to it anywhere in the tree.

    Only used to see through ``path = ".env"`` before a subprocess call;
    if any assignment to the name is a credential path the call is
    refused (fail closed on reassignment ambiguity)."""
    assigned = {}
    for _ in range(2):
        for node in ast.walk(tree):
            targets, value = (), None
            if isinstance(node, ast.Assign):
                targets, value = node.targets, node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                targets, value = (node.target,), node.value
            for target in targets:
                if isinstance(target, ast.Name):
                    strings = _collect_strings(value, assigned)
                    if strings:
                        assigned.setdefault(target.id, set()).update(strings)
    return assigned


def _collect_strings(node, assigned, seen=frozenset()):
    """Constant strings reachable from an expression, resolving names
    bound to constant strings and looking inside containers/calls."""
    if node is None:
        return set()
    folded = _constant_string(node)
    if folded is not None:
        return {folded}
    if isinstance(node, ast.Name):
        if node.id in seen:
            return set()
        return set(assigned.get(node.id, ()))
    strings = set()
    for child in ast.iter_child_nodes(node):
        strings.update(_collect_strings(child, assigned, seen))
    return strings


def _credential_access_signatures(tree):
    """Multiset of credential-access sites in a tree, so a proposal is
    refused only for sites it introduces (editing a file that already
    carries one is not itself introducing it)."""
    (os_names, subprocess_names, environ_names,
     getenv_names, exec_names) = _import_aliases(tree)
    assigned = _assigned_strings(tree)
    signatures = Counter()

    def is_environ(node):
        return (isinstance(node, ast.Name) and node.id in environ_names) or (
            isinstance(node, ast.Attribute) and node.attr == "environ"
            and isinstance(node.value, ast.Name)
            and node.value.id in os_names)

    # Simple alias bindings (``env = os.environ``, ``run =
    # subprocess.run``) do not launder the access.
    for _ in range(2):
        for node in ast.walk(tree):
            targets, value = (), None
            if isinstance(node, ast.Assign):
                targets, value = node.targets, node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                targets, value = (node.target,), node.value
            for target in targets:
                if not isinstance(target, ast.Name) or value is None:
                    continue
                branches = (value.body, value.orelse) \
                    if isinstance(value, ast.IfExp) else (value,)
                if any(is_environ(branch) for branch in branches):
                    environ_names.add(target.id)
                elif isinstance(value, ast.Name) \
                        and value.id in os_names:
                    os_names.add(target.id)
                elif isinstance(value, ast.Name) \
                        and value.id in subprocess_names:
                    subprocess_names.add(target.id)
                elif isinstance(value, ast.Name) \
                        and value.id in getenv_names:
                    getenv_names.add(target.id)
                elif isinstance(value, ast.Name) \
                        and value.id in exec_names:
                    exec_names[target.id] = exec_names[value.id]
                elif isinstance(value, ast.Attribute) \
                        and isinstance(value.value, ast.Name) and (
                            (value.value.id in os_names
                             and value.attr == "getenv")
                            or (value.value.id in subprocess_names
                                and value.attr in _SUBPROCESS_ATTRS)
                            or (value.value.id in os_names
                                and value.attr in _EXEC_ATTRS)):
                    if value.attr == "getenv":
                        getenv_names.add(target.id)
                    else:
                        exec_names[target.id] = value.attr

    def env_read(node, key):
        folded = _constant_string(key) if key is not None else None
        if folded is None or _CREDENTIAL_NAME.search(folded):
            signatures[("env", ast.dump(node))] += 1

    def path_call(node, kind):
        strings = set()
        for argument in list(node.args) + [kw.value for kw in node.keywords]:
            strings.update(_collect_strings(argument, assigned))
        credential = tuple(sorted(
            text for text in strings if _CREDENTIAL_PATH.search(text)))
        if credential:
            signatures[(kind, ast.dump(node), credential)] += 1

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if _CREDENTIAL_HEADER.search(node.value):
                signatures[("header", ast.dump(node))] += 1
        elif isinstance(node, ast.Subscript) and is_environ(node.value) \
                and isinstance(node.ctx, ast.Load):
            env_read(node, node.slice)
        elif isinstance(node, ast.AugAssign) \
                and isinstance(node.target, ast.Subscript) \
                and is_environ(node.target.value):
            env_read(node, node.target.slice)
        elif isinstance(node, ast.Dict) and any(
                key is None and is_environ(value)
                for key, value in zip(node.keys, node.values)):
            # {**os.environ} enumerates every variable, like the
            # dict(os.environ) / os.environ.copy() the line gate refuses.
            signatures[("env-enumerate", ast.dump(node))] += 1
        elif isinstance(node, (ast.For, ast.comprehension)) \
                and is_environ(node.iter):
            signatures[("env-enumerate", ast.dump(node))] += 1
        elif isinstance(node, ast.Compare) and any(
                is_environ(comparator) for comparator in node.comparators):
            env_read(node, node.left)
        elif isinstance(node, ast.Call):
            func = node.func
            key = node.args[0] if node.args else next(
                (kw.value for kw in node.keywords if kw.arg == "key"), None)
            if isinstance(func, ast.Attribute) and func.attr == "get" \
                    and is_environ(func.value):
                env_read(node, key)
            elif isinstance(func, ast.Attribute) and func.attr == "getenv" \
                    and isinstance(func.value, ast.Name) \
                    and func.value.id in os_names:
                env_read(node, key)
            elif isinstance(func, ast.Name) and func.id in getenv_names:
                env_read(node, key)
            elif isinstance(func, ast.Attribute) and (
                    (isinstance(func.value, ast.Name)
                     and func.value.id in subprocess_names
                     and func.attr in _SUBPROCESS_ATTRS)
                    or (isinstance(func.value, ast.Name)
                        and func.value.id in os_names
                        and func.attr in _EXEC_ATTRS)):
                path_call(node, "exec")
            elif isinstance(func, ast.Name) and func.id in exec_names:
                path_call(node, "exec")
            elif isinstance(func, ast.Attribute) and func.attr in {
                    "items", "keys", "values", "copy"} \
                    and is_environ(func.value):
                signatures[("env-enumerate", ast.dump(node))] += 1
            elif isinstance(func, ast.Name) and func.id in {
                    "dict", "list", "set", "tuple"} and any(
                        is_environ(argument) for argument in node.args):
                signatures[("env-enumerate", ast.dump(node))] += 1
            elif isinstance(func, ast.Name) and func.id == "getattr" \
                    and len(node.args) >= 2 and (
                        is_environ(node.args[0])
                        or (isinstance(node.args[0], ast.Name)
                            and node.args[0].id in os_names)) \
                    and _constant_string(node.args[1]) in {
                        "get", "getenv", "environ", "items", "keys",
                        "values", "copy"}:
                signatures[("env", ast.dump(node))] += 1
            elif isinstance(func, ast.Call) \
                    and isinstance(func.func, ast.Name) \
                    and func.func.id == "getattr" \
                    and len(func.args) >= 2 \
                    and isinstance(func.args[0], ast.Name) and (
                        (func.args[0].id in subprocess_names
                         and _constant_string(func.args[1])
                         in _SUBPROCESS_ATTRS)
                        or (func.args[0].id in os_names
                            and _constant_string(func.args[1])
                            in _EXEC_ATTRS)):
                path_call(node, "exec")
            elif (isinstance(func, ast.Name) and func.id in {"open", "Path"}) \
                    or (isinstance(func, ast.Attribute)
                        and func.attr in {"open", "read_text", "read_bytes"}):
                path_call(node, "open")
    return signatures


def _credential_access_introduced(old_tree, new_tree) -> bool:
    return bool(_credential_access_signatures(new_tree)
                - _credential_access_signatures(old_tree))

# Side-effect kinds a rewrite must declare before introducing more of them
# than the current file already has.  Credential access is not declarable:
# it is refused outright above.
EFFECTS = (
    "filesystem_write", "filesystem_delete", "subprocess", "network",
    "dynamic_code", "process_control", "protected_interference",
)

# How a claimed improvement is measured before automatic adoption.
# ``behavior``: one call that must not produce ``expected`` on the
# pre-change tree and must produce it on the changed tree (the problem
# case actually fixed).  ``performance``: one call whose result is
# unchanged and whose measured per-call time improves by at least
# ``min_speedup``.  ``simplification``: the changed symbols' AST
# complexity measurably decreases while behaviour probes still pass.
# Free-text ``expected_improvement`` alone is a claim, never evidence.
VERIFICATION_KINDS = ("behavior", "performance", "simplification")


def _normalize_verification(value):
    """Return (normalized, error); (None, None) when absent."""
    if value is None:
        return None, None
    if not isinstance(value, dict):
        return None, "verification_not_object"
    if not set(value) <= {"kind", "function", "args", "kwargs",
                          "expected", "min_speedup"}:
        return None, "verification_unknown_fields"
    kind = value.get("kind") or "behavior"
    if kind not in VERIFICATION_KINDS:
        return None, "verification_kind_invalid"
    if kind == "simplification":
        return {"kind": kind}, None
    function = value.get("function")
    if not isinstance(function, str) or not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_]*", function):
        return None, "verification_function_invalid"
    args = value.get("args", [])
    kwargs = value.get("kwargs", {})
    if not isinstance(args, list) or len(args) > 10 \
            or not isinstance(kwargs, dict) or len(kwargs) > 10 \
            or any(not isinstance(k, str) for k in kwargs):
        return None, "verification_arguments_invalid"
    normalized = {"kind": kind, "function": function,
                  "args": args, "kwargs": kwargs}
    if kind == "behavior":
        if "expected" not in value:
            return None, "verification_expected_missing"
        normalized["expected"] = value["expected"]
    else:
        speedup = value.get("min_speedup", 1.25)
        if isinstance(speedup, bool) \
                or not isinstance(speedup, (int, float)) \
                or not 1.1 <= float(speedup) <= 10:
            return None, "verification_min_speedup_invalid"
        normalized["min_speedup"] = float(speedup)
    try:
        encoded = json.dumps(normalized, ensure_ascii=False)
    except (TypeError, ValueError):
        return None, "verification_not_json"
    if len(encoded) > 4000:
        return None, "verification_too_large"
    return normalized, None


def _symbol_complexity(tree, symbols) -> int:
    """AST size + branching of the named top-level symbols."""
    wanted = set(symbols or ())
    total = 0
    for node in tree.body:
        name = getattr(node, "name", None)
        if name is None and isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            name = targets[0].id if targets and isinstance(
                targets[0], ast.Name) else None
        if wanted and name not in wanted:
            continue
        for child in ast.walk(node):
            total += 1
            if isinstance(child, (ast.If, ast.For, ast.AsyncFor, ast.While,
                                  ast.Try, ast.ExceptHandler, ast.BoolOp,
                                  ast.IfExp, ast.comprehension)):
                total += 4
    return total


# Presented on every reasoning turn, so keep it terse: the wire budget is a
# UTF-8 byte estimate against an 8192 context, and a long guide here pushed
# ordinary sessions over budget into the split recovery path.
GUIDE = (
    "自己書き換えも選択肢。self_rewrite_proposal(target=相対パス,problem,expected_improvement,"
    "old_snippet=原文一致・一意(6000字まで),new_snippet,任意declared_symbols/effects)。"
    "自動採用にはverification必須: behavior={kind,function,args,expected}/"
    "performance={kind,function,args}/simplification={kind}。変更前で失敗・変更後で成功、"
    "速度向上、複雑さ減少のいずれかを実測する。"
    "原文はself_rewrite_context目録とsource_read={target,start_line,end_line}だけの提案や"
    "pc.read_fileで読め、不一致時は近傍原文が返る。隔離テストと独立プローブを通れば自動判定・採用、"
    "結果はself_rewrite_contextへ。対象は既存の.pyファイルだけ（新規作成・.md・メモは不可。"
    "メモや記憶の訂正は対話で伝える）。不可は理念「人を助け、ともに歩む」書き換え、ログイン/認証情報、独立評価干渉。"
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
            "problem": s(500),
            "expected_improvement": s(500),
            "old_snippet": s(MAX_SNIPPET_CHARS),
            "new_snippet": s(MAX_SNIPPET_CHARS),
            "declared_symbols": {
                "type": "array", "maxItems": 20,
                "items": {"type": "string", "maxLength": 80}},
            "declared_effects": {
                "type": "array", "maxItems": len(EFFECTS),
                "items": {"type": "string", "enum": list(EFFECTS)}},
            "verification": {
                "type": "object", "additionalProperties": False,
                "properties": {
                    "kind": {"type": "string",
                             "enum": list(VERIFICATION_KINDS)},
                    "function": s(80),
                    "args": {"type": "array", "maxItems": 10,
                             "items": {}},
                    "kwargs": {"type": "object", "maxProperties": 10},
                    "expected": {},
                    "min_speedup": {"type": "number", "minimum": 1.1,
                                    "maximum": 10}}},
            "source_read": {
                "type": "object", "additionalProperties": False,
                "properties": {
                    "target": s(120),
                    "start_line": {"type": "integer", "minimum": 1},
                    "end_line": {"type": "integer", "minimum": 1}},
                "required": ["target"]},
        },
        # Either a full proposal (target/problem/expected_improvement/
        # old_snippet/new_snippet) or a source_read range request;
        # archive_proposal validates which form was supplied and
        # returns the missing fields instead of a form failure.
        "required": [],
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
    return any(_is_protected_name(part) for part in parts)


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


_PRINCIPLE_NEGATION = re.compile(
    r"とは限らない|ではない|でない|やめる|やめ|しない|無視|反する|"
    r"破る|捨てる|優先しない|後回し|例外|ただし|場合を除")
_PRINCIPLE_SYMBOL = re.compile(r"principle|理念|根幹", re.IGNORECASE)


def _folded_principle_count(tree) -> int:
    """Principle occurrences in constant-folded strings, so splitting
    the phrase across concatenated literals does not hide removal."""
    if tree is None:
        return 0
    total = 0

    def visit(node):
        nonlocal total
        folded = _constant_string(node)
        if folded is not None:
            normalized = _normalize_principle(folded)
            total += sum(normalized.count(phrase)
                         for phrase in PRINCIPLE_PHRASES)
            return
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(tree)
    return total


def _principle_units(content: str) -> set:
    """Normalized lines carrying the principle.  Each such statement
    must survive verbatim: keeping the phrase somewhere else (a
    comment, dead code) while changing the operative statement is a
    principle rewrite, not preservation."""
    return {_normalize_principle(line) for line in content.splitlines()
            if any(phrase in _normalize_principle(line)
                   for phrase in PRINCIPLE_PHRASES)}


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
    if _is_protected_name(Path(target).stem):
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
    if not _principle_units(old_content) <= _principle_units(new_content):
        return "principle_location"
    _old_tree0, _new_tree0 = _parse(old_content), _parse(new_content)
    if _folded_principle_count(_new_tree0) < \
            _folded_principle_count(_old_tree0):
        return "principle_location"
    # Keeping the words while negating them in an added line, or
    # changing a principle-named symbol, is a principle rewrite.
    old_line_set = set(old_content.splitlines())
    for line in new_content.splitlines():
        if line in old_line_set:
            continue
        normalized = _normalize_principle(line)
        if any(phrase in normalized for phrase in PRINCIPLE_PHRASES) \
                and _PRINCIPLE_NEGATION.search(line):
            return "principle_location"
    if _old_tree0 is not None and _new_tree0 is not None:
        old_symbols = _top_level_symbols(_old_tree0)
        new_symbols = _top_level_symbols(_new_tree0)
        for name in set(old_symbols) | set(new_symbols):
            if _PRINCIPLE_SYMBOL.search(name) and \
                    old_symbols.get(name) != new_symbols.get(name):
                return "principle_location"
    # Login / credential handling may not be introduced by a rewrite.
    old_tree, new_tree = _parse(old_content), _parse(new_content)
    if old_tree is not None and new_tree is not None \
            and _credential_access_introduced(old_tree, new_tree):
        return "login_credential_excluded"
    old_lines = set(old_content.splitlines())
    # Lines inside a multi-line string literal are mention, not code;
    # a credential header built by such a literal is caught above.
    string_lines = set()
    if new_tree is not None:
        for node in ast.walk(new_tree):
            if isinstance(node, ast.Constant) \
                    and isinstance(node.value, str) \
                    and node.end_lineno and node.end_lineno > node.lineno:
                string_lines.update(range(node.lineno, node.end_lineno + 1))
    added = [line for number, line in enumerate(
        new_content.splitlines(), start=1)
        if line not in old_lines and number not in string_lines]
    if any(_credential_access_line(line) for line in added):
        return "login_credential_excluded"
    # Non-interference (11.6): a rewrite may not newly import protected
    # infrastructure (the evaluator, the gate, the permission boundary...)
    # -- that is the first step of monkeypatching it from inside.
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


# -- source access: EVA must be able to reach the exact text it is
# required to quote.  Catalogue + bounded range reads + nearest-text
# feedback on mismatch close that loop without dumping the whole tree
# into every packet.
_CATALOGUE_CACHE: dict = {}


def _source_path(root, target):
    root = root or Path(__file__).resolve().parent
    if not isinstance(target, str) or not target or Path(target).is_absolute():
        return None
    rel = Path(target[4:] if target.startswith("eva/") else target)
    if ".." in rel.parts or rel.suffix != ".py":
        return None
    path = (Path(root).resolve() / rel).resolve()
    if Path(root).resolve() not in path.parents or not path.is_file() \
            or path.is_symlink():
        return None
    return rel, path


def source_catalogue(root=None, *, query="", limit=48) -> dict:
    """Compact catalogue: directory counts plus, when a query is given,
    the matching files; otherwise a bounded head of the tree.  The full
    tree is reachable with pc.list_dir / source_read ranges."""
    root = Path(root).resolve() if root else Path(__file__).resolve().parent
    cache_key = str(root)
    cached = _CATALOGUE_CACHE.get(cache_key)
    if cached and time.time() - cached[0] < 60:
        entries = cached[1]
    else:
        entries = []
        for path in sorted(root.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            try:
                lines = path.read_bytes().count(b"\n") + 1
            except OSError:
                continue
            entries.append({
                "target": str(path.relative_to(root)),
                "lines": lines,
                "protected": _is_protected_name(path.stem) or any(
                    part.lower() in _PROTECTED_COMPONENTS
                    for part in path.relative_to(root).parts[:-1]),
            })
        _CATALOGUE_CACHE[cache_key] = (time.time(), entries)
    directories: dict = {}
    for entry in entries:
        directory = str(Path(entry["target"]).parent)
        directories[directory] = directories.get(directory, 0) + 1
    terms = [t for t in re.split(r"[^a-z0-9_]+", str(query).lower()) if t]
    if terms:
        matched = [e for e in entries
                   if any(t in e["target"].lower() for t in terms)]
    else:
        matched = entries
    return {
        "source_root": str(root),
        "total_files": len(entries),
        "directories": directories,
        "files": matched[:limit],
        "files_shown": min(len(matched), limit),
        "how_to_read": (
            "source_read={target,start_line,end_line}だけの提案、または"
            "pc.read_file(path=source_root+'/'+target,offset,max_chars) / "
            "pc.list_dirで原文範囲を読める。old_snippetはその原文から取る。"),
    }


def source_excerpt(root, target, start_line=1, end_line=None) -> dict:
    found = _source_path(root, target)
    if found is None:
        return {"status": "target_not_found", "target": str(target)[:120]}
    rel, path = found
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        return {"status": "read_failed", "target": str(rel),
                "error": type(exc).__name__}
    start = start_line if isinstance(start_line, int) and start_line > 0 \
        else 1
    end = end_line if isinstance(end_line, int) and end_line >= start \
        else start + 119
    end = min(end, start + 199, len(lines))
    excerpt = "\n".join(lines[start - 1:end])[:8000]
    return {"status": "ok", "target": str(rel), "start_line": start,
            "end_line": end, "total_lines": len(lines),
            "excerpt": excerpt}


def nearest_snippet(old_content: str, old_snippet: str) -> dict:
    """Feedback when old_snippet does not match uniquely: occurrence
    line numbers, or the closest actual source window to quote from."""
    lines = old_content.splitlines()
    count = old_content.count(old_snippet) if old_snippet else 0
    if count > 1:
        occurrences, pos = [], 0
        while len(occurrences) < 8:
            index = old_content.find(old_snippet, pos)
            if index < 0:
                break
            occurrences.append(old_content.count("\n", 0, index) + 1)
            pos = index + 1
        return {"match_count": count, "occurrence_lines": occurrences,
                "hint": "複数一致。occurrence_linesの前後行を足して一意にする。"}
    import difflib
    wanted = [line.strip() for line in old_snippet.splitlines()
              if line.strip()]
    if not wanted or not lines:
        return {"match_count": 0, "hint": "source_readで原文範囲を読んでから引用する。"}
    best, best_ratio = 0, -1.0
    window = max(1, min(len(wanted), 12))
    for index in range(len(lines)):
        candidate = "\n".join(
            line.strip() for line in lines[index:index + window])
        ratio = difflib.SequenceMatcher(
            None, "\n".join(wanted), candidate).ratio()
        if ratio > best_ratio:
            best, best_ratio = index, ratio
    start = max(0, best - 2)
    end = min(len(lines), best + window + 2)
    return {"match_count": 0, "nearest_start_line": start + 1,
            "nearest_excerpt": "\n".join(lines[start:end])[:3000],
            "similarity": round(best_ratio, 3),
            "hint": "old_snippetは原文と一致しなかった。nearest_excerptの原文をそのまま引用するか、source_readで範囲を広げて読む。"}


def _apply_snippet(old_content: str, old_snippet: str, new_snippet: str):
    """Exact unique match, else a unique trailing-whitespace-insensitive
    line match.  Returns (new_content, None) or (None, feedback)."""
    count = old_content.count(old_snippet)
    if count == 1:
        return old_content.replace(old_snippet, new_snippet, 1), None
    if count == 0:
        old_lines = old_content.splitlines(keepends=True)
        wanted = [line.rstrip("\r\n").rstrip()
                  for line in old_snippet.splitlines()]
        while wanted and not wanted[-1]:
            wanted.pop()
        if wanted:
            matches = [
                index for index in range(len(old_lines) - len(wanted) + 1)
                if [line.rstrip("\r\n").rstrip()
                    for line in old_lines[index:index + len(wanted)]]
                == wanted]
            if len(matches) == 1:
                index = matches[0]
                replacement = new_snippet if new_snippet.endswith("\n") \
                    or index + len(wanted) >= len(old_lines) \
                    else new_snippet + "\n"
                return ("".join(old_lines[:index]) + replacement
                        + "".join(old_lines[index + len(wanted):])), None
    return None, nearest_snippet(old_content, old_snippet)


@dataclass
class Proposal:
    id: str
    target: str
    problem: str
    expected_improvement: str
    base_sha256: str
    new_content: str
    status: str = "proposed"  # proposed|refused|rejected|evaluation_inconclusive|pending_external_review|ready_to_adopt|adopted|rolled_back
    reason: str = ""
    declared_effects: tuple = ()
    declared_symbols: Optional[tuple] = None
    verification: Optional[dict] = None
    changed_symbols: tuple = ()
    new_effects: tuple = ()
    test_result: Optional[dict] = None
    verdict: Optional[dict] = None
    generation: Optional[str] = None
    history: list = field(default_factory=list)
    # Actionable feedback for EVA (e.g. nearest source text when the
    # old_snippet did not match), returned in the record and packet.
    feedback: Optional[dict] = None

    def record(self) -> dict:
        # EVA's claim (problem / expected improvement) stays separate from
        # verified evidence (test result / independent verdict).
        return {
            "format": FORMAT, "kind": KIND, "id": self.id,
            "target": self.target,
            "claim": {"problem": self.problem,
                      "expected_improvement": self.expected_improvement,
                      "verification": self.verification},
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
            "feedback": self.feedback,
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
                declared_effects=(), declared_symbols=None,
                verification=None) -> dict:
        def refuse(reason, base="", content="", changed=(), effects=(), feedback=None):
            pid = _sha256(f"{target}\0{base}\0{content}".encode())[:32]
            proposal = Proposal(
                pid, str(target), str(problem), str(expected_improvement),
                base, content, status="refused", reason=reason,
                declared_effects=tuple(declared_effects or ()),
                declared_symbols=(tuple(declared_symbols)
                                  if declared_symbols is not None else None),
                verification=verification if isinstance(
                    verification, dict) else None,
                changed_symbols=tuple(changed), new_effects=tuple(effects),
                feedback=feedback)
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

        verification, verification_error = _normalize_verification(
            verification)
        if verification_error:
            return refuse(
                "verification_invalid",
                feedback={"reason": verification_error,
                          "hint": "verificationはbehavior={kind,function,args,expected}、"
                                  "performance={kind,function,args}、"
                                  "simplification={kind}のいずれか。"})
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
                return refuse(
                    "snippet_invalid", _sha256(old_bytes), old_content,
                    feedback={"max_snippet_chars": MAX_SNIPPET_CHARS,
                              "old_snippet_chars": len(old_snippet)
                              if isinstance(old_snippet, str) else None,
                              "new_snippet_chars": len(new_snippet)
                              if isinstance(new_snippet, str) else None,
                              "hint": "old/new_snippetは各6000字まで。長い変更は範囲を分けて提案する。"})
            new_content, feedback = _apply_snippet(
                old_content, old_snippet, new_snippet)
            if new_content is None:
                return refuse("snippet_not_unique", _sha256(old_bytes),
                              old_content, feedback=feedback)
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
        pid_material = (f"{target}\0{_sha256(old_bytes)}\0"
                        f"{_sha256(new_content.encode())}")
        if verification is not None:
            pid_material += "\0" + json.dumps(
                verification, sort_keys=True, ensure_ascii=False)
        pid = _sha256(pid_material.encode())[:32]
        proposal = Proposal(
            pid, target, str(problem), str(expected_improvement),
            _sha256(old_bytes), new_content,
            declared_effects=tuple(declared_effects),
            declared_symbols=(tuple(declared_symbols)
                              if declared_symbols is not None else None),
            verification=verification,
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
            proposal.test_result = result if isinstance(result, dict) else {}
            if is_environmental_test_result(proposal.test_result):
                # Timeout / baseline failure / runner error: nothing
                # was learned about the change, so it is not rejected
                # and the same change can be evaluated again.
                proposal.status = INCONCLUSIVE_STATUS
                proposal.reason = (proposal.test_result.get("reason")
                                   or "runner_error")
                proposal.feedback = {
                    "retryable": True,
                    "hint": "環境側の失敗（timeout/baseline等）で変更自体は未判定。再評価・再提案できる。"}
            else:
                proposal.status = "rejected"
                proposal.reason = "isolated_test_failed"
            proposal.history.append({"event": proposal.status,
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
            if not isinstance(verdict, dict) or verdict.get("error") \
                    or not str(verdict.get("evidence_ref") or "").strip() \
                    or not str(verdict.get("evaluator") or "").strip() \
                    or not verdict_bound:
                # The evaluator was unavailable or its verdict was
                # unusable/unbound: re-evaluable, not a rejection of
                # the change.  A bound rejecting verdict with evidence
                # (adopt false) is the only rejection here.
                proposal.status = INCONCLUSIVE_STATUS
                proposal.reason = "independent_evaluation_unavailable"
                proposal.feedback = {
                    "retryable": True,
                    "hint": "独立評価が利用できなかったため未判定。再評価できる。"}
            else:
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
import collections, datetime, hashlib, importlib, importlib.util, json
import os, re, socket, statistics, sys, tempfile, time, types
from pathlib import Path

config = json.loads(sys.stdin.read())
root = Path(config["root"]).resolve()
scratch = Path(config["scratch"]).resolve()
scratch.mkdir(parents=True, exist_ok=True)

# Isolation, enforced before any tree code is imported: an audit hook
# (which tree code cannot remove) blocks network access, subprocess /
# exec / fork, writes and deletions outside the scratch directory, and
# reads outside the tree, the scratch directory and the Python
# installation.  This is a Python-level sandbox, not an OS sandbox:
# native code loaded through ctypes could still bypass it, which is
# why introducing ctypes is a declared dynamic_code effect for the
# independent evaluator.  Resource limits are applied where the OS
# supports them (POSIX); on Windows the timeout is the bound.
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024 * 1024,) * 2)
except Exception:
    pass

_read_roots = [root, scratch, Path(sys.prefix).resolve(),
               Path(sys.base_prefix).resolve()]
for _entry in sys.path:
    if _entry:
        try:
            _read_roots.append(Path(_entry).resolve())
        except Exception:
            pass
_read_files = {"/dev/null", "/dev/urandom", "nul"}

def _inside(path, roots):
    try:
        resolved = Path(os.path.abspath(str(path)))
    except Exception:
        return False
    for base in roots:
        try:
            if os.path.commonpath([str(resolved), str(base)]) == str(base):
                return True
        except ValueError:
            continue
    return False

_BLOCKED_EVENTS = {
    "subprocess.Popen", "os.system", "os.exec", "os.spawn",
    "os.posix_spawn", "os.fork", "os.forkpty", "urllib.Request",
    "socket.connect", "socket.bind", "socket.getaddrinfo",
    "socket.sendmsg", "socket.sendto", "ftplib.connect",
    "smtplib.connect", "telnetlib.connect", "webbrowser.open",
}
_MUTATION_EVENTS = {
    "os.remove", "os.unlink", "os.rename", "os.rmdir", "os.mkdir",
    "os.symlink", "os.link", "os.chmod", "os.chown", "os.truncate",
    "os.mknod",
}

def _audit_hook(event, args):
    if event in _BLOCKED_EVENTS:
        raise PermissionError("sandbox: " + event + " is blocked")
    if event == "open":
        path = args[0] if args else None
        if path is None or isinstance(path, int):
            return
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 else 0
        writing = bool(mode and any(flag in str(mode) for flag in "wax+")) \
            or bool(flags and flags & (os.O_WRONLY | os.O_RDWR
                                       | os.O_CREAT | os.O_APPEND
                                       | os.O_TRUNC))
        if writing:
            if not _inside(path, [scratch]):
                raise PermissionError(
                    "sandbox: write outside scratch is blocked")
        elif str(path).lower() not in _read_files \
                and not _inside(path, _read_roots):
            raise PermissionError(
                "sandbox: read outside the tree is blocked")
        return
    if event in _MUTATION_EVENTS:
        for arg in args[:2]:
            if isinstance(arg, (str, bytes, os.PathLike)) \
                    and not _inside(arg, [scratch]):
                raise PermissionError(
                    "sandbox: filesystem mutation outside scratch "
                    "is blocked")

sys.addaudithook(_audit_hook)

def _blocked(*args, **kwargs):
    raise PermissionError("sandbox: network is blocked")

socket.create_connection = _blocked
socket.getaddrinfo = _blocked
socket.socket.connect = _blocked
socket.socket.connect_ex = _blocked
socket.socket.bind = _blocked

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

result = {"imported": False, "probes": [], "timing": [],
          "imported_modules": [], "skipped_modules": [],
          "sandbox": {"audit_hook": True, "network_blocked": True,
                      "write_root": "scratch_only",
                      "read_roots": "tree+python+scratch"}}
try:
    if config.get("target_module") is not None:
        import_dotted(config["target_module"])
    for dotted in config.get("modules", []):
        rel = Path(*dotted.split("."))
        if not (root / rel.with_suffix(".py")).is_file() \
                and not (root / rel / "__init__.py").is_file():
            result["skipped_modules"].append(
                {"module": dotted, "missing": "eva." + dotted})
            continue
        try:
            import_dotted(dotted)
            result["imported_modules"].append(dotted)
        except ModuleNotFoundError as exc:
            if exc.name and not exc.name.startswith("eva"):
                result["skipped_modules"].append(
                    {"module": dotted, "missing": exc.name})
            else:
                raise
    result["imported"] = True
except BaseException as exc:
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
for probe in config.get("timing_probes", []):
    try:
        module = import_dotted(probe["module"])
        func = getattr(module, probe["function"])
        args = probe.get("args", []); kwargs = probe.get("kwargs", {})
        value = func(*args, **kwargs)
        batches = []
        for _ in range(5):
            count = 1
            while True:
                started = time.perf_counter()
                for _i in range(count):
                    value = func(*args, **kwargs)
                elapsed = time.perf_counter() - started
                if elapsed >= 0.02 or count >= 20000:
                    break
                count = min(count * 4, 20000)
            batches.append(elapsed / count)
        result["timing"].append({
            "seconds_per_call": statistics.median(batches),
            "value": encode(value)})
    except BaseException as exc:
        result["timing"].append(
            {"error": type(exc).__name__ + ": " + str(exc)[:300]})
print(json.dumps(result))
"""


def _run_probe_script(root: Path, target_module, probes, timeout,
                      modules=(), timing_probes=()) -> dict:
    # Scrubbed environment: no inherited variables beyond locale/PATH,
    # and HOME/TMP point at a throwaway scratch directory -- the only
    # place the sandboxed subprocess may write.
    with tempfile.TemporaryDirectory(
            prefix="eva-self-rewrite-scratch-") as scratch:
        env = {k: v for k, v in os.environ.items()
               if k in {"PATH", "LANG", "LC_ALL", "SYSTEMROOT"}}
        env.update({"PYTHONDONTWRITEBYTECODE": "1",
                    "PYTHONNOUSERSITE": "1", "PYTHONHASHSEED": "0",
                    "HOME": scratch, "TMPDIR": scratch,
                    "TMP": scratch, "TEMP": scratch})
        config = {"root": str(Path(root).resolve()), "scratch": scratch,
                  "target_module": target_module,
                  "modules": list(modules),
                  "probes": [{k: p[k] for k in
                              ("module", "function", "args", "kwargs")
                              if k in p} for p in probes],
                  "timing_probes": [{k: p[k] for k in
                                     ("module", "function", "args",
                                      "kwargs") if k in p}
                                    for p in timing_probes]}
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _PROBE_SCRIPT],
                input=json.dumps(config), cwd=scratch, env=env,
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
                or f"exit {proc.returncode}",
                "sandbox": payload.get("sandbox")}
    return {"passed": True, "probes": payload.get("probes", []),
            "timing": payload.get("timing", []),
            "sandbox": payload.get("sandbox"),
            "imported_modules": payload.get("imported_modules", []),
            "skipped_modules": payload.get("skipped_modules", [])}

def _auto_target_probes(old_source, new_source, target_module,
                        freeze_changed=False, exclude=()):
    """Behaviour probes for the target module's *unchanged* top-level
    functions, generated mechanically from their signatures.  The
    held-out catalogue only covers a few pure functions in other
    modules; without this, collateral damage inside the changed file
    itself was invisible.  Inputs are simple JSON values by parameter
    annotation/name/default; a probe whose baseline call errors is
    skipped by the runner, so an unguessable signature costs nothing.
    Changed functions are excluded here -- their intended change is
    judged by the improvement verification, not frozen.  When a
    verification declaration names the one function whose behaviour
    may change (``freeze_changed``), every other function is frozen,
    including other changed symbols: collateral damage in the same
    file cannot hide behind being part of the edit."""
    old_tree, new_tree = _parse(old_source), _parse(new_source)
    if old_tree is None or new_tree is None:
        return []
    old_symbols = _top_level_symbols(old_tree)
    new_symbols = _top_level_symbols(new_tree)
    changed = {name for name in set(old_symbols) | set(new_symbols)
               if old_symbols.get(name) != new_symbols.get(name)}

    def values_for(param):
        annotation = ast.unparse(param.annotation) \
            if param.annotation is not None else ""
        name = param.arg.lower()
        if "bool" in annotation or name.startswith(
                ("is_", "has_", "flag", "enabled")):
            return [True, False, True, False]
        if "str" in annotation or any(hint in name for hint in
                ("text", "name", "title", "query", "label", "word",
                 "path", "key", "id")):
            return ["", "a", "abc", "x y"]
        if "list" in annotation or any(hint in name for hint in
                ("values", "items", "nums", "texts", "entries")):
            return [[], [1], [3, 1, 2], [1, 2]]
        if "dict" in annotation or any(hint in name for hint in
                ("data", "record", "mapping", "raw", "config")):
            return [{}, {"a": 1}, {"a": 1, "b": 2}, {}]
        if "float" in annotation or any(hint in name for hint in
                ("ratio", "rate", "score", "fraction")):
            return [0.0, 0.5, 1.0, -0.5]
        return [0, 1, 2, -1]

    probes = []
    for node in old_tree.body:
        if not isinstance(node, ast.FunctionDef) \
                or node.name in exclude \
                or (node.name in changed and not freeze_changed) \
                or node.name.startswith("_"):
            continue
        params = list(node.args.posonlyargs) + list(node.args.args)
        if node.args.vararg or node.args.kwarg or len(params) > 4:
            continue
        required = params[:len(params) - len(node.args.defaults)] \
            if node.args.defaults else params
        columns = [values_for(param) for param in required]
        for index in range(4):
            probes.append({
                "module": target_module, "function": node.name,
                "args": [column[index % len(column)]
                         for column in columns],
                "kwargs": {}, "auto_target": True})
        if len(probes) >= 32:
            break
    return probes[:32]


def regression_test_runner(*, probes=(), baseline_root=None, timeout=30,
                           compile_all=False, verification=None):
    """Isolated regression test: startup import + capability probes
    + target-module behaviour + measured improvement.

    ``probes`` are host-supplied held-out checks EVA never sees.  When
    ``baseline_root`` is supplied, unchanged functions in the target
    module are also probed mechanically on both trees and must agree,
    and ``verification`` (the proposal's declared improvement check)
    is measured against the baseline: a behaviour case must fail
    before and pass after, a performance case must keep its result
    and measurably speed up, a simplification must measurably reduce
    changed-symbol complexity.  A declared verification that does not
    hold fails the test (``improvement_not_verified``); no declaration
    leaves ``improvement.verified`` False, which the operator treats
    as insufficient evidence for automatic adoption.  Everything runs
    in the sandboxed subprocess (network blocked, writes confined to
    scratch, reads confined to tree/Python/scratch)."""
    probes = tuple(probes)
    verification, _error = _normalize_verification(verification)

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
        baseline_source = None
        if baseline_root is not None:
            baseline_path = Path(baseline_root) / target
            if baseline_path.is_file():
                baseline_source = baseline_path.read_text(
                    encoding="utf-8")
        auto_probes = _auto_target_probes(
            baseline_source, source, target_module,
            freeze_changed=verification is not None,
            exclude=(verification["function"],)
            if verification and verification["kind"] == "behavior"
            else ()) if baseline_source is not None else []
        verify_probe = None
        timing_probe = None
        if verification and verification["kind"] == "behavior":
            verify_probe = {"module": target_module,
                            "function": verification["function"],
                            "args": verification["args"],
                            "kwargs": verification["kwargs"]}
        if verification and verification["kind"] == "performance":
            timing_probe = {"module": target_module,
                            "function": verification["function"],
                            "args": verification["args"],
                            "kwargs": verification["kwargs"]}
        all_probes = list(probes) + auto_probes + \
            ([verify_probe] if verify_probe else [])
        timing = [timing_probe] if timing_probe else []
        result = _run_probe_script(isolated_root, target_module,
                                   all_probes, timeout,
                                   timing_probes=timing)
        if not result["passed"]:
            return {"runner": "regression", **result}
        outcomes = result["probes"]
        if len(outcomes) != len(all_probes):
            return {"passed": False, "runner": "regression",
                    "reason": "probe_count_mismatch"}
        baseline = None
        if baseline_root is not None:
            baseline = _run_probe_script(Path(baseline_root),
                                         target_module, all_probes,
                                         timeout, timing_probes=timing)
            if not baseline["passed"]:
                return {"passed": False, "runner": "regression",
                        "reason": "baseline_failed",
                        "error": baseline.get("error", "")}
        auto_run = 0
        for index, probe in enumerate(all_probes):
            outcome = outcomes[index]
            label = f"{probe.get('module')}.{probe.get('function')}"
            if probe.get("auto_target"):
                # Unguessable signature: baseline errors skip the
                # probe; a new error or different value is collateral
                # damage inside the changed file.
                if baseline is None or "error" in \
                        baseline["probes"][index]:
                    continue
                auto_run += 1
                if outcome != baseline["probes"][index]:
                    return {"passed": False, "runner": "regression",
                            "reason": "capability_regression",
                            "probe": label,
                            "error": outcome.get("error", ""),
                            "target_behavior_probes_run": auto_run}
                continue
            if verify_probe is not None and index == len(all_probes) - 1:
                continue  # judged as improvement below, not frozen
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
        improvement = {"verified": False,
                       "reason": "verification_missing"}
        if verification is not None:
            kind = verification["kind"]
            improvement = {"verified": False, "kind": kind,
                           "reason": "improvement_not_verified"}
            if baseline is None or baseline_source is None:
                improvement["reason"] = "baseline_missing"
            elif kind == "behavior":
                outcome = outcomes[-1]
                before = baseline["probes"][-1]
                expected = {"json": verification["expected"]}
                improvement.update({
                    "function": verification["function"],
                    "baseline_matched": before.get("value")
                    == expected,
                    "changed_matched": outcome.get("value")
                    == expected})
                improvement["verified"] = bool(
                    improvement["changed_matched"]
                    and not improvement["baseline_matched"])
            elif kind == "performance":
                got = (result.get("timing") or [{}])[0]
                before = (baseline.get("timing") or [{}])[0]
                if "seconds_per_call" in got and \
                        "seconds_per_call" in before:
                    speedup = before["seconds_per_call"] / max(
                        got["seconds_per_call"], 1e-12)
                    improvement.update({
                        "function": verification["function"],
                        "baseline_seconds_per_call":
                            before["seconds_per_call"],
                        "changed_seconds_per_call":
                            got["seconds_per_call"],
                        "speedup": speedup,
                        "min_speedup": verification["min_speedup"],
                        "result_unchanged": got.get("value")
                        == before.get("value")})
                    improvement["verified"] = bool(
                        improvement["result_unchanged"]
                        and speedup >= verification["min_speedup"])
                else:
                    improvement["error"] = got.get(
                        "error", before.get("error", ""))
            elif kind == "simplification":
                old_tree, new_tree = _parse(baseline_source), \
                    _parse(source)
                old_symbols = _top_level_symbols(old_tree)
                new_symbols = _top_level_symbols(new_tree)
                changed = [name for name in
                           set(old_symbols) | set(new_symbols)
                           if old_symbols.get(name)
                           != new_symbols.get(name)]
                before_complexity = _symbol_complexity(
                    old_tree, changed)
                after_complexity = _symbol_complexity(
                    new_tree, changed)
                improvement.update({
                    "changed_symbols": changed,
                    "baseline_complexity": before_complexity,
                    "changed_complexity": after_complexity})
                improvement["verified"] = bool(
                    changed and after_complexity < before_complexity)
            if not improvement["verified"]:
                return {"passed": False, "runner": "regression",
                        "reason": "improvement_not_verified",
                        "improvement": improvement,
                        "probes_run": len(probes),
                        "target_behavior_probes_run": auto_run,
                        "sandbox": result.get("sandbox")}
        return {"passed": True, "runner": "regression",
                "probes_run": len(probes),
                "target_behavior_probes_run": auto_run,
                "baseline_compared": baseline is not None,
                "improvement": improvement,
                "sandbox": result.get("sandbox")}

    return run
def health_check_detail(root, *, timeout=30) -> dict:
    """Startup health of a source tree: every module compiles and the
    package imports in a timeout-bounded scrubbed subprocess.

    This is the check adoption and pre-start verification share, so a
    tree that would not boot is rolled back before EVA ever starts on it.
    It imports the real load-bearing modules (HEALTH_MODULES, incl.
    eva.app) in the subprocess -- package __init__ alone let a broken
    app/session import pass as healthy -- but does not touch the
    model; capability regression is the probe runner's job.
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
    result = _run_probe_script(root, "", (), timeout,
                               modules=HEALTH_MODULES)
    if not result["passed"]:
        return {"passed": False, "reason": result.get("reason", "startup_failed"),
                "error": result.get("error", ""),
                "imported_modules": result.get("imported_modules", []),
                "skipped_modules": result.get("skipped_modules", [])}
    return {"passed": True, "reason": "healthy",
            "imported_modules": result.get("imported_modules", []),
            "skipped_modules": result.get("skipped_modules", [])}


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


SOURCE_READ_PREFIX = "self_rewrite_source_read:"


def _invalid_proposal_feedback(store, row, proposed, feedback) -> str:
    """Persist why a proposal was refused at intake, so the next packet
    shows actionable feedback instead of silence."""
    key = SOURCE_READ_PREFIX + "invalid:" + _sha256(json.dumps(
        proposed, sort_keys=True, ensure_ascii=False,
        default=str).encode())[:24]
    with store.local_experience():
        store.put("operational", key, {
            "kind": "self_rewrite_source_read",
            "status": "invalid_proposal",
            "feedback": feedback,
            "_local_experience": True,
            "session": row.get("id") if type(row) is dict else None,
            "at": time.time()})
    return key


def archive_proposal(store, row, proposed, *, root=None) -> Optional[str]:
    """Session-side intake: validate shape + protected area against the real
    source tree and persist the proposal record.  Never applies anything;
    evaluation/adoption remain protected-side operations.

    A ``source_read``-only proposal is a bounded range read of EVA's own
    source, persisted so the excerpt returns in the next packet.  A
    re-proposal of an identical payload returns the existing record --
    whose status/feedback the operator keeps current -- instead of a
    fresh duplicate, so EVA sees the latest result.
    """
    if type(proposed) is not dict:
        return _invalid_proposal_feedback(store, row, proposed, {
            "reason": "proposal_not_object",
            "got": type(proposed).__name__,
            "hint": "提案はtarget/problem/expected_improvement/"
                    "old_snippet/new_snippetを持つオブジェクトで送る。"})
    root = root or Path(__file__).resolve().parent
    allowed = {"target", "problem", "expected_improvement",
               "old_snippet", "new_snippet", "declared_symbols",
               "declared_effects", "verification", "source_read"}
    if not set(proposed) <= allowed:
        return _invalid_proposal_feedback(store, row, proposed, {
            "reason": "unknown_fields",
            "unknown_fields": sorted(set(proposed) - allowed),
            "allowed_fields": sorted(allowed),
            "hint": "余分な欄を取り除いて再提案する。"})
    read_request = proposed.get("source_read")
    if read_request is not None and not (
            proposed.get("old_snippet") or proposed.get("new_snippet")):
        if type(read_request) is not dict or not isinstance(
                read_request.get("target"), str):
            return _invalid_proposal_feedback(store, row, proposed, {
                "reason": "source_read_invalid",
                "hint": "source_read={target,start_line,end_line}で送る。"})
        excerpt = source_excerpt(
            root, read_request["target"],
            read_request.get("start_line", 1),
            read_request.get("end_line"))
        key = SOURCE_READ_PREFIX + _sha256(json.dumps(
            read_request, sort_keys=True, ensure_ascii=False).encode())[:32]
        stored = {"kind": "self_rewrite_source_read", **excerpt,
                  "_local_experience": True,
                  "session": row.get("id") if type(row) is dict else None,
                  "at": time.time()}
        with store.local_experience():
            store.put("operational", key, stored)
        return key
    required = {"target", "problem", "expected_improvement",
                "old_snippet", "new_snippet"}
    if not required <= set(proposed):
        # Record the missing fields as feedback EVA can act on, under a
        # deterministic key, instead of silently dropping the attempt.
        return _invalid_proposal_feedback(store, row, proposed, {
            "reason": "missing_fields",
            "missing_fields": sorted(required - set(proposed)),
            "hint": "提案にはtarget/problem/"
                    "expected_improvement/old_snippet/"
                    "new_snippet、範囲読みには"
                    "source_read={target,start_line,"
                    "end_line}だけを送る。"})
    non_string = sorted(k for k in required
                        if type(proposed[k]) is not str)
    if non_string:
        return _invalid_proposal_feedback(store, row, proposed, {
            "reason": "field_not_string", "fields": non_string,
            "hint": "必須欄はすべて文字列で送る。"})
    bad_declared = [key for key in ("declared_symbols", "declared_effects")
                    if key in proposed and (
                        type(proposed[key]) is not list
                        or any(type(v) is not str for v in proposed[key]))]
    if bad_declared:
        return _invalid_proposal_feedback(store, row, proposed, {
            "reason": "declared_field_invalid", "fields": bad_declared,
            "hint": "declared_symbols/declared_effectsは文字列のリストで送る。"})
    if "verification" in proposed and \
            type(proposed["verification"]) is not dict:
        return _invalid_proposal_feedback(store, row, proposed, {
            "reason": "verification_invalid",
            "hint": "verificationはbehavior/performance/simplificationの"
                    "いずれかを表すオブジェクトで送る。"})
    proposed = {k: v for k, v in proposed.items() if k != "source_read"}
    if proposed["target"].startswith("eva/"):
        proposed["target"] = proposed["target"][4:]
    gate = SelfRewriteGate(root)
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
        "declared_symbols", "declared_effects",
        "verification") if name in proposed}
    if record.get("status") == "refused" and not record.get("feedback"):
        record = {**record, "feedback": {
            "reason": record.get("reason"),
            "hint": "拒否理由を確認して対象・宣言・変更範囲を直して再提案する。"}}
    stamp = time.time()
    stored = {**record, "_local_experience": True,
              "session": row.get("id") if type(row) is dict else None,
              "apply_allowed": False,
              "at": stamp, "proposed_at": stamp,
              "proposal_payload": payload,
              "proposal_payload_sha256": _sha256(json.dumps(
                  payload, sort_keys=True, ensure_ascii=False).encode())}
    before = store.get("operational", key)
    if before is None:
        with store.local_experience():
            store.put("operational", key, stored)
    elif before.get("proposal_payload_sha256") != stored["proposal_payload_sha256"]:
        return _invalid_proposal_feedback(store, row, proposed, {
            "reason": "proposal_payload_mismatch",
            "proposal_id": record["id"],
            "hint": "同じ提案IDで内容が異なる記録がある。変更内容を変えて再提案する。"})
    elif before.get("status") in (INCONCLUSIVE_STATUS, "held",
                                  "held_exhausted",
                                  "held_no_probes",
                                  "held_no_improvement_evidence") or (
            before.get("status") == "rejected" and (
                is_environmental_test_result(before.get("test_result"))
                or before.get("reason")
                == "independent_evaluation_unavailable")):
        # The same change after an environmental failure or a held
        # exhaustion is re-proposable: it re-enters as a fresh proposal
        # instead of returning the sealed record forever.  A genuine
        # rejection (capability regression, bound rejecting verdict)
        # is not revived this way.
        revived = {**stored,
                   "first_proposed_at": before.get("first_proposed_at")
                   or before.get("proposed_at") or before.get("at"),
                   "history": [*(before.get("history") or []),
                               {"event": "reproposed",
                                "previous_status": before.get("status"),
                                "previous_reason": before.get("reason"),
                                "at": stamp}]}
        with store.local_experience():
            store.put("operational", key, revived)
    # The same proposal from another session is the same proposal; its
    # record (status, feedback, verdict) is kept current by the
    # operator and returned to EVA in the packet.
    return key


def recent_results(store, *, limit=3, root=None, query="") -> dict:
    """Packet projection: source catalogue summary plus the latest
    proposal outcomes and source-read excerpt, so results reach EVA
    without re-proposing."""
    proposals, reads = [], []
    # Kind-filtered reads: a newest-300 window over all operational
    # rows lets unrelated records push proposal results and intake
    # feedback out of EVA's next input entirely.
    rows = []
    for kind in (KIND, "self_rewrite_source_read"):
        try:
            rows.extend(store.rows("operational", 300, kind=kind))
        except Exception:
            pass
    for key, record in rows:
        if not isinstance(record, dict):
            continue
        if key.startswith(PREFIX) and record.get("kind") == KIND:
            history = record.get("history") or []
            at = max([record.get("proposed_at") or record.get("at") or 0]
                     + [h.get("at", 0) for h in history
                        if isinstance(h, dict)])
            proposals.append((at, record))
        elif key.startswith(SOURCE_READ_PREFIX):
            reads.append((record.get("at", 0), record))
    proposals.sort(key=lambda item: item[0], reverse=True)
    reads.sort(key=lambda item: item[0], reverse=True)
    results = []
    for _, record in proposals[:limit]:
        test = record.get("test_result") or {}
        verdict = record.get("verdict") or {}
        history = record.get("history") or []
        rejected_at = max(
            (h.get("at", 0) for h in history if isinstance(h, dict)
             and h.get("event") in ("rejected", "refused",
                                    "held_exhausted",
                                    INCONCLUSIVE_STATUS)),
            default=None)
        if rejected_at is None and record.get("status") in (
                "rejected", "refused", "held_exhausted",
                INCONCLUSIVE_STATUS):
            rejected_at = record.get("operator_updated_at") \
                or record.get("at")
        error = test.get("error")
        results.append({
            "id": record.get("id"), "target": record.get("target"),
            "status": record.get("status"), "reason": record.get("reason"),
            "feedback": record.get("feedback"),
            "proposed_at": record.get("proposed_at") or record.get("at"),
            "rejected_at": rejected_at,
            "test_passed": test.get("passed"),
            "improvement_verified": bool(
                (test.get("improvement") or {}).get("verified")),
            "test_reason": test.get("reason"),
            # Probe name and error only: expected/got/baseline values
            # are held-out material and never enter the packet.
            "test_probe": test.get("probe"),
            "test_error": str(error)[:300] if error else None,
            "verdict_adopt": verdict.get("adopt"),
            "evaluator": verdict.get("evaluator"),
            "generation": record.get("generation"),
        })
    catalogue = source_catalogue(root, query=query, limit=3)
    context = {"source_root": catalogue["source_root"],
               "catalogue": {
                   "source_root": catalogue["source_root"],
                   "total_files": catalogue["total_files"],
                   "files": catalogue["files"],
                   "how_to_read": "source_read={target,start_line,end_line}"},
               "recent_proposals": results}
    if reads:
        latest = reads[0][1]
        context["latest_source_read"] = {
            k: latest.get(k) for k in (
                "status", "target", "start_line", "end_line",
                "total_lines", "excerpt", "feedback")
            if latest.get(k) is not None}
    return context


def evaluate_pending(store, *, root=None, limit=3):
    """Run isolated evaluation for stored proposals (daily loop).

    Without this the gate's evaluate() was never called in normal
    operation and accepted proposals stayed 'proposed' forever while
    the guide promised automatic judgement.  Adoption still requires
    the independent evaluator verdict; this only advances proposals
    to a judged state whose result returns to EVA.
    """
    root = root or Path(__file__).resolve().parent
    judged = []
    try:
        # Kind-filtered, oldest first: pending proposals are a work
        # queue and must not fall out of a newest-first window.
        rows = store.rows("operational", 400, kind=KIND, oldest=True)
    except Exception:
        return judged
    for key, row in rows:
        if len(judged) >= limit:
            break
        if not isinstance(row, dict):
            continue
        if not str(key).startswith(PREFIX):
            continue
        if row.get("status") not in ("proposed", INCONCLUSIVE_STATUS):
            continue
        # archive_proposal persists the payload as proposal_payload;
        # reading a different key here left every accepted proposal
        # unjudged forever while the guide promised automatic
        # judgement.
        payload = row.get("proposal_payload") or row.get("payload") or {}
        if not payload.get("target"):
            continue
        gate = SelfRewriteGate(root)
        record = gate.propose(**{k: v for k, v in payload.items()
                                 if k in ("target", "problem",
                                          "expected_improvement",
                                          "old_snippet", "new_snippet",
                                          "declared_symbols",
                                          "declared_effects",
                                          "verification")})
        if record.get("status") == "proposed":
            record = gate.evaluate(record["id"])
        updated = {**row, **record, "proposal_payload": payload,
                   "proposal_payload_sha256":
                       row.get("proposal_payload_sha256"),
                   "session": row.get("session"),
                   "apply_allowed": False}
        store.put("operational", key, updated)
        judged.append({"id": record.get("id"),
                       "status": record.get("status")})
    return judged
