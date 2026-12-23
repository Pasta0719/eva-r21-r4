"""Held-out capability probes for self-rewrite evaluation (operator side).

The probe *catalogue* (which pure functions, how to generate inputs) lives
in the repository; the concrete probe *set* -- random unknown inputs and
their expected values -- is generated only on the operator machine at
provision time and stored under the self-rewrite root, never in the
repository and never written back to EVA's profile or source tree.  EVA
therefore cannot fit the exact inputs, and the operator state/show output
carries only probe ids and counts.

Selection rule (``select_probes``): probes in the target module whose
function is a mechanically changed symbol are excluded -- an intended
behaviour change is judged by the independent verdict, not frozen by a
baseline.  Every other probe runs against both the isolated changed tree
and the pre-change baseline and must agree exactly, which catches
collateral capability regression on unknown inputs.  Expected values
recorded at generation time are operator evidence only; they are stripped
before the runner sees the probes, so a legitimately adopted change does
not make the stored expectations a stale second baseline.  Regenerate the
set explicitly (provision --regenerate-probes) to refresh inputs.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import secrets

from eva import self_rewrite
from eva.kernel import canonical

FORMAT = "eva-self-rewrite-probes/1"
MAX_SELECTED = 24


def _token(rng):
    return "".join(rng.choice("abcdefghjkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ0123456789")
                   for _ in range(rng.randrange(3, 14)))


def _number(rng):
    return rng.randrange(-10_000, 10_000) / rng.choice((1, 1, 2, 4, 10))


def _value(rng, depth=0):
    kind = rng.randrange(5 if depth else 7)
    if kind == 0:
        return _token(rng)
    if kind == 1:
        return _number(rng)
    if kind == 2:
        return rng.choice((True, False))
    if kind == 3:
        return [_number(rng) for _ in range(rng.randrange(0, 6))]
    if kind == 4:
        return [_token(rng) for _ in range(rng.randrange(0, 5))]
    if kind == 5:
        return {_token(rng): _value(rng, depth + 1)
                for _ in range(rng.randrange(1, 4))}
    return None


# Curated pure functions with light imports.  Calling arbitrary EVA code
# with generated arguments would be unsafe; every entry here is
# deterministic and side-effect free, and generation drops any probe that
# errors on the current tree instead of storing a broken expectation.
CATALOGUE = (
    ("kernel", "canonical", lambda rng: [_value(rng)]),
    ("kernel", "digest", lambda rng: [_value(rng)]),
    ("kernel", "unit", lambda rng: [_number(rng)]),
    ("dsl", "typecheck", lambda rng: [
        rng.choice(([_number(rng) for _ in range(3)], _token(rng),
                    _number(rng), True,
                    [_token(rng) for _ in range(2)])),
        rng.choice(("num", "bool", "text", "nums", "texts", "graph"))]),
    ("dsl", "node", lambda rng: [
        rng.choice(("abs", "lower", "sum", "sort")),
        rng.choice(("num", "text", "nums")),
        {"op": "input", "type": "num"}]),
    ("dsl", "execute", lambda rng: [
        {"input_type": "nums", "output_type": "nums",
         "ast": {"op": "sort", "type": "nums",
                 "args": [{"op": "input", "type": "nums"}]}},
        [_number(rng) for _ in range(rng.randrange(1, 7))]]),
    ("interest_record", "fraction",
     lambda rng: [rng.choice((_number(rng), "x", None, 0.5))]),
    ("interest_record", "nonnegative_int",
     lambda rng: [rng.choice((rng.randrange(-5, 100), 1.5, "3", None))]),
    ("interest_record", "normalize_interest", lambda rng: [
        _token(rng),
        {"strength": rng.random(), "uncertainty": rng.random(),
         "concept_ids": [_token(rng), _token(rng)],
         "learning_progress": rng.random(),
         "recent_information_gain": rng.random(),
         "observation_count": rng.randrange(0, 50)}]),
)


def generate_probes(source_root, *, per_function=3, rng=None, timeout=30):
    """Generate a fresh probe set against the current source tree.

    Runs on the operator machine only; the result is stored under the
    self-rewrite root by the caller.  Expected values are computed in the
    same scrubbed subprocess the regression runner uses.
    """
    rng = rng or secrets.SystemRandom()
    probes = []
    for module, function, make_args in CATALOGUE:
        for index in range(per_function):
            probes.append({
                "id": f"{module}.{function}#{index}",
                "module": module, "function": function,
                "args": make_args(rng), "kwargs": {}})
    result = self_rewrite._run_probe_script(
        Path(source_root), "", probes, timeout)
    if not result["passed"]:
        raise SystemExit(
            "probe generation failed: tree does not import "
            f"({result.get('error', result.get('reason'))})")
    kept, dropped = [], []
    for probe, outcome in zip(probes, result["probes"]):
        if "error" in outcome:
            dropped.append(probe["id"])
            continue
        kept.append({**probe, "expected": outcome["value"]})
    if not kept:
        raise SystemExit(
            "probe generation produced no usable probes; refusing to "
            "provision an empty held-out set")
    return {
        "format": FORMAT,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "probes": kept,
        "dropped": dropped,
    }


def probes_path(root):
    return Path(root) / "probes" / "probes.json"


def load_probes(root):
    path = probes_path(root)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf8"))
    if data.get("format") != FORMAT or not isinstance(data.get("probes"), list):
        raise SystemExit(f"probe file invalid: {path}")
    return data


def store_probes(root, data, *, regenerate=False):
    """Write a generated set; never silently overwrite an existing one."""
    path = probes_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    backup = None
    if path.exists():
        if not regenerate:
            return path, None
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        backup = path.with_name(path.name + f".bak-{stamp}")
        suffix = 1
        while backup.exists():
            suffix += 1
            backup = path.with_name(path.name + f".bak-{stamp}-{suffix}")
        os.replace(path, backup)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(canonical(data).encode())
    return path, backup


def probes_sha256(root):
    path = probes_path(root)
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def target_module(target):
    parts = list(Path(str(target)).with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def select_probes(data, target, changed_symbols=(), *, limit=MAX_SELECTED):
    """Runner-ready probes for one proposal (expected values stripped).

    Target-module probes come first (collateral damage is most likely
    there), then the remaining core set in id order, capped at ``limit``.
    Probes on mechanically changed symbols are excluded as documented in
    the module docstring.
    """
    if not data:
        return []
    module = target_module(target)
    changed = set(changed_symbols or ())
    selected = []
    for probe in data.get("probes", []):
        if (probe.get("module") == module
                and probe.get("function") in changed):
            continue
        selected.append({
            "id": probe.get("id"),
            "module": probe["module"], "function": probe["function"],
            "args": probe.get("args", []),
            "kwargs": probe.get("kwargs", {})})
    selected.sort(key=lambda probe: (
        probe["module"] != module, str(probe["id"])))
    return selected[:limit]
