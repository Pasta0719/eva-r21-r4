"""Source-level proposals for Daily's ordinary learner, with a closed grammar."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from ..kernel import canonical
from ..perception.example_manifest import unique

POLICIES = ("native", "compose_first", "reuse_first")
REVIEW_FORMAT = "eva-daily-meta-source-review/1"


def render(changes):
    if type(changes) is not dict or set(changes) != {"without_inherited", "with_inherited"}:
        raise ValueError("unknown_source_patch_fields")
    if changes["without_inherited"] != "native" or changes["with_inherited"] not in POLICIES:
        raise ValueError("unsupported_source_patch")
    branch = {
        "native": "return current",
        "compose_first": "return 'compose'",
        "reuse_first": "return 'reuse'",
    }[changes["with_inherited"]]
    # Only fixed renderer bytes are executable. No candidate-provided
    # identifiers, syntax, literals, functions or imports enter this module.
    return ("def choose_strategy(current, has_inherited):\n"
            "    if not has_inherited:\n"
            "        return current\n"
            f"    {branch}\n").encode("utf-8")


def revision_function(changes, source):
    expected = render(changes)
    if source != expected:
        raise ValueError("meta_revision_source_mismatch")
    scope = {"__builtins__": {}}
    exec(compile(expected, "<eva-inspected-learning-revision>", "exec"), scope, scope)
    return scope["choose_strategy"]


def runtime_anchor():
    root = Path(__file__).resolve().parents[1]
    paths = ("learning/__init__.py", "learning/meta_source.py", "learning/meta_trial.py",
             "evolution/__init__.py", "laboratory/__init__.py")
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in paths}


def acceptable(report):
    """Frozen adoption predicate. The nominee has no write authority here."""
    if report.get("format") != REVIEW_FORMAT or report.get("runtime_anchor") != runtime_anchor():
        return False
    if report.get("boundary") != "independently_owned_unseen_tasks" or report.get("repeatable") is not True:
        return False
    try:
        base, improved, onward = report["baseline"], report["candidate"], report["next_method"]
        counts = ("exact", "total", "previous_exact", "previous_total", "attempts", "steps")
        if any(type(arm.get(key)) is not int or arm[key] < 0 for arm in (base, improved) for key in counts):
            return False
        return (base["total"] == improved["total"] >= 4 and improved["exact"] == improved["total"]
                and improved["exact"] >= base["exact"]
                and base["previous_total"] == improved["previous_total"] >= 1
                and improved["previous_exact"] == improved["previous_total"]
                and improved["attempts"] <= base["attempts"] and improved["steps"] <= base["steps"]
                and (improved["attempts"], improved["steps"]) != (base["attempts"], base["steps"])
                and all(type(onward.get(key)) is int and onward[key] >= 0 for key in
                        ("baseline_attempts", "candidate_attempts", "baseline_steps", "candidate_steps"))
                and onward.get("same_method") is True and onward.get("actual_use") is True
                and onward.get("with_exact") is True and onward.get("without_exact") is True
                and onward["candidate_attempts"] <= onward["baseline_attempts"]
                and onward["candidate_steps"] <= onward["baseline_steps"]
                and (onward["candidate_attempts"], onward["candidate_steps"])
                    != (onward["baseline_attempts"], onward["baseline_steps"]))
    except (KeyError, TypeError):
        return False


def load_approved(path, signer):
    path = Path(path)
    with path.open("rb") as file:
        raw = file.read(180_001)
    if len(raw) > 180_000:
        raise ValueError("meta_review_too_large")
    envelope = json.loads(raw, object_pairs_hook=unique)
    report = envelope["review"]
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(signer)).verify(
            bytes.fromhex(envelope["signature"]), canonical(report).encode("utf-8"))
    except InvalidSignature:
        raise ValueError("meta_review_signature_invalid") from None
    expiry = datetime.fromisoformat(report["expires"])
    if expiry.tzinfo is None or expiry <= datetime.now(timezone.utc) or not acceptable(report):
        raise ValueError("meta_review_not_eligible")
    source = render(report["changes"])
    if hashlib.sha256(source).hexdigest() != report["source_sha256"]:
        raise ValueError("meta_revision_source_mismatch")
    return report["source_sha256"], revision_function(report["changes"], source)
