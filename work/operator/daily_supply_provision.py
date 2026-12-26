"""Provision ordinary-route evaluation supply (issuer/reviewer keys, banks, policy).

Repository version of the deployment proposal script.  Run once on the
operator PC; re-running is idempotent and never overwrites an existing key,
bank, or policy.  The one deliberate mutation is ``--sync-references``:
when new semantic kinds have been implemented since provisioning, it
expands an existing standing policy's ``references`` to every implemented
kind, leaving the banks (and every other field) untouched, after backing
the previous policy up beside it.  Widening the approval scope is that
explicit operator action only -- supply/check merely report the drift.

The evaluator root must live outside the repository and outside the EVA
profile (and neither may live inside the root): issuer/reviewer private
keys and bank seeds must not sit where EVA reads its own files or where a
git commit could pick them up.  Private keys are written only under the
root and are never printed.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import load_pem_private_key

from eva.kernel import canonical, digest
from daily_evaluation_supply import (
    FULL_COMPOSITION, FULL_GENERAL, FULL_PARAPHRASE, FULL_RESEARCH, FULL_SPEC,
    composition_drift,
    general_drift, paraphrase_drift, research_drift, spec_drift,
    paths_overlap, reference_drift, validate_standing_policy)
from daily_material_author import REFERENCES
from daily_supply_review import AUTO_REVIEW_FORMAT, AUTO_REVIEW_SCOPE

SPLITS = ("training", "holdout", "replay", "comparison")
REPO_ROOT = Path(__file__).resolve().parents[2]
DIRS = ("inbox", "issuer", "issuer/pool", "issuer/records",
        "reviewer", "reviewer/drafts", "reviewer/reviewed", "public", "tools")


def write_new(path, data):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)


def write_atomic(path, data):
    temporary = path.with_suffix(path.suffix + ".pending")
    temporary.write_bytes(data)
    temporary.replace(path)


def ensure_key(path):
    if path.exists():
        if path.is_symlink():
            raise SystemExit(f"refusing symlinked key file: {path}")
        key = load_pem_private_key(path.read_bytes(), password=None)
        if not isinstance(key, Ed25519PrivateKey):
            raise SystemExit(f"not an Ed25519 private key: {path}")
        return key, False
    key = Ed25519PrivateKey.generate()
    write_new(path, key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption()))
    return key, True


def _create_policy(root, references):
    banks = {}
    for split in SPLITS:
        bank = {"split": split, "seed": os.urandom(32).hex(),
                "origin": f"generated-bank-{split}-v1"}
        bank_path = root / "issuer" / "records" / (split + ".json")
        if bank_path.exists():
            raise SystemExit(
                f"bank exists but policy does not; inspect manually: {bank_path}")
        write_new(bank_path, canonical(bank).encode())
        banks[split] = {"file": split + ".json", "sha256": digest(bank)}
    return {
        "format": "eva-generated-domain/1",
        "references": references,
        "composition": dict(FULL_COMPOSITION),
        "paraphrase": dict(FULL_PARAPHRASE),
        "spec_authoring": dict(FULL_SPEC),
        "research_authoring": dict(FULL_RESEARCH),
        "general_authoring": dict(FULL_GENERAL),
        "context": "typed evidence",
        "metric": "existing-protected-lab/1",
        "generation": "bounded-disjoint/1",
        "scope": "standing-domain/1",
        "exposure_inventory": "stopped-wire/1",
        "basis": "standing semantic scope approved by the owner; generated inputs, "
                 "dual-implementation oracle, exposure screening, single use, "
                 "separate reviewer signature required before issuance",
        "banks": banks,
    }


def _sync_references(root, policy_path, policy, *, authorize_paraphrase=False,
                     authorize_spec=False,
                     authorize_research=False, authorize_general=False,
                     authorize_comparison=False):
    """Expand references to all implemented kinds and authorize the full
    composition grammar; banks stay untouched."""
    target = sorted(REFERENCES)
    comparison_missing = "comparison" not in (policy.get("banks") or {})
    if (sorted(policy.get("references") or []) == target
            and not composition_drift(policy)
            and not (authorize_paraphrase and paraphrase_drift(policy))
            and not (authorize_spec and spec_drift(policy))
            and not (authorize_research and research_drift(policy))
            and not (authorize_general and general_drift(policy))
            and not (authorize_comparison and comparison_missing)):
        return policy, False, None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    backup = policy_path.with_name(
        policy_path.name + f".bak-{stamp}")
    suffix = 1
    while backup.exists():
        suffix += 1
        backup = policy_path.with_name(
            policy_path.name + f".bak-{stamp}-{suffix}")
    write_new(backup, policy_path.read_bytes())
    synced = {**policy, "references": target,
              "composition": dict(FULL_COMPOSITION)}
    if authorize_comparison and comparison_missing:
        # A fourth, separately seeded bank: the blind comparison
        # split the daily-growth attribution replays with and
        # without the prior skill.  Without it every composite
        # adoption stayed unmeasured
        # (independent_comparison_missing).  Existing banks and
        # their seeds are untouched.
        bank = {"split": "comparison", "seed": os.urandom(32).hex(),
                "origin": "generated-bank-comparison-v1"}
        bank_path = root / "issuer" / "records" / "comparison.json"
        if bank_path.exists():
            raise SystemExit(
                "comparison bank exists but policy does not name it; "
                f"inspect manually: {bank_path}")
        write_new(bank_path, canonical(bank).encode())
        synced["banks"] = {**policy["banks"],
                           "comparison": {"file": "comparison.json",
                                          "sha256": digest(bank)}}
    if authorize_paraphrase:
        synced["paraphrase"] = dict(FULL_PARAPHRASE)
    if authorize_spec:
        synced["spec_authoring"] = dict(FULL_SPEC)
    if authorize_research:
        synced["research_authoring"] = dict(FULL_RESEARCH)
    if authorize_general:
        synced["general_authoring"] = dict(FULL_GENERAL)
    problems = validate_standing_policy(synced, root / "issuer" / "records")
    if problems:
        raise SystemExit(
            "synced policy would be invalid: " + ", ".join(problems))
    write_atomic(policy_path, canonical(synced).encode())
    return synced, True, backup


def provision(root, *, references=None, sync_references=False,
              authorize_paraphrase=False, authorize_spec=False,
              authorize_research=False, authorize_general=False,
              authorize_comparison=False,
              authorize_auto_review=False,
              profile=None, repo_root=None):
    """Create/fill the evaluator layout under ``root``; returns a report dict
    containing public keys and counts only, never secret values."""
    root = Path(root).resolve()
    repo = Path(repo_root).resolve() if repo_root else REPO_ROOT
    if paths_overlap(root, repo):
        raise SystemExit(
            "evaluator root must be outside the repository "
            f"(root={root}, repo={repo})")
    if profile is not None and paths_overlap(root, Path(profile).resolve()):
        raise SystemExit(
            "evaluator root must be outside the EVA profile "
            f"(root={root}, profile={Path(profile).resolve()})")
    if references is not None and sync_references:
        raise SystemExit(
            "--references and --sync-references are mutually exclusive")
    if references is not None:
        unknown = [ref for ref in references if ref not in REFERENCES]
        if unknown or not references:
            raise SystemExit(f"unknown references: {unknown}")
    for name in DIRS:
        (root / name).mkdir(parents=True, exist_ok=True)

    issuer, issuer_new = ensure_key(root / "issuer" / "issuer.pem")
    reviewer, reviewer_new = ensure_key(root / "reviewer" / "reviewer.pem")
    issuer_pub = issuer.public_key().public_bytes_raw().hex()
    reviewer_pub = reviewer.public_key().public_bytes_raw().hex()
    if issuer_pub == reviewer_pub:
        raise SystemExit(
            "issuer and reviewer keys must differ; remove one and re-run")
    for name, value in (("issuer.pub.hex", issuer_pub),
                        ("reviewer.pub.hex", reviewer_pub)):
        write_atomic(root / "public" / name, (value + "\n").encode())

    catalogue = root / "issuer" / "pool" / "catalogue.json"
    if not catalogue.exists():
        write_new(catalogue, canonical({"approved_files": {}}).encode())

    policy_path = root / "issuer" / "policy-standing.json"
    policy_created = policy_synced = False
    backup = None
    if policy_path.exists():
        try:
            policy = json.loads(policy_path.read_text(encoding="utf8"))
        except (OSError, ValueError) as exc:
            raise SystemExit(
                f"existing policy unreadable ({type(exc).__name__}); "
                f"inspect manually: {policy_path}") from None
        problems = validate_standing_policy(
            policy, root / "issuer" / "records")
        if problems:
            raise SystemExit(
                "existing policy invalid (" + ", ".join(problems) +
                f"); left unchanged: {policy_path}")
        if (sync_references or authorize_paraphrase or authorize_spec
                or authorize_research or authorize_general
                or authorize_comparison):
            policy, policy_synced, backup = _sync_references(
                root, policy_path, policy,
                authorize_paraphrase=authorize_paraphrase,
                authorize_spec=authorize_spec,
                authorize_research=authorize_research,
                authorize_general=authorize_general,
                authorize_comparison=authorize_comparison)
    else:
        policy = _create_policy(
            root, list(references) if references else sorted(REFERENCES))
        problems = validate_standing_policy(
            policy, root / "issuer" / "records")
        if problems:  # created banks are already on disk; never write a bad policy
            raise SystemExit(
                "created policy invalid: " + ", ".join(problems))
        write_new(policy_path, canonical(policy).encode())
        policy_created = True

    # Automatic reviewer signing is an explicit operator grant, like
    # every other scope widening: provision writes the standing grant
    # only when asked, naming the exact reviewer key it covers.  The
    # auto reviewer refuses to sign without it; manual phrase signing
    # remains available either way.
    auto_review_path = root / "reviewer" / "auto-review-standing.json"
    auto_review_authorized = False
    if authorize_auto_review:
        grant = {"format": AUTO_REVIEW_FORMAT, "scope": AUTO_REVIEW_SCOPE,
                 "reviewer_public_key": reviewer_pub,
                 "basis": "operator standing grant: mechanical independent "
                          "review may sign generated drafts that pass the "
                          "full re-check (binding, policy, exposure, "
                          "dual-oracle answers, diversity); issuer and "
                          "reviewer keys remain separate"}
        if auto_review_path.exists():
            try:
                existing = json.loads(
                    auto_review_path.read_text(encoding="utf8"))
            except (OSError, ValueError):
                existing = None
            if existing != grant:
                write_atomic(auto_review_path, canonical(grant).encode())
        else:
            write_new(auto_review_path, canonical(grant).encode())
        auto_review_authorized = True
    elif auto_review_path.exists():
        try:
            existing = json.loads(auto_review_path.read_text(encoding="utf8"))
            auto_review_authorized = (
                isinstance(existing, dict)
                and existing.get("format") == AUTO_REVIEW_FORMAT
                and existing.get("scope") == AUTO_REVIEW_SCOPE
                and existing.get("reviewer_public_key") == reviewer_pub)
        except (OSError, ValueError):
            auto_review_authorized = False

    return {
        "root": str(root),
        "issuer_public_key": issuer_pub,
        "issuer_key_created": issuer_new,
        "reviewer_public_key": reviewer_pub,
        "reviewer_key_created": reviewer_new,
        "authorized_references": list(policy.get("references") or []),
        "missing_references": reference_drift(policy),
        "composition": policy.get("composition"),
        "composition_drift": composition_drift(policy),
        "paraphrase": policy.get("paraphrase"),
        "paraphrase_drift": paraphrase_drift(policy),
        "spec_authoring": policy.get("spec_authoring"),
        "spec_drift": spec_drift(policy),
        "research_authoring": policy.get("research_authoring"),
        "research_drift": research_drift(policy),
        "general_authoring": policy.get("general_authoring"),
        "general_drift": general_drift(policy),
        "comparison_bank": "comparison" in (policy.get("banks") or {}),
        "policy_created": policy_created,
        "policy_synced": policy_synced,
        "policy_backup": str(backup) if backup else None,
        "auto_review_authorized": auto_review_authorized,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True,
                        help="evaluator root, e.g. C:\\EVA-Eval "
                             "(outside profile and repo)")
    parser.add_argument("--profile", type=Path,
                        help="EVA profile dir; root must not overlap it")
    parser.add_argument("--references", default="",
                        help="comma-separated meaning kinds to authorize "
                             "on first provision; default: all implemented")
    parser.add_argument("--authorize-paraphrase", action="store_true",
                        help="authorize deterministic paraphrase mapping of "
                             "free-wording criteria onto canonical kinds "
                             "(explicit scope widening; banks unchanged, "
                             "previous policy backed up beside it)")
    parser.add_argument("--authorize-spec", action="store_true",
                        help="authorize authored spec kinds (tasks outside "
                             "the enumerated kinds, stated as a bounded "
                             "typed expression or extracted from plain "
                             "wording; explicit scope widening, banks "
                             "unchanged, previous policy backed up)")
    parser.add_argument("--authorize-research", action="store_true",
                        help="authorize research extraction/comparison "
                             "kinds (document tasks evaluated on unseen "
                             "synthetic documents with planted fields; "
                             "explicit scope widening, banks unchanged, "
                             "previous policy backed up)")
    parser.add_argument("--authorize-general", action="store_true",
                        help="authorize general evaluation of every task "
                             "not decided by sensibility/preference "
                             "(unseen prose worlds; explicit scope "
                             "widening, banks unchanged, previous "
                             "policy backed up)")
    parser.add_argument("--authorize-comparison", action="store_true",
                        help="add the blind comparison bank to an "
                             "existing policy so composite adoptions "
                             "get a with/without prior-skill "
                             "contribution measurement (explicit scope "
                             "widening; existing banks unchanged, "
                             "previous policy backed up)")
    parser.add_argument("--authorize-auto-review", action="store_true",
                        help="authorize the separate auto-reviewer resident "
                             "to sign generated drafts that pass the full "
                             "mechanical re-check, without a human phrase "
                             "each time (explicit standing grant naming "
                             "the reviewer key; criteria unchanged)")
    parser.add_argument("--authorize-all", action="store_true",
                        help="authorize every implemented evaluation kind "
                             "(references, composition, paraphrase, spec, "
                             "research and general) and automatic reviewer "
                             "signing in one explicit action, so no grant "
                             "is silently left behind")
    parser.add_argument("--sync-references", action="store_true",
                        help="expand an existing policy's references to all "
                             "implemented kinds (banks unchanged, previous "
                             "policy backed up beside it)")
    args = parser.parse_args(argv)
    references = ([item.strip() for item in args.references.split(",")
                   if item.strip()] or None)
    report = provision(args.root, references=references,
                       sync_references=args.sync_references or args.authorize_all,
                       authorize_paraphrase=args.authorize_paraphrase or args.authorize_all,
                       authorize_spec=args.authorize_spec or args.authorize_all,
                       authorize_research=args.authorize_research or args.authorize_all,
                       authorize_general=args.authorize_general or args.authorize_all,
                       authorize_comparison=args.authorize_comparison or args.authorize_all,
                       authorize_auto_review=args.authorize_auto_review or args.authorize_all,
                       profile=args.profile)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
