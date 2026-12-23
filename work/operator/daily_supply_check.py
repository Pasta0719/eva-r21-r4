"""Static deployment check for ordinary-route evaluation supply.

Repository version of the deployment proposal script.  Prints no secret
values: only public keys, counts, reason codes, and pass/fail lines.
Reference drift (implemented semantic kinds the standing policy does not
authorize yet) is displayed as a DRIFT line, not a failure -- a deliberate
subset is a valid deployment, and widening the scope is the operator's
explicit ``daily_supply_provision.py --sync-references`` decision.  Pass
``--strict-references`` to make drift fail the check.
"""
import argparse
import json
import sqlite3
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import load_pem_private_key

from daily_evaluation_supply import (
    composition_drift, domain_references, paraphrase_drift,
    general_drift, research_drift, spec_drift,
    reference_drift,
    validate_standing_policy)
from daily_material_author import REFERENCES


def check_supply(root, profile=None, *, strict_references=False):
    """(ok, lines) for the deployment under ``root``."""
    root = Path(root).resolve()
    lines = []
    failures = []

    def report(ok, label, detail=""):
        lines.append(("OK  " if ok else "FAIL") + f" {label}"
                     + (f"  {detail}" if detail else ""))
        if not ok:
            failures.append(label)

    def info(label, detail=""):
        lines.append(f"INFO {label}" + (f"  {detail}" if detail else ""))

    for name in ("inbox", "issuer", "issuer/pool", "issuer/records",
                 "reviewer", "reviewer/drafts", "reviewer/reviewed", "public"):
        report((root / name).is_dir(), f"dir {name}")
    pubs = {}
    for role in ("issuer", "reviewer"):
        key_path = root / role / (role + ".pem")
        pub_path = root / "public" / (role + ".pub.hex")
        try:
            if key_path.is_symlink():
                raise ValueError("symlinked key")
            key = load_pem_private_key(key_path.read_bytes(), password=None)
            derived = key.public_key().public_bytes_raw().hex()
            pinned = pub_path.read_text(encoding="utf8").strip()
            pubs[role] = derived
            report(isinstance(key, Ed25519PrivateKey) and derived == pinned,
                   f"{role} key matches pinned public key", derived)
        except (OSError, ValueError) as exc:
            report(False, f"{role} key readable", type(exc).__name__)
    if len(pubs) == 2:
        report(pubs["issuer"] != pubs["reviewer"],
               "issuer and reviewer keys differ")
    try:
        catalogue = json.loads(
            (root / "issuer/pool/catalogue.json").read_text(encoding="utf8"))
        report(isinstance(catalogue.get("approved_files"), dict),
               "pool catalogue parses",
               f"approved_files={len(catalogue.get('approved_files', {}))}")
    except (OSError, ValueError) as exc:
        report(False, "pool catalogue parses", type(exc).__name__)
    try:
        policy = json.loads(
            (root / "issuer/policy-standing.json").read_text(encoding="utf8"))
        problems = validate_standing_policy(
            policy, root / "issuer" / "records")
        refs = domain_references(policy)
        report(not problems, "standing policy and banks",
               f"references={len(refs)}"
               + (" problems=" + ",".join(problems) if problems else ""))
        drift = reference_drift(policy)
        if composition_drift(policy):
            lines.append(
                "DRIFT composition_not_authorized"
                "  (expand with daily_supply_provision.py"
                " --sync-references if intended)")
            if strict_references:
                failures.append("composition drift")
        if paraphrase_drift(policy):
            lines.append(
                "DRIFT paraphrase_not_authorized"
                "  (expand with daily_supply_provision.py"
                " --authorize-paraphrase if intended)")
            if strict_references:
                failures.append("paraphrase drift")
        if spec_drift(policy):
            lines.append(
                "DRIFT spec_authoring_not_authorized"
                "  (expand with daily_supply_provision.py"
                " --authorize-spec if intended)")
            if strict_references:
                failures.append("spec authoring drift")
        if research_drift(policy):
            lines.append(
                "DRIFT research_authoring_not_authorized"
                "  (expand with daily_supply_provision.py"
                " --authorize-research if intended)")
            if strict_references:
                failures.append("research authoring drift")
        if general_drift(policy):
            lines.append(
                "DRIFT general_authoring_not_authorized"
                "  (expand with daily_supply_provision.py"
                " --authorize-general if intended)")
            if strict_references:
                failures.append("general authoring drift")
        unknown = sorted(set(refs) - set(REFERENCES))
        if unknown:
            report(False, "policy references implemented",
                   "unknown=" + ",".join(unknown))
        if drift:
            lines.append(
                f"DRIFT references_missing={len(drift)} "
                f"implemented={len(REFERENCES)} authorized={len(refs)} "
                "missing=" + ",".join(drift)
                + "  (expand with daily_supply_provision.py "
                  "--sync-references if intended)")
            if strict_references:
                failures.append("reference drift")
        else:
            info("references in sync with implemented kinds",
                 f"references={len(refs)}")
    except (OSError, ValueError) as exc:
        report(False, "standing policy and banks", type(exc).__name__)
    ledger = root / "issuer/ledger.sqlite"
    if ledger.exists():
        try:
            with sqlite3.connect(f"file:{ledger}?mode=ro", uri=True) as db:
                issued = db.execute("SELECT count(*) FROM issuance").fetchone()[0]
                reserved = db.execute("SELECT count(*) FROM reserved").fetchone()[0]
            report(True, "ledger readable",
                   f"issuance={issued} reserved_inputs={reserved}")
        except sqlite3.Error as exc:
            report(False, "ledger readable", type(exc).__name__)
    else:
        info("ledger not created yet (created on first supply run)")
    lock = root / "issuer/ledger.lock"
    if lock.exists():
        try:
            info("supply lock file", "pid=" + lock.read_text(
                encoding="utf8").strip())
        except OSError:
            info("supply lock file present")
    queue = root / "issuer/review-queue.json"
    if queue.exists():
        try:
            rows = json.loads(queue.read_text(encoding="utf8")).get("requests", [])
            info("review queue", str([(row.get("request", "")[:8],
                                        row.get("reason")) for row in rows]))
        except (OSError, ValueError):
            report(False, "review queue parses")
    for label, pattern in (("drafts", "reviewer/drafts/*.draft.json"),
                           ("signed reviews", "reviewer/reviewed/*.review.json"),
                           ("inbox evidence", "inbox/*.evidence.json"),
                           ("inbox supply notices", "inbox/*.supply.json")):
        info(label, str(len(list(root.glob(pattern)))))
    if profile is not None:
        profile = Path(profile)
        requests = profile / "evaluation-requests.json"
        pending = 0
        if requests.exists():
            try:
                rows = json.loads(
                    requests.read_text(encoding="utf8")).get("requests", [])
                pending = sum(1 for row in rows
                              if row.get("status") == "pending_independent_material")
                info("profile requests", str([
                    (row.get("id", "")[:8], row.get("status"),
                     row.get("supply_state"), row.get("held_reason"))
                    for row in rows]))
            except (OSError, ValueError):
                report(False, "profile evaluation-requests.json parses")
        else:
            info("no evaluation-requests.json in profile yet "
                 "(normal before first request)")
        exposure = profile / "evaluation-exposure.json"
        if exposure.exists():
            try:
                data = json.loads(exposure.read_text(encoding="utf8"))
                if data.get("status") == "incomplete" and pending:
                    # Incomplete exposure blocks every generated draft;
                    # passing the check here hid the actual gate.
                    report(False, "exposure complete",
                           f"reason={data.get('reason')} pending={pending}")
                elif data.get("status") == "incomplete":
                    info("exposure incomplete (no pending requests)",
                         f"reason={data.get('reason')}")
                else:
                    info("exposure", f"{data.get('format', data.get('status'))} "
                                     f"calls={data.get('calls')} "
                                     f"epoch={data.get('epoch')}")
            except (OSError, ValueError):
                report(False, "profile evaluation-exposure.json parses")
        elif pending:
            report(False, "exposure complete",
                   f"evaluation-exposure.json missing pending={pending}")
        else:
            info("no evaluation-exposure.json yet (no pending requests)")
        status = profile / "daily-status.json"
        if status.exists():
            try:
                data = json.loads(status.read_text(encoding="utf8"))
                evaluation = data.get("evaluation") or {}
                info("eva stage", f"{data.get('stage')} "
                                  f"inbox_enabled={evaluation.get('inbox_enabled')}")
            except (OSError, ValueError):
                report(False, "profile daily-status.json parses")
    if profile is None:
        info("profile not given",
             "request/exposure state NOT checked; pass --profile")
    lines.append("RESULT: " + ("FAIL " + ", ".join(failures) if failures
                               else "all static checks passed"))
    return not failures, lines


def main(argv=None, *, out=print):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True,
                        help="evaluator root, e.g. C:\\EVA-Eval")
    parser.add_argument("--profile", type=Path,
                        help="EVA profile dir (to show request state)")
    parser.add_argument("--strict-references", action="store_true",
                        help="fail when the policy does not authorize every "
                             "implemented semantic kind")
    args = parser.parse_args(argv)
    ok, lines = check_supply(args.root, args.profile,
                             strict_references=args.strict_references)
    for line in lines:
        out(line)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
