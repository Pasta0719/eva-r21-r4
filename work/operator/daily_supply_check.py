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
from datetime import datetime, timezone
import hashlib
import json
import sqlite3
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey, Ed25519PublicKey)
from cryptography.hazmat.primitives.serialization import load_pem_private_key

from eva.kernel import canonical
from daily_evaluation_supply import (
    code_stamp, composition_drift, domain_references, holder_path,
    paraphrase_drift, general_drift, read_holder, research_drift,
    spec_drift, reference_drift, supply_reason,
    validate_standing_policy)
from daily_material_author import REFERENCES
from daily_supply_auto_review import reviewer_stamp
from daily_supply_review import AUTO_REVIEW_FORMAT, AUTO_REVIEW_SCOPE


RESIDENT_STALE_SECONDS = 1200


def _age_seconds(value, *, now=None):
    """Age of an ISO timestamp, or None when unreadable."""
    if not isinstance(value, str):
        return None
    try:
        at = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if at.tzinfo is None:
        at = at.replace(tzinfo=timezone.utc)
    return ((now or datetime.now(timezone.utc)) - at).total_seconds()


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

    info("evaluator root", str(root))
    if profile is not None:
        info("profile", str(Path(profile).resolve()))
    pending_rows = []
    policy_obj = None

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
        policy_obj = policy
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
    holder = read_holder(holder_path(lock))
    current_stamp = code_stamp()
    if holder:
        info("supply resident holder",
             f"pid={holder.get('pid')} stamp={holder.get('stamp')} "
             f"started_at={holder.get('started_at')} "
             f"heartbeat_at={holder.get('heartbeat_at')} "
             f"current_stamp={current_stamp}")
    else:
        info("supply resident holder",
             f"absent current_stamp={current_stamp}")
    queue = root / "issuer/review-queue.json"
    if queue.exists():
        try:
            rows = json.loads(queue.read_text(encoding="utf8")).get("requests", [])
            info("review queue", str([(row.get("request", "")[:8],
                                        row.get("reason")) for row in rows]))
            if rows:
                # The resident republishes the queue every cycle; an
                # old queue file with work in it means the resident
                # is wedged, not that the work is merely waiting.
                age = (datetime.now(timezone.utc).timestamp()
                       - queue.stat().st_mtime)
                if age > RESIDENT_STALE_SECONDS:
                    report(False, "review queue fresh",
                           f"{len(rows)} queued request(s), queue last "
                           f"updated {int(age)}s ago; supply resident "
                           "may be wedged")
            for row in rows:
                reason = str(row.get("reason") or "")
                if reason.startswith(("reviewed_invalid:", "supply_error:",
                                      "pool_unavailable:",
                                      "auto_review_refused:",
                                      "supply_authorization_missing_")) \
                        or reason in ("issued_bundle_replaced",
                                      "evidence_unreadable",
                                      "issuance_record_invalid"):
                    report(False, "review queue reason",
                           f"{str(row.get('request', ''))[:8]} {reason}")
        except (OSError, ValueError, AttributeError):
            report(False, "review queue parses")
    # A signed review that does not bind the current draft candidate
    # (stale candidate after reissue) is not a signed draft.
    unsigned_drafts = []
    for draft_path in sorted((root / "reviewer/drafts").glob("*.draft.json")):
        request = draft_path.name.removesuffix(".draft.json")
        reviewed_path = root / "reviewer/reviewed" / (request + ".review.json")
        if not reviewed_path.exists():
            unsigned_drafts.append(request)
            continue
        try:
            candidate = json.loads(
                draft_path.read_text(encoding="utf8")).get("candidate_sha256")
            reviewed_envelope = json.loads(
                reviewed_path.read_text(encoding="utf8"))
            approval = reviewed_envelope.get("approval") or {}
            reviewed_candidate = hashlib.sha256(canonical(
                reviewed_envelope["draft"]).encode()).hexdigest()
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            report(False, "signed review binds current draft",
                   request[:8] + " unreadable")
            continue
        if approval.get("candidate_sha256") != candidate \
                or reviewed_candidate != candidate:
            unsigned_drafts.append(request)
            report(False, "signed review binds current draft",
                   request[:8] + " candidate mismatch (re-sign needed)")
    # Automatic reviewer: an unsigned draft with no live, current
    # auto reviewer (or no standing grant) is a stall, not a wait.
    reviewer_holder = read_holder(
        holder_path(root / "reviewer/review.lock"))
    reviewer_current = reviewer_stamp()
    if reviewer_holder:
        info("auto reviewer holder",
             f"pid={reviewer_holder.get('pid')} "
             f"stamp={reviewer_holder.get('stamp')} "
             f"started_at={reviewer_holder.get('started_at')} "
             f"heartbeat_at={reviewer_holder.get('heartbeat_at')} "
             f"current_stamp={reviewer_current}")
    else:
        info("auto reviewer holder",
             f"absent current_stamp={reviewer_current}")
    grant_ok = False
    grant_path = root / "reviewer/auto-review-standing.json"
    if grant_path.exists():
        try:
            grant = json.loads(grant_path.read_text(encoding="utf8"))
            grant_ok = (
                isinstance(grant, dict)
                and grant.get("format") == AUTO_REVIEW_FORMAT
                and grant.get("scope") == AUTO_REVIEW_SCOPE
                and grant.get("reviewer_public_key") == pubs.get("reviewer")
                and pubs.get("reviewer") != pubs.get("issuer"))
        except (OSError, ValueError, AttributeError):
            grant_ok = False
    info("auto review standing grant", "authorized" if grant_ok else "absent")
    if unsigned_drafts:
        if not grant_ok:
            report(False, "auto review standing grant",
                   f"{len(unsigned_drafts)} unsigned draft(s); run "
                   "daily_supply_provision.py --authorize-all")
        elif not reviewer_holder:
            report(False, "auto reviewer holder",
                   f"absent with {len(unsigned_drafts)} unsigned "
                   "draft(s); start the auto reviewer resident")
        elif reviewer_holder.get("stamp") != reviewer_current:
            report(False, "auto reviewer code stamp",
                   f"holder pid={reviewer_holder.get('pid')} "
                   f"stamp={reviewer_holder.get('stamp')} "
                   f"current_stamp={reviewer_current}")
        elif (_age_seconds(reviewer_holder.get("heartbeat_at"))
              or 0) > RESIDENT_STALE_SECONDS:
            report(False, "auto reviewer heartbeat fresh",
                   f"holder pid={reviewer_holder.get('pid')} "
                   f"heartbeat_at={reviewer_holder.get('heartbeat_at')} "
                   f"with {len(unsigned_drafts)} unsigned draft(s); "
                   "reviewer may be wedged")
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
                pending_rows = [row for row in rows if isinstance(row, dict)
                                and row.get("status")
                                == "pending_independent_material"]
                pending = len(pending_rows)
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
                    if pending:
                        covered = set(data.get("requests") or [])
                        mismatch = [
                            str(row.get("id", ""))[:8]
                            for row in pending_rows
                            if row.get("id") not in covered
                            or row.get("identity") != data.get("identity")]
                        if data.get("format") != "eva-daily-wire-exposure/1" \
                                or not isinstance(data.get("calls"), int) \
                                or data.get("calls", 0) < 1 or mismatch:
                            report(False, "exposure matches pending requests",
                                   f"format={data.get('format')} "
                                   f"calls={data.get('calls')} "
                                   f"uncovered={mismatch}")
            except (OSError, ValueError):
                report(False, "profile evaluation-exposure.json parses")
        elif pending:
            report(False, "exposure complete",
                   f"evaluation-exposure.json missing pending={pending}")
        else:
            info("no evaluation-exposure.json yet (no pending requests)")
        # Per pending request: authorization drift that actually blocks
        # it, invalid inbox evidence, and stale held notices fail here
        # instead of looking like an ordinary wait.
        for row in pending_rows:
            ident = str(row.get("id") or "")
            if policy_obj is not None:
                reason = supply_reason(row, policies=[policy_obj])
                if reason.startswith("supply_authorization_missing_"):
                    report(False, "pending request authorized",
                           f"{ident[:8]} {reason}")
            evidence = root / "inbox" / (ident + ".evidence.json")
            if evidence.exists():
                problem = None
                try:
                    bundle = json.loads(evidence.read_text(encoding="utf8"))
                    manifest = bundle["manifest"]
                    expires = datetime.fromisoformat(manifest["expires"])
                    if manifest.get("request") != ident \
                            or manifest.get("identity") != row.get("identity"):
                        problem = "binding mismatch"
                    elif expires <= datetime.now(timezone.utc):
                        problem = f"expired {manifest['expires']}"
                    elif pubs.get("issuer"):
                        Ed25519PublicKey.from_public_bytes(
                            bytes.fromhex(pubs["issuer"])).verify(
                            bytes.fromhex(bundle["signature"]),
                            canonical(manifest).encode())
                except InvalidSignature:
                    problem = "signature invalid"
                except (OSError, ValueError, KeyError, TypeError,
                        AttributeError) as exc:
                    problem = "unreadable " + type(exc).__name__
                if problem:
                    report(False, "inbox evidence valid",
                           f"{ident[:8]} {problem}")
            notice_path = root / "inbox" / (ident + ".supply.json")
            if notice_path.exists() and policy_obj is not None:
                try:
                    notice = json.loads(
                        notice_path.read_text(encoding="utf8"))["notice"]
                    reason = supply_reason(row, policies=[policy_obj])
                    if reason != notice.get("reason"):
                        report(False, "inbox supply notice current",
                               f"{ident[:8]} notice={notice.get('reason')} "
                               f"current={reason}")
                except (OSError, ValueError, KeyError, TypeError,
                        AttributeError):
                    report(False, "inbox supply notice current",
                           ident[:8] + " unreadable")
        if pending:
            if not holder:
                report(False, "supply resident holder",
                       f"absent with {pending} pending request(s); "
                       "start the supply resident")
            elif holder.get("stamp") != current_stamp:
                report(False, "supply resident code stamp",
                       f"holder pid={holder.get('pid')} "
                       f"stamp={holder.get('stamp')} "
                       f"current_stamp={current_stamp}")
            elif (_age_seconds(holder.get("heartbeat_at"))
                  or 0) > RESIDENT_STALE_SECONDS:
                report(False, "supply resident heartbeat fresh",
                       f"holder pid={holder.get('pid')} "
                       f"heartbeat_at={holder.get('heartbeat_at')} "
                       f"with {pending} pending request(s); "
                       "resident may be wedged")
        status = profile / "daily-status.json"
        if status.exists():
            try:
                data = json.loads(status.read_text(encoding="utf8"))
                evaluation = data.get("evaluation") or {}
                info("eva stage", f"{data.get('stage')} "
                                  f"inbox_enabled={evaluation.get('inbox_enabled')}")
                ingress = evaluation.get("ingress") or {}
                if ingress.get("status") in ("rejected_or_unavailable",
                                             "unavailable"):
                    detail = (f"status={ingress.get('status')} "
                              f"reason={ingress.get('reason')} "
                              f"file={ingress.get('file')} "
                              f"at={ingress.get('at')}")
                    if pending:
                        report(False, "evaluation ingress", detail)
                    else:
                        info("evaluation ingress last failure", detail)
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
