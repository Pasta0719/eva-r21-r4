"""Optional evaluator-owned supply from an already approved independent pool."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import time

from cryptography.hazmat.primitives.serialization import load_pem_private_key
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from eva.cognition.independent_material import SPLITS
from eva.cognition.daily_wire_exposure import CHECK, FORMAT, literal, typed_atoms
from eva.kernel import canonical, digest
from eva.learning import Task, input_signature
from eva.perception.example_manifest import parse_table, unique
from eva.research.public_lane import publish


def bounded_json(path, limit):
    with path.open("rb") as stream:
        payload = stream.read(limit + 1)
    if len(payload) > limit:
        raise ValueError("approved_item_too_large")
    return json.loads(payload, object_pairs_hook=unique), hashlib.sha256(payload).hexdigest()


STANDING_SCOPE = "standing-domain/1"
LEGACY_SCOPE = "typed-total-function/1"


def domain_references(policy):
    """Semantic kinds a generated-domain policy authorizes, in policy order.

    A standing-domain/1 policy names meaning kinds (``references``, or a
    single ``reference``); it never enumerates research source IDs or the
    learner's free-text operation wording, so an unknown source or a new
    phrasing of the same meaning still matches.  Legacy policies keep their
    single reference plus the enumerated checks in matching_reference().
    """
    refs = policy.get("references")
    if refs is None:
        refs = [policy.get("reference")]
    if (not isinstance(refs, list) or not refs or len(refs) > 64
            or any(not isinstance(ref, str) for ref in refs)):
        return []
    return list(dict.fromkeys(refs))


def matching_reference(policy, row):
    """The one authorized semantic kind this request falls under, or None.

    Acceptance stays exact: the (criterion, input_type, output_type) triple
    must equal a pre-approved reference triple, the operation must be stated,
    and every cited source must be a well-formed source ID (existence in the
    learner's store is checked learner-side before the request is made and
    again before material is accepted).  Only the legacy scope additionally
    requires the operation wording and source IDs to have been enumerated in
    advance.
    """
    from daily_material_author import REFERENCES, HEX
    try:
        task = row["task"]
        sources = row["sources"]
        if (not isinstance(task.get("operation"), str) or not task["operation"].strip()
                or len(task["operation"]) > 500
                or not isinstance(sources, list) or not sources
                or any(not isinstance(h, str) or not HEX.fullmatch(h) for h in sources)):
            return None
        triple = (task["criterion"], task["input_type"], task["output_type"])
        matches = [ref for ref in domain_references(policy)
                   if REFERENCES.get(ref) == triple]
        if len(matches) != 1:
            return None
        if policy.get("scope") == LEGACY_SCOPE:
            if (task["operation"] not in policy.get("operations", [])
                    or not set(sources) <= set(policy.get("approved_sources", []))):
                return None
        elif policy.get("scope") != STANDING_SCOPE:
            return None
        return matches[0]
    except (KeyError, TypeError, AttributeError):
        return None


def generate_domain(policy,row,root,tmp):
    """A standing domain is a signed scope for semantics, never an individual dataset."""
    from daily_material_author import REFERENCES,HEX,exact
    from eva.cognition.daily_wire_exposure import typed_atoms
    import hmac
    task=row["task"]
    ref=matching_reference(policy,row)
    if ref is None:
        return None
    criterion,source,target=REFERENCES[ref]
    if (policy["metric"]!="existing-protected-lab/1" or policy["generation"]!="bounded-disjoint/1"
        or policy["exposure_inventory"]!="stopped-wire/1" or not policy["basis"].strip()
        or policy["scope"] not in (STANDING_SCOPE,LEGACY_SCOPE)
        or (policy["scope"]==LEGACY_SCOPE and not isinstance(policy.get("operations"),list))):
        raise PermissionError("unsupported_method_authority")
    # Three separately enrolled entropy sources. No learner answer, program, model
    # or material file participates in computing labels.
    salts=set()
    origins=set()
    records={}
    atoms=set()
    splits=(*SPLITS,"comparison") if "comparison" in policy["banks"] else SPLITS
    for split in splits:
        bank,_=exact(root,policy["banks"][split])
        key=bytes.fromhex(bank["seed"])
        origin=bank["origin"].strip().casefold()
        if (bank["split"]!=split or len(key)!=32 or key in salts or key==bytes(32)
            or not 8<=len(origin)<=170 or origin in origins):raise ValueError("bank_separation")
        salts.add(key)
        origins.add(origin)
        def stream():
            for i in range(4096):
                yield int.from_bytes(hmac.digest(key,canonical(["bounded-disjoint/1",ref,row["id"],split,i]).encode(),"sha256"),"big")
        numbers=stream()
        def token(n):
            return ("Z" if n%2 else "z")+format(next(numbers),"x")[:6+n%17]
        def number(i):
            return (10000+next(numbers)%90000)*(-1 if i%2 else 1)
        values=[]
        for i in range(8):
            for _ in range(128):
                n=2+i%6
                if source=="num":v=number(i)
                elif source=="nums":v=[number(i+j) for j in range(n)]
                elif source=="texts":v=[token(i+j) for j in range(n)]
                elif source=="graph":v={"root":[token(i+j) for j in range(n)]}
                elif source=="text":
                    v=token(i)
                    if ref!="ascii-identifier-length/1":v=" "*(i%3)+v+" "*((i+1)%3)
                else:raise ValueError("unsupported_generated_input")
                seen=typed_atoms(v)
                if not atoms&seen:
                    atoms.update(seen)
                    values.append(v)
                    break
            else:raise ValueError("input_generation_exhausted")
        record=dict(format="eva-daily-evaluator-records/1",origin=origin,inputs=values,split=split)
        path=tmp/("generated-"+split+".json")
        with path.open("xb") as f:f.write(canonical(record).encode())
        records[split]=dict(file=path.name,sha256=digest(record))
    return dict(format="eva-daily-material-author-policy/1",reference=ref,criterion=criterion,
                input_type=source,output_type=target,dataset=task["dataset"],context=policy["context"],
                research_sources=row["sources"],records=records,exposure_inventory="stopped-wire/1")


def collection(root):
    catalogue, _ = bounded_json(root / "catalogue.json", 200_000)
    for name, expected in sorted(catalogue["approved_files"].items())[:256]:
        if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*[.]dataset[.]json", name):
            raise ValueError("invalid_catalogue_filename")
        path = root / name
        if path.resolve().parent != root:
            raise ValueError("catalogue_file_outside_root")
        candidate, actual = bounded_json(path, 120_000)
        if actual != expected or candidate.get("non_exposure_attested") is not True:
            raise ValueError("approved_item_hash_or_attestation")
        spec, seen = validate_material(candidate, actual)
        yield actual, candidate, spec, seen


def validate_material(candidate, actual):
    material = candidate["material"]
    parsed = {key: parse_table(canonical(material[key])) for key in SPLITS}
    if any(not rows or rows[1] != key for key, rows in parsed.items()):
        raise ValueError("invalid_approved_split")
    spec = parsed["training"][0]
    if any(row[0] != spec for row in parsed.values()):
        raise ValueError("approved_schema_mismatch")
    Task(actual, spec["criterion"], spec["input_type"], spec["output_type"],
         parsed["training"][2], parsed["holdout"][2]).validate()
    seen = [digest(input_signature(row[0])) for content in parsed.values() for row in content[2]]
    if comparison := candidate.get("comparison"):
        separate = parse_table(canonical(comparison["data"]))
        if not separate or separate[:2] != (spec, "holdout") or len(separate[2]) < 4:
            raise ValueError("comparison_material_invalid")
        seen.extend(digest(input_signature(row[0])) for row in separate[2])
    if len(set(seen)) != len(seen):
        raise ValueError("approved_splits_overlap")
    return spec, seen


def reviewed_material(root, reviewer, row):
    """Read one request-bound attestation from the independent reviewer."""
    path = root / (row["id"] + ".review.json")
    try:
        if path.is_symlink() or path.resolve().parent != root:
            return None
        envelope, _ = bounded_json(path, 135_000)
        if set(envelope) != {"approval", "signature", "draft"}:
            return None
        approval, draft = envelope["approval"], envelope["draft"]
        actual = hashlib.sha256(canonical(draft).encode()).hexdigest()
        if approval != {
            "format": "eva-daily-reviewed-material/1",
            "request": row["id"],
            "identity": row["identity"],
            "candidate_sha256": actual,
            "decision": "approve_independent_material",
        } or draft.get("non_exposure_attested") is not False or draft.get("exposure_check") != CHECK:
            return None
        if (draft["research_anchors"] != row["sources"] or
                not re.fullmatch(r"[0-9a-f]{128}", envelope["signature"])):
            return None
        reviewer.verify(bytes.fromhex(envelope["signature"]), canonical(approval).encode())
        item = {**draft, "non_exposure_attested": True}
        spec, seen = validate_material(item, actual)
        return actual, item, spec, seen
    except (OSError, ValueError, KeyError, TypeError, AttributeError, InvalidSignature):
        return None


OUTSIDE_TRIPLE = "criterion_triple_outside_approved_references"
SUPPLY_NOTICE_FORMAT = "eva-independent-supply-notice/1"


def supply_reason(row, compatible=False, unavailable_exposure=False):
    """Why this request cannot be supplied right now, as a stable code.

    A triple outside the pre-approved references is a definitive
    non-acceptance for generated supply, not a transient shortage; the
    learner is told so (signed notice) and holds the request instead of
    waiting indefinitely.  Material arriving later can still revive it.
    """
    from daily_material_author import REFERENCES
    task = row.get("task") or {}
    if (task.get("criterion"), task.get("input_type"), task.get("output_type")) \
            not in set(REFERENCES.values()):
        return OUTSIDE_TRIPLE
    if unavailable_exposure:
        return "evaluation_wire_unavailable_or_overlap"
    if compatible:
        return "approved_material_consumed"
    return "no_approved_match"


def generated_draft(row, domains, exposure_path, draft_dir):
    """Author one unsigned generated-domain draft for the separate reviewer.

    The issuer never attests its own generated material: the draft goes to a
    reviewer-owned directory and only a reviewer-signed envelope in
    reviewed_dir can turn it into issued material on a later emit() pass.
    Returns a reason code, or None when no domain covers this request.
    """
    import tempfile
    seen_refs = set()
    for policy, records_root in domains:
        ref = matching_reference(policy, row)
        if ref is None or ref in seen_refs:
            continue
        seen_refs.add(ref)
        try:
            exposure, _ = bounded_json(exposure_path, 650_000)
            if (exposure.get("format") != FORMAT or exposure["identity"] != row["identity"]
                    or row["id"] not in exposure["requests"]
                    or type(exposure["calls"]) is not int or exposure["calls"] < 1):
                return "evaluation_wire_unavailable_or_overlap"
            with tempfile.TemporaryDirectory() as scratch:
                tmp = Path(scratch)
                resolved = generate_domain(policy, row, records_root, tmp)
                if resolved is None:
                    continue
                (tmp / "snapshot.json").write_text(canonical(exposure), encoding="utf8")
                resolved["exposure_inventory"] = dict(
                    file="snapshot.json", sha256=digest(exposure), kind=FORMAT)
                path = tmp / "resolved.json"
                path.write_text(canonical(resolved), encoding="utf8")
                from daily_training_supply import propose
                item, receipt = propose(row, tmp, path, digest(resolved))
            draft_dir.mkdir(parents=True, exist_ok=True)
            publish(draft_dir / (row["id"] + ".draft.json"), {
                "format": "eva-daily-generated-draft/1", "request": row["id"],
                "identity": row["identity"], "reference": ref,
                "candidate_sha256": receipt["candidate_sha256"],
                "draft": item, "receipt": receipt})
            return "generated_draft_awaiting_review"
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            return str(exc) if type(exc) is ValueError and str(exc) in {
                "input_overlap_or_exposure", "bank_separation",
                "input_generation_exhausted", "method_input_type"} \
                else "generated_domain_unavailable"
    return None


def publish_supply_notice(inbox, private, row, reason):
    """Signed non-acceptance notice; carries no material and no answers."""
    path = inbox / (row["id"] + ".supply.json")
    try:
        existing, _ = bounded_json(path, 32_000)
        notice = existing.get("notice") or {}
        if (notice.get("request") == row["id"] and notice.get("reason") == reason
                and notice.get("identity") == row["identity"]):
            return
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    notice = {"format": SUPPLY_NOTICE_FORMAT, "request": row["id"],
              "identity": row["identity"], "state": "held", "reason": reason,
              "at": datetime.now(timezone.utc).isoformat()}
    publish(path, {"notice": notice,
                   "signature": private.sign(canonical(notice).encode()).hex()})


def emit(requests, pool, inbox, ledger, private, *, review_queue=None, reviewed_dir=None, reviewer=None,
         generated_domains=(), draft_dir=None):
    ready, _ = bounded_json(requests, 650_000)
    if ready.get("format") != "eva-evaluation-requests/1":
        raise ValueError("unknown_request_catalogue")
    candidates = list(collection(pool))
    def permits_wire(item, row):
        if "exposure_check" not in item:
            return True  # Existing independently attested, externally supplied material.
        if item["exposure_check"] != CHECK:
            return False
        try:
            actual, _ = bounded_json(requests.parent / "evaluation-exposure.json", 650_000)
            if (actual.get("format") != FORMAT or actual["identity"] != row["identity"] or
                    row["id"] not in actual["requests"] or actual["calls"] < 1):
                return False
            fields = set(actual["literal_fields"])
            seen = set(actual["seen"])
            material = item["material"]
            protected = [*material["holdout"]["rows"], *material["replay"]["rows"]]
            if "comparison" in item:
                protected.extend(item["comparison"]["data"]["rows"])
            for pair in protected:
                value = pair[0]
                if digest(input_signature(value)) in seen:
                    return False
                if isinstance(value, str):
                    if literal(value) in fields:
                        return False
                elif (actual.get("typed_capture") != "bounded-atoms/1"
                        or typed_atoms(value) & fields):
                    # Non-text inputs need the typed-atom capture; without it
                    # exposure cannot be ruled out and supply must not issue.
                    return False
            return True
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return False
    new = waiting = 0
    unresolved = {}
    for row in ready["requests"][:48]:
        ident = row["id"]
        if not isinstance(ident, str) or len(ident) != 64 or any(ch not in "0123456789abcdef" for ch in ident):
            continue
        if row.get("status") != "pending_independent_material" or row.get("resume_when") == "protected_assessment":
            continue
        with ledger:
            saved = ledger.execute("SELECT payload FROM issuance WHERE request=?", (ident,)).fetchone()
            if saved:
                bundle = json.loads(saved[0])
            else:
                bundle = None
                compatible = False
                unavailable_exposure = False
                approved = reviewed_material(reviewed_dir, reviewer, row) if reviewed_dir is not None else None
                available = [approved, *candidates] if approved is not None else candidates
                for allowed, item, spec, fingerprints in available:
                    if (not set(row["sources"]).intersection(item["research_anchors"]) or
                            any(row["task"][key] != spec[key] for key in ("dataset", "criterion", "input_type", "output_type"))):
                        continue
                    compatible = True
                    if not permits_wire(item, row):
                        unavailable_exposure = True
                        continue
                    if ledger.execute("SELECT 1 FROM issuance WHERE item=?", (allowed,)).fetchone() or any(
                            ledger.execute("SELECT 1 FROM reserved WHERE input=?", (f,)).fetchone() for f in fingerprints):
                        continue
                    manifest = {"format": "eva-independent-daily/1", "request": ident, "identity": row["identity"],
                        "research_sources": row["sources"], "expires": (datetime.now(timezone.utc) + timedelta(days=2)).isoformat(),
                        **{key: item[key] for key in ("non_exposure_attested", "provenance", "material")},
                        **({"comparison": item["comparison"]} if "comparison" in item else {}),
                        **({"exposure_check": item["exposure_check"]} if "exposure_check" in item else {})}
                    bundle = {"manifest": manifest, "signature": private.sign(canonical(manifest).encode()).hex()}
                    ledger.execute("INSERT INTO issuance VALUES(?,?,?)", (ident, allowed, canonical(bundle)))
                    ledger.executemany("INSERT INTO reserved VALUES(?)", ((f,) for f in fingerprints))
                    new += 1
                    break
                if bundle is None:
                    waiting += 1
                    reason = supply_reason(row, compatible, unavailable_exposure)
                    if reason == OUTSIDE_TRIPLE:
                        # Definitive non-acceptance is recorded back to the
                        # learner, signed, so it holds instead of waiting.
                        publish_supply_notice(inbox, private, row, reason)
                    elif draft_dir is not None and generated_domains:
                        drafted = generated_draft(
                            row, generated_domains,
                            requests.parent / "evaluation-exposure.json", draft_dir)
                        if drafted:
                            reason = drafted
                    if review_queue is not None:
                        # Only proposal metadata; this file conveys no approval or evaluation answers.
                        unresolved[ident] = {"request": ident, "identity": row["identity"],
                            "research_sources": row["sources"],
                            "task": {key: row["task"][key] for key in ("dataset", "criterion", "input_type", "output_type")},
                            "state": "requires_independent_review",
                            "reason": reason}
                    continue
        path = inbox / (ident + ".evidence.json")
        if path.exists():
            if bounded_json(path, 120_000)[0] != bundle:
                raise ValueError("issued_bundle_replaced")
        else:
            publish(path, bundle)
    if review_queue is not None:
        publish(review_queue, {"format": "eva-independent-daily-review-queue/1",
                               "requests": list(unresolved.values())})
    return {"new_issuance": new, "waiting_for_qualified_material": waiting}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("requests", "pool", "inbox", "ledger", "private-key"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--review-queue", type=Path,
                        help="Evaluator-only JSON file for currently unmatched requests")
    parser.add_argument("--reviewed-dir", type=Path, help="Reviewer-owned directory with signed draft approvals")
    parser.add_argument("--reviewer-public-key", help="Pinned separate reviewer Ed25519 public key, as hex")
    parser.add_argument("--generated-domain", type=Path, action="append", default=[],
                        help="Standing generated-domain policy JSON (repeatable); "
                             "its banks are read from --domain-records")
    parser.add_argument("--domain-records", type=Path,
                        help="Evaluator-only directory holding generated-domain bank records")
    parser.add_argument("--draft-dir", type=Path,
                        help="Reviewer-owned directory receiving unsigned generated drafts")
    args = parser.parse_args()
    if (args.reviewed_dir is None) != (args.reviewer_public_key is None):
        parser.error("--reviewed-dir and --reviewer-public-key must be specified together")
    if bool(args.generated_domain) != (args.domain_records is not None and args.draft_dir is not None):
        parser.error("--generated-domain requires --domain-records and --draft-dir together")
    key, inbox, requests, pool, ledger_path = (item.resolve() for item in
        (args.private_key, args.inbox, args.requests, args.pool, args.ledger))
    if any(item.is_relative_to(inbox) for item in (key, ledger_path, pool)):
        raise SystemExit("Keep evaluator credentials, ledger and pool outside the learner's inbox.")
    queue = args.review_queue.resolve() if args.review_queue else None
    if queue is not None and (
        queue.suffix != ".json" or queue.parent != ledger_path.parent
        or queue.is_relative_to(inbox) or queue.is_relative_to(requests.parent)
        or queue in {key, ledger_path, requests, (pool / "catalogue.json").resolve()}
        or queue.name.endswith(".dataset.json")
    ):
        raise SystemExit("Keep the review queue beside the evaluator ledger and outside learner directories.")
    private = load_pem_private_key(key.read_bytes(), password=None)
    if not isinstance(private, Ed25519PrivateKey):
        raise SystemExit("An externally provisioned evaluator Ed25519 key is required.")
    reviewed = reviewer = None
    if args.reviewed_dir is not None:
        reviewed = args.reviewed_dir.resolve(strict=True)
        if (not reviewed.is_dir() or reviewed.is_relative_to(requests.parent)
                or reviewed.is_relative_to(inbox) or inbox.is_relative_to(reviewed)
                or requests.parent.is_relative_to(reviewed)):
            parser.error("Keep signed drafts in a separate reviewer-only directory")
        if not re.fullmatch(r"[0-9a-f]{64}", args.reviewer_public_key):
            parser.error("Reviewer key must be 64 lower-case hex digits")
        public_raw = bytes.fromhex(args.reviewer_public_key)
        if public_raw == private.public_key().public_bytes_raw():
            parser.error("Reviewer and issuer keys must be different")
        reviewer = Ed25519PublicKey.from_public_bytes(public_raw)
    domains = ()
    draft_dir = None
    if args.generated_domain:
        records = args.domain_records.resolve(strict=True)
        draft_dir = args.draft_dir.resolve()
        if (not records.is_dir() or records.is_relative_to(inbox)
                or records.is_relative_to(requests.parent)
                or draft_dir.is_relative_to(inbox)
                or draft_dir.is_relative_to(requests.parent)
                or draft_dir == records):
            parser.error("Keep domain banks and generated drafts outside learner directories")
        draft_dir.mkdir(parents=True, exist_ok=True)
        loaded = []
        for policy_path in args.generated_domain:
            policy, _ = bounded_json(policy_path.resolve(strict=True), 32_000)
            if policy.get("format") != "eva-generated-domain/1" or not domain_references(policy):
                parser.error("Generated-domain policy must name authorized semantic kinds")
            loaded.append((policy, records))
        domains = tuple(loaded)
    with sqlite3.connect(ledger_path) as ledger:
        ledger.executescript("CREATE TABLE IF NOT EXISTS issuance(request TEXT PRIMARY KEY,item TEXT UNIQUE,payload TEXT);"
                             "CREATE TABLE IF NOT EXISTS reserved(input TEXT PRIMARY KEY);")
        while True:
            if requests.is_file():
                print(json.dumps(emit(requests, pool, inbox, ledger, private, review_queue=queue,
                                      reviewed_dir=reviewed, reviewer=reviewer,
                                      generated_domains=domains, draft_dir=draft_dir)), flush=True)
            if not args.watch:
                return
            time.sleep(30)


if __name__ == "__main__":
    main()
