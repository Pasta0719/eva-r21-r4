"""Issuer-side delivery only. No evaluator reservation, verdict or adoption authority."""
import argparse
import json
import re
import sqlite3
import time
from pathlib import Path
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey, Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import load_pem_private_key
from daily_evaluation_supply import (
    bounded_json, reviewed_material, stable_failure_code)
from daily_material_author import FIELDS, HEX, RECORD, prepare
from eva.cognition.daily_training_nomination import DOMAIN, decode
from eva.cognition.daily_wire_exposure import FORMAT, MAX_TOKENS, literal
from eva.kernel import canonical, digest
from eva.learning import input_signature
from eva.research.public_lane import publish


def _offer_unusable(offer, now):
    """True when a stored offer can never be accepted as-is: already
    expired, or issued before the one-day bound with a longer expiry
    (the receiver rejects expires > issued + 86400 outright, so waiting
    for a seven-day offer to expire would seal the request for days).
    Such an offer is re-issued immediately, for the same material."""
    if not isinstance(offer, dict):
        return True
    issued, expires = offer.get("issued"), offer.get("expires")
    if type(issued) is not int or type(expires) is not int \
            or expires <= now:
        return True
    return expires > issued + 86400


def formal_triple(row):
    """((criterion, input_type, output_type), reference) or None.

    The formal semantic kind is re-derived here, independent-side,
    from the original wording (``criterion_original`` when carried,
    else the criterion wording) and the operation wording -- never
    trusted from the learner's stated canonical string.  Material and
    request are then bound by this formal triple, so a paraphrase, an
    authored spec, or a general/research wording is not discarded for
    failing to match the material schema field-for-field, and the
    family's types replace the proposal's declared types.  A stated
    criterion that is a different formal kind than the one the
    original wording re-derives to does not bind.
    """
    try:
        task = row["task"]
        stated = task.get("criterion")
        original = task.get("criterion_original") or stated
        operation = task.get("operation")
        source, target = task.get("input_type"), task.get("output_type")
        from daily_evaluation_supply import _derive_canonical
        derived, _paraphrased = _derive_canonical(
            original, operation, source, target)
        if derived is None and stated != original:
            derived, _paraphrased = _derive_canonical(
                stated, operation, source, target)
            original = stated
        if derived is None:
            return None
        from eva.cognition.criterion_general import (
            general_triple, is_general)
        from eva.cognition.criterion_research import (
            is_research, research_triple)
        from eva.cognition.criterion_spec import is_spec, spec_triple
        triple = None
        if is_general(derived):
            triple = general_triple(derived)
        elif is_research(derived):
            triple = research_triple(derived)
        elif is_spec(derived):
            triple = spec_triple(derived)
        if triple is None:
            triple = (derived, source, target)
        if stated not in (triple[0], derived, original):
            return None
        return triple, derived
    except (KeyError, TypeError, AttributeError):
        return None


def _request_task(row):
    """Request task bound by the formal triple, original wording kept."""
    formal = formal_triple(row)
    if formal is None:
        raise ValueError("criterion_triple_outside_approved_references")
    (criterion, source, target), _reference = formal
    task = row["task"]
    original = task.get("criterion_original") or task.get("criterion")
    return {"dataset": task["dataset"], "criterion": criterion,
            "input_type": source, "output_type": target,
            **({"operation": task["operation"]}
               if task.get("operation") else {}),
            **({"criterion_original": original}
               if original and original != criterion else {})}


def _publish_supply_notice(inbox, issuer, row, reason):
    """Signed reason code back to the learner; no material/answers."""
    try:
        from eva.cognition.independent_material import (
            NOTICE_REASONS, SUPPLY_NOTICE_FORMAT)
        # A suffixed stable code (unsupported_reference_form:...)
        # notices under its base code, with the full code as detail.
        detail = None
        if reason not in NOTICE_REASONS:
            base = str(reason).split(":", 1)[0]
            if base not in NOTICE_REASONS:
                return
            detail, reason = str(reason)[:300], base
        path = inbox / (row["id"] + ".supply.json")
        if path.is_symlink():
            return
        try:
            existing, _ = bounded_json(path, 32_000)
            notice = existing.get("notice") or {}
            if (notice.get("request") == row["id"]
                    and notice.get("reason") == reason
                    and notice.get("identity") == row["identity"]):
                return
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
        notice = {"format": SUPPLY_NOTICE_FORMAT, "request": row["id"],
                  "identity": row["identity"], "state": "held",
                  "reason": reason,
                  **({"detail": detail} if detail else {}),
                  "at": time.strftime("%Y-%m-%dT%H:%M:%S+00:00",
                                      time.gmtime())}
        publish(path, {"notice": notice,
                       "signature": issuer.sign(
                           canonical(notice).encode()).hex()})
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass


def _withdraw_supply_notice(inbox, ident):
    try:
        path = inbox / (ident + ".supply.json")
        if path.exists() and not path.is_symlink():
            path.unlink()
    except OSError:
        pass


def screened(row, exposure, approved):
    if not approved:
        return False
    _,item,spec,_=approved
    formal=formal_triple(row)
    if formal is None:
        return False
    triple,_reference=formal
    if spec["dataset"]!=row["task"]["dataset"] or (
            spec["criterion"],spec["input_type"],spec["output_type"])!=triple:
        return False
    origins=item["provenance"]
    names=[origins[k].strip().casefold() for k in ("training","holdout","replay")]
    if len(set(names))!=3 or any(not 8<=len(n)<=230 for n in names):
        return False
    if (exposure.get("format")!=FORMAT or exposure["identity"]!=row["identity"]
        or row["id"] not in exposure["requests"] or type(exposure["calls"])!=int
        or exposure["calls"]<1 or not HEX.fullmatch(exposure["head"])
        or not 1<=len(exposure["literal_fields"])<=MAX_TOKENS
        or not all(HEX.fullmatch(h) for h in exposure["literal_fields"]+exposure["seen"])):
        return False
    if "comparison" in item:
        return False
    private=[v[0] for k in ("holdout","replay") for v in item["material"][k]["rows"]]
    public=[v[0] for v in item["material"]["training"]["rows"]]
    if spec["input_type"]!="text":
        if exposure.get("typed_capture")!="bounded-atoms/1":return False
        from eva.cognition.daily_wire_exposure import typed_atoms
        fields=set(exposure["literal_fields"])
        for v in public:fields.update(typed_atoms(v))
        for v in private:
            atoms=typed_atoms(v)
            if fields & atoms or digest(input_signature(v)) in exposure["seen"]:return False
            fields.update(atoms)
        return True
    if not all(type(v)==str and RECORD.fullmatch(v) for v in private+public):
        return False
    fields=set(exposure["literal_fields"])|{literal(v) for v in public}
    return all(literal(v) not in fields and digest(input_signature(v)) not in exposure["seen"] for v in private)



def propose(row,records,policy,pin):
    request={"request":row["id"],"identity":row["identity"],"research_sources":row["sources"],
        **({"signal_anchor":row["signal_anchor"]} if row.get("signal_anchor") else {}),
        "task":_request_task(row),
        "state":"requires_independent_review"}
    return prepare(records,policy,pin,request)


def supply(requests,reviewed,inbox,db,issuer,reviewer,*,workspace=None,policies=()):
    if issuer.public_key().public_bytes_raw()==reviewer.public_bytes_raw():
        raise ValueError("separate_reviewer_required")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS delivery(id TEXT PRIMARY KEY,scope TEXT,material TEXT UNIQUE,body TEXT);
        CREATE TABLE IF NOT EXISTS used_input(hash TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS pending(id TEXT PRIMARY KEY,scope TEXT,reason TEXT);
        CREATE TABLE IF NOT EXISTS reissue(id TEXT PRIMARY KEY,count INTEGER);
    """)
    data,_=bounded_json(requests,650000)
    if data.get("format")!="eva-evaluation-requests/1":
        raise ValueError("wrong_request_format")
    try:
        exposure,_=bounded_json(requests.parent/"evaluation-exposure.json",650000)
    except (OSError,ValueError):
        exposure={}
    result={}
    for row in data["requests"]:
        if (not isinstance(row,dict) or row.get("status")!="pending_independent_material"
            or row.get("resume_when")!="protected_assessment" or row.get("required")!=["training"]):
            continue
        ident=row.get("id")
        if not isinstance(ident,str) or not HEX.fullmatch(ident):
            continue
        scope=digest(row)
        # Record definitive non-acceptance distinctly from a transient
        # shortage of reviewed material, so the pending ledger shows why.
        # The kind is re-derived from the original wording: a formal
        # general/research/spec task is supplyable even though its
        # stated criterion is the formal wording, not the reference id.
        reason=("criterion_triple_outside_approved_references"
                if formal_triple(row) is None else "review_required")
        try:
            if (not row["sources"] or not all(HEX.fullmatch(k) for k in row["sources"])
                or ident!=digest([row["session"],row["task"],row["sources"],"protected_training/1"])):
                raise ValueError("invalid_request")
            approved=reviewed_material(reviewed,reviewer,row)
            if not approved and workspace:
                queue={"request":ident,"identity":row["identity"],"research_sources":row["sources"],
                       "task":_request_task(row),
        "state":"requires_independent_review"}
                pending=workspace/(ident+".queue.json")
                if not pending.exists():
                    publish(pending,{"format":"eva-independent-daily-review-queue/1","requests":[queue]})
                for policy,pin in policies:
                    draft=workspace/(ident+"-"+pin+".unsigned.json")
                    if draft.exists():
                        continue
                    try:
                        item,receipt=propose(row,policy.parent,policy,pin)
                    except (KeyError,TypeError,ValueError,OSError,AttributeError):
                        continue
                    publish(draft,{"draft":item,"receipt":receipt})
            if not screened(row,exposure,approved):
                raise ValueError("insufficient_evidence")
            material,item,spec,fingerprints=approved
            now=int(time.time())
            reason="reserved_or_changed"
            with db:
                db.execute("BEGIN IMMEDIATE")
                old=db.execute("SELECT scope,material,body FROM delivery WHERE id=?",(ident,)).fetchone()
                if old and old[:2]!=(scope,material):
                    raise ValueError("changed")
                payload=json.loads(old[2]) if old else None
                if payload is not None and _offer_unusable(
                        payload.get("offer")
                        if isinstance(payload, dict) else None, now):
                    # The receiver accepts at most a one-day offer, so an
                    # expired or pre-update long-expiry offer is
                    # re-issued for the same request, owner, sources and
                    # reviewed training material -- never new material
                    # under an old reservation -- a bounded number of
                    # times.  Training inputs stay reserved exactly once
                    # in used_input.
                    row_count=db.execute(
                        "SELECT count FROM reissue WHERE id=?",
                        (ident,)).fetchone()
                    count=row_count[0] if row_count else 0
                    if count>=7:
                        reason="expired_requires_new_review_and_request"
                        raise ValueError(reason)
                    db.execute(
                        "INSERT INTO reissue VALUES(?,1) ON CONFLICT(id) "
                        "DO UPDATE SET count=count+1",(ident,))
                    payload=None
                if payload is None:
                    body=dict(format="eva-daily-training-offer/1",request=ident,owner=row["identity"],
                              sources=row["sources"],issued=now,expires=now+86400,training=item["material"]["training"])
                    payload={"offer":body,"signature":issuer.sign(DOMAIN+canonical(body).encode()).hex()}
                    if not old:
                        db.executemany("INSERT INTO used_input VALUES(?)",[(f,) for f in fingerprints])
                        db.execute("INSERT INTO delivery VALUES(?,?,?,?)",(ident,scope,material,canonical(payload)))
                    else:
                        db.execute("UPDATE delivery SET body=? WHERE id=?",
                                   (canonical(payload),ident))
                _formal=formal_triple(row)
                _decode_row=row if _formal is None else {**row,"task":{
                    **row["task"],"criterion":_formal[0][0],
                    "input_type":_formal[0][1],"output_type":_formal[0][2]}}
                decode(canonical(payload).encode(),issuer.public_key(),_decode_row,now)
                db.execute("DELETE FROM pending WHERE id=?",(ident,))
            path=inbox/(ident+".training.json")
            reason="destination_conflict"
            if path.is_symlink():
                raise ValueError("conflict")
            if path.exists() and bounded_json(path,52500)[0]!=payload:
                # Replacing our own expired or pre-update long-expiry
                # offer for this request is the reissue path; a
                # different live offer is a conflict.
                try:
                    existing,_=bounded_json(path,52500)
                    existing_offer=existing.get("offer") or {}
                    replaceable=(existing_offer.get("request")==ident
                                 and existing_offer.get("owner")==row["identity"]
                                 and _offer_unusable(existing_offer,now))
                except (OSError,ValueError,AttributeError):
                    replaceable=False
                if not replaceable:
                    raise ValueError("conflict")
                publish(path,payload)
            elif not path.exists():
                publish(path,payload)
            _withdraw_supply_notice(inbox,ident)
            result[ident]="delivered"
        except (ValueError,TypeError,AttributeError,KeyError,OSError,sqlite3.IntegrityError) as exc:
            # Name the actual gate when it is a stable code, instead of
            # the generic stage reason (destination_conflict and the
            # expiry bound keep their established codes).
            code=stable_failure_code(exc)
            if reason in ("review_required","reserved_or_changed"):
                reason=code
            with db:
                db.execute("""INSERT INTO pending VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET
                    scope=excluded.scope,reason=excluded.reason WHERE scope!=excluded.scope OR reason!=excluded.reason""",
                    (ident,scope,reason))
            _publish_supply_notice(inbox,issuer,row,reason)
            result[ident]=reason
    return result


def main():
    p=argparse.ArgumentParser()
    for k in ("requests","reviewed","inbox","ledger","issuer","reviewer"):
        p.add_argument("--"+k,required=True)
    p.add_argument("--policy",nargs=2,action="append",default=[],metavar=("FILE","SHA256"))
    p.add_argument("--watch",action="store_true")
    a=p.parse_args()
    req,root,inbox,ledger,key=[Path(x).resolve() for x in (a.requests,a.reviewed,a.inbox,a.ledger,a.issuer)]
    zones=[req.parent,root,inbox,ledger.parent]
    if (any(x.is_relative_to(y) or y.is_relative_to(x) for i,x in enumerate(zones) for y in zones[i+1:])
        or any(key.is_relative_to(x) for x in zones[:3]) or key==ledger or not HEX.fullmatch(a.reviewer)):
        p.error("separate issuer, reviewer, request and delivery directories required")
    policies=[(Path(f).resolve(strict=True),pin) for f,pin in a.policy]
    if any(not HEX.fullmatch(pin) or any(path.is_relative_to(zone) for zone in zones[:3]) for path,pin in policies):
        p.error("use independent evaluator policies and verified pins")
    issuer=load_pem_private_key(key.read_bytes(),password=None)
    if not isinstance(issuer,Ed25519PrivateKey):
        raise ValueError("wrong issuer type")
    reviewer=Ed25519PublicKey.from_public_bytes(bytes.fromhex(a.reviewer))
    with sqlite3.connect(ledger) as db:
        while True:
            if req.is_file():
                print(json.dumps(supply(req,root,inbox,db,issuer,reviewer,workspace=ledger.parent,policies=policies)),flush=True)
            if not a.watch:
                break
            time.sleep(10)

if __name__=="__main__":
    main()
