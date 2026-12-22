"""Fail-closed release-check helper. Evaluator receipts are inputs, not generated passes.

Only use evaluator-reviewed receipts from actual acceptance runs. Matching a
digest checks build association and integrity; it does not authenticate who
wrote a receipt or validate its underlying claims.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
from datetime import datetime

REQUIRED = tuple("ABCDEFGHIJ") + ("windows",)
LAUNCH = ("Start.bat", "Setup.ps1", "Update.ps1", "update_install.py", "pyproject.toml")


def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build_id(source):
    files = [source / x for x in LAUNCH] + sorted((source / "eva").rglob("*.py"))
    if not all(x.is_file() for x in files) or not any(p.parent != source for p in files):
        raise ValueError("incomplete candidate source")
    items = [(file.relative_to(source).as_posix(), hash_file(file)) for file in files]
    return hashlib.sha256(json.dumps(items, ensure_ascii=False, separators=(",",":")).encode()).hexdigest()


def check_live(path, candidate):
    rows = [
        json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    if len(rows) < 3 or rows[0].get("kind") != "start" or rows[-1].get("kind") != "end":
        return "continuous run has no settled start/end"
    first, last = rows[0], rows[-1]
    if first.get("mode") != "isolated_loopback_model" or not first.get("model"):
        return "no real model run"
    if first.get("build_id") != candidate or last.get("build_id") != candidate:
        return "continuous run is for a different or unspecified build"
    def time(x):
        stamp = datetime.fromisoformat(x["at"])
        if stamp.tzinfo is None:
            raise ValueError("timestamp lacks time zone")
        return stamp.timestamp()
    wall = [time(row) for row in rows]
    if any(a > b for a,b in zip(wall,wall[1:])) or wall[-1] - wall[0] < 3600:
        return "not 60 continuous minutes"
    if any(b-a > 150 for a,b in zip(wall,wall[1:])):
        return "missing coverage in continuous trace"
    seconds = last.get("seconds")
    if not isinstance(seconds, (float,int)) or not math.isfinite(seconds) or seconds < 3600:
        return "missing monotonic duration"
    if last.get("identity_preserved") is not True:
        return "identity preservation not verified"
    if last.get("chat", {}).get("ok", 0) <= 0 or last.get("think", {}).get("ok", 0) <= 0:
        return "no successful real chat/structured reasoning"
    if (last.get("chat", {}).get("error", 0) or last.get("think", {}).get("error", 0)
            or last.get("faults_sampled_last_500", 0)):
        return "one or more unaccepted live faults"
    points = [row.get("evaluation") for row in rows if row.get("kind")=="sample"]
    required_signals={"contributions_by_role","contributions_with_resolved_independent_evidence",
        "recent_learning_stages","learning_adopted_sample","recorded_skill_calls","policy_evaluations",
        "activity_sample","topic_top_share","named_topic_outcomes","pending_exact_count","oldest_pending_seconds"}
    if not points or any(not isinstance(point,dict) or not required_signals <= point.keys() for point in points):
        return "missing traces for cognition, learning, focus, skill use or queue"
    # This line does not assign quality from a traffic counter. Nonzero counters
    # show observation; semantic quality must have a separately reviewed receipt.
    return None


def verify(source, path):
    candidate = build_id(source)
    ledger=json.loads(path.read_text(encoding="utf-8"))
    claims=ledger.get("gates", {})
    if not isinstance(claims, dict):
        raise ValueError("gates record not an object")
    findings={}
    if ledger.get("build_id") != candidate:
        findings["build"] = "ledger and candidate build IDs differ"
    for key in REQUIRED:
        item=claims.get(key,{})
        if item.get("status")!="pass":
            findings[key]=item.get("reason") or "no accepted receipt"
            continue
        if item.get("build_id")!=candidate:
            findings[key]="receipt build mismatch"
            continue
        root=path.parent.resolve()
        proof=(root/item.get("artifact","")).resolve()
        claimed_digest=item.get("sha256")
        if not proof.is_relative_to(root) or not proof.is_file() or not claimed_digest or hash_file(proof)!=claimed_digest:
            findings[key]="artifact missing, outside evidence folder, or checksum mismatch"
            continue
        if key=="I":
            explanation=check_live(proof,candidate)
            review=(root/item.get("quality_review_artifact","")).resolve()
            review_hash=item.get("quality_review_sha256")
            if explanation:
                findings[key]=explanation
            elif (not review.is_relative_to(root) or not review.is_file() or not review_hash
                    or hash_file(review)!=review_hash):
                findings[key]="a reviewed record of live quality and failures is required separately from the duration log"
        if key=="windows" and (item.get("platform")!="Windows" or item.get("mode")!="physical"):
            findings[key]="Windows physical evidence not present"
    return {"build_id":candidate,"status":"ready_for_release_review" if not findings else "not_ready",
            "blocked":findings,"note":"The final decision also requires trusted evaluator review."}


if __name__=="__main__":
    try:
        result=verify(Path.cwd(),Path(sys.argv[1]))
    except (IndexError, OSError, ValueError, TypeError, KeyError) as e:
        print(json.dumps({"status":"not_ready","error":str(e)},ensure_ascii=False))
        sys.exit(2)
    print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False))
    sys.exit(0 if result["status"]=="ready_for_release_review" else 1)
