"""Propose, independently compare, or approve a bounded Daily learner source revision."""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import sqlite3

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import load_pem_private_key

from eva.daily import MODEL, URL
from eva.intelligence.backends import InferenceBackend, InferenceRequest
from eva.kernel import canonical
from eva.learning.meta_source import acceptable, render, runtime_anchor
from eva.perception.example_manifest import unique
from eva.research.public_lane import publish, read


def payload(path, limit=240_000):
    with path.open("rb") as file:
        raw = file.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("file_too_large")
    return json.loads(raw, object_pairs_hook=unique)


async def propose(profile, out):
    if read(profile / "daily-profile.json") != {"format": "eva-daily/1"}:
        raise ValueError("experimental_daily_profile_required")
    with sqlite3.connect((profile / "eva.db").resolve().as_uri() + "?mode=ro", uri=True) as db:
        observations = [json.loads(value) for value, in db.execute("""
            SELECT body FROM learning_results ORDER BY updated DESC LIMIT 12""")]
    facts = [{k: row.get(k) for k in ("status","reason","attempts","holdout_score") if
              type(row.get(k)) in {int,float} or k=="status" and row.get(k) in {"adopted","rejected"}}
             for row in observations]
    if not facts:
        raise ValueError("no_measured_learning_experience")
    backend = InferenceBackend("compatible", URL, schema_format="prompt")
    try:
        models = await backend.list_models()
        details = next(model for model in models if model["id"] == MODEL)
        schema = {"type":"object","additionalProperties":False,"required":["with_inherited","without_inherited"],
                  "properties":{"with_inherited":{"enum":["native","reuse_first","compose_first"]},
                                "without_inherited":{"enum":["native"]}}}
        request = InferenceRequest("think",[
            {"role":"system","content":"EVAの実測された学習経験をもとに、既存能力が使える場合に試す順序の変更を選びます。"
             "根拠となる測定が不足している場合はnativeを選びます。評価資料は見えません。"},
            {"role":"user","content":json.dumps({"learner_source":render({"with_inherited":"native",
                  "without_inherited":"native"}).decode(),"run_statistics":facts}, ensure_ascii=False)}],
            response_schema=schema, token_budget=600, timeout=75, local_only=True)
        changes = await backend.generate(MODEL, request, await backend.capabilities(MODEL, details))
    finally:
        await backend.close()
    candidate = render(changes)
    (out/"candidate-learner.py").write_bytes(candidate)
    publish(out/"proposal.json", {"changes":changes,"model":MODEL,"experience":facts,
        "source_sha256":hashlib.sha256(candidate).hexdigest(),"runtime_anchor":runtime_anchor()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    cmd = commands.add_parser("propose")
    cmd.add_argument("--profile", type=Path, required=True)
    cmd.add_argument("--out", type=Path, required=True)
    cmd = commands.add_parser("evaluate")
    cmd.add_argument("--proposal", type=Path, required=True)
    cmd.add_argument("--private-corpus", type=Path, required=True)
    cmd.add_argument("--out", type=Path, required=True)
    cmd = commands.add_parser("approve")
    cmd.add_argument("--review", type=Path, required=True)
    cmd.add_argument("--private-key", type=Path, required=True)
    cmd.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    if args.operation == "propose":
        asyncio.run(propose(args.profile.resolve(), args.out))
        return 0
    if args.operation == "evaluate":
        from eva.learning.meta_trial import compare
        proposal = payload(args.proposal)
        if (proposal["runtime_anchor"] != runtime_anchor()
                or proposal["source_sha256"] != hashlib.sha256(render(proposal["changes"])).hexdigest()):
            raise ValueError("proposal_source_or_baseline_changed")
        report = asyncio.run(compare(proposal["changes"], payload(args.private_corpus), args.out))
        publish(args.out/"review.json", report)
        return 0 if acceptable(report) else 1
    report = payload(args.review)
    if not acceptable(report):
        raise ValueError("candidate_did_not_meet_independent_thresholds")
    signer = load_pem_private_key(args.private_key.read_bytes(), password=None)
    if not isinstance(signer, Ed25519PrivateKey):
        raise ValueError("independent_ed25519_reviewer_key_required")
    publish(args.out/"approval.json", {"review":report,
            "signature":signer.sign(canonical(report).encode("utf-8")).hex()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
