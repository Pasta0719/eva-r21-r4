"""One targeted citation replay on a disposable copy. No worker or evaluator."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import re
from contextlib import closing
import tempfile

from eva.app import EVA
from eva.cognition import citation_diagnostics, research_origin, session
from eva.daily import Daily, LAMQ, MODEL, URL, profile
from eva.kernel import digest
from eva.research import public_lane

# Exact session ID from the retained Windows checkpoint (not from a new model).
SESSION = "cognition-session:d5bb88476cad6560ec7a07e0a1c68106249818fbdb9dc5876f3131ec39c91433"
GROWTH = "growth-5c22cd64d4e943eabfc8fe4ed71d1f53"
ORIGINAL = Path.home() / "Documents" / "Codex" / "2026-12-22" / "new-chat" / "work" / "real4" / GROWTH / "profile" / "eva.db"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_quiescent(source):
    wal=source.with_name(source.name+"-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError("R4_RETAINED_PROFILE_WAL_PRESENT")


def retained_digest_matches(hashes):
    for filename,expected in hashes.items():
        check_quiescent(filename)
        if sha(filename)!=expected:
            raise ValueError("R4_RETAINED_PROFILE_CHANGED")


def clone(source, target):
    if not source.is_file():
        raise ValueError("R4_RETAINED_PROFILE_NOT_FOUND")
    status = public_lane.read(source.with_name("daily-status.json"))
    if status.get("stage") != "stopped" or source.with_name("eva.lock").exists():
        raise ValueError("R4_RETAINED_PROFILE_NOT_CONFIRMED_STOPPED")
    check_quiescent(source)
    before={source:sha(source)}
    marker=None
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro&immutable=1", uri=True)) as src:
        original = src.execute("SELECT body FROM operational WHERE id=?", (SESSION,)).fetchone()
        if not original:
            raise ValueError("R4_RETAINED_SESSION_NOT_FOUND")
        row = json.loads(original[0])
        if (row.get("state"),row.get("stage"),row.get("seed",{}).get("table")) != ("ready","reason","research_followup"):
            raise ValueError("R4_RETAINED_SESSION_NOT_AT_BEFORE_RETRY")
        if row.get("pending") or row.get("inference_inflight"):
            raise ValueError("R4_RETAINED_SESSION_PENDING")
        protected=src.execute("SELECT body FROM operational WHERE id=?",
                               ("daily-protected-training-profile",)).fetchone()
        if protected:
            marker=json.loads(protected[0])
            if (type(marker) is not dict or set(marker)!={"format","training_signer"}
                    or marker["format"]!="eva-daily-protected-training-profile/1"
                    or type(marker["training_signer"]) is not str
                    or not re.fullmatch(r"[a-f0-9]{64}",marker["training_signer"])):
                raise ValueError("R4_RETAINED_TRAINING_PIN_INVALID")
            wire=source.with_name("evaluation-wire.sqlite")
            if not wire.is_file() or wire.is_symlink():
                raise ValueError("R4_RETAINED_WIRE_CAPTURE_MISSING")
            check_quiescent(wire)
            before[wire]=sha(wire)
            with closing(sqlite3.connect(wire.as_uri()+"?mode=ro&immutable=1",uri=True)) as src_wire:
                with closing(sqlite3.connect(target.with_name(wire.name))) as dst_wire:
                    src_wire.backup(dst_wire)
        with closing(sqlite3.connect(target)) as dst:
            src.backup(dst)
    retained_digest_matches(before)
    return before,marker


def replay_daily(directory, marker):
    if marker is None:
        return Daily(directory)
    inbox=directory/"replay-empty-training"
    inbox.mkdir()
    return Daily(directory, protected_training_inbox=inbox, evaluation_signer=marker["training_signer"])


def fixture(app, daily):
    """Introduces known invented sources only; never a real-growth claim."""
    daily.permit(True)
    sources = [public_lane.source({"DOI": "10.0000/r4-fixture-" + str(i),
                "title": ["Synthetic cooling-control study " + str(i)], "abstract": text})
               for i, text in enumerate((
                  "The cooling-control experiment used a sealed chamber. It ran at four degrees Celsius.",
                  "The second cooling-control experiment used an open chamber. It ran at four degrees Celsius."))]
    batch = {"epoch": daily.epoch, "query":"cooling-control experiment",
             "at":"local-synthetic-fixture", "sources":sources}
    daily.ingest(app, {"batches":[{**batch, "id":digest(batch)}]})
    daily.permit(False)
    key,event = app.store.rows("events", event_type="research_followup")[0]
    return session.new(app,research_origin.event_seed(app.store,key,event))


async def replay_saved_recall(app,row):
    """Retry only the exact earlier local recall on the disposable profile."""
    last=next((e for e in reversed(row["journal"]) if e["kind"]=="retrieval"),None)
    if (not last or last.get("status")!="no_local_match"
            or not isinstance(last.get("conditions"),dict) or not last.get("attempt")
            or not row["seed"].get("origin_source_ids")
            or row["action_calls"]>=session.LIMITS["actions"]):
        raise ValueError("R4_RETAINED_RECALL_NOT_ELIGIBLE")
    plan=last["conditions"]
    if plan.get("scope")!="documents" or plan.get("document"):
        raise ValueError("R4_RETAINED_RECALL_NOT_PUBLIC_DOCUMENT_SCOPE")
    base=len(row["journal"])
    replay=session.save(app.store,row,stage="recall",action_calls=row["action_calls"]+1,
                        pending={"action":"recall","intent":last["attempt"],"model":"retained_local_search",
                                 "missing":last.get("search",{}).get("missing") or
                                           (row.get("reasoning") or {}).get("missing") or row["seed"]["label"],
                                 "search_conditions":plan})
    done=await session._execute_plan(app,replay)
    result=next((e for e in done["journal"][base:] if e["kind"]=="retrieval"),None)
    trace=(result or {}).get("search") or {}
    summary={"recorded_status":last["status"],"replayed_status":(result or {}).get("status"),
             "retrieved_count":len((result or {}).get("retrieved") or []),
             "new_public_count":sum(r.get("document_id") in row["seed"]["origin_source_ids"]
                                    for r in (result or {}).get("retrieved",[])),
             "research_windows_examined":trace.get("research_windows_examined"),
             "unknown_name_count":len(trace.get("explicit_not_observed") or []),
             "issues":sorted({r["reason"] for r in trace.get("known_without_usable_excerpt",[])}),
             "term_scope":(trace.get("public_term_partition") or {}).get("status")}
    return done,summary


async def run(directory, *, previous, marker=None, research=False, recall_only=False):
    daily = replay_daily(directory,marker)
    app = EVA(directory/"eva.db", directory/"experiments", daily=daily)
    try:
        daily.configure(app)
        if marker is not None and (daily.wire is None or daily.wire.db is None
                                   or app.registry.before_request != daily.wire.before_request):
            raise ValueError("R4_RETAINED_WIRE_CAPTURE_UNAVAILABLE")
        if marker is not None:
            print("R4_RETAINED_TRAINING_BOUNDARY_PRESERVED",flush=True)
        enabled=[(key,r.get("url")) for key,r in app.store.rows("intelligence_backends") if r.get("enabled")]
        if enabled != [(LAMQ,URL)]:
            raise ValueError("R4_REPLAY_REQUIRES_LOOPBACK_LAMQ_ONLY")
        if previous:
            row=app.store.get("operational",SESSION)
            if not session._daily_fit_retry(app,row):
                raise ValueError("R4_RETAINED_PRE_HTTP_REFUSAL_NOT_CONFIRMED")
        else:
            row=fixture(app,daily)
        recall=None
        if research:
            row,recall=await replay_saved_recall(app,row)
            if recall_only or not recall["new_public_count"]:
                print(json.dumps({"mode":"retained_local_research_retry","recall":recall,
                                  "reasoning_sent":False,"acquisition_claimed":False}),flush=True)
                return
        await app.registry.refresh()
        if not any(m.get("model_id")==MODEL and m.get("availability") is True
                   for _,m in app.store.rows("model_registry",backend_id=LAMQ)):
            raise ValueError("R4_REPLAY_35B_NOT_AVAILABLE")
        # Run through the production reasoner, but do not launch research,
        # execution, learning, adoption, or other scheduler work.
        end=await session._reason(app,row)
        recs=end["journal"][len(row["journal"]):]
        decisions=[e for e in recs if e["kind"]=="interpretation"]
        result={"mode":"retained_local_research_retry" if research else
                       "retained_before_retry" if previous else "synthetic_public_sources",
                "session":row["id"],"state":end["state"],
                "events":[[e["kind"],e.get("status")] for e in recs],
                "citation":decisions[-1].get("citation") if decisions else None}
        if research:
            result.update(recall=recall, acquisition_claimed=False,
                          independent_request=bool(end.get("independent_request")))
        trace_path=directory/citation_diagnostics.FILENAME
        if trace_path.is_file():
            entries=[json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
            decision=next((e for e in reversed(entries) if e["kind"]=="citation_assessment"),None)
            if decision:
                result["request_id"]=decision.get("request_id")
                result["submitted_span"]=decision["submitted"]["source"]
                result["sent_span_ids"]=decision.get("sent_span_ids")
                result["selected_spans"]=decision.get("selected_spans")
                result["search_assessment"]=decision["search_assessment"]
        print(json.dumps(result, ensure_ascii=True), flush=True)
    finally:
        await app.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("-m","--mode",choices=("retained","fixture","research","recall-check"),default="retained")
    args=parser.parse_args()
    base=Path(__file__).resolve().parents[2]
    directory=Path(tempfile.mkdtemp(prefix="CitationReplay-",dir=base))
    profile(directory)
    print(f"EVA_R4_CITATION_PROFILE={directory}",flush=True)
    print(f"EVA_R4_CITATION_LOG={directory/citation_diagnostics.FILENAME}",flush=True)
    previous=args.mode in {"retained","research","recall-check"}
    try:
        before,marker=clone(ORIGINAL,directory/"eva.db") if previous else ({},None)
        os.environ[citation_diagnostics.FLAG]="1"
        asyncio.run(run(directory,previous=previous,marker=marker,
                        research=args.mode in {"research","recall-check"},recall_only=args.mode=="recall-check"))
    except (OSError,sqlite3.Error,ValueError) as exc:
        raise SystemExit(str(exc)) from None
    finally:
        if previous and "before" in locals():
            retained_digest_matches(before)
            print("R4_RETAINED_DB_SHA256_UNCHANGED",flush=True)


if __name__=="__main__":
    main()
