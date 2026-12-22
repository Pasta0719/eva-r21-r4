"""Bounded single-source research trial; not autonomous discovery or independent grading."""
import argparse
import asyncio
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import tempfile
import time

import httpx
from lxml import html

from eva.app import EVA
from eva.cognition import citation_diagnostics, independent_material, session
from eva.daily import Daily, LAMQ, MODEL, URL, profile
from eva.kernel import digest, now
from eva.research import browser_web, public_lane

DOI = "10.1049/enc2.70038"
PUBLISHER = "https://ietresearch.onlinelibrary.wiley.com/doi/" + DOI
TITLE = "Distribution network planning based on double deep Q-network with self-adjusting parameters"
H = {"h1", "h2", "h3", "h4"}
REQUEST = independent_material.REQUEST

def publisher_excerpt(markup):
    if DOI not in markup.casefold():
        raise ValueError("publisher_doi_missing")
    doc = html.fromstring(browser_web.InertDocument.render(markup))
    text = lambda node: " ".join(node.text_content().split())
    headings = [node for node in doc.iter() if node.tag in H
                and re.fullmatch(r"6\s*[.|]?\s*CONCLUSIONS?", text(node), re.I)]
    if len(headings) != 1:
        raise ValueError("publisher_body_heading_missing_or_ambiguous")
    rows = []
    for node in headings[0].xpath("following::*"):
        if node.tag in H:
            break
        if node.tag not in {"p", "li"} or any(parent.tag in {"p", "li"} for parent in node.iterancestors()):
            continue
        if row := text(node):
            rows.append(row)
    body = " ".join(rows)
    if len(body) < 200 or "distribution network planning" not in body.casefold():
        raise ValueError("publisher_body_not_verified")
    return body[:4600]

async def fetch_source():
    reader = browser_web.Reader(lambda: True)  # one user-authorized fixed public URL; no search or private input
    try:
        report({"stage":"publisher_preflight"})
        markup = await asyncio.wait_for(reader.document(
            PUBLISHER, max_pacing_wait=180,
            on_pacing=lambda delay: report({"stage":"publisher_pacing_wait","seconds":delay})), 205)
        excerpt = publisher_excerpt(markup)
        source = public_lane.entry("Web", PUBLISHER, TITLE, excerpt)
        if not source or source["coverage"] != "extract":
            raise ValueError("publisher_extract_missing")
        return source
    finally:
        await reader.http.aclose()

def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def signing_pin(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError("retained_profile_not_found")
    if (public_lane.read(path.with_name("daily-status.json")).get("stage") != "stopped"
            or path.with_name("eva.lock").exists()):
        raise ValueError("retained_profile_not_stopped")
    wal = path.with_name(path.name+"-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError("retained_profile_has_wal")
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1", uri=True)) as db:
        data = db.execute("SELECT body FROM operational WHERE id=?", ("daily-protected-training-profile",)).fetchone()
    marker = json.loads(data[0]) if data else {}
    pin = marker.get("training_signer", "")
    if (marker.get("format") != "eva-daily-protected-training-profile/1"
            or not isinstance(pin, str) or not re.fullmatch(r"[a-f0-9]{64}",pin)):
        raise ValueError("retained_signing_pin_missing")
    return pin

def report(value):
    print(json.dumps(value, ensure_ascii=True), flush=True)

async def trial(directory, pin, source, *, transport=None, seconds=900, max_ticks=24):
    profile(directory)
    inbox = directory/"empty-training"
    inbox.mkdir()
    daily = Daily(directory, protected_training_inbox=inbox, evaluation_signer=pin,
                  fresh_profile=True, public_providers=["Crossref","Web"], web_frontend=browser_web.WIBY)
    app = EVA(directory/"eva.db", directory/"experiments", daily=daily)
    try:
        daily.configure(app)
        if daily.wire is None or daily.wire.db is None or app.registry.before_request != daily.wire.before_request:
            raise ValueError("protected_wire_unavailable")
        enabled = [(k,r.get("url")) for k,r in app.store.rows("intelligence_backends") if r.get("enabled")]
        if enabled != [(LAMQ,URL)]:
            raise ValueError("loopback_only_required")
        if transport is not None:
            app.registry.transports[LAMQ] = transport
        daily.permit(True)
        batch = {"epoch":daily.epoch,"query":"distribution network planning","at":now(),
                 "sources":[source],"question_scope":"owner_selected_publisher_extract"}
        daily.ingest(app,{"batches":[{**batch,"id":digest(batch)}]})
        daily.permit(False)  # no discovery worker, no follow-on public fetching in this limited trial
        entered = [k for k,r in app.store.rows("research_sources") if r.get("url")==PUBLISHER]
        if len(entered)!=1:
            raise ValueError("publisher_extract_not_ingested")
        report({"stage":"body_excerpt_ingested","source_id":entered[0],"coverage":"extract",
                "bytes":len(source["body"].encode()),"body_sha256":hashlib.sha256(source["body"].encode()).hexdigest(),
                "origin":"owner_selected_source","model":"fixture" if transport is not None else MODEL})
        await app.registry.refresh()
        if not any(x.get("availability") is True for _,x in app.store.rows("model_registry",backend_id=LAMQ,model_id=MODEL)):
            raise ValueError("lamq_35b_unavailable")
        stop = time.monotonic()+seconds
        state = "tick_limit"
        for _ in range(max_ticks):
            remaining = stop-time.monotonic()
            if remaining <= 0:
                state = "time_limit"
                break
            try:
                await asyncio.wait_for(app.tick(wait=True), remaining)
            except TimeoutError:
                state = "time_limit"
                break
            matching = [r for _,r in app.store.rows("operational",kind=REQUEST)
                        if r.get("status")=="pending_independent_material"
                        and set(r.get("sources", []))==set(entered)]
            if matching:
                state = "pending_independent_material"
                break
            if app.tick_count % 3 == 0:
                report({"stage":"scheduler_progress","ticks":app.tick_count})
        journals = [r for _,r in session.rows(app.store)
                    if set(r["seed"].get("origin_source_ids", []))==set(entered)]
        requests = [r for _,r in app.store.rows("operational",kind=REQUEST)]
        linked = [{"id":r["id"],"status":r["status"],"task":r["task"]} for r in requests
                  if set(r.get("sources",[]))==set(entered)]
        result = {"stage":state,"model":"fixture" if transport is not None else MODEL,
                  "sessions":[{"state":r["state"],"reason":r.get("reason"),
                               "events":[[e["kind"],e.get("status"),e.get("citation")] for e in r["journal"]]}
                              for r in journals],
                  "linked_requests":linked,"adopted_skills":len(app.store.genome()["inherited_skill_ids"]),
                  "generation":app.store.genome()["generation"],"training_files":len(list(inbox.iterdir())),
                  "evaluation_performed":False,"autonomous_source_discovery":False}
        report(result)
        if result["adopted_skills"] or result["generation"] != 1 or result["training_files"]:
            raise ValueError("unexpected_state_change")
        return result
    finally:
        await app.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retained-db",required=True,type=Path)
    args=parser.parse_args()
    retained=args.retained_db.absolute()
    started = False
    before = None
    import os
    os.environ[citation_diagnostics.FLAG]="1"
    try:
        pin = signing_pin(retained)
        before = fingerprint(retained)
        source = asyncio.run(fetch_source())
        started = True
        directory = Path(tempfile.mkdtemp(prefix="EVA-R4-Publisher-"))
        print(f"EVA_R4_PUBLISHER_PROFILE={directory}",flush=True)
        asyncio.run(trial(directory,pin,source))
    except (ValueError,PermissionError,OSError,RuntimeError,httpx.HTTPError,sqlite3.Error) as exc:
        report({"stage":"trial_stopped" if started else "preflight_stopped","error":type(exc).__name__,
                "reason":str(exc)[:220]})
        raise SystemExit(2) from None
    finally:
        if before is not None:
            if signing_pin(retained) != pin or fingerprint(retained) != before:
                raise SystemExit("RETAINED_DATABASE_CHANGED_OR_NOT_QUIESCENT")
            print("R4_RETAINED_DB_SHA256_UNCHANGED",flush=True)

if __name__ == "__main__":
    main()
