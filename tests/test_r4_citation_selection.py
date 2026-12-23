import asyncio
import json
from pathlib import Path

import httpx
import pytest

from eva.app import EVA
from eva.cognition import citation_diagnostics, citation_spans, research_origin, session
from eva.cognition.grounding import CitationError
from eva.daily import Daily, LAMQ, MODEL
from eva.kernel import digest
from eva.research import public_lane
from test_cognition_session import assessment
from test_daily_desktop import workspace


@pytest.mark.parametrize("stage", ["full", "split"])
@pytest.mark.parametrize("selection", ["valid", "bad_id", "abstain", "three", "mixed", "duplicate", "empty_part", "overlimit"])
def test_public_research_selects_only_current_wire_spans(tmp_path, monkeypatch, stage, selection):
    async def run():
        path = workspace(tmp_path)
        daily = Daily(path)
        app = EVA(path / "eva.db", path / "experiments", daily=daily)
        daily.configure(app)
        app.resources.pressure = lambda *_: .1
        app.configure(semantic_memory=False, initiative=False)
        phases = []
        quote = "The reference instrument was kept below 4 degrees Celsius."
        source = public_lane.source({"DOI":"10.1234/conditions", "title":["Instrument conditions"],
                                     "abstract":quote + " Another observation concerns water levels."})
        extras = ["The observation mentions lake ice.", "The controls logged frost outside."]
        added = [public_lane.source({"DOI":f"10.1234/extra-{i}", "title":[f"Extra {i}"],
                                     "abstract":t}) for i,t in enumerate(extras)]
        choices={"bad_id":"O1.999","abstain":"","three":"O1.1,O2.1,O3.1",
                 "mixed":"O1.1,O2.1,O3.999","duplicate":"O1.1,O1.1",
                 "empty_part":"O1.1,,O2.1","overlimit":"O1.1,O1.2,O2.1,O3.1"}
        def mock(request):
            if request.method == "GET":
                return httpx.Response(200,json={"data":[{"id":MODEL,"context_length":8192}]})
            body = json.loads(request.content)
            packet = json.loads(body["messages"][-1]["content"])
            assert packet["citation_mode"] == citation_spans.MODE
            phase = packet.get("budget_phase", "full")
            phases.append(phase)
            if phase == "select":
                response = {"action":"defer"}
            else:
                root = packet["sources"][0]
                assert "text" not in root
                span = next(s for s in root["quote_spans"] if s["text"] == quote)
                response = assessment("defer", source=span["id"] if selection=="valid" else choices[selection])
                response.pop("quote")
            return httpx.Response(200,json={"choices":[{"message":{"content":json.dumps(response)},
                                                         "finish_reason":"stop"}]})
        try:
            app.registry.transports[LAMQ] = httpx.MockTransport(mock)
            await app.registry.refresh()
            daily.permit(True)
            batch={"epoch":daily.epoch,"query":"instrument conditions","at":"fixture","sources":[source,*added]}
            daily.ingest(app,{"batches":[{**batch,"id":digest(batch)}]})
            event_id,event=app.store.rows("events",event_type="research_followup")[0]
            row=session.new(app,research_origin.event_seed(app.store,event_id,event))
            row=session.record(app.store,row,"retrieval",status="no_local_match",attempt="none",
                               conditions={"mode":"compare","terms":["instrument","chamber"]},
                               retrieved=[],memory_ids=[])
            if stage == "split":
                monkeypatch.setattr(session,"_daily_fit_retry",lambda *_: True)
                row=session.save(app.store,row,preview_split_v4_pending=True)
            final=await session._reason(app,row)
            entry=next(e for e in final["journal"] if e["kind"]=="interpretation")
            assert phases==(["select","complete"] if stage=="split" else ["full"])
            rows = [json.loads(line) for line in (path / citation_diagnostics.FILENAME).read_text().splitlines()]
            assert rows[-1]["request_id"]==rows[-2]["request_id"]
            assert rows[-1]["sent_span_ids"]
            assert entry["submitted_citation"]["quote"] is None
            expected={"valid":"span_selected","three":"span_selected","bad_id":"invalid_unknown_citation_span_id",
                      "mixed":"span_selected","abstain":"not_provided",
                      # Separator/duplication/over-limit tail are form only;
                      # the primary span binds as declared.
                      "duplicate":"span_selected","empty_part":"span_selected",
                      "overlimit":"span_selected"}
            assert entry["citation"]==expected[selection]
            search=next(e for e in final["journal"] if e["kind"]=="retrieval_assessment")
            if selection in {"valid","three","mixed","duplicate","empty_part","overlimit"}:
                # Empty search adds nothing new, but a grounded citation of
                # a prior source is still recorded as progress.
                assert search["status"]=="interpretation_on_prior_source_after_empty_search"
                assert search["provenance"] is not None
            else:
                assert search["status"]=="no_new_information" and search["provenance"] is None
            if selection in {"valid","three","mixed","duplicate","empty_part","overlimit"}:
                assert entry["status"]=="provisional_grounded"
                assert entry["provenance"]["quote"]==quote
                assert entry["provenance"]["ref"]["origin"]=="stored_public_research"
                assert entry["provenance"]["entailment"]=="not_independently_evaluated"
                assert rows[-1]["resolved_quote"]==quote
                if selection=="three":
                    assert rows[-1]["selected_spans"]==["O1.1","O2.1","O3.1"]
                    assert rows[-1]["additional_quotes"]==extras
                if selection=="mixed":
                    # A bad corroborating span no longer discards the bound
                    # primary; the rejection is recorded instead.
                    assert entry["citation_rejections"]==[
                        {"position":2,"code":"invalid_unknown_citation_span_id"}]
                    assert entry["secondary_spans_bound"]==1
                    assert len(entry["comparison_sources"])==1
            else:
                assert entry["status"]=="unbound_proposal" and entry["provenance"] is None
                assert rows[-1]["selected_spans"]==[]
            assert not app.store.genome()["inherited_skill_ids"]
        finally:
            await app.close()
    monkeypatch.setenv(citation_diagnostics.FLAG,"1")
    asyncio.run(run())


def test_registry_refuses_unsent_or_changed_and_keeps_comparison_contract():
    source = "Exact text from the first document. Exact text from another paragraph."
    packet = {"sources":[{"id":"O1","text":source},{"id":"O2","text":"Second source."}],
              "memories":[{"id":"M1","record":"Remembered phrase.","record_id":"durable"},
                          {"id":"M2","record":"Non-quotable summary."}],
              "document_catalogue":[{"id":"N1"}]}
    out,schema,registry=citation_spans.project(packet,session.SEMANTIC,comparing=True)
    assert "quote" not in schema["properties"] and "quote" not in schema["required"]
    assert set(schema["properties"]["comparison_sources"]["items"]["properties"])=={"source"}
    assert "M2.1" not in registry and "N1.1" not in registry
    assert "text" in packet["sources"][0] and out["sources"][0]["quote_spans"][1]["id"]=="O1.2"
    current={"O1":{"text":source},"O2":{"text":"Second source."}}
    assert citation_spans.resolve("O1.2",registry,{"sources":{"O1"}},current)==("O1","Exact text from another paragraph.")
    for token,offered,expected in (("O1",{"sources":{"O1"}},"invalid_unknown_citation_span_id"),
                                   ("O2.1",{"sources":{"O1"}},"invalid_citation_span_not_supplied"),
                                   ("O1.1",{"memories":{"O1"}},"invalid_citation_span_not_supplied")):
        with pytest.raises(CitationError,match=expected):
            citation_spans.resolve(token,registry,offered,current)
    with pytest.raises(CitationError,match="source_changed"):
        citation_spans.resolve("O1.1",registry,{"sources":{"O1"}},{"O1":{"text":"Changed"}})


def test_replay_clones_only_stopped_exact_session_and_preserves_original(tmp_path):
    import runpy
    import sqlite3
    runner=runpy.run_path(str(Path(__file__).resolve().parents[1]/"work"/"EVA"/"Replay-R4-Citation.py"))
    source=tmp_path/"eva.db"
    target=tmp_path/"clone.db"
    with sqlite3.connect(source) as db:
        db.execute("CREATE TABLE operational (id TEXT PRIMARY KEY, body TEXT NOT NULL)")
        db.execute("INSERT INTO operational VALUES (?,?)",
                   (runner["SESSION"],json.dumps({"state":"ready","stage":"reason","seed":{"table":"research_followup"}})))
    status=source.with_name("daily-status.json")
    status.write_text('{"stage":"running"}')
    with pytest.raises(ValueError,match="NOT_CONFIRMED_STOPPED"):
        runner["clone"](source,target)
    assert not target.exists()
    status.write_text('{"stage":"stopped"}')
    wal=source.with_name("eva.db-wal")
    wal.write_bytes(b"not empty")
    with pytest.raises(ValueError,match="WAL_PRESENT"):
        runner["clone"](source,target)
    wal.unlink()
    before=source.read_bytes()
    assert runner["clone"](source,target)==({source:runner["sha"](source)},None)
    with sqlite3.connect(target) as db:
        db.execute("DELETE FROM operational")
    assert source.read_bytes()==before


def test_comparison_resolves_primary_and_distinct_secondary_at_runtime(tmp_path, monkeypatch):
    async def run():
        path=workspace(tmp_path)
        daily=Daily(path)
        app=EVA(path/"eva.db",path/"experiments",daily=daily)
        daily.configure(app)
        app.resources.pressure=lambda *_: .1
        app.configure(semantic_memory=False,initiative=False)
        texts=["Experiment A used a sealed chamber at 4 C.",
               "Experiment B used an open chamber at 4 C."]
        def mock(request):
            if request.method=="GET":
                return httpx.Response(200,json={"data":[{"id":MODEL,"context_length":8192}]})
            pkt=json.loads(json.loads(request.content)["messages"][-1]["content"])
            first,second=[r["quote_spans"][0]["id"] for r in pkt["sources"]][:2]
            result=assessment("defer",source=first,comparison_sources=[
                {"source":second},{"source":"O1.999"}])
            result.pop("quote")
            return httpx.Response(200,json={"choices":[{"message":{"content":json.dumps(result)},
                                                        "finish_reason":"stop"}]})
        try:
            app.registry.transports[LAMQ]=httpx.MockTransport(mock)
            await app.registry.refresh()
            daily.permit(True)
            sources=[public_lane.source({"DOI":f"10.1234/case-{i}", "title":[f"Experiment {i}"],
                                         "abstract":t}) for i,t in enumerate(texts)]
            batch={"epoch":daily.epoch,"query":"chamber 4 C","at":"fixture","sources":sources}
            daily.ingest(app,{"batches":[{**batch,"id":digest(batch)}]})
            key,event=app.store.rows("events",event_type="research_followup")[0]
            seed=research_origin.event_seed(app.store,key,event)
            row=session.new(app,seed)
            # Supply a recorded retrieval receipt, not a successful interpretation.
            fields=("file","line","end_line","document_id","sha256","chunk_id","offset","end_offset")
            row=session.record(app.store,row,"retrieval",status="records_retrieved_unassessed",
                               attempt="fresh",conditions={"mode":"compare","terms":["chamber","4 c"]},
                               retrieved=[{k:r[k] for k in fields} for r in seed["origin_refs"]],
                               memory_ids=[])
            final=await session._reason(app,row)
            e=next(r for r in final["journal"] if r["kind"]=="retrieval_assessment")
            assert e["status"]=="criterion_witnessed_provisional"
            assert e["semantics_independently_verified"] is False
            assert e["provenance"]["quote"]==texts[0]
            positive,rejected=e["comparison_sources"]
            assert positive["provenance"]["quote"]==texts[1]
            assert rejected["status"]=="invalid_unknown_citation_span_id"
        finally:
            await app.close()
    asyncio.run(run())


def test_retained_protected_launch_preserves_pin_and_capture_through_real_request(tmp_path, monkeypatch, capsys):
    import runpy
    import sqlite3
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from eva.intelligence.registry import Registry

    runner=runpy.run_path(str(Path(__file__).resolve().parents[1]/"work"/"EVA"/"Replay-R4-Citation.py"))
    source=tmp_path/"stopped"
    target=tmp_path/"replay"
    source.mkdir()
    target.mkdir()
    pin=Ed25519PrivateKey.generate().public_key().public_bytes_raw().hex()

    async def prepare():
        daily=Daily(source,protected_training_inbox=source/"original-inbox",evaluation_signer=pin,fresh_profile=True)
        app=EVA(source/"eva.db",source/"experiments",daily=daily)
        try:
            daily.configure(app)
            row=runner["fixture"](app,daily)
            row={**row,"id":runner["SESSION"]}
            row=session.record(app.store,row,"technical_failure",phase="reason",
                               status="prompt_budget_exceeded",diagnostics=[
                                   {"error":"PromptBudgetExceeded","failure_stage":"before_http_context_fit",
                                    "wire_max_tokens":None,"fit_reasons":["protected_input_and_generation_floor_exceed_context"],
                                    "context_length":8192,"model":MODEL}])
            assert session._daily_fit_retry(app,row)
            with daily.wire.db:
                daily.wire.db.execute("UPDATE coverage SET calls=3")
        finally:
            await app.close()

    asyncio.run(prepare())
    # The exact preserved trace is required, not a blank substitute.
    wire=source/"evaluation-wire.sqlite"
    temporary=source/"held-wire.sqlite"
    wire.rename(temporary)
    with pytest.raises(ValueError,match="WIRE_CAPTURE_MISSING"):
        runner["clone"](source/"eva.db",target/"eva.db")
    temporary.rename(wire)
    hashes,marker=runner["clone"](source/"eva.db",target/"eva.db")
    assert marker["training_signer"]==pin and len(hashes)==2

    def mock(request):
        if request.method=="GET":
            return httpx.Response(200,json={"data":[{"id":MODEL,"context_length":8192}]})
        body=json.loads(request.content)
        pkt=json.loads(body["messages"][-1]["content"])
        if pkt.get("budget_phase")=="select":
            result={"action":"defer"}
        else:
            result=assessment("defer",source=pkt["sources"][0]["quote_spans"][0]["id"])
            result.pop("quote")
        return httpx.Response(200,json={"choices":[{"message":{"content":json.dumps(result)},
                                                    "finish_reason":"stop"}]})

    original_refresh=Registry.refresh
    async def refresh(self):
        self.transports[LAMQ]=httpx.MockTransport(mock)
        return await original_refresh(self)

    monkeypatch.setattr(Registry,"refresh",refresh)
    monkeypatch.setenv(citation_diagnostics.FLAG,"1")
    asyncio.run(runner["run"](target,previous=True,marker=marker))
    log=capsys.readouterr().out
    assert "R4_RETAINED_TRAINING_BOUNDARY_PRESERVED" in log
    end=json.loads(next(l for l in log.splitlines() if l.startswith("{")))
    assert end["citation"]=="span_selected" and end["submitted_span"] in end["sent_span_ids"]
    assert not list((target/"replay-empty-training").iterdir())
    assert not (source/"original-inbox").exists()
    runner["retained_digest_matches"](hashes)
    with sqlite3.connect(target/"evaluation-wire.sqlite") as copy:
        assert copy.execute("SELECT calls FROM coverage").fetchone()[0]>3

    other=tmp_path/"wrong-pin"
    other.mkdir()
    _,marker=runner["clone"](source/"eva.db",other/"eva.db")
    with pytest.raises(PermissionError,match="同じ署名公開鍵"):
        asyncio.run(runner["run"](other,previous=True,marker={**marker,"training_signer":"a"*64}))
