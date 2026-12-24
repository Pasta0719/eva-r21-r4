"""An AND miss must not become evidence; model may choose a narrower recall."""
import asyncio
import json

import httpx
import pytest

from eva.app import EVA
from eva.cognition import session
from eva.daily import Daily,LAMQ,MODEL
from eva.kernel import digest
from eva.research import public_lane
from test_cognition_session import assessment
from test_daily_desktop import workspace


@pytest.mark.parametrize("case",["disjoint","joint","zero"])
def test_daily_replans_only_after_observed_term_partition(tmp_path,case):
    async def run():
        path=workspace(tmp_path)
        daily=Daily(path)
        app=EVA(path/"eva.db",path/"experiments",daily=daily)
        daily.configure(app)
        app.resources.pressure=lambda *_:.1
        app.configure(initiative=False,semantic_memory=False)
        terms=["network scheduling","grid balance","book indexing","library schema"]
        books=("The book indexing plan used a library schema."
               if case!="zero" else "The paper contained only an unrelated anecdote.")
        grid="The network scheduling model used grid balance."
        if case=="joint":
            grid="The network scheduling and grid balance model ruled out book indexing and library schema."
        records=[]
        for i,(title,fresh) in enumerate((("Engineering schedules",grid),("Library metadata",books))):
            source=public_lane.source({"DOI":f"10.1234/query-{i}","title":[title],
                                      "abstract":"A short baseline note starts the paper. "+fresh})
            records.append({**source,"question_evidence":"A short baseline note starts the paper."})
        seen=[]

        def mock(req):
            if req.method=="GET":
                return httpx.Response(200,json={"data":[{"id":MODEL,"context_length":8192}]})
            pkt=json.loads(json.loads(req.content)["messages"][-1]["content"])
            pending=pkt.get("pending_search_review") or {}
            hint=pending.get("public_term_partition")
            if pkt.get("budget_phase")=="select":
                # Mirror the completion choice below: first turn recalls the
                # original terms, a partition hint recalls scoped, else defer.
                result={"action":"recall" if not seen or hint else "defer"}
            else:
                result=assessment("wait")
                if pkt.get("citation_mode"):
                    if not seen:
                        seen.append("original")
                        result=assessment("recall",search_plan={"terms":terms,"files":["Engineering schedules","Library metadata"],"scope":"documents"})
                    elif hint:
                        assert case=="disjoint"
                        assert hint["status"]=="named_sources_match_different_terms"
                        assert pending["retrieved"]==[] and pending["status"]=="no_local_match"
                        assert len(hint["matches"])==2
                        seen.append("scoped")
                        result=assessment("recall",search_plan={"terms":terms[:2],"files":["Engineering schedules"],"scope":"documents"})
                    elif pending.get("retrieved"):
                        assert case in {"disjoint","joint"}
                        offered=next(s["id"] for doc in pkt["sources"] for s in doc["quote_spans"] if "network scheduling" in s["text"])
                        result=assessment("defer",source=offered,understanding="The local excerpt describes the selected calculation.")
                    else:
                        result=assessment("defer")
                    result.pop("quote")
            return httpx.Response(200,json={"choices":[{"message":{"content":json.dumps(result)},
                                                        "finish_reason":"stop"}]})

        try:
            app.registry.transports[LAMQ]=httpx.MockTransport(mock)
            await app.registry.refresh()
            daily.permit(True)
            batch={"epoch":daily.epoch,"query":"baseline note","at":"fixture","sources":records}
            daily.ingest(app,{"batches":[{**batch,"id":digest(batch)}]})
            daily.permit(False)
            for _ in range(14):
                await app.tick(wait=True)
            row=next(r for _,r in session.rows(app.store) if r["seed"]["table"]=="research_followup")
            recs=[e for e in row["journal"] if e["kind"]=="retrieval"]
            reviews=[e for e in row["journal"] if e["kind"]=="retrieval_assessment"]
            assert not app.store.genome()["inherited_skill_ids"]
            if case=="disjoint":
                assert seen==["original","scoped"]
                assert [e["status"] for e in recs]==["no_local_match","records_retrieved_unassessed"]
                assert reviews[0]["status"]=="no_new_information" and reviews[0]["provenance"] is None
                assert reviews[1]["status"]=="criterion_witnessed_provisional"
                assert reviews[1]["provenance"]["quote"]==grid
            else:
                assert seen==["original"] and len(recs)==1
                assert not recs[0]["search"].get("public_term_partition")
                if case=="joint":
                    assert recs[0]["status"]=="records_retrieved_unassessed"
                else:
                    # Zero: only one named source matches a term subset,
                    # so there is no partition to replan from.  Current
                    # partial-match semantics return that excerpt as
                    # navigation (match_level=partial, missing terms
                    # named), not as an AND match and not as no match.
                    assert recs[0]["status"]=="records_retrieved_unassessed"
                    assert recs[0]["search"]["match_level"]=="partial"
                    # Indexes refer to conditions.terms (sorted):
                    # grid balance + network scheduling matched.
                    assert recs[0]["search"]["matched_term_indexes"]==[1,3]
                    assert recs[0]["search"]["missing_term_indexes"]==[0,2]
        finally:
            await app.close()
    asyncio.run(run())


def test_replan_hint_survives_split_completion_without_new_search_permissions():
    from eva.cognition import session_prompt
    packet={"session":{},"available_actions":["recall","defer"],
            "pending_search_review":{"status":"no_local_match","retrieved":[],
                                     "public_term_partition":{"status":"named_sources_match_different_terms"}}}
    completed=session_prompt.stage_packet(packet,"complete","recall")
    assert completed["available_actions"]==["recall"]
    assert completed["pending_search_review"]["retrieved"]==[]
    assert session_prompt.PUBLIC_TERM_PARTITION_GUIDE in session_prompt.completion_instructions("recall",completed,False,False)
    assert session_prompt.PUBLIC_TERM_PARTITION_GUIDE not in session_prompt.completion_instructions("recall",{},False,False)
