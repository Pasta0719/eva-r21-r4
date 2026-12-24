"""Bounded, local, provenance-checked follow-up retrieval for an inquiry."""
from __future__ import annotations

import json
from itertools import islice
import re

from ..kernel import digest
from ..memory import search as memory_search, operational_notice
from ..perception import documents
from .inquiry_threads import related
from .observation_review import _source, reviewed_evidence
from .proposal_checks import source_terms

MAX_DOCS, MAX_CHUNKS, MAX_ADDITIONS = 120, 384, 3


def identity(ref):
    return (ref["sha256"], ref["chunk_id"].rsplit(":", 1)[-1],
            ref["line"], ref["end_line"], digest(ref["text"]))


def distinct(ref, previous):
    return not any(identity(ref)==identity(old)
        or (ref["sha256"]==old["sha256"] and ref["chunk_id"].rsplit(":",1)[-1]==old["chunk_id"].rsplit(":",1)[-1]
            and (ref["text"] in old["text"] or old["text"] in ref["text"]))
        for old in previous)


def linked(app, thread):
    """Original review witnesses, not just the quote chosen as hypothesis support."""
    store=app.store
    refs=[]
    key=thread.get("review_id")
    review=store.get("observation_reviews",key,{}) if isinstance(key,str) and key else {}
    # A canonical handoff's packet can include related documents even when
    # only the original was cited in the extracted question/hypothesis.
    if isinstance(review,dict) and review.get("state")=="reviewed":
        sources=review.get("sources")
        if isinstance(sources,dict):
            refs.extend(islice(sources.values(),6))
        artifacts=review.get("artifacts")
        if isinstance(artifacts,dict):
            for artifact in islice(artifacts.values(),12):
                if (isinstance(artifact,dict) and artifact.get("status") in ("accepted","provisional")
                        and isinstance(artifact.get("refs"),list)):
                    refs.extend(artifact["refs"][:2])
    history=thread.get("history")
    for entry in (history[-3:] if isinstance(history,list) else ()):
        if isinstance(entry,dict) and isinstance(entry.get("evidence"),list):
            refs.extend(entry["evidence"][:4])
    return [r for raw in refs if isinstance(raw,dict) and isinstance(raw.get("document_id"),str)
            and (r:=app.inquiry_threads.extract(raw))]


def _unseen_ranges(lo, hi, read_ranges):
    """Return only unexplored offsets without changing the document text."""
    for start,end in sorted(read_ranges):
        if end<=lo:
            continue
        if start>=hi:
            break
        if start>lo:
            yield lo,start
        lo=max(lo,end)
        if lo>=hi:
            return
    if lo<hi:
        yield lo,hi


def search(app, question, missing, refs, histories, witnesses, *, newer_than=None, conditions=None, seen_ids=(), seen_content=(), research_ids=()):
    """Search named observations, saved review spans, observed chunks and memory.

    A match is navigation, not entailment. No query leaves the local store.
    """
    store=app.store
    from .session_search import normalized, content_key, has_term, TermFeedback
    from . import research_origin
    direct = conditions is not None
    terms = conditions["terms"] if direct else []
    scope = conditions["scope"] if direct else "both"
    mode=conditions.get("mode","terms") if direct else "legacy"
    targets = set(conditions["files"]) if direct else set()
    query = " ".join([*sorted(targets),*terms]) if direct else " ".join(f"{missing} {question}".split())[:540]
    bound=conditions.get("document") if direct else None
    allowed_scoped = {ref["document_id"] for ref in witnesses}
    def visible(doc):
        return (not documents.evaluation_only(store,doc)
                and (not doc.get("cognition_reply_request") or doc["id"] in allowed_scoped))
    anchor_terms=source_terms(question)
    gap_terms=source_terms(missing)
    query_terms=anchor_terms|gap_terms
    exact_fields={m.casefold() for m in re.findall(r"(?<!\w)[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]{2,}(?!\w)",missing)}
    trace={"status":"searched","query":query,"missing":missing,
           "targets":["saved_review_witnesses","observed_documents","local_memory"],
           "documents_examined":0,"document_windows_examined":0,"truncated":False,
           "known_without_usable_excerpt":[],"retrieved":[],"memory_ids":[]}
    if direct:
        trace["conditions"]=conditions
        trace["targets"]=({"documents":["saved_review_witnesses","observed_documents"],
                           "memory":["local_memory"],"both":trace["targets"]})[scope]
    trace["duplicate_windows"]=0
    trace["examined_indexed_files"]=[]
    candidates=[]
    partial_candidates=[]
    consumed=set(seen_content)|{content_key(r["text"]) for r in refs}
    exact_keys=set()
    used_ids=set(seen_ids)
    ambiguous=set()
    partial_terms={}
    # Near-miss accounting for terms mode only; compare already reports
    # comparison_missing_terms and lines reports requested line gaps.
    feedback=TermFeedback(terms if direct and mode=="terms" else [])
    joint_public_match=False

    def coverage(name,hits):
        nonlocal joint_public_match
        if not (mode=="terms" and len(targets)>1 and name in targets):
            return
        if hits.issuperset(terms):
            joint_public_match=True
        elif hits:
            partial_terms.setdefault(name,set()).update(hits)

    def consider(raw, rank, *, named=False):
        if bound and (raw.get("document_id")!=bound["id"] or raw.get("sha256")!=bound["sha256"]):
            return
        if newer_than and raw.get("document_id") not in new_docs:
            return
        exact=(research_origin.exact(store,raw) if raw.get("origin")=="stored_public_research"
               else app.inquiry_threads.extract(raw))
        if not exact:
            return
        if not visible(store.get("observed_documents",exact["document_id"],{})):
            return
        if targets and not bound and normalized(exact["file"]) in ambiguous:
            return
        plain=normalized(exact["text"])
        hits={t for t in terms if has_term(t,plain)}
        if direct and mode=="terms" and (not targets or normalized(exact["file"]) in targets):
            feedback.observe(hits)
        if exact.get("origin")=="stored_public_research":
            coverage(normalized(exact["file"]),hits)
        if direct and mode=="terms" and hits and not hits.issuperset(terms) and (
                not targets or normalized(exact["file"]) in targets):
            # Partial match: kept aside and used only when no window in
            # the whole search contains every term.  It is navigation,
            # never criterion evidence (assessment checks the quote).
            already=not distinct(exact,refs)
            if not already and content_key(plain) not in consumed:
                key=identity(exact)
                if key not in exact_keys:
                    exact_keys.add(key)
                    partial_candidates.append(((len(hits),rank),exact,hits))
            return
        if direct and ((mode=="terms" and not hits.issuperset(terms))
                       or (mode=="compare" and not hits)
                       or targets and normalized(exact["file"]) not in targets):
            return
        already_read=any(exact["sha256"]==r["sha256"] and exact["text"] in r["text"] for r in refs) if mode=="lines" else not distinct(exact,refs)
        if already_read or content_key(plain) in consumed:
            trace["duplicate_windows"]+=1
            return
        source_tokens=source_terms(exact["text"])
        gap=len(source_tokens&gap_terms)
        both=len(source_tokens&query_terms)
        if not (direct or named or exact_fields&source_tokens or (rank==2 and (gap or related(question,exact["text"])>=.19))
                or (both>=2 and (gap>=2 or related(query,exact["text"])>=.19))):
            return
        key=identity(exact)
        if key not in exact_keys:
            exact_keys.add(key)
            candidates.append(((int(named),len(hits),gap,rank,both),exact,hits))

    new_docs = set() if not newer_than else {key for (key,) in store.db.execute(
        "SELECT id FROM observed_documents WHERE updated>? ORDER BY updated DESC LIMIT ?",(newer_than,MAX_DOCS))}
    if newer_than:
        trace["since_catalogue_update"]=newer_than
    records = app.inquiry_threads._corpus() if scope!="memory" and not targets else []
    explicit=(targets if direct else {n.casefold() for n in documents.positive_file_refs(query,store)}) if scope!="memory" else set()
    linked_ids={r["document_id"] for r in witnesses}
    explicit_docs=[]
    public_snapshots=[]
    public_names={}
    # Only snapshots already linked to this session. Keep the same authority and cap.
    if scope!="memory" and not newer_than and not bound and research_ids:
        trace["targets"].append("session_research_snapshots")
        trace["research_windows_examined"]=0
        for key in list(dict.fromkeys(research_ids))[:6]:
            saved=research_origin.source(store,key)
            if not saved:
                trace["known_without_usable_excerpt"].append({"document_id":key,"reason":"missing_or_changed_research_snapshot"})
                continue
            if not visible(store.get("observed_documents",key,{})):
                continue
            title=normalized(research_origin.display_name(saved))
            public_snapshots.append((key,saved,title))
            public_names.setdefault(title,set()).add(key)
    if bound:
        doc=store.get("observed_documents",bound["id"],{})
        if (doc.get("id")==bound["id"] and doc.get("sha256")==bound["sha256"] and
                doc.get("status")=="complete" and not doc.get("cognition_reply_request") and visible(doc)):
            explicit_docs.append(doc)
        else:
            trace["known_without_usable_excerpt"].append({"reason":"catalogue_snapshot_changed_or_not_permitted"})
    for name in ([] if bound else sorted(explicit)[:5]):
        # Filename presence is checked separately from retrieval limits.
        matching=store.rows("observed_documents",4,filename=name)
        if not matching:
            matching=[(key,json.loads(body)) for key,body in store.db.execute(
                "SELECT id,body FROM observed_documents WHERE lower(json_extract(body,'$.filename'))=? LIMIT 4",(name,))]
        matching=[(k,d) for k,d in matching if visible(d)]
        public_keys=public_names.get(name,set())
        if (len(public_keys)>1 or (public_keys and any(key not in public_keys for key,_ in matching))
                or len({d.get("sha256") for _,d in matching})>1):
            ambiguous.add(name)
            trace["known_without_usable_excerpt"].append({"name":name,"reason":"ambiguous_snapshot"})
            continue
        for key,doc in matching[:1]:
            if doc.get("status")=="complete":
                explicit_docs.append(doc)
            else:
                trace["known_without_usable_excerpt"].append({"name":name,"document_id":key,"reason":"not_indexed"})
        if not matching and not public_keys:
            trace.setdefault("explicit_not_observed",[]).append(name)
    for ref in (witnesses if scope!="memory" and mode!="lines" else ()):
        consider(ref,2)
    for ref in (reviewed_evidence(store,query,limit=8) if scope!="memory" and mode!="lines" else ()):
        consider(ref,1)
    if public_snapshots:
        for key,saved,title in public_snapshots:
            if targets and (title not in targets or title in ambiguous):
                continue
            body=saved["body"]
            body_sha=digest(body)
            seen=[(r["offset"],r["end_offset"]) for r in refs
                  if r.get("origin")=="stored_public_research" and r.get("document_id")==key
                  and r.get("sha256")==body_sha and type(r.get("offset")) is int
                  and type(r.get("end_offset")) is int and 0<=r["offset"]<r["end_offset"]<=len(body)]
            if mode=="terms" and (len(targets)>1 or not targets or title in targets):
                for lo,hi in seen:
                    plain=normalized(body[lo:hi])
                    seen_hits={t for t in terms if has_term(t,plain)}
                    coverage(title,seen_hits)
                    # Already-read ranges are excluded from the scan below;
                    # observing them lets feedback distinguish "full window
                    # exists but was read" from "terms never co-occur".
                    if not targets or title in targets:
                        feedback.observe(seen_hits)
            if mode=="lines":
                first,last=conditions["lines"]
                offsets=[0,*[m.end() for m in re.finditer(r"\n",body)],len(body)]
                lo,hi=offsets[min(first-1,len(offsets)-1)],offsets[min(last,len(offsets)-1)]
                ranges=((j,min(j+380,end)) for start,end in _unseen_ranges(lo,hi,seen)
                        for j in range(start,end,380))
            else:
                # Sliding windows are bounded independently from local file search.
                ranges=((j,min(j+380,end)) for start,end in _unseen_ranges(0,len(body),seen)
                        for j in range(start,end,220))
            before=len(candidates)
            for lo,hi in ranges:
                if trace["research_windows_examined"]>=120:
                    trace["truncated"]=True
                    break
                trace["research_windows_examined"]+=1
                consider({"document_id":key,"origin":"stored_public_research","offset":lo,"end_offset":hi},
                         2,named=title in targets)
            if title in targets and len(candidates)==before:
                trace["known_without_usable_excerpt"].append({"document_id":key,"reason":"no_new_matching_research_excerpt"})
    ranked=sorted({d["id"]:d for d in [*records,*explicit_docs]}.values(),key=lambda doc:(
        -int(doc in explicit_docs),-int(doc["id"] in linked_ids),
        -len(query_terms&source_terms(doc["filename"])),doc["id"]))
    total=store.db.execute("SELECT count(*) FROM observed_documents WHERE json_extract(body,'$.status')='complete'").fetchone()[0]
    trace["truncated"]|=total>MAX_DOCS
    for doc in ranked[:MAX_DOCS]:
        if not visible(doc):
            continue
        if newer_than and doc["id"] not in new_docs:
            continue
        named=doc in explicit_docs
        if normalized(doc["filename"]) in ambiguous:
            continue
        count=doc.get("chunk_count",0)
        remaining=MAX_CHUNKS-trace["document_windows_examined"]
        if remaining<min(24,count):
            trace["truncated"]=True
            break
        trace["documents_examined"]+=1
        if len(trace["examined_indexed_files"])<12:
            trace["examined_indexed_files"].append(doc["filename"])
        before=len(candidates)
        prefix=doc.get("content_owner") or doc["id"]
        if direct:
            # Bounded literal matching uses the actual saved windows. Do not
            # re-rank generic hits first and thereby hide the required span.
            scan=min(count,remaining)
            trace["truncated"]|=scan<count
            if mode=="lines":
                first,last=conditions["lines"]
                indexed=store.db.execute(
                    """SELECT id, body FROM document_chunks WHERE id BETWEEN ? AND ?
                       AND json_extract(body,'$.first_line')<=? AND json_extract(body,'$.last_line')>=?
                       ORDER BY id LIMIT 5""",
                    (prefix+":00000000",prefix+":99999999",last,first))
                windows_iter=((int(row["id"].rsplit(":",1)[1]),json.loads(row["body"])) for row in indexed)
            else:
                windows_iter=enumerate(islice(documents.chunks(store,doc),scan))
            for i,hit in windows_iter:
                trace["document_windows_examined"]+=1
                if hit is None:
                    trace["known_without_usable_excerpt"].append({"document_id":doc["id"],"reason":"missing_chunks"})
                    break
                body=hit["text"]
                if mode=="lines":
                    first,last=conditions["lines"]
                    if hit["first_line"]>last:
                        break
                    if hit["last_line"]<first:
                        continue
                    # Match the index's newline definition; never normalize stored characters.
                    offsets=[0,*[m.end() for m in re.finditer(r"\r\n|\r|\n",body)]]
                    start=offsets[max(first-hit["first_line"],0)]
                    end=offsets[min(last-hit["first_line"]+1,len(offsets)-1)] if last-hit["first_line"]+1<len(offsets) else len(body)
                    windows=[(j,body[j:min(j+400,end)]) for j in range(start,end,400)]
                else:
                    plain=normalized(body)
                    if not any(has_term(t,plain) for t in terms):
                        continue
                    windows=[(j,body[j:j+400]) for j in (range(0,max(1,len(body)-280),120)
                             if len(body)>400 else (0,))]
                for offset,part in windows:
                    if not part.strip():
                        continue
                    # Reject unrelated probes before reading the reference from SQLite.
                    plain=normalized(part)
                    hits={t for t in terms if has_term(t,plain)}
                    if mode=="terms" and not hits.issuperset(terms):
                        if hits and (not targets or normalized(doc["filename"]) in targets):
                            consider({"document_id":doc["id"],"sha256":doc["sha256"],
                                      "chunk_id":f"{prefix}:{i:08d}","offset":offset,
                                      "end_offset":offset+len(part),"text":part},0,named=named)
                        elif not targets or normalized(doc["filename"]) in targets:
                            feedback.observe(hits)
                        continue
                    if mode=="compare" and not hits:
                        continue
                    consider({"document_id":doc["id"],"sha256":doc["sha256"],
                              "chunk_id":f"{prefix}:{i:08d}","offset":offset,
                              "end_offset":offset+len(part),"text":part},0,named=named)
        elif 0<count<=min(48,remaining):
            trace["document_windows_examined"]+=count
            try:
                hits,_=documents.evidence(store,doc,query,limit=3)
            except ValueError:
                if len(trace["known_without_usable_excerpt"])<12:
                    trace["known_without_usable_excerpt"].append({"document_id":doc["id"],"reason":"missing_chunks"})
                continue
            for hit in hits:
                # A complete compact JSON object is usable by the typed executor.
                sub=documents.excerpt(hit,query,limit=400) if len(hit["text"])>400 else hit
                offset=sub["start"]-hit["start"]
                consider({"document_id":doc["id"],"sha256":doc["sha256"],
                          "chunk_id":f"{prefix}:{int(hit['id'][1:])-1:08d}","offset":offset,
                          "end_offset":offset+len(sub["text"]),"text":sub["text"]},0,named=named)
        elif count:
            trace["truncated"]=True
            pages=_source(store,doc)
            trace["document_windows_examined"]+=min(24,count)
            for raw in pages:
                consider(raw,0,named=named)
        if named and len(candidates)==before and not any(ref["document_id"]==doc["id"] for ref in refs):
            trace["known_without_usable_excerpt"].append({"document_id":doc["id"],"reason":"no_matching_excerpt"})
    def redundant_window(ref,other):
        if (ref["chunk_id"]!=other["chunk_id"] or mode=="lines" or
                not all("offset" in r and "end_offset" in r for r in (ref,other))):
            return False
        overlap=min(ref["end_offset"],other["end_offset"])-max(ref["offset"],other["offset"])
        return overlap*2>=min(ref["end_offset"]-ref["offset"],other["end_offset"]-other["offset"])

    picked=[]
    covered=set()
    remaining_candidates=list(candidates)
    while remaining_candidates and len(picked)<MAX_ADDITIONS:
        def priority(item):
            rank,ref,hits=item
            if mode=="lines":
                return (-ref["line"],-ref.get("offset",0),ref["chunk_id"])
            return ((len(hits-covered) if mode=="compare" else 0),
                    int(not any(r["sha256"]==ref["sha256"] for r in picked)),
                    rank,-ref["line"],-ref.get("offset",0),ref["chunk_id"])
        best=max(remaining_candidates,key=priority)
        remaining_candidates.remove(best)
        _,ref,hits=best
        if (distinct(ref,picked) and not any(redundant_window(ref,r) for r in picked)
                and content_key(ref["text"]) not in {content_key(r["text"]) for r in picked}
                and (mode=="lines" or sum(r["sha256"]==ref["sha256"] for r in picked)<2)):
            picked.append(ref)
            covered.update(hits)
    # A named-source term partition is the more specific diagnosis:
    # the terms are split across the named sources, so the next step
    # is a scoped replan against one source, not partial excerpts from
    # both presented as retrieved records.  Partial navigation below
    # applies only when no such partition was observed.
    partitioned = (not joint_public_match and not trace["truncated"]
                   and len(partial_terms) >= 2
                   and any(left-right and right-left
                           for left in partial_terms.values()
                           for right in partial_terms.values()))
    if direct and mode=="terms" and not picked and partial_candidates and not partitioned:
        for _rank,ref,hits in sorted(partial_candidates,key=lambda item:item[0],reverse=True):
            if len(picked)>=MAX_ADDITIONS:
                break
            if distinct(ref,picked) and not any(redundant_window(ref,r) for r in picked):
                picked.append(ref)
                covered.update(hits)
        if picked:
            trace["match_level"]="partial"
            trace["matched_term_indexes"]=[i for i,t in enumerate(terms) if t in covered]
            trace["missing_term_indexes"]=[i for i,t in enumerate(terms) if t not in covered]
    if mode=="lines":
        first,last=conditions["lines"]
        trace["requested_lines_without_new_excerpt"]=sorted(set(range(first,last+1))-
            {i for ref in picked for i in range(ref["line"],ref["end_line"]+1)})
    if mode=="compare":
        trace["comparison_covered_terms"]=sorted(covered)
        trace["comparison_missing_terms"]=sorted(set(terms)-covered)
    if remaining_candidates:
        trace["omitted_matching_windows"]=True
        trace["truncated"]=True
    known={r["id"] for r in histories}|used_ids
    known_text=consumed|{content_key(r["text"]) for r in refs}|{content_key(r["text"]) for r in picked}
    episodes=[]
    memory_rows=()
    if not newer_than and scope!="documents":
        if direct:
            local=store.rows("episodes",384)
            trace["memory_records_examined"]=len(local)
            trace["truncated"]|=len(local)==384
            memory_rows=({**rec,"id":key} for key,rec in local if not operational_notice(rec)
                         and not rec.get("provenance",{}).get("local_document"))
        elif query_terms:
            memory_rows=memory_search(store,query,limit=6)
    for rec in memory_rows:
        text=rec.get("text","")
        h=content_key(text)
        if direct and mode=="terms" and rec["id"] not in known and h not in known_text:
            feedback.observe({t for t in terms if has_term(t,normalized(text))})
        if rec["id"] not in known and h not in known_text and (
                all(has_term(t,normalized(text)) for t in terms) if direct else related(query,text)>=.19):
            known_text.add(h)
            episodes.append({"id":rec["id"],"text":text,"scope":"saved_utterance_not_validated_fact"})
            if len(episodes)>=2:
                break
    trace["matches"]="additional_records_retrieved" if picked or episodes else (
        "known_but_not_retrieved" if trace["known_without_usable_excerpt"] else
        "no_match_in_bounded_catalogue" if trace["truncated"] else "no_match_in_searched_records")
    if not picked and partitioned:
        trace["public_term_partition"]={
            "status":"named_sources_match_different_terms","mode":"terms",
            "matches":[{"file":name,"term_indexes":[i for i,term in enumerate(terms) if term in matches]}
                       for name,matches in sorted(partial_terms.items())]}
    if direct and mode=="terms":
        trace["term_feedback"]=feedback.summary()
    trace["retrieved"]=[{k:r.get(k) for k in ("document_id","sha256","chunk_id","file","line","end_line",
                                               "offset","end_offset")} for r in picked]
    trace["memory_ids"]=[r["id"] for r in episodes]
    return picked,episodes,trace
