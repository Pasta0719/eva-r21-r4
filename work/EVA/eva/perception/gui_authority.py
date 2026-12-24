"""Read-only GUI DTO and observer authority over recognized saved references.

It consults the same native indexed scope/evaluation-partition gates as H1/H2.
It neither opens the original file nor changes cognition, sync or model routing.
An old unlabeled body is not proof of a path or evidence relationship.
"""
from __future__ import annotations

import json

from ..kernel import digest
from ..memory import MONITOR_PERMISSION_EPOCH
from .documents import evaluation_only, indexed_catalogue, indexed_metadata, require_indexed_scope
from .file_access import ReadDenied, policy

TABLES = frozenset({"episodes", "thoughts", "knowledge_claims", "events", "goals",
                    "inquiry_threads", "observation_reviews", "source_inquiries"})
MAX_NODES, MAX_LINKS, MAX_DEPTH, MAX_SCAN = 6000, 80, 18, 512


def gui_memory_revision(store):
    """Opaque stamp from the same scope as the display projection."""
    try:
        scope = policy(store)
        files = store.get("permissions", "files", {})
        monitor = store.get("operational", MONITOR_PERMISSION_EPOCH, {}).get("revision", 0)
        if type(monitor) is not int or monitor < 0 or not isinstance(files, dict):
            return None
        stamp = digest([scope.revision, scope.recovery_disarmed, [str(p) for p in scope.denied],
                        [str(p) for p in scope.on_demand], monitor, files])
        return scope.revision, monitor, stamp
    except (ReadDenied, AttributeError, ValueError, TypeError):
        return None


def _id(value):
    return isinstance(value, str) and bool(value.strip())


def _ref(value):
    return value.get("ref") if isinstance(value, dict) and isinstance(value.get("ref"), dict) else {}


class GUIProjection:
    def __init__(self, store):
        self.store = store
        self.lineage = self  # same authority for selected panels and nested DTOs
        # A projection lives for one snapshot/recall.  The scope policy,
        # linked records and document proofs do not change inside it,
        # so they are read once instead of once per row: a status
        # refresh over hundreds of rows used to repeat the same store
        # reads hundreds of times on the event loop.
        self._policy = None
        self._linked_cache = {}
        self._proved = set()
        self._document_exists = {}

    def require_document(self, key, expected=None):
        row = indexed_metadata(self.store,key)
        if row is None:
            raise ReadDenied("unproved_gui_document")
        require_indexed_scope(self.store, row)
        if expected is not None and expected != row.get("sha256"):
            raise ReadDenied("changed_indexed_snapshot")
        if evaluation_only(self.store, row):
            raise ReadDenied("evaluation_partition")
        return row

    def partitioned_learning_status(self, key, record):
        """Project status, not evidence, from a locally indexed learning run.

        The holdout and replay roles are proved by typed manifest metadata tied
        to the exact saved source hash. Never open their chunks, advertise a
        locator or restore free-form text/results from this projection.
        """
        sources=record.get("sources")
        counts=record.get("example_counts")
        state=record.get("state")
        if (not isinstance(key,str) or len(key)!=64 or any(c not in "0123456789abcdef" for c in key)
                or record.get("id")!=key or type(state) is not str or state not in {
                    "evaluating","replaying","applied","adopted","rejected","interrupted","failed","access_unavailable"}
                or type(sources) is not dict or set(sources)!={"training","holdout","replay"}
                or type(counts) is not dict or set(counts)!=set(sources)):
            return None
        seen=set()
        try:
            for split, refs in sources.items():
                count=counts[split]
                if type(count) is not int or not 1<=count<=(4 if split=="replay" else 36):
                    return None
                if type(refs) is not list or not 1<=len(refs)<=min(4,count):
                    return None
                for ref in refs:
                    # No guessed lineage for unsupported historical receipt or
                    # human-report shapes; no widening of general recall.
                    if type(ref) is not dict or set(ref)!={"document_id","sha256"}:
                        return None
                    ident, sha=ref["document_id"],ref["sha256"]
                    if (not _id(ident) or len(ident)>160 or ident in seen or type(sha) is not str
                            or len(sha)!=64 or any(c not in "0123456789abcdef" for c in sha)):
                        return None
                    seen.add(ident)
                    doc=indexed_metadata(self.store,ident)
                    if doc is None or doc.get("status")!="complete" or doc.get("sha256")!=sha:
                        return None
                    require_indexed_scope(self.store,doc)
                    role=doc.get("evaluation_manifest")
                    if split=="training":
                        if role is not None:
                            return None
                    elif (type(role) is not dict or type(role.get("version")) is not int
                          or role["version"]!=1 or role.get("split")!=split or role.get("sha256")!=sha):
                        return None
        except (ReadDenied, AttributeError, ValueError, TypeError, RecursionError, OverflowError):
            return None
        view={"id":key,"state":state,"projection":"partitioned_status_only","example_counts":dict(counts)}
        gap=record.get("gap")
        if type(gap) is str and gap in {"information","knowledge","capability","unclear"}:
            view["gap"]=gap
        score=record.get("holdout_score")
        if type(score) in (int,float) and 0<=score<=1:
            view["holdout_score"]=score
        return view

    def file_observations(self):
        # Operator lifecycle UI needs only status/metadata, not parsed AST.
        chosen=[]
        for row in indexed_catalogue(self.store,limit=12):
            try:
                require_indexed_scope(self.store,row)
            except ReadDenied:
                continue
            keys=("filename","status","stages","chunk_count","analysis_status","error")
            chosen.append((row["id"],{k:row[k] for k in keys if row.get(k) is not None}))
        return chosen

    def allows(self, body, *, scope_only=False):
        try:
            self._walk(body, scope_only=scope_only)
        except (ReadDenied, AttributeError, ValueError, TypeError, RecursionError, OverflowError):
            return False
        return True

    def _walk(self, body, *, scope_only=False):
        # No natural-language descendant guesses. Follow exact existing keys.
        pending=[(body,0,scope_only)]
        if self._policy is None:
            self._policy = policy(self.store)
        control=self._policy
        restricted=bool(control.denied or control.recovery_disarmed)
        seen=set()
        proved=set()
        steps=0

        def linked(table,key):
            if not _id(key) or (table,key) in seen:
                return
            if len(seen)>=MAX_LINKS:
                raise ReadDenied("gui_lineage_bound")
            seen.add((table,key))
            if (table,key) not in self._linked_cache:
                self._linked_cache[(table,key)] = self.store.get(table,key)
            value=self._linked_cache[(table,key)]
            if isinstance(value,dict):
                pending.append((value,depth+1,only or table=="inquiry_threads"))
            elif restricted:
                raise ReadDenied("unproved_gui_lineage")

        def document(key, expected=None, origin=None):
            if not _id(key):
                return
            if origin=="saved_memory":
                linked("episodes",key)
                return
            if key not in self._document_exists:
                self._document_exists[key] = bool(self.store.db.execute(
                    "SELECT 1 FROM observed_documents WHERE id=?", (key,)).fetchone())
            if self._document_exists[key]:
                proof=(key,None if only else expected)
                if proof not in proved and proof not in self._proved:
                    self.require_document(*proof)
                    proved.add(proof)
                    self._proved.add(proof)
                return
            if origin=="stored_public_research":
                from ..cognition.research_origin import source
                if source(self.store,key):
                    return
            if origin=="human_report":
                event=self.store.get("events",key,{})
                if event.get("source")=="human" and event.get("event_type")=="cognition_reply":
                    attachment=(event.get("content") or {}).get("attachment")
                    if attachment:
                        pending.append((attachment,depth+1,only))
                    return
            if restricted:
                raise ReadDenied("unproved_gui_document")

        while pending:
            node,depth,only=pending.pop()
            steps+=1
            if steps>MAX_NODES or depth>MAX_DEPTH:
                raise ReadDenied("gui_lineage_bound")
            if isinstance(node,list):
                if len(node)>MAX_NODES:
                    raise ReadDenied("gui_lineage_bound")
                pending.extend((v,depth+1,only) for v in node if isinstance(v,(dict,list)))
                continue
            if not isinstance(node,dict):
                continue
            if len(node)>MAX_NODES:
                raise ReadDenied("gui_lineage_bound")
            mode=node.get("origin")
            mode=mode if isinstance(mode,str) else None
            document(node.get("document_id"),node.get("sha256"),mode)
            if mode=="saved_memory":
                linked("episodes",node.get("record_id"))
            ids=node.get("document_ids")
            refs=node.get("source_refs")
            if isinstance(ids,list):
                for key in ids:
                    document(key)
            if isinstance(refs,list):
                for ref in refs:
                    if isinstance(ref,dict):
                        document(ref.get("document_id") or ref.get("id"),ref.get("sha256"),ref.get("origin"))
            table,key=node.get("table"),node.get("id",node.get("record"))
            if table=="observed_documents" or node.get("record_type")=="source_snapshot":
                document(key,node.get("sha256"))
            elif table in ("episodes","inquiry_threads","experience_learning"):
                linked(table,key)
            elif table=="operational" and isinstance(key,str) and key.startswith("cognition-session:"):
                linked(table,key)
            for name in ("session_id","parent_id","child_id"):
                sid=node.get(name)
                if isinstance(sid,str) and sid.startswith("cognition-session:"):
                    linked("operational",sid)
            if node.get("kind")=="cognition_session":
                for key in node.get("experience_ids") or ():
                    linked("episodes",key)
            if node.get("activity_route")=="local_inquiry" and _id(node.get("origin_id")):
                linked("inquiry_threads",node["origin_id"])
            for event_id in node.get("triggering_event_ids") or ():
                linked("events",event_id)
            citation=_ref(node.get("source_citation"))
            usable_citation=_id(citation.get("document_id")) or (
                citation.get("origin")=="saved_memory" and _id(citation.get("record_id")))
            if restricted and node.get("source_citation") is not None and not usable_citation:
                raise ReadDenied("unproved_gui_lineage")
            if restricted and node.get("local_document") is True and not (
                    _id(node.get("document_id")) or
                    isinstance(ids,list) and any(_id(x) for x in ids) or
                    isinstance(refs,list) and any(isinstance(r,dict) and _id(r.get("document_id") or r.get("id")) for r in refs)
                    or isinstance(node.get("session_id"),str) and node["session_id"].startswith("cognition-session:")
                    or usable_citation):
                raise ReadDenied("unproved_gui_lineage")
            pending.extend((v,depth+1,only) for v in node.values() if isinstance(v,(dict,list)))

    def get(self, table, key, record=None):
        if table not in TABLES or not _id(key):
            return None
        if record is None:
            record=self.store.get(table,key)
        if not isinstance(record,dict):
            return None
        if table=="goals":
            origins=record.get("originating_events") or []
            evidence=record.get("planning_evidence_ids") or []
            if not isinstance(origins,list) or not isinstance(evidence,list) or len(origins)+len(evidence)>MAX_LINKS:
                return None
            records=[record]
            for ident in origins:
                if isinstance(ident,str) and ident.startswith("cognition-session:"):
                    records.append({"session_id":ident})
                elif isinstance(ident,str) and (event:=self.store.get("events",ident)):
                    records.append(event)
            for ident in evidence:
                if isinstance(ident,str) and self.store.db.execute(
                        "SELECT 1 FROM observed_documents WHERE id=?", (ident,)).fetchone():
                    records.append({"table":"observed_documents","id":ident})
            return record if self.allows(records) else None
        return record if self.allows(record,scope_only=table in ("inquiry_threads","source_inquiries")) else None

    def visible(self, table, limit, *, eligible=lambda _:True):
        if table not in TABLES or type(limit) is not int or not 0<=limit<=MAX_SCAN:
            raise ValueError("invalid_gui_projection_limit")
        selected=[]
        if not limit:
            return selected
        # callers projecting a batch take the same transaction as the stamp.
        # Bodies come back in the same query: one round trip for the
        # scan window instead of a separate read per row.
        rows=self.store.db.execute(
            f"SELECT id,body FROM {table} ORDER BY updated DESC,id LIMIT ?", (MAX_SCAN,))
        for key, body in rows:
            try:
                record=json.loads(body)
            except (TypeError, ValueError):
                continue
            row=self.get(table,key,record)
            if row is not None and eligible(row):
                selected.append((key,row))
                if len(selected)>=limit:
                    break
        return selected

    def displayed_workspace(self, state):
        def allowed(record):
            if not isinstance(record,dict):
                return False
            key=record.get("event_id")
            return (not isinstance(key,str) or self.get("events",key) is not None) and self.allows(record)
        view=dict(state) if isinstance(state,dict) else {}
        for field in ("unresolved_questions","contributions"):
            rows=view.get(field)
            if isinstance(rows,list):
                view[field]=[record for record in rows if allowed(record)]
        recent=view.get("recent_event")
        if isinstance(recent,str) and self.get("events",recent) is None:
            view.update(recent_event=None,attention=[],recalled_ids=[])
        elif isinstance(view.get("recalled_ids"),list):
            view["recalled_ids"]=[key for key in view["recalled_ids"] if self.get("episodes",key) is not None]
        current=view.get("current")
        if ((isinstance(current,dict) and not allowed(current)) or
                (isinstance(current,str) and self.get("thoughts",current) is None)):
            view["current"]=None
        return view

    def recall(self,query,embedding=None):
        # The calling GUI's optional strictly local embedding receives only
        # the user's query, not any result rows or old record body.
        from ..memory import search
        from .documents import evidence, find_document
        def projected(**options):
            return [row for row in search(self.store,query,32,**options)
                    if isinstance(row.get("id"),str) and self.get("episodes",row["id"]) is not None][:8]
        local=projected()
        if embedding is not None:
            space,vector=embedding
            semantic=projected(space=space,embedded=vector)
            if semantic:
                local=list({row["id"]:row for row in (*local,*semantic)}.values())
                local.sort(key=lambda row:-row["score"])
        doc,_=find_document(self.store,query,metadata_first=True)
        if doc and doc.get("chunk_count"):
            self.require_document(doc["id"],doc["sha256"])
            hits,_=evidence(self.store,doc,query,limit=3)
            local=[{"id":f"{doc['id']}:{hit['id']}","score":1.,"kind":"source_excerpt",
                    "text":f"{doc['filename']}:{hit['first_line']}–{hit['last_line']}\n{hit['text']}",
                    "timestamp":doc["stages"]["read"]} for hit in hits]+local
        return local[:8]
