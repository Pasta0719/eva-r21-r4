"""Shared read-only evidence acquisition. Providers do not submit model requests."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from ..perception.documents import bare_scope_text, evaluation_provenance, evidence, excerpt, reference, static_report, STATE_LABELS
from ..memory import operational_notice, search
from pathlib import PurePosixPath
from .conversation_focus import Resolution, resolve
from .continuity import history_records, topic_score
from .self_model import (ANAPHORA, PERSON, requested, render as render_self,
                         separate_public_research_status, snapshot)
from .source_walk import retrieve, render, wants_walk
from .source_facts import wanted
from .source_graph import observation_bundle, explain_bundle
from .evidence_bundle import collect
from .observation_review import reviewed_evidence
from . import experience_context as experiences

# These families influence retrieval, not reply text, file names or function IDs.
TOPICS = (
    (r"質問|回答|返事|返答|応答|対話|発言|話しかけ|返して|聞いた|会話|reply|response|chat|message", "chat reply dialogue"),
    (r"順序|順番|前後|先に|後から|どちらから|並び|割り込|追い越|行き違|FIFO|turn order", "order sequence queue ordered"),
    (r"考え|思考|活動|研究|自律|裏で|別(?:の|に進めている)(?:仕事|作業)|(?:自分|自身|君|そちら)の(?:仕事|作業|調査)|バックグラウンド|background|worker", "think background activity deliberation"),
    (r"途中|同時|待[つちっ]|待機|生成中|作っている|返す間|返答中|止ま|進み|続[くけ]|保留|止め|並行|pause|pending|concurrent", "wait pending schedule process pause resume"),
    (r"画面|表示|届|見え|描画|render|display", "display paint output"),
    (r"どう動|仕組|どう処理|内部|手順|経路|流れ|挙動|内部の設計|実装|code|implementation|workflow", "process implementation flow"),
)
INWARD = re.compile(r"あなた|君|そっち|そちら|きみ|自分|エヴァ|EVA|私が.{0,12}(?:送|聞|質問)|"
                    r"こちらが.{0,12}(?:送|聞|質問)|(?:質問|返事|回答).{0,15}(?:され|している|まで|とき|中)",re.I)
DISAVOW = re.compile(r"(?:コード|ソース|実装|観測した資料).{0,8}(?:ではなく|抜きで|は不要|は見ない)",re.I)
EXTERNAL = re.compile(r"(?:一般論|一般的|他のAI|他のサービス|一般には|通常のAI|ChatGPTでは)",re.I)
RUNTIME = re.compile(r"(?:直近|実行記録|履歴|実際に起き|実測|過去に|さっき|記録にある|したこと)",re.I)


def intent(text):
    clean=bare_scope_text(text)
    selected=tuple(i for i,(pattern,_) in enumerate(TOPICS) if re.search(pattern,clean,re.I))
    self_process = bool(not DISAVOW.search(clean) and not EXTERNAL.search(clean)
                        and INWARD.search(clean) and len(selected)>=2 and set(selected)&{1,2,3,4,5})
    return self_process, " ".join(TOPICS[i][1] for i in selected), selected


def document_anchor(store,text):
    """Name equivalents without file extension; no recent-file substitution."""
    clean=bare_scope_text(text).casefold()
    potential={}
    for meta in store.db.execute("""
        SELECT id, json_extract(body,'$.filename') AS filename,
          json_extract(body,'$.origin') AS origin, json_extract(body,'$.sha256') AS sha
        FROM observed_documents ORDER BY updated DESC LIMIT 192
    """):
        if not isinstance(meta["filename"],str):
            continue
        name=PurePosixPath(meta["filename"]).stem.casefold()
        if len(name)>=3 and (name in clean or name in text.casefold()) and not re.search(
                re.escape(name)+r"[」』`\s]*(?:ではなく|じゃなく|は不要|は除外)",text,re.I):
            potential.setdefault(meta["origin"] or meta["id"],meta)
    if len({row["sha"] or row["id"] for row in potential.values()})==1:
        return store.get("observed_documents",next(iter(potential.values()))["id"])
    return None


def shared_memory(store, text, event=None, *, private=True, exclude=(), relevant_only=False):
    memories={}
    if event:
        for key in event.get("related_memory_ids",[])[:12]:
            if row:=store.get("episodes",key):
                memories[key]={"id":key,**row,"score":1.}
    try:
        found=search(store,text,8)
    except (OSError,ValueError):
        # Memory ranking can depend on the current verified genome.
        found=[]
    for row in found:
        # Ranking embeddings (especially broad episode matches) are a candidate
        # signal, not permission to inject unrelated material into a new task.
        if relevant_only and topic_score(text,row["text"]) < .22:
            continue
        memories.setdefault(row["id"],row)
    return [row for key,row in memories.items() if key not in exclude
            and not row.get("provenance",{}).get("local_document") and not operational_notice(row)
            and not evaluation_provenance(store,row.get("provenance"))
            and (private or not row.get("provenance",{}).get("private"))]


@dataclass
class Bundle:
    query: str
    rows: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)
    next_self: dict = field(default_factory=dict)
    self_state: dict | None = None
    public_research_status: bool = False
    issues: list = field(default_factory=list)
    fallback: list = field(default_factory=list)
    code_required: bool = False
    scopes: set = field(default_factory=set)

    def add(self, provider, content, *, label="", token=None, identity=None, private=True, tag=None):
        if not content:
            return
        c=content if isinstance(content,str) else json.dumps(content,ensure_ascii=False,separators=(",",":"))
        self.rows.append({"id":token or f"R{len(self.rows)+1}","text":c,"provider":provider,
                          "label":label,"record_id":identity,"private":private,"tag":tag})


def _source(app, bundle, resolution, trace, *, inferred, expansion, topics):
    store=app.store
    text=bundle.query
    doc, issue, files=resolution.document,resolution.issue,resolution.explicit
    graph=None
    if (inferred or ((doc or files or issue) and wants_walk(text,anchor=doc,explicit=files))) and not (
        issue and len(set(files))<2
    ):
        # Anchor an explicit or contextual referent; never pin an inferred scope to
        # the last file. Rank across saved versions; typed graph retries internally.
        anchor=doc if files or resolution.previous_query else None
        graph=retrieve(store,text+" "+expansion if inferred else text, anchor, files)
        detail,refs=render(graph)
        roles=wanted(text,topics)
        checks=[]
        if roles:
            selected={}
            for idx in graph.get("index",{}).values():
                for fact in idx.logic:
                    if fact["kind"] in roles:
                        selected.setdefault(fact["kind"],(idx.doc,fact))
            for rec,fact in selected.values():
                title=rec.get("installed_relative") or rec["filename"]
                label=reference({"filename":title},fact["first"],fact["last"])
                checks.append(f"{fact['text']} {label}")
                bundle.add("behavior",fact["text"],label=label,identity=rec["id"],tag=fact["kind"])
                refs.extend({"id":rec["id"],"sha256":rec["sha256"],"line":line,"kind":"logic"}
                            for line in {fact["first"],fact["last"]})
            if checks:
                bundle.fallback.append("コードで確認できた条件：\n"+"\n".join(checks))
        bundle.provenance["source_refs"]=refs
        docids=list(dict.fromkeys(r["id"] for r in refs))
        if docids:
            bundle.provenance["document_ids"]=docids
        if trace:
            trace.stage("retrieval","symbol_expansion", searched=graph["searched"], rounds=graph["rounds"],
                        recovered_edges=len(graph["edges"]), evidence=refs, limits_reached=graph["omitted"],
                        missing_kinds=[g[-1] for g in graph["gaps"]]+[g[-1] for g in graph["observed_gaps"]],
                        graph_status=graph["status"])
        if detail and refs:
            # Independent passages are available to the reasoner, not just a
            # prewritten list. Each description and each citation stays bound.
            by_id={}
            for ref in refs:
                by_id.setdefault(ref["id"],[]).append(ref)
            # Keep coverage across files before filling remaining context.
            sections=[ln for ln in detail.splitlines() if ln.startswith(("-", "入力側", "表示側", "渡される", "結果通知", "コード上"))]
            idx=graph.get("index",{})
            for key, matched in list(by_id.items())[:6]:
                unit_index=idx.get(key)
                if unit_index is None:
                    continue
                record=unit_index.doc
                title=record.get("installed_relative") or record["filename"]
                marker="["+title+":"
                relevant=[s for s in sections if marker in s][:6]
                witness=[]
                for ref in matched[:6]:
                    pos=ref["line"]-1
                    line=unit_index.lines[pos].strip()[:150] if pos<len(unit_index.lines) else ""
                    witness.append(f"{pos+1}: {line}")
                label=", ".join(marker+str(ref["line"])+"]" for ref in matched[:4])
                bundle.add("code", "\n".join([*relevant,*witness])[:880], label=label, identity=key)
            bundle.fallback.append(detail)
        elif detail:
            bundle.issues.append(detail)
        if inferred and not refs:
            bundle.issues.append("自分の稼働の仕組みを説明できる関連コードは、検索した観測から確認できません。")
        if graph["gaps"] or graph["observed_gaps"] or graph["omitted"]:
            names=[f"{g[1]} / {g[2]} ({g[-1]})" for g in graph["gaps"][:4]]
            names += [f"{name} ({status})" for name,status in graph["observed_gaps"][:4]]
            if names:
                bundle.issues.append("未照合の参照: "+"、".join(names))
    if not bundle.rows and len({name.casefold() for name in files})>1:
        related=observation_bundle(store,files)
        bundle.provenance["document_ids"]=[d["id"] for d in related["documents"].values()]
        detail=explain_bundle(related)
        if trace:
            trace.stage("retrieval","document_index",found=len(related["documents"]),
                        absent=len(related["missing"]), evidence_edges=len(related["relationships"]))
        if related["documents"]:
            bundle.add("document", detail)
        bundle.fallback.append(detail)
    elif not bundle.rows and (doc or issue) and not inferred:
        if issue:
            bundle.issues.append(issue)
        elif doc:
            bundle.provenance.update(document_id=doc["id"],sha256=doc.get("sha256"))
            status=doc["status"]
            if trace:
                trace.stage("retrieval","observed_document",document_id=doc["id"],interpretation_state=status)
            if status in {"waiting","reading","failed"} or not doc.get("chunk_count"):
                bundle.issues.append(f"{doc['filename']}：{STATE_LABELS[status]}。"+
                                     (f" {doc['error']}" if doc.get("error") else ""))
            else:
                query=text+("\n"+resolution.previous_query if resolution.previous_query else "")
                try:
                    hits,symbols=evidence(store,doc,query,limit=4)
                except (ValueError,KeyError,TypeError):
                    hits,symbols=[],[]
                    bundle.issues.append(f"{doc['filename']}の観測記録はありますが、保存断片を取得できません。")
                if hits:
                    hits=[excerpt(h,query) for h in hits]
                    if trace:
                        trace.stage("retrieval","matched_excerpt_bundle",document_id=doc["id"],observed_sha256=doc["sha256"],
                            symbol_matches=len(symbols), ranges=[{"chunk_id":h["id"],"first_line":h["first_line"],
                            "last_line":h["last_line"]} for h in hits],continued_reference=bool(resolution.previous_query))
                    for h in hits[:3]:
                        bundle.add("document",h["text"],label=reference(doc,h["first_line"],h["last_line"]),
                                   token=h["id"],identity=doc["id"])
                    bundle.meta.update(source=doc["filename"],state=status, static_symbols=[
                        {**s,"calls":s.get("calls",[])[:10],"awaits":s.get("awaits",[])[:6]} for s in symbols[:5]])
                    origin="インストール内のファイルを観測した時点の内容" if doc.get("installed_relative") else "実行中のEVAと同一とは確認していない写し"
                    bundle.meta["lead"]=f"観測した {doc['filename']}（SHA-256 {doc['sha256'][:12]}…）。{origin}。"
                    fallback=static_report(doc,[excerpt(h,query,limit=390) for h in hits],symbols)
                    if status!="complete":
                        fallback=f"状態：{STATE_LABELS[status]}。\n"+fallback
                    bundle.fallback.append(fallback)
                    bundle.provenance["citations"]=[hits[0]["id"]]
    return graph


def acquire(app, text, *, mode="dialogue", event=None, before_turn=None, trace=None,
            prior_doc=None, prior_self=None, cognition_thread=None):
    """Common, bounded collect → check → expand pipeline for both consumers."""
    private=(mode=="dialogue" or bool((event or {}).get("provenance",{}).get("private")))
    prior_self=prior_self or {}
    web_status, other=(separate_public_research_status(text) if mode=="dialogue" else (False,text))
    if web_status:
        text=other
    result=Bundle(text,public_research_status=web_status)
    if web_status and not other:
        result.next_self=prior_self
        if trace:
            trace.stage("scope","public_research_status")
            trace.stage("retrieval","live_operator_state_only")
        return result
    inferred, expansion, topics=intent(text)
    if cognition_thread:
        from .session import dialogue_context
        context=dialogue_context(app,cognition_thread)
        result.scopes.add("cognition_session")
        result.provenance.update(local_document=True,session_id=context["session_id"])
        result.add("activity",{k:v for k,v in context.items() if k!="sources"},
                   identity=context["session_id"],label="対応する認知セッション")
        for ref in context["sources"]:
            result.add("document",ref["text"],identity=context["session_id"],
                       label=f"{ref['file']}:{ref['line']}–{ref['end_line']}")
        result.fallback.append("この発言を、関連する認知活動「"+context["focus"]+"」に照合しました。")
        return result
    resolution=resolve(app.store,text,prior_doc or {}) if private else None
    if resolution and inferred and not resolution.explicit and resolution.issue and not re.search(
            r"前の資料|さっきの資料|先ほどの資料|別の観測版|指定された時期",text):
        # A prior multi-file referent does not override a new workflow question.
        resolution=Resolution(None)
    if resolution and not (resolution.issue or resolution.explicit):
        if implicit:=document_anchor(app.store,text):
            if not resolution.previous_query:
                resolution=Resolution(implicit, explicit=(implicit["filename"],))
    observed=bool(resolution and (resolution.document or resolution.issue or resolution.explicit))
    recalled,experience_focus=(experiences.select(app.store,text,mode=mode,event=event,before_turn=before_turn)
                              if private else ([],False))
    # Questions about decisions made from observations are about experiences,
    # not implicitly about the implementation of the source-reading pipeline.
    explicit_source=bool(resolution and resolution.explicit) or bool(re.search(r"ソースコード|実装|呼び出し|関数|コード",text))
    if mode=="activity":
        experience_focus=bool(recalled and experience_focus)
    if mode=="dialogue" and experience_focus and not explicit_source:
        observed=inferred=False
    source_selected=private and (observed or inferred)
    if recalled or experience_focus:
        result.meta["experiences"]=recalled
        if mode=="dialogue":
            result.scopes.add("experience")
            result.provenance["local_document"]=True
            if not recalled:
                result.issues.append("今回確認した記録の範囲では、関連する経験を特定できませんでした。記録がないとは断定しません。")
    if trace:
        trace.stage("scope","source_bundle" if resolution and len(set(resolution.explicit))>1 else
                    "unresolved_source" if resolution and resolution.issue and not resolution.document else
                    "source" if observed else "inferred_source" if source_selected else "conversation_or_self",
                    named_references=len(resolution.explicit) if resolution else 0,
                    contextual_anchor=bool(resolution and resolution.previous_query))
        trace.stage("retrieval","not_resolved" if resolution and resolution.issue and not resolution.document
                    else "dialogue_and_self_records")
    if source_selected:
        result.scopes.add("source")
        result.provenance["local_document"]=True
        result.code_required=bool(inferred or observed)
        graph=_source(app,result,resolution,trace,inferred=inferred and not observed,expansion=expansion,
                      topics=topics)
    else:
        graph=None
    for item in recalled:
        result.add("experience", experiences.describe(item), label=experiences.label(item),
                   identity=item["id"], tag=item["kind"])
    memory=shared_memory(app.store,text,event,private=private,exclude=(before_turn,),relevant_only=mode=="activity")
    if (not source_selected or inferred) and not experience_focus:
        for row in memory[:3]:
            if row.get("kind") in {"assistant","dialogue"}:
                continue
            if mode=="dialogue" and app.settings["allow_remote_chat"] and row.get("provenance",{}).get("private") and not inferred:
                continue
            result.add("memory",str(row.get("text",""))[:250],identity=row["id"],
                       private=bool(row.get("provenance",{}).get("private")))
    result.meta["memories"]=memory
    old=prior_self.get("facets",[]) if ANAPHORA.match(text) else []
    facets, excluded=requested(text,old)
    if experience_focus:
        # Retrospective coverage is not supplied by the static list of active
        # goals or older skill summaries. Explicit identity / DNA questions can
        # still be answered with the canonical current-state ledger.
        families,_,_=experiences.scope(text,mode)
        if "activity" in families and not re.search(r"現在の(?:目標|目的)|活動中|まさに今|本来の目的",text):
            facets=tuple(f for f in facets if f not in {"goals","motive","current_activity"})
        if families & {"experiment","acquisition","revision"} and not re.search(r"現在の(?:世代|DNA)|何世代|個体ID|一覧",text,re.I):
            facets=tuple(f for f in facets if f not in {"experiments","acquisition","effects","goals","motive","capabilities","improvement"})
    # A workflow question describes behavior, not an inventory of unrelated
    # abilities. Include self facets only if the clauses request them.
    fetch_self=bool(facets and (not inferred or set(facets)&{"lineage","usage","effects","identity"}))
    if fetch_self and private:
        state=snapshot(app,text,with_usage=bool(set(facets)&{"usage","effects"}))
        report,focus=render_self(facets,state,text,prior_self.get("skill_ids",[]) if old else [])
        result.self_state=state
        result.next_self={"facets":list(facets),"skill_ids":focus,"generation":state.get("generation")}
        if not observed or re.search(r"世代|DNA|ゲノム|能力|目的",text,re.I):
            for facet in facets:
                detail,_=render_self((facet,),state,text,prior_self.get("skill_ids",[]) if old else [])
                if not any(r["text"]==detail for r in result.rows if r["provider"]=="self"):
                    result.add("self",detail,label="個体の保存状態",tag=facet)
            result.fallback.append(("現在の稼働状態：\n" if observed else "")+report)
            result.scopes.add("self")
            if observed:
                result.provenance.setdefault("evidence_scopes",[]).append("現在の稼働状態")
    if (inferred or RUNTIME.search(text)) and private and not experience_focus:
        records=history_records(app.store,text,local=True)
        for row in records[:2]:
            data={k:v for k,v in row.items() if k in {"description","activity","result","kind","reason","hypothesis","topic","status","at","origin_excerpt","origin_type","result_ids"}}
            if data:
                result.add("activity",data,label="稼働履歴（コード上の経路とは別）",identity=row.get("id"))
    if doc_ids:=result.provenance.get("document_ids") or ([result.provenance["document_id"]] if result.provenance.get("document_id") else []):
        if mode == "dialogue" and source_selected:
            # Observed research aids the same retrieval pipeline, but only an
            # exact, query-matched source quote is supplied as evidence. No
            # hypothesis or generated prose enters the answer as a fact.
            for row in reviewed_evidence(app.store,text,allowed_documents=set(doc_ids),limit=1):
                if any(row["text"] in entry["text"] for entry in result.rows):
                    continue
                result.add("document",row["text"],label=reference(
                    {"filename":row["label"]},row["line"]),identity=row["document_id"],tag="reviewed_raw_quote")
                result.provenance.setdefault("observation_review_ids",[]).append(row["review_id"])
        extra,next_self=collect(app,text,doc_ids,prior_self)
        result.next_self=next_self or result.next_self
        for section in extra:
            if section.scope=="現在の稼働状態" and "self" in result.scopes:
                continue
            result.add("runtime" if section.references else "scope",section.text,label=section.scope,
                       identity=next(iter(section.references),None))
            result.fallback.append(f"{section.scope}：\n{section.text}")
            result.provenance.setdefault("evidence_scopes",[]).append(section.scope)
            result.provenance.setdefault("runtime_receipt_ids",[]).extend(section.references)
    if getattr(app, "daily", None) is not None and mode == "dialogue" and not result.code_required:
        from ..daily import dialogue_sources
        for ref in dialogue_sources(app.store, text):
            source_row=app.store.get("research_sources",ref["document_id"]) or {}
            provider=source_row.get("provider","公開資料")
            # Saved public material carries its retrieval date so a
            # stale excerpt is never presented as current; the fresh
            # lookup route runs first and this is only its fallback.
            retrieved=str(source_row.get("retrieved_at") or "")[:10]
            freshness=f"（{retrieved}取得）" if retrieved else "（取得日不明）"
            result.add("research", ref["text"],
                       label=ref["file"] + freshness + " (" + ref["url"] + ")",
                       identity=ref["document_id"], tag="public_source_excerpt")
            result.provenance.setdefault("public_source_ids", []).append(ref["document_id"])
            result.fallback.append(f"{provider}の資料「{ref['file']}」{freshness}（{ref['url']}）\n{ref['text']}")
    # Background reads precisely the same providers, never exposes them on a
    # remote inference request. Content is kept in-context, not shared storage.
    if trace:
        trace.stage("retrieval",trace.rows["retrieval"]["status"],
                    context_providers=sorted({r["provider"] for r in result.rows}),
                    unresolved=len(result.issues), consumers="shared_acquisition",
                    workflow_facets=list(topics), self_facets=list(facets) if fetch_self and private else [])
    return result
