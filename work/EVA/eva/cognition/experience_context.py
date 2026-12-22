"""Read-only projections of existing EVA ledgers, shared by local reasoning.

A projection points at a saved record, never duplicates it as knowledge. Access
receipts record what reached/was cited in an inference, not its hidden reasoning.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone

from ..kernel import digest, now
from ..learning import policy_value
from ..perception.documents import bare_scope_text
from .proposal_checks import source_terms
from .continuity import topic_score, overlap

FAMILIES = {
    "revision": r"仮説|予想|見立て|見解|認識|思い込|考え[をが](?:変|改|修|訂)|考え直|考え.{0,12}(?:変わ|誤り)|見直|覆[っし]|訂正|判断.{0,12}(?:変|修正)|revis|changed.{0,12}(?:mind|view)",
    "experiment": r"実験|実測|試験|テスト|測定|検証結果|評価結果|experiment|test result",
    "acquisition": r"能力.{0,12}(?:獲得|身につ|採用)|獲得.{0,12}(?:能力|技能)|習得|身に[つ付]け|何を学[んび]|学習.{0,8}(?:成果|結果)|acquir|learned skill",
    "activity": r"関心|取り組|進めて|活動|調べて|検討|研究|何に興味|interest|doing|activity",
    "dialogue": r"話した|前.{0,4}(?:対話|会話)|やり取り|伝えた|聞いた|conversation",
    "observation": r"観測|読んだ|資料|根拠|observ",
    "knowledge": r"確定知識|裏付けられた|分かっていること|verified knowledge",
}
OWN = re.compile(r"自身|自分|エヴァ|EVA|きみ|君|あなた|you",re.I)
RECENT = re.compile(r"最近|直近|近頃|このところ|ここのところ|今日は|今日の|今[日週月]|ここ数|先ほど|さっき|recent|lately",re.I)
GENERAL = re.compile(r"一般論|一般的|とは何|定義とは|仮に|架空の|他のAI|in general",re.I)
EXPECTED = {
    "revision": {"revision"},
    "experiment": {"experiment"},
    "acquisition": {"acquisition"},
    "activity": {"activity","revision","observation","experiment","acquisition"},
    "dialogue": {"dialogue"},
    "observation": {"observation","revision"},
    "knowledge": {"knowledge"},
}


def scope(query, mode):
    plain=bare_scope_text(query)
    recent=bool(RECENT.search(plain))
    families={key for key,expr in FAMILIES.items() if re.search(expr,plain,re.I)}
    explicit=bool(families and (recent or OWN.search(plain)) and not GENERAL.search(plain))
    if mode=="dialogue" and not explicit:
        # Still allow topic-bound recall for specific personal experience requests.
        explicit=bool(families & {"revision","acquisition","experiment","dialogue"} and
                     not GENERAL.search(plain) and re.search(r"以前|経緯|記録|実際|何があっ|どうなっ|何をした|how did",plain,re.I))
    if mode=="dialogue":
        retrospective=bool(recent or re.search(
            r"以前|過去|経緯|履歴|記録|実際に(?:行|試|獲得|使)|行った|得た|したとき|何があっ|どうなっ|何をした|how did",plain,re.I))
        explicit=explicit and (retrospective or "revision" in families)
        if re.search(r"処理|順序|返事|応答|動く|仕組|呼び出し|行目",plain) and not retrospective:
            explicit=False
    if families & {"revision","experiment","acquisition","dialogue","knowledge"}:
        families.discard("activity")
        if families & {"revision","experiment","acquisition"}:
            families.discard("observation")  # context for the requested event, not a second request for raw documents
    return families,recent,explicit


def short(x,n=120):
    return str(x or "").strip()[:n]


def ref(table,key,**coords):
    return {"table":table,"id":key,**coords}


def card(kind,status,table,key,at,headline,fields,*,extra=(), parents=(), part=None):
    identity=digest(["experience",table,key,part])
    return {"id":identity,"kind":kind,"status":status,"at":at,"headline":short(headline,125),
            "details":fields,"refs":[ref(table,key,**({"entry":part} if part is not None else {})),*extra],
            "parents":list(parents)}


def _stamp(value):
    if not isinstance(value,str):
        return 0.
    try:
        instant=datetime.fromisoformat(value)
        return instant.replace(tzinfo=instant.tzinfo or timezone.utc).timestamp()
    except (ValueError, OverflowError, OSError):
        return 0.


def read_cards(store,limit=28):
    from ..perception.documents import evaluation_only, evaluation_provenance, evaluation_refs
    from .inquiry_threads import InquiryThreads
    resolve_source=InquiryThreads(store,None).extract
    from .session import visible_memory
    for key,row in visible_memory(store,limit,with_entry_digest=True):
        kind={"interpretation":"activity","measured_result":"experiment","skill_result":"acquisition"}.get(row["kind"],"activity")
        provenance=row.get("provenance") or []
        if isinstance(provenance,dict):
            provenance=[provenance["ref"]] if provenance.get("ref") else []
        evidence=[ref("observed_documents",r["document_id"],file=r.get("file"),chunk=r.get("chunk_id"),
                    line=r.get("line"),end_line=r.get("end_line"),sha256=r.get("sha256")) for r in provenance
                    if r.get("document_id")]
        paired, development_ref = None, None
        if "paired_research" in row:
            from . import development_records
            refs = store.rows("operational", 2, kind=development_records.KIND,
                             session=row["session_id"], receipt=row.get("isolated_outcome_receipt"))
            if len(refs) == 1:
                development_ref, _ = refs[0]
                paired = development_records.measured_experience(store, development_ref,
                    expected_entry_digest=row["_entry_digest"])
                # Do not present an already collected card if a source or the
                # journal changed before the separate read snapshot.
                if paired != row["paired_research"]:
                    continue
            elif not refs and development_records.JOURNAL_FIELD not in row:
                # Legacy sessions remain readable; no backfill or new status.
                paired = development_records.legacy_experience(
                    store,row["session_id"],row.get("isolated_outcome_receipt"),row["_entry_digest"])
            if not paired:
                continue
        yield card(kind,row["status"],"operational",row["session_id"],row["at"],
                   row.get("question") or row.get("text") or row["origin"]["label"],
                   {"理解":short(row.get("understanding"),230),"仮説":short(row.get("hypothesis"),160),
                    "未解決":short(row.get("missing")),"状態":row["label"],"実測":row.get("outputs"),
                    "適用範囲":row.get("scope") or row.get("effect_status"),
                    "検索結果の解釈":short(row.get("interpretation"),190),"残った不足":short(row.get("remaining_gap")),
                    **({"方法の比較（探索のみ・未採用）":paired} if paired else {})},
                   extra=[*evidence,*([ref("operational",development_ref)] if development_ref else []),
                          *(ref("episodes",r["record_id"]) for r in provenance
                                     if r.get("origin")=="saved_memory" and r.get("record_id"))],part=key)
    from . import observation_experience
    for key,row in store.rows("operational",limit,kind=observation_experience.KIND):
        if outcome:=observation_experience.read(store,key):
            yield card("experiment",outcome["outcome"],"operational",key,row["at"],
                       observation_experience.LABEL,outcome)
    from ..learning.standing_method_review import measured_nonadoptions
    for key, row in measured_nonadoptions(store, limit):
        if not _stamp(row.get("at")):
            continue
        yield card("experiment","measured_no_adoption","operational",key,row["at"],
                   "学習方法の独立評価と不採用",
                   {"結果":"独立比較は完了したが、採用に必要な性能上の改善は確認されなかった。",
                    "扱い":"未採用の実測経験。確定知識や教師データではない。",
                    "再検討":"別の候補を評価するには未使用の独立評価範囲と新しい承認が必要。"})
    from ..learning import method_review_feedback
    if review := method_review_feedback.visible(store):
        key, row, measurements = review
        observed=measurements["recurring"]["observed_preflights"]
        yield card("experiment","measured_method_cost_without_causal_result","operational",key,row["at"],
                   "改善方法の学習時と継続利用時の費用・効果の見直し",
                   {"検討理由":measurements["reconsideration"]["signals"],
                    "観測した事前探索":observed["observed_fit_probes_subtotal"],
                    "隔離照合の呼び出し":observed["isolated_check_invocations"],
                    "範囲":"隔離前の実測作業。運用全体の対照効果は未測定。",
                    "再検証":"新しい課題で独立評価、既存能力維持、累積費用を別に比較する候補。未実行。",
                    "注意":"採用・継承・教師データを変更した記録ではない"})
    for key,row in store.rows("inquiry_threads",limit):
        if any(evaluation_refs(store,row.get(field)) for field in ("refs","question_refs","hypothesis_refs")):
            continue
        for idx,history in enumerate((row.get("history") or [])[-8:]):
            if not isinstance(history,dict) or history.get("hypothesis_updated") is not True:
                continue
            if evaluation_refs(store,history.get("evidence")):
                continue
            former,current=history.get("previous_hypothesis"),history.get("hypothesis")
            if not former or not current or former==current:
                continue
            sources=[]
            for r in (history.get("evidence") or [])[:4]:
                if not isinstance(r,dict) or not r.get("document_id"):
                    continue
                doc=store.get("observed_documents",r["document_id"],{})
                exact=resolve_source(r)
                coords=exact or r
                sources.append(ref("observed_documents",r["document_id"],file=short((exact or {}).get("file") or r.get("file") or doc.get("filename")),
                                   chunk=coords.get("chunk_id"),line=coords.get("line"),end_line=coords.get("end_line",coords.get("line")),
                                   sha256=r.get("sha256"),resolution="stored_range" if exact else "unresolved_range"))
            result=history.get("result") or {}
            measured=result.get("status")=="measured"
            source_label="、".join(f"{r['file']}:{r['line']}" for r in sources if r["resolution"]=="stored_range")
            detail={"以前":short(former),"変更後":short(current),"評価の種類":"保存資料内の局所照合" if measured else "未確認",
                    "判定":short(result.get("kind") or result.get("reason"),65),
                    "一致":result.get("consistent") if type(result.get("consistent")) is bool else None,
                    "根拠":source_label or "保存された変更記録。原文範囲は確認できず"}
            yield card("revision","provisional_revision","inquiry_threads",key,history.get("at"),
                       row.get("question") or current,detail,extra=sources,part=history.get("request_id") or digest([history.get("at"),former,current,idx]))
    lab_candidates={}
    for key,row in store.rows("evolution_candidates",limit*2):
        for eid in row.get("experiment_ids",[])[:4]:
            lab_candidates.setdefault(eid,(key,row))
    for key,row in store.rows("experiments",limit):
        candidate,link=lab_candidates.get(key,(None,{}))
        target=link.get("identified_problem") or row.get("task") or row.get("description")
        if not target and candidate is None:
            continue
        experiment={"課題":short(target),"合否":row.get("passed") if type(row.get("passed")) is bool else None,
                    "反復照合":row.get("repeatable") if type(row.get("repeatable")) is bool else None,
                    "スコア":row.get("score"),"範囲":"隔離評価。実運用の効果ではない"}
        yield card("experiment","measured_test" if row.get("repeatable") is True else "test_attempt",
                   "experiments",key,row.get("timestamp"),target,experiment,
                   extra=[ref("evolution_candidates",candidate)] if candidate else [])
    inherited=set(store.genome()["inherited_skill_ids"])
    growth={sid:(gid,item) for gid,item in store.rows("generation_history",limit)
            if item.get("status")=="adopted" for sid in item.get("skills",[])}
    linked_tasks={r["skill_id"]:(key,r) for key,r in store.rows("experience_learning",limit)
                  if r.get("skill_id") and r.get("state") in {"adopted","applied"}}
    for key,row in store.rows("skills",limit):
        gen,history=growth.get(key,(None,{}))
        evals=[(eid, r) for eid in row.get("evaluation_results",[])[:4] if (r:=store.get("experiments",eid))]
        task_key,learned=linked_tasks.get(key,(None,{}))
        target=learned.get("proposed_task") or row.get("description") or row.get("task")
        if not target:
            continue
        yield card("acquisition","adopted" if gen or key in inherited else "skill_record",
                   "skills",key,history.get("created_at") or (evals[0][1].get("timestamp") if evals else None),
                   target,{"能力":short(target),"採用世代":row.get("generation_acquired"),"現在継承中":key in inherited,
                           "独立評価":[{"合格":r.get("passed"),"スコア":r.get("score")} for _,r in evals],
                           "範囲":"採用・継承の記録。使用実績や効果そのものではない"},
                   extra=[*[ref("experiments",eid) for eid,_ in evals], *([ref("generation_history",gen)] if gen else []),
                          *([ref("experience_learning",task_key)] if task_key else [])])
    for key,row in store.rows("experience_learning",limit):
        if row.get("state") not in {"classified","applied","rejected","failed","adopted"}:
            continue
        name=row.get("question") or row.get("proposed_task")
        if name:
            yield card("activity","measured_operation" if row["state"]=="applied" else "diagnostic_record",
                       "experience_learning",key,row.get("at"),name,{"状態":row["state"],"不足の分類":row.get("gap"),
                        "提案":short(row.get("proposed_task")),"暫定の処理結果":short((row.get("result") or {}).get("outputs"),80),
                        "範囲":"診断・再適用。実運用への効果は未測定"})
    for key,row in store.rows("history",limit):
        if row.get("error") or row.get("kind") not in {"research","consolidate","learn","self_evaluate","experiment","improve","revisit"}:
            continue
        name=row.get("hypothesis")
        if name:
            goals=[ref("goals",gid) for gid in (row.get("goal_ids") or [])[:3] if store.get("goals",gid)]
            evidence=[ref("episodes",eid) for eid in (row.get("result_evidence_ids") or [])[:3] if store.get("episodes",eid)]
            yield card("activity","executed_activity","history",key,row.get("timestamp"),name,
                       {"種類":row["kind"],"記録された情報利得":row.get("gain"),
                        "範囲":"処理の記録。関心の存在や成果の正しさを自動確定しない"},extra=goals+evidence)
    for key,row in store.rows("operational",limit,kind="grounded_activity_result"):
        data=row.get("result") or {}
        aim=data.get("related_question") or (store.get("thoughts",row.get("thought_id",""),{}).get("question"))
        if aim and row.get("state") in {"reviewed","classified","applied","adopted"}:
            table="inquiry_threads" if row.get("route")=="local_inquiry" else "experience_learning"
            yield card("activity","executed_local_check" if row.get("measured") and table=="inquiry_threads"
                       else "diagnostic_record","operational",key,row.get("at"),aim,
                       {"種類":row.get("route"),"判定":row.get("decision"),"一致":data.get("consistent"),
                        "不足":data.get("gap"),"範囲":data.get("scope") or "ローカル活動の記録。外部の事実は確定しない"},
                       extra=[ref(table,row["source_record"])] if row.get("source_record") else [])
    for key,row in store.rows("operational",limit,kind="inquiry_resolution"):
        data=row.get("result") or {}
        for interpretation in (row.get("interpretations") or [])[-2:]:
            source=interpretation["ref"]
            snap=store.get("observed_documents",source["document_id"],{})
            if (snap.get("status")!="complete" or snap.get("sha256")!=source["sha256"]
                    or evaluation_only(store,snap)):
                continue
            yield card("activity","provisional_document_interpretation","operational",key,row.get("at"),row["question"],
                       {"解釈":short(interpretation["interpretation"],230),"原文引用":interpretation["quote"],
                        "不足":interpretation["gap"],"範囲":"資料に基づくモデルの解釈。実測や外部事実の確定ではない"},
                       part=interpretation["context_id"],extra=[ref("inquiry_threads",row["origin_id"]),ref("observed_documents",source["document_id"],
                           chunk=source["chunk_id"],line=source["line"],end_line=source["end_line"],sha256=source["sha256"])])
        if (not row.get("question") or row.get("state") not in {"completed","waiting","rejected"}
                or evaluation_refs(store,row.get("reference_ids"))
                or any(evaluation_refs(store,x.get("ref")) for x in row.get("interpretations",[]) if isinstance(x,dict))):
            continue
        yield card("activity","recorded_inquiry_resolution","operational",key,row.get("at"),row["question"],
                   {"不足":row.get("gap"),"必要なもの":short(row.get("missing")),"選択":row.get("selected"),
                    "結果":data.get("status"),"出力":short(data.get("outputs"),100),"範囲":data.get("scope"),
                    "判断":short(row.get("selection_reason")),
                    "暫定の修正仮説":short((data.get("feedback") or {}).get("provisional_revision")),
                    "残る問い":short((data.get("feedback") or {}).get("next_question")),
                    "仮説とは別の計算上の予測照合":(data.get("feedback") or {}).get("hypothesis_assessment")},
                   extra=[ref("inquiry_threads",row["origin_id"]),
                          *(ref("observed_documents",doc) for doc in row.get("reference_ids",[])[:4])])
    for key,row in store.rows("operational",limit,kind="cognitive_center"):
        for item in row.get("findings",[])[-2:]:
            source=resolve_source(item.get("ref"))
            if not source or item.get("quote") not in source["text"]:
                continue
            yield card("activity","provisional_document_interpretation","operational",key,row.get("at"),
                       row.get("focus") or item.get("question") or item["finding"],
                       {"解釈":item["finding"],"暫定仮説":item["hypothesis"],"未解決":item["question"],
                        "原文":item["quote"],"暫定目的":row.get("provisional_goal",{}).get("purpose"),
                        "範囲":"引用を照合したモデル解釈。実測・意味の独立検証ではない"},
                       part=digest([item["finding"],item["quote"]]),
                       extra=[ref("observed_documents",source["document_id"],file=source["file"],
                                  line=source["line"],end_line=source["end_line"],sha256=source["sha256"])])
    for key,row in store.rows("observation_reviews",limit):
        if row.get("state") not in {"reviewed","complete","provisional","done","analyzed","accepted"}:
            continue
        doc=store.get("observed_documents",row.get("document_id",""),{})
        if evaluation_only(store,doc):
            continue
        artifacts=row.get("artifacts") or {}
        verified=artifacts.get("observation") or {}
        claim=artifacts.get("question") or {}
        if doc and verified.get("status")=="accepted":
            yield card("observation","source_observation","observation_reviews",key,row.get("at"),doc.get("filename"),
                       {"資料内の観測":short(verified.get("text")),"暫定の問い":short(claim.get("text")),
                        "範囲":"原文の記録。資料中の主張を事実とは断定しない"},
                       extra=[ref("observed_documents",doc["id"],file=doc.get("filename"),sha256=doc.get("sha256"))])
    for key,row in store.rows("knowledge_claims",limit):
        if evaluation_provenance(store,row.get("provenance")):
            continue
        confidence=row.get("confidence")
        has_support=bool(row.get("evidence") and type(confidence) in {float,int} and confidence>=.75
                         and row.get("kind") in {"fact","observation","verified"}
                         and not (row.get("conflict") or row.get("contradictions")))
        name=" ".join(short(row.get(x),36) for x in ("subject","predicate","value")).strip()
        if name:
            yield card("knowledge","supported_knowledge_record" if has_support else "unverified_knowledge_record",
                       "knowledge_claims",key,row.get("updated_at") or row.get("timestamp") or row.get("provenance",{}).get("retrieved_at"),name,
                       {"根拠":short(row.get("evidence")),"主張の種類":row.get("kind"),"範囲":"知識台帳の登録状態。独立した実測とは別"})
    for key,row in store.rows("episodes",limit):
        if (row.get("kind") not in {"dialogue","assistant"} or row.get("reply_failed") or row.get("spontaneous")
                or evaluation_provenance(store,row.get("provenance"))):
            continue
        text=short(row.get("text"))
        if text:
            yield card("dialogue","recorded_utterance","episodes",key,row.get("timestamp"),text,
                       {"発言者":"EVA" if row["kind"]=="assistant" else "利用者","範囲":"発言の記録。発言内容の事実性は未検証"},
                       parents=[row.get("provenance",{}).get("conversation_event")])


def select(store,query,*,mode,event=None,before_turn=None,exclude_tables=(),strict=False):
    families,recent,explicit=scope(query,mode)
    if mode=="dialogue" and not explicit:
        return [],False
    expected=set().union(*(EXPECTED[k] for k in families)) if families else set()
    content=(event or {}).get("content",{})
    excluded={before_turn,(event or {}).get("id")}
    anchors={x for x in [*content.get("result_evidence_ids",[]),*content.get("goal_ids",[]),
                         *(event or {}).get("related_memory_ids",[])] if isinstance(x,str)}
    # Reuse observed semantic concepts/aliases, not topic labels invented by
    # this filter. Require a shared concept or multiple independent terms;
    # scope, recency and record type never suffice on their own.
    query_terms=source_terms(query)
    semantic=[]
    if strict:
        from .continuity import key as norm
        text=norm(query)
        for _,concept in store.rows("concepts",180):
            names=tuple(n for n in map(norm,[str(concept.get("name") or ""),
                *(str(x) for x in (concept.get("aliases") or [])[:6])]) if len(n)>=4)
            if any(n in text for n in names):
                semantic.append(names)
    clock=_stamp(now())
    options=[]
    broad_history=recent or bool(re.search(r"履歴|一覧|経緯|これまで|以前|過去|記録|history|recent",query,re.I))
    extended = mode=="activity" and store.get("operational","inference",{}).get("multi") and not recent
    for item in read_cards(store,limit=112) if extended else read_cards(store):
        if item["refs"][0]["table"] in exclude_tables:
            continue
        if any(r["id"] in excluded for r in item["refs"]) or excluded.intersection(item["parents"])-{None}:
            continue
        linked=bool(anchors & {r["id"] for r in item["refs"]})
        affinity=topic_score(query,item["headline"])
        ts=_stamp(item["at"])
        if recent and (not ts or not 0<=clock-ts<=30*86400) and not linked:
            continue
        right=item["kind"] in expected
        alias=False
        if strict and not linked:
            key_text=norm(item["headline"])
            alias=any(any(n in key_text for n in names) for names in semantic)
            independent=len(query_terms & source_terms(item["headline"]))
            if not (alias or (independent>=2 and overlap(query,item["headline"])>=.14)):
                continue
        if mode=="activity":
            if not (linked or (strict and alias) or (affinity>=.20 and (right or affinity>=.33)) or (explicit and recent and right)):
                continue
        elif not (linked or (strict and alias) or affinity>=.42 or (right and (broad_history or affinity>=.18))):
            continue
        if strict and not linked:
            # This policy can reorder only already-admissible experience cards.
            # Use the standard retention input and stored importance when present.
            record=store.get(item["refs"][0]["table"],item["refs"][0]["id"],{})
            importance=record.get("importance",.5) if isinstance(record,dict) else .5
            importance=min(1.,max(0.,float(importance))) if type(importance) in {float,int} else .5
            retention=1/(1+max(0.,clock-ts)/86400) if ts else 0.
            predicted=policy_value(store,"policy:memory_rank",[affinity,importance,retention],affinity)
            affinity += max(-.12,min(.12,predicted-affinity))
        options.append((linked,right,affinity,ts,item))
    options.sort(key=lambda r:(-int(r[0]),-int(r[1]),-(r[3] if recent else r[2]),-(r[2] if recent else r[3]),r[4]["id"]))
    picked=[]
    seen=set()
    for _,right,_,_,item in options:
        if not right and explicit and picked:
            continue
        stamp=(item["kind"],item["refs"][0]["id"])
        if stamp in seen:
            continue
        seen.add(stamp)
        picked.append(item)
        if len(picked)>=(6 if extended else 3):
            break
    return picked,explicit


def describe(item):
    return {"種類":item["kind"],"状態":item["status"],"日時":item["at"],"対象":item["headline"],**item["details"]}


def label(item):
    names={"revision":"仮説変更","experiment":"実験","acquisition":"能力獲得","activity":"活動",
           "observation":"資料観測","knowledge":"知識台帳","dialogue":"会話"}
    return f"{names[item['kind']]} {item['refs'][0]['id'][:10]}"


def receipt(store, key, consumer, items, *, supplied=(), cited=(), mode=""):
    if not items:
        return
    refs=[]
    for item in items:
        eid=item["id"]
        refs.append({"id":eid,"kind":item["kind"],"status":item["status"],"headline":item["headline"],
                     "sources":item["refs"],"retrieved":True,"supplied":eid in supplied,"cited":eid in cited})
    if refs:
        store.put("experience_access",key,{"at":now(),"consumer":consumer,"mode":mode,"references":refs})
        for old,_ in store.rows("experience_access",201)[200:]:
            store.delete("experience_access",old)
